from pathlib import Path

from engine_jev.classifier import PlanBClassifier
from engine_jev.dataset import TicketCase


def _fake_response(probs_by_name):
    return {"answers": {"question": {"type": "choice", "probabilities": probs_by_name}}}


def test_two_stage_shortlist_and_forced_fallback(toy_env, monkeypatch):
    calls = []

    def fake_decide(settings, payload):
        criteria = payload["questions"]["question"]["criteria"]
        names = list(criteria)
        calls.append((criteria, payload["state"]))
        probs = dict.fromkeys(names, 0.0)
        if len(names) == 4:
            probs["Beta"] = 0.4
            probs["Alpha"] = 0.35
            probs["Gamma"] = 0.2
            probs["Fallback"] = 0.05
            elapsed = 11.0
        else:
            assert set(names) == {"Alpha", "Beta", "Fallback"}
            assert "Gamma" not in names
            assert "Alpha definition" in criteria["Alpha"]
            probs["Alpha"] = 0.8
            probs["Beta"] = 0.15
            probs["Fallback"] = 0.05
            elapsed = 7.0
        return _fake_response(probs), elapsed

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)
    rules_path, models_path, _ = toy_env
    planner = PlanBClassifier(
        rules_path, models_path=models_path, candidate_k=2, stage1_fields=("definition",)
    )
    case = TicketCase("id1", "标题", "正文", "L1", "A")
    result = planner.predict(case)

    assert result.stage1_choice == "B"
    assert result.shortlist == ("B", "A")
    assert result.candidates == ("B", "A", "OTHER")
    assert result.choice_level2 == "A"
    assert result.choice_level1 == "L1"
    assert result.stage1_ms == 11.0 and result.stage2_ms == 7.0
    assert len(calls) == 2
    assert calls[0][1] == "工单标题：标题\n工单描述：正文"


def test_fallback_not_duplicated_when_already_in_shortlist(toy_env, monkeypatch):
    def fake_decide(settings, payload):
        names = list(payload["questions"]["question"]["criteria"])
        if len(names) == 4:
            probs = {"Alpha": 0.05, "Beta": 0.05, "Gamma": 0.1, "Fallback": 0.8}
            elapsed = 3.0
        else:
            assert names == ["Gamma", "Fallback"]
            probs = {"Gamma": 0.9, "Fallback": 0.1}
            elapsed = 2.0
        return _fake_response(probs), elapsed

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)
    rules_path, models_path, _ = toy_env
    planner = PlanBClassifier(rules_path, models_path=models_path, candidate_k=2)
    result = planner.predict_text("正文")
    assert result.shortlist == ("OTHER", "C")
    assert result.candidates == ("OTHER", "C")
    assert result.choice_level2 == "C"


def test_stage1_definition_include_fields_keep_full_rules_in_stage2(toy_env, monkeypatch):
    seen = []

    def fake_decide(settings, payload):
        criteria = payload["questions"]["question"]["criteria"]
        seen.append(criteria)
        probs = {name: 1.0 / len(criteria) for name in criteria}
        return _fake_response(probs), 5.0

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)
    rules_path, models_path, _ = toy_env
    planner = PlanBClassifier(
        rules_path,
        models_path=models_path,
        candidate_k=2,
        stage1_fields=("definition", "include"),
    )
    result = planner.predict_text("正文")

    assert planner.stage1_fields == ("definition", "include")
    assert result.shortlist == ("A", "B")
    s1_criteria, s2_criteria = seen
    assert set(s1_criteria) == {"Alpha", "Beta", "Gamma", "Fallback"}
    assert "Alpha definition" in s1_criteria["Alpha"]
    assert "Include Alpha include" in s1_criteria["Alpha"]
    assert "Exclude" not in s1_criteria["Alpha"]
    assert "E.g." not in s1_criteria["Alpha"]
    assert len(s2_criteria) == 3
    for text in s2_criteria.values():
        assert "Include " in text
        assert "Exclude " in text
        assert "E.g. " in text


def test_k32_models_config_keeps_stage1_signature_and_server_margin():
    root = Path(__file__).resolve().parents[1]
    rules = root / "config" / "rules.json"
    base = PlanBClassifier(
        rules,
        models_path=root / "config" / "models.json",
        candidate_k=8,
        stage1_fields=("definition", "include"),
    )
    wide = PlanBClassifier(
        rules,
        models_path=root / "config" / "models-s1inc.json",
        candidate_k=32,
        stage1_fields=("definition", "include"),
    )
    assert base.stage1_signature == wide.stage1_signature
    assert base.full_signature == wide.full_signature
    assert wide.candidate_k == 32
    assert wide.settings["max_request_bytes"] == 64500
    assert wide.settings["max_request_bytes"] < 65536


def test_stage2_levers_default_off_and_fallback_rank_gate(toy_env, monkeypatch):
    captured = []

    def fake_decide(settings, payload):
        q = payload["questions"]["question"]
        names = list(q["criteria"])
        captured.append((names, q["instructions"], q["criteria"]))
        probs = dict.fromkeys(names, 0.0)
        if len(names) == 4:
            # S1 ranking: Gamma(0.5) > Beta(0.25) > Fallback(0.2) > Alpha(0.05)
            probs.update({"Gamma": 0.5, "Beta": 0.25, "Fallback": 0.2, "Alpha": 0.05})
        else:
            for n in names:
                probs[n] = 1.0 / len(names)
        return _fake_response(probs), 3.0

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)
    rules_path, models_path, _ = toy_env

    default_planner = PlanBClassifier(rules_path, models_path=models_path, candidate_k=2)
    assert default_planner.stage2_instructions is None
    assert default_planner.stage2_preserve_order is False
    assert default_planner.fallback_max_rank is None
    default_res = default_planner.predict_text("正文")
    assert default_res.candidates == ("C", "B", "OTHER")

    gated = PlanBClassifier(
        rules_path,
        models_path=models_path,
        candidate_k=2,
        fallback_max_rank=2,
        stage2_preserve_order=True,
        stage2_instructions="只看主诉裁决。",
    )
    gated_res = gated.predict_text("正文")
    assert gated_res.shortlist == ("C", "B")
    assert gated_res.candidates == ("C", "B")
    names, instructions, criteria = captured[-1]
    assert names == ["Gamma", "Beta"]
    assert instructions.startswith("只看主诉裁决。\n")
    assert "G1 Use description." in instructions
    assert "Exclude " in criteria["Gamma"]


def test_stage2_fields_filter_samples_and_keep_default_full(toy_env, monkeypatch):
    seen = []

    def fake_decide(settings, payload):
        q = payload["questions"]["question"]
        seen.append(q["criteria"])
        names = list(q["criteria"])
        probs = {name: 1.0 / len(names) for name in names}
        return _fake_response(probs), 2.0

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)
    rules_path, models_path, _ = toy_env
    planner = PlanBClassifier(
        rules_path,
        models_path=models_path,
        candidate_k=2,
        stage2_fields=("definition", "exclude"),
    )
    planner.predict_text("正文")
    s2_criteria = seen[-1]
    assert all("Exclude " in text and "E.g. " not in text and "Include " not in text for text in s2_criteria.values())

    default_planner = PlanBClassifier(rules_path, models_path=models_path, candidate_k=2)
    default_planner.predict_text("正文")
    assert all("E.g. " in text for text in seen[-1].values())


def test_bracket_tournament_reranks_small_groups_then_final(toy_env, monkeypatch):
    # toy_env has 4 options (A, B, C, OTHER). Use 6 options for 2 groups of 3.
    import json

    raw = {
        "intent": {
            "instructions": "Classify.",
            "global_rules": [{"id": "G1", "text": "Use facts."}],
            "options": [
                {
                    "id": f"L{i}",
                    "name": f"N{i}",
                    "definition": f"d{i}",
                    "include": [f"inc{i}"],
                    "exclude": [f"exc{i}"],
                    "samples": [f"s{i}"],
                }
                for i in range(6)
            ],
        },
        "label_meta": {f"L{i}": {"level1": "Top", "type": "specific"} for i in range(6)},
    }
    import pytest

    rp = toy_env[0]
    rp.write_text(json.dumps(raw), encoding="utf-8")

    calls = []

    def fake_decide(settings, payload):
        names = list(payload["questions"]["question"]["criteria"])
        calls.append(names)
        # S1 strict ranking: L5 > L4 > L3 > L2 > L1 > L0
        if len(names) == 6:
            vals = [0.06, 0.09, 0.12, 0.15, 0.23, 0.35]
            probs = {f"N{i}": vals[i] for i in range(6)}
            return _fake_response(probs), 4.0
        # group1 has N5, N4, N3 -> pick N3 and N4 (N5 excluded by group rerank!)
        # group2 has N2, N1, N0 -> pick N1 and N2
        # final pool order is S1 order among winners -> [N4, N3, N2, N1] -> 4 finalists
        probs = {n: 0.05 for n in names}
        for target in ("N4", "N3", "N1", "N2"):
            if target in names:
                probs[target] = 0.0
        if len(names) == 3:
            if "N5" in names:
                probs["N3"], probs["N4"], probs["N5"] = 0.6, 0.3, 0.1
            else:
                probs["N1"], probs["N2"], probs["N0"] = 0.5, 0.4, 0.1
        else:
            assert len(names) == 4
            probs["N1"] = 0.7
            probs["N4"] = 0.2
            probs["N3"] = 0.06
            probs["N2"] = 0.04
        return _fake_response(probs), 2.0

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)
    planner = PlanBClassifier(
        rp,
        models_path=toy_env[1],
        candidate_k=6,
        bracket_groups=2,
        bracket_advance=2,
    )
    res = planner.predict_text("工单正文")

    assert res.shortlist == ("L5", "L4", "L3", "L2", "L1", "L0")
    # group winners: from G1 (N5,N4,N3) top2 are N3,N4; from G2 (N2,N1,N0) top2 are N1,N2
    # sorted by S1 rank: N4(rank2), N3(rank3), N2(rank4), N1(rank5)
    assert res.candidates == ("L4", "L3", "L2", "L1")
    assert res.choice_level2 == "L1"
    assert [s[0] for s in res.stage2_scores][0] == "L1"
    assert len(calls) == 4
    assert len(calls[0]) == 6 and all(len(c) == 3 for c in calls[1:3]) and len(calls[3]) == 4
    assert res.stage2_ms == 6.0
    assert res.stage1_ms == 4.0

    with pytest.raises(ValueError):
        PlanBClassifier(rp, models_path=toy_env[1], candidate_k=3, bracket_groups=2)
