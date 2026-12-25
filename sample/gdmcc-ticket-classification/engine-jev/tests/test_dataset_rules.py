import json
from pathlib import Path

import pytest
from semantic_classifier import Classifier
from semantic_classifier.config import load_rules

from engine_jev.classifier import PlanBClassifier
from engine_jev.dataset import (
    format_ticket_text,
    load_cases,
    read_ids_file,
    select_cases,
    select_cases_by_ids,
)
from engine_jev.rules import build_stage1_rules, build_stage2_rules, core_rules, label_levels

ENGINE_ROOT = Path(__file__).resolve().parents[1]


def test_repository_rules_config_is_valid_and_compact_stage1_fits_budget():
    rules_path = ENGINE_ROOT / "config" / "rules.json"
    models_path = ENGINE_ROOT / "config" / "models.json"
    full = Classifier(core_rules(load_rules(rules_path)), models=models_path)
    assert len(full.labels) == 243
    assert "redirect_to_human" not in full.labels
    levels = label_levels(json.loads(rules_path.read_text(encoding="utf-8")))
    assert len(levels) == 243 and len(set(levels.values())) == 33

    compact = Classifier(
        core_rules(build_stage1_rules(load_rules(rules_path), ("definition",))),
        models=models_path,
    )
    long_ticket = format_ticket_text("标题" * 100, "描述" * 1500)
    payload = compact.request(long_ticket)
    size = len(json.dumps(payload, ensure_ascii=False).encode())
    assert size < 60000
    assert "label_meta" not in json.dumps(payload, ensure_ascii=False)


def test_stage_projection_and_original_order(toy_env):
    _, _, rules = toy_env
    s1 = build_stage1_rules(rules, ("definition", "include"))
    assert "global_rules" in s1["intent"]
    for opt in s1["intent"]["options"]:
        assert "include" in opt and "exclude" not in opt and "samples" not in opt

    s2 = build_stage2_rules(rules, ["C", "A"])
    assert [o["id"] for o in s2["intent"]["options"]] == ["A", "C"]
    assert "exclude" in s2["intent"]["options"][0]

    s2_ordered = build_stage2_rules(
        rules, ["C", "A", "C"], instructions="Custom S2 discipline", preserve_order=True
    )
    assert [o["id"] for o in s2_ordered["intent"]["options"]] == ["C", "A"]
    assert s2_ordered["intent"]["instructions"] == "Custom S2 discipline"
    assert "global_rules" in s2_ordered["intent"]
    with pytest.raises(ValueError):
        build_stage2_rules(rules, ["A", "B"], instructions="   ")

    with pytest.raises(ValueError):
        build_stage1_rules(rules, ("include",))
    with pytest.raises(ValueError):
        build_stage2_rules(rules, ["A"])


def test_dataset_loading_never_exposes_metadata_and_checks_levels(tmp_path):
    label_levels_map = {"A": "L1", "B": "L1"}
    rows = [
        {
            "id": "t1",
            "input": {"title": "标题1", "description": "正文1"},
            "label": {"level1": "L1", "level2": "A"},
            "metadata": {"工单类型": "SECRET_META_VALUE"},
        },
        {
            "id": "t2",
            "input": {"title": "标题2", "description": "正文2"},
            "label": {"level1": "L1", "level2": "B"},
            "metadata": {},
        },
        {
            "id": "t3",
            "input": {"title": "标题3", "description": "正文3"},
            "label": {"level1": "L1", "level2": "A"},
        },
    ]
    (tmp_path / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    cases = load_cases(tmp_path, "train", label_levels=label_levels_map)
    assert len(cases) == 3
    assert all("SECRET_META_VALUE" not in c.text for c in cases)
    assert cases[0].text == "工单标题：标题1\n工单描述：正文1"
    assert select_cases(cases, 2, seed=7) == select_cases(cases, 2, seed=7)
    assert len(select_cases(cases, 99, seed=1)) == 3

    rows[0]["label"]["level1"] = "WRONG"
    (tmp_path / "test.jsonl").write_text(json.dumps(rows[0], ensure_ascii=False) + "\n")
    with pytest.raises(ValueError, match="level1"):
        load_cases(tmp_path, "test", label_levels=label_levels_map)

    with pytest.raises(ValueError):
        format_ticket_text(" ", "")


def test_v5a_rules_keep_stage1_signature_and_touch_only_five_labels():
    root = ENGINE_ROOT / "docs" / "rule_snapshots"
    v3_path = root / "rules-v3-65fed0e9.json"
    v5a_path = root / "rules-v5a.json"
    v3 = PlanBClassifier(v3_path, models_path=ENGINE_ROOT / "config" / "models.json")
    v5a = PlanBClassifier(v5a_path, models_path=ENGINE_ROOT / "config" / "models.json")
    assert v5a.stage1_signature == v3.stage1_signature
    assert v5a.full_signature != v3.full_signature
    raw3 = json.loads(v3_path.read_text(encoding="utf-8"))
    raw5 = json.loads(v5a_path.read_text(encoding="utf-8"))
    changed = {
        a["id"] for a, b in zip(raw3["intent"]["options"], raw5["intent"]["options"], strict=True) if a != b
    }
    assert changed == {
        "未经同意订购流量包",
        "前单未解决/再次跟进",
        "产品依赖条件校验失败",
        "多项移动资费争议",
        "多项独立诉求并列",
    }
    for a, b in zip(raw3["intent"]["options"], raw5["intent"]["options"], strict=True):
        assert a["definition"] == b["definition"]


def test_select_cases_by_ids_and_ids_file_formats(tmp_path):
    label_levels_map = {"A": "L1", "B": "L1"}
    rows = [
        {
            "id": f"t{i}",
            "input": {"title": f"t{i}", "description": "d"},
            "label": {"level1": "L1", "level2": "A"},
        }
        for i in range(5)
    ]
    (tmp_path / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    cases = load_cases(tmp_path, "train", label_levels=label_levels_map)
    assert [c.id for c in select_cases_by_ids(cases, ["t3", "t1", "t3"])] == ["t1", "t3"]
    with pytest.raises(ValueError, match="not found"):
        select_cases_by_ids(cases, ["t1", "missing"])

    plain = tmp_path / "plain.txt"
    plain.write_text("t3\nt1\nt3\n", encoding="utf-8")
    assert read_ids_file(plain) == ["t3", "t1"]

    jsonl = tmp_path / "ids.jsonl"
    jsonl.write_text('{"id": "t2", "extra": 1}\n{"id": "t4"}\n', encoding="utf-8")
    assert read_ids_file(jsonl) == ["t2", "t4"]

    arr = tmp_path / "ids.json"
    arr.write_text(json.dumps(["t5", {"id": "t0"}]), encoding="utf-8")
    assert read_ids_file(arr) == ["t5", "t0"]
