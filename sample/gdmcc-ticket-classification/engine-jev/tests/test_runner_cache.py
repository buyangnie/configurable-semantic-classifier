import json

import pytest
from semantic_classifier import DecisionError

from engine_jev.cache import load_stage1_cache, run_stage1_cache, sweep_shortlist_recall
from engine_jev.classifier import PlanBResult, Stage1Result
from engine_jev.dataset import TicketCase
from engine_jev.runner import run_evaluation


def cases():
    return [
        TicketCase("c1", "t1", "d1", "L1", "A"),
        TicketCase("c2", "t2", "d2", "L1", "B"),
        TicketCase("c3", "t3", "d3", "L2", "C"),
    ]


def fake_plan_result(choice="A"):
    order = [choice] + [c for c in ("A", "B", "C", "OTHER") if c != choice]
    scores = tuple((code, 1.0 if i == 0 else 0.0) for i, code in enumerate(order))
    s2_scores = (
        (choice, 0.8),
        (order[1], 0.2),
    )
    return PlanBResult(
        choice_level2=choice,
        choice_level1="L1" if choice in ("A", "B") else ("L2" if choice == "C" else "LX"),
        stage1_choice=choice,
        stage1_scores=scores,
        stage2_scores=s2_scores,
        shortlist=(order[0], order[1]),
        candidates=(order[0], order[1], "OTHER"),
        stage1_ms=100.0,
        stage2_ms=50.0,
    )


def test_runner_persistence_resume_and_manifest_guard(tmp_path):
    out = tmp_path / "run"
    calls = []

    def predict(case):
        calls.append(case.id)
        return fake_plan_result(case.level2)

    manifest = {"fallback_labels": ["OTHER"], "tag": 1}
    summary = run_evaluation(predict, cases(), out, manifest)
    assert summary["complete"] is True and summary["total"] == 3
    assert summary["top1"] == 1.0 and summary["level2_accuracy"] == 1.0
    assert "level1_accuracy" not in summary and "by_level1" not in summary
    assert calls == ["c1", "c2", "c3"]

    with pytest.raises(ValueError, match="not empty"):
        run_evaluation(predict, cases(), out, manifest)

    resumed = run_evaluation(
        lambda c: (_ for _ in ()).throw(AssertionError("should not call")),
        cases(),
        out,
        manifest,
        resume=True,
    )
    assert resumed["level2_accuracy"] == 1.0

    with pytest.raises(ValueError, match="manifest mismatch"):
        run_evaluation(predict, cases(), out, {"tag": 2}, resume=True)


def test_runner_error_isolation_and_resume_missing_only(tmp_path):
    out = tmp_path / "run"
    fail_ids = {"c2"}

    def flaky(case):
        if case.id in fail_ids:
            raise DecisionError("transient timeout", model_call_ms=12.5)
        return fake_plan_result(case.level2)

    summary = run_evaluation(
        flaky, cases(), out, {"fallback_labels": ["OTHER"]}, max_consecutive_errors=5
    )
    assert summary["complete"] is False and summary["missing"] == 1
    assert summary["level2_accuracy"] == 1.0  # scored over the 2 successful cases

    fail_ids.clear()
    resumed = run_evaluation(flaky, cases(), out, {"fallback_labels": ["OTHER"]}, resume=True)
    assert resumed["complete"] is True and resumed["total"] == 3
    lines = (out / "predictions.jsonl").read_text().splitlines()
    assert len(lines) == 3  # no duplicate records for already completed cases


def test_runner_circuit_breaker_writes_partial_summary(tmp_path):
    out = tmp_path / "run"

    def always_down(case):
        raise DecisionError("server down")

    with pytest.raises(RuntimeError, match="consecutive"):
        run_evaluation(
            always_down,
            cases(),
            out,
            {"fallback_labels": []},
            max_consecutive_errors=2,
        )
    partial = json.loads((out / "summary.json").read_text())
    assert partial["complete"] is False and partial["missing"] == 3


def test_stage1_cache_resume_reuse_and_offline_sweep(tmp_path):
    cache_dir = tmp_path / "cache"
    labels = ["A", "B", "C", "OTHER"]
    manifest = {"stage1_signature": "sig1", "dataset_sha256": "ds1", "labels": labels}

    # c2 (expected B) ranks 2nd so sweep recall can be checked precisely.
    def predict(case):
        expected = case.level2
        rest = [code for code in labels if code != expected]
        base = {expected: 0.6, rest[0]: 0.2, rest[1]: 0.15, rest[2]: 0.05}
        if case.id == "c2":
            base = {"A": 0.5, "B": 0.4, "C": 0.05, "OTHER": 0.05}
        ordered = tuple(sorted(base.items(), key=lambda kv: (-kv[1], kv[0])))
        return Stage1Result(choice=ordered[0][0], scores=ordered, model_call_ms=10.0)

    summary = run_stage1_cache(predict, cases(), cache_dir, manifest)
    assert summary["complete"] is True

    loaded = load_stage1_cache(
        cache_dir, expected_stage1_signature="sig1", expected_dataset_sha256="ds1"
    )
    assert len(loaded) == 3 and loaded["c2"].choice == "A"

    swept = sweep_shortlist_recall(cache_dir, [1, 2, 4])
    assert swept["stage1_top1"] == pytest.approx(2 / 3)
    assert [row["recall"] for row in swept["recall_by_k"]] == [pytest.approx(2 / 3), 1.0, 1.0]

    with pytest.raises(ValueError, match="different stage1 rules"):
        load_stage1_cache(
            cache_dir, expected_stage1_signature="sig2", expected_dataset_sha256="ds1"
        )
    with pytest.raises(ValueError, match="different dataset"):
        load_stage1_cache(
            cache_dir, expected_stage1_signature="sig1", expected_dataset_sha256="ds2"
        )


def test_stage1_cache_retries_only_failed_rows(tmp_path):
    cache_dir = tmp_path / "cache"
    manifest = {"stage1_signature": "sig", "dataset_sha256": "ds", "labels": list("AB")}
    fail = {"b"}

    def predict(case):
        if case.id in fail:
            raise DecisionError("timeout")
        return Stage1Result(choice="A", scores=(("A", 1.0), ("B", 0.0)), model_call_ms=5.0)

    cs = [
        TicketCase("a", "t", "d", "L", "A"),
        TicketCase("b", "t", "d", "L", "A"),
    ]
    out = run_stage1_cache(predict, cs, cache_dir, manifest, max_consecutive_errors=5)
    assert out["complete"] is False and out["cached"] == 1
    fail.clear()
    out2 = run_stage1_cache(predict, cs, cache_dir, manifest, resume=True)
    assert out2["complete"] is True and out2["cached"] == 2
