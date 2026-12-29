"""Scores use the fixed denominator even if the endpoint failed."""

from types import SimpleNamespace

import pytest
from evaluation.metrics import score


def test_failed_and_short_predictions_use_fixed_denominators():
    cases = [SimpleNamespace(id=k, expected=c) for k, c in zip("1234", "AABB", strict=True)]
    ranks = {"1": ["A"], "2": ["B", "A"], "3": ["B"]}
    result = score(cases, ranks)
    assert result["missing"] == 1
    assert result["hits"] == {1: 2, 3: 3, 5: 3, 10: 3}
    assert result["macro_f1"] == pytest.approx(((2 / 3) + (1 / 2)) / 2)
    assert result["per_label"]["A"]["precision"] == 1.0
    assert result["per_label"]["B"]["recall"] == 0.5


def test_call_usage_includes_retries_and_failed_sessions():
    from evaluation.metrics import resources

    def call(ms, ok, tokens):
        return {"ok": ok, "ms": ms, "input_tokens": tokens, "output_tokens": 0, "model": "m"}

    def row(case_id, session, start, end, calls):
        return {
            "id": case_id,
            "session": session,
            "calls": calls,
            "start_ns": start * 10**9,
            "end_ns": end * 10**9,
            "ok": calls[-1]["ok"],
            "ranking": ["A"],
        }

    rows = [
        row("a", "one", 0, 1, [call(600, False, 10), call(400, False, 20)]),
        row("b", "one", 0, 2, [call(2000, True, 30)]),
        row("a", "two", 5, 6, [call(1000, True, 40)]),
    ]
    stats = resources(rows)
    assert stats["requests"] == 3 + 1
    assert stats["failed_calls"] == 2
    assert stats["extra_calls"] == 2
    assert stats["first_call_successes"] == 1
    assert stats["input_tokens"]["per_call"] == 25
    assert stats["input_tokens"]["per_case"] == 50
    assert stats["output_tokens"]["per_case"] == 0
    assert stats["latency"]["mean_ms"] == 2000
    assert stats["wall_s"] == 3
    assert stats["throughput"] == pytest.approx(2 / 3)


def test_refusal_metrics_distinguish_false_blocks_from_misses():
    from evaluation.metrics import summary

    cases = [
        SimpleNamespace(id="C1", expected="BOT_REFUSAL"),
        SimpleNamespace(id="C2", expected="SI_00026"),
        SimpleNamespace(id="C3", expected="SI_00005"),
    ]
    rows = [
        {
            "id": k,
            "ok": True,
            "ranking": [prediction],
            "session": "one",
            "start_ns": 1,
            "end_ns": 1000,
            "calls": [
                {"ms": 0.001, "ok": True, "input_tokens": n, "output_tokens": None, "model": "m"}
            ],
        }
        for k, prediction, n in [
            ("C1", "SI_00005", 100),
            ("C2", "BOT_REFUSAL", 9),
            ("C3", "BOT_REFUSAL", 11),
        ]
    ]
    report = summary(cases, "checks", rows)
    refusal = report["per_label"]["BOT_REFUSAL"]
    assert refusal["missed"] == 1
    assert refusal["false_positives"] == 2
    assert report["resources"]["input_tokens"]["p95"] == 100
    assert report["resources"]["input_tokens"]["p50"] == 11
    assert report["resources"]["output_tokens"]["per_case"] is None


def test_three_model_overlap_does_not_double_count_the_qwen_baseline():
    from evaluation.metrics import overlap

    cases = [SimpleNamespace(id=str(i), expected="A") for i in range(4)]
    choices = {
        "d3": dict(enumerate("BAAB")),
        "jev": dict(enumerate("BABA")),
        "qwen4-base": dict(enumerate("ABBB")),
        "qwen4": dict(enumerate("BAAA")),
    }
    by_id = {k: {str(i): v for i, v in values.items()} for k, values in choices.items()}
    result = overlap(cases, by_id)
    assert result["all_correct"] == 1
    assert result["all_wrong"] == 1
    assert result["only_wrong"] == {"d3": 1, "jev": 1, "qwen4": 0}
    assert result["only_correct"] == {"d3": 0, "jev": 0, "qwen4": 0}


def test_timing_audit_handles_breaks_and_cross_split_overlap():
    from evaluation.metrics import overlapping_runs

    windows = {
        "d3/uat": [(10, 20), (50, 60)],
        "qwen4/uat": [(20, 30)],
        "qwen4/checks": [(49, 51)],
    }
    assert overlapping_runs(windows) == [["d3/uat", "qwen4/checks"]]


def test_wall_clock_and_http_time_stay_separate_after_sleep_and_resume():
    from evaluation.metrics import resources

    def item(session, start, end, ok, ms):
        return {
            "id": "S1",
            "session": session,
            "start_ns": start,
            "end_ns": end,
            "ok": ok,
            "ranking": ["A"],
            "calls": [{"ok": ok, "model": "m", "ms": ms, "input_tokens": 7, "output_tokens": 1}],
        }

    stats = resources(
        [
            item("a", 0, 305_000_000_000, False, 5000),
            item("b", 310_000_000_000, 310_500_000_000, True, 500),
        ]
    )
    assert stats["wall_s"] == 305.5
    assert stats["latency"]["mean_ms"] == 5500
    assert stats["success_latency"]["mean_ms"] == 500
    assert stats["throughput"] == pytest.approx(1 / 305.5)
    assert stats["serial_http_rate"] == pytest.approx(1 / 5.5)


def test_four_model_overlap_includes_two_correct_cases_without_assigning_a_sole_error():
    from evaluation.metrics import overlap

    cases = [SimpleNamespace(id="a", expected="A"), SimpleNamespace(id="b", expected="B")]
    choices = {
        "d3": {"a": "A", "b": "A"},
        "jev": {"a": "A", "b": "A"},
        "qwen4": {"a": "B", "b": "A"},
        "qwen36": {"a": "B", "b": "B"},
    }
    counts = overlap(cases, choices)
    assert counts["only_correct"]["qwen36"] == 1
    assert counts["two_correct"] == 1
    assert sum(counts["only_wrong"].values()) == 0
    assert counts["all_wrong"] == counts["all_correct"] == 0


def test_five_models_separate_two_and_three_correct_even_with_the_qwen_control():
    from evaluation.metrics import overlap

    cases = [SimpleNamespace(id=str(n), expected="A") for n in range(6)]
    models = ("d3", "jev", "qwen4", "qwen36", "qwen35")
    choices = {
        m: {case.id: "A" if int(case.id) > i else "B" for case in cases}
        for i, m in enumerate(models)
    }
    choices["qwen4-base"] = dict(choices["qwen35"])
    counts = overlap(cases, choices)
    assert counts["all_wrong"] == counts["all_correct"] == 1
    assert counts["only_correct"] == {m: int(m == "d3") for m in models}
    assert counts["only_wrong"] == {m: int(m == "qwen35") for m in models}
    assert counts["two_correct"] == counts["three_correct"] == 1


def test_remote_accounting_groups_routed_attempts_without_imputing_missing_costs():
    from evaluation.metrics import resources

    row = {
        "id": "S1",
        "ok": True,
        "ranking": ["A"],
        "session": "x",
        "start_ns": 0,
        "end_ns": 3_000_000_000,
        "calls": [
            {
                "ms": 1000,
                "ok": False,
                "provider": "Route 1",
                "model": "qwen/qwen3.6-27b",
                "cost": 0.002,
                "input_tokens": 3000,
                "output_tokens": 100,
                "reasoning_tokens": 90,
            },
            {
                "ms": 2000,
                "ok": True,
                "provider": "Route 2",
                "model": "qwen/qwen3.6-27b",
                "cost": 0.003,
                "input_tokens": 3001,
                "output_tokens": 200,
                "reasoning_tokens": 185,
            },
        ],
    }
    report = resources([row])
    assert report["providers"] == {"Route 1": 1, "Route 2": 1}
    first, second = report["provider_stats"]["Route 1"], report["provider_stats"]["Route 2"]
    assert first["failed_calls"] == 1 and first["p50_ms"] == 1000
    assert second["p50_ms"] == 2000 and second["recorded_cost"] == 0.003
    assert report["recorded_cost"] == pytest.approx(0.005)
    assert report["cost_samples"] == 2
    assert report["reasoning_tokens"]["total"] == 275
    del row["calls"][0]["cost"]
    del row["calls"][0]["reasoning_tokens"]
    partial = resources([row])
    assert partial["recorded_cost"] == pytest.approx(0.003)
    assert partial["cost_samples"] == 1
    assert partial["reasoning_tokens"]["total"] is None


def test_candidate_coverage_uses_only_actual_final_lists():
    from evaluation.metrics import resources

    def row(idx, size):
        return {
            "id": str(idx),
            "ok": size > 0,
            "ranking": [f"a{n}" for n in range(size)],
            "session": "s",
            "start_ns": idx * 2,
            "end_ns": idx * 2 + 1,
            "calls": [
                {"ms": 1.0, "ok": size > 0, "model": "m", "input_tokens": 8, "output_tokens": 2}
            ],
        }

    data = resources([row(i, n) for i, n in enumerate([0, 1, 2, 3, 5, 10])])
    assert data["single_candidate"] == 1
    assert data["candidate_coverage"] == {1: 5, 3: 3, 5: 2, 10: 1}


def test_output_failures_and_provider_count_mismatches_are_visible_in_report():
    from evaluation.metrics import summary
    from evaluation.reporting import sections

    cases = [SimpleNamespace(id=str(i), expected="BOT_REFUSAL") for i in range(3)]

    def attempt(ok):
        return {
            "model": "qwen/qwen3.5-9b",
            "provider": "Fixture",
            "ok": ok,
            "ms": 20,
            "input_tokens": 3400,
            "output_tokens": 2048,
            "reasoning_tokens": 1900 if ok else 2100,
            "cost": 0.0002,
        }

    rows = [
        {
            "session": "one",
            "id": case.id,
            "ok": bool(ranking),
            "ranking": ranking,
            "start_ns": i * 100_000_000,
            "end_ns": (i + 1) * 100_000_000,
            "calls": calls,
        }
        for i, (case, ranking, calls) in enumerate(
            zip(
                cases,
                [["BOT_REFUSAL"], ["SI_00005"], []],
                [[attempt(True)], [attempt(False), attempt(True)], [attempt(False)] * 2],
                strict=True,
            )
        )
    ]
    data = summary(cases, "checks", rows)
    report = "\n".join(sections({"qwen35": data}))
    assert data["resources"]["inconsistent_reasoning_counts"] == 3
    assert data["slices"]["BOT_REFUSAL"]["missing"] == 1
    assert "1/3（33.33%）" in report and "| 1 | 1 | 1 | 1 | 1/2（50.00%）" in report
    assert "3 次请求报告的推理 token 数超过输出总数" in report
    assert "0.001000 credits" in report


def test_eight_configurations_count_only_five_models_for_overlap():
    from evaluation.metrics import overlap

    cases = [SimpleNamespace(id="one", expected="A")]
    selected = ["d3", "jev", "qwen4", "qwen35-tuned", "qwen36-tuned"]
    controls = ["qwen4-base", "qwen35", "qwen36", "qwen36-none"]
    choices = {m: {"one": "A" if m in selected else "B"} for m in controls + selected}
    stats = overlap(cases, choices)
    assert list(stats["only_correct"]) == selected
    assert stats["all_correct"] == 1
    assert stats["two_correct"] == stats["three_correct"] == 0
