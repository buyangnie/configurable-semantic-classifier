import sys
from pathlib import Path

import pytest

from semantic_classifier.evaluation import Case


@pytest.fixture(scope="module")
def benchmark():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
    import benchmark

    return benchmark


def test_paired_accounts_for_regressions(benchmark):
    cases = [
        Case("a", "Pay", "x"),
        Case("b", "pay\nYes", "y"),
        Case("c", "Different", "z"),
        Case("d", "Third", "x"),
    ]
    ours = {"a": ["x"], "b": ["y"], "c": ["x"], "d": ["y"]}
    challenger = {"a": ["x"], "b": ["x"], "c": ["z"], "d": ["z"]}
    delta = benchmark.paired(cases, ours, challenger, interval=True)
    assert delta["groups"] == 3
    assert delta["fixed"] == delta["broke"] == delta["both_correct"] == delta["both_wrong"] == 1
    assert delta["net"] == 0
    assert delta["cluster_ci95_pp"][0] < 0 < delta["cluster_ci95_pp"][1]


def test_serial_rates_and_nearest_ranks(benchmark):
    result = benchmark.stats(range(1, 101))
    assert result["p50_ms"] == 50
    assert result["p95_ms"] == 95
    assert result["p99_ms"] == 99
    assert result["serial_per_s"] == pytest.approx(1000 / 50.5)


def test_measure_passes_only_text_and_k(benchmark):
    class Spy:
        def classify(self, text, *, top_k):
            assert text in {benchmark.WARMUP, "test"}
            return {"ranking": ["x"][:top_k]}

    ranks, timing = benchmark.measure(Spy(), [Case("x", "test", "x")], 2, 10)
    assert ranks == {"x": ["x"]}
    assert len(timing["repeat_mean_ms"]) == 2


def test_manifest_rejects_changed_inputs(benchmark, tmp_path, monkeypatch):
    lock = tmp_path / "freeze.json"
    monkeypatch.setattr(benchmark, "LOCK", lock)
    benchmark.freeze()
    assert benchmark.check_lock()["primary"]
    with pytest.raises(FileExistsError):
        benchmark.freeze()
    monkeypatch.setattr(benchmark, "fingerprint", lambda: {})
    with pytest.raises(ValueError, match="Frozen program"):
        benchmark.check_lock()
