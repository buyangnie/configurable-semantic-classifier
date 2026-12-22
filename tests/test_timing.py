import csv
import json

import pytest

from semantic_classifier.timing import CallTimings


def test_legacy_log_has_no_fabricated_latency(tmp_path):
    log = tmp_path / "legacy.jsonl"
    log.write_text('{"id":"a"}\n{"id":"b","model_call_ms":null}\n')
    info = CallTimings.from_log(log).summary()
    assert info.pop("missing") == 2
    assert info.pop("count") == 0
    assert all(value is None for value in info.values())


def test_measured_zero_is_distinct_from_missing():
    timings = CallTimings()
    timings.add("old", None)
    timings.add("new", 0.0)
    stats = timings.summary()
    assert stats["count"] == stats["missing"] == 1
    assert stats["p50_ms"] == stats["p99_ms"] == 0.0
    assert stats["slowest_id"] == "new"


@pytest.mark.parametrize("ms", [False, "30", -1, float("nan"), float("inf")])
def test_invalid_durations_are_rejected(ms):
    with pytest.raises(ValueError, match="model_call_ms"):
        CallTimings().add("example", ms)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{}],
        [{"id": "a"}, {"id": "a"}],
        [{"id": "a", "run_id": "first"}, {"id": "b", "run_id": "other"}],
    ],
)
def test_do_not_count_corrupt_or_mixed_runs(tmp_path, rows):
    log = tmp_path / "invalid.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        CallTimings.from_log(log)


def test_csv_protects_formula_like_case_ids(tmp_path):
    timings = CallTimings()
    timings.add(" =1+2", 1.234)
    timings.add("x,001", 2.345)
    output = tmp_path / "result.csv"
    timings.write_csv(output)
    with output.open(encoding="utf-8-sig", newline="") as file:
        assert list(csv.reader(file))[1:] == [["' =1+2", "1.234"], ["x,001", "2.345"]]
