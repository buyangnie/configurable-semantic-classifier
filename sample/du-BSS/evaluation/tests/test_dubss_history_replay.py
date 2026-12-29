"""Historical scores must be complete and aligned before comparison."""

import json
from types import SimpleNamespace

import pytest
from evaluation.replay_history import read_rankings


def test_replay_validates_order_coverage_source_and_choice(tmp_path):
    path = tmp_path / "saved.jsonl"
    cases = [SimpleNamespace(id="S1", expected="B")]
    entry = {
        "id": "S1",
        "expected": "B",
        "choice": "A",
        "run_id": "old:data",
        "scores": [{"id": "A", "score": 0.6}, {"id": "B", "score": 0.4}],
    }

    def read():
        return read_rankings(path, cases, ("A", "B"), "data")

    path.write_text(json.dumps(entry) + "\n")
    assert read() == {"S1": ["A", "B"]}
    for change in [
        {"id": "S2"},
        {"expected": "A"},
        {"choice": "B"},
        {"run_id": "old:other"},
        {"scores": entry["scores"][:1]},
        {"scores": entry["scores"][::-1]},
    ]:
        path.write_text(json.dumps({**entry, **change}) + "\n")
        with pytest.raises(ValueError):
            read()
    path.write_text("")
    with pytest.raises(ValueError):
        read()
