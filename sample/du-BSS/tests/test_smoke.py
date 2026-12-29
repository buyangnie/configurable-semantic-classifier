"""Offline smoke tests for the du-BSS sample wrapper (run explicitly, outside core sdist)."""

import json
from pathlib import Path

import pytest
from dubss import format_input

DUBSS_ROOT = Path(__file__).resolve().parents[1]


def test_format_input_concatenates_previous_user_turns():
    assert format_input("Now?") == "Now?"
    assert format_input("Now?", ["Earlier 1", "Earlier 2"]) == "Earlier 1\nEarlier 2\nNow?"
    with pytest.raises(ValueError):
        format_input("Now?", ["ok", "  "])


def test_dataset_files_have_no_history_fields():
    for name in ("uat.jsonl", "checks.jsonl"):
        rows = [
            json.loads(line)
            for line in (DUBSS_ROOT / "data" / name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert all("history" not in row for row in rows)
        assert all(isinstance(row["text"], str) and row["text"].strip() for row in rows)


def test_previous_python_entry_point_keeps_old_requests(monkeypatch):
    monkeypatch.syspath_prepend(str(DUBSS_ROOT / "scripts"))
    from dubss_classifier import DuBSSClassifier

    request = DuBSSClassifier().request("And SMS?", history=["Data?"])
    assert request["state"] == "Data?\nAnd SMS?"
    assert set(request["questions"]) == {"question", "priority"}
    llm = DuBSSClassifier(provider="splash", priority_rules=None)
    assert len(llm.labels) == 91
    assert llm.request("hi")["messages"][1]["content"] == "hi"


def test_main_candidates_share_codes_names_and_order():
    def names(engine):
        path = DUBSS_ROOT / f"engine-{engine}/config/rules.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        return [(o["id"], o["name"]) for o in spec["options"]]

    assert names("systemone") == names("llm")
