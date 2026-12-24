import json

import pytest

from semantic_classifier.evaluation import read_cases


def test_jsonl_cases_support_plain_and_role_aware_history(tmp_path):
    path = tmp_path / "cases.jsonl"
    rows = [
        {"id": "one", "text": "now", "expected": "A"},
        {
            "id": "two",
            "text": "again",
            "history": ["earlier"],
            "expected": "B",
        },
        {
            "id": "three",
            "text": "and this",
            "history": [{"role": "assistant", "content": "reply"}],
            "expected": "A",
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    cases = list(read_cases(path))
    assert [(c.id, c.text, c.history, c.expected) for c in cases] == [
        ("one", "now", (), "A"),
        ("two", "again", ("earlier",), "B"),
        ("three", "and this", ({"role": "assistant", "content": "reply"},), "A"),
    ]


def test_read_cases_rejects_non_jsonl_and_unknown_fields(tmp_path):
    excel = tmp_path / "cases.xlsx"
    excel.write_bytes(b"not excel")
    with pytest.raises(ValueError, match="jsonl"):
        list(read_cases(excel))

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id":"x","text":"hi","expected":"A","history":["ok",1]}\n')
    with pytest.raises(ValueError, match="history"):
        list(read_cases(bad))
