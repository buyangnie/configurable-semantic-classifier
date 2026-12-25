import json

import pytest

from semantic_classifier.evaluation import read_cases


def test_read_cases_reads_plain_text_fields(tmp_path):
    path = tmp_path / "cases.jsonl"
    rows = [
        {"id": "one", "text": "now", "expected": "A"},
        {"id": "two", "text": "earlier\nnow", "expected": "B"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    cases = list(read_cases(path))
    assert [(c.id, c.text, c.expected) for c in cases] == [
        ("one", "now", "A"),
        ("two", "earlier\nnow", "B"),
    ]


def test_read_cases_rejects_non_jsonl_and_legacy_history(tmp_path):
    excel = tmp_path / "cases.xlsx"
    excel.write_bytes(b"not excel")
    with pytest.raises(ValueError, match="jsonl"):
        list(read_cases(excel))

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id":"x","text":"hi","expected":"A","history":["ok"]}\n')
    with pytest.raises(ValueError, match="history"):
        list(read_cases(bad))
