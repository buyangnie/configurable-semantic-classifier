"""Offline smoke tests for the du-BSS sample wrapper (run explicitly, outside core sdist)."""

import json
import sys
from pathlib import Path

import pytest

DUBSS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DUBSS_ROOT / "scripts"))

from dubss_classifier import DuBSSClassifier, format_input  # noqa: E402


def test_rules_files_are_valid_core_single_question_specs():
    from semantic_classifier import Classifier

    main = Classifier(DUBSS_ROOT / "config" / "rules.json")
    prio = Classifier(DUBSS_ROOT / "config" / "priority.json")
    import csv

    with (DUBSS_ROOT / "data/intents.csv").open(encoding="utf-8-sig") as f:
        codes = tuple(row["意图编码"] for row in csv.DictReader(f) if row["绑定识别提示词"] == "是")
    assert main.labels == codes and len(main.labels) == 91
    assert "PASS" in prio.labels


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


def test_priority_fusion_formula_and_single_request_payload(tmp_path, monkeypatch):
    main_spec = {
        "instructions": "Main",
        "options": [
            {"id": "A", "name": "Alpha", "definition": "A"},
            {"id": "B", "name": "Beta", "definition": "B"},
        ],
    }
    prio_spec = {
        "instructions": "Prio",
        "options": [
            {"id": "PASS", "name": "Pass", "definition": "pass"},
            {"id": "B", "name": "BoostB", "definition": "boost b"},
        ],
    }
    mpath = tmp_path / "m.json"
    ppath = tmp_path / "p.json"
    mpath.write_text(json.dumps(main_spec))
    ppath.write_text(json.dumps(prio_spec))
    captured = {}

    def tiny_decide(settings, payload):
        captured["payload"] = payload
        return (
            {
                "answers": {
                    "question": {
                        "type": "choice",
                        "probabilities": {"Alpha": 0.8, "Beta": 0.2},
                    },
                    "priority": {
                        "type": "choice",
                        "probabilities": {"Pass": 0.5, "BoostB": 0.5},
                    },
                }
            },
            7.5,
        )

    monkeypatch.setattr("dubss_classifier.decide", tiny_decide)
    c = DuBSSClassifier(mpath, ppath)
    result = c.classify("Now", history=["Before"], top_k=1)
    assert captured["payload"]["state"] == "Before\nNow"
    assert set(captured["payload"]["questions"]) == {"question", "priority"}

    # A: 0.5*0.8 + 0 = 0.40; B: 0.5*0.2 + 0.5 = 0.60
    assert result["choice"] == "B"
    assert result["ranking"] == ["B"]
    assert result["probabilities"] == {"B": pytest.approx(0.6)}
    assert result["model_call_ms"] == 7.5
