"""Public request contract preserved across the move from scripts/dubss_classifier.py."""

import csv
from pathlib import Path

from dubss_systemone import DuBSSClassifier


def test_default_request_covers_all_codes_with_separate_permission_and_language_routing():
    path = Path(__file__).resolve().parents[2] / "data/intents.csv"
    with path.open(encoding="utf-8-sig") as f:
        codes = tuple(row["意图编码"] for row in csv.DictReader(f) if row["绑定识别提示词"] == "是")
    for provider in ("ollama", "typesafe"):
        clf = DuBSSClassifier(provider=provider)
        assert clf.labels == codes and len(codes) == 91
        request = clf.request("Now?", history=["Earlier 1", "Earlier 2"])
        assert request["state"] == "Earlier 1\nEarlier 2\nNow?"
        assert set(request["questions"]) == {"question", "priority", "policy"}
        assert len(request["questions"]["policy"]["criteria"]) == 2
        assert len(request["questions"]["question"]["criteria"]) == 91
        assert len(request["questions"]["priority"]["criteria"]) == 3
        assert "PASS" not in clf.labels


def test_fusion_keeps_main_ranking_and_uses_one_model_call(model_server):
    url, replies, requests = model_server
    spec = {
        "instructions": "Main",
        "options": [
            {"id": "A", "name": "Alpha", "definition": "A"},
            {"id": "B", "name": "Beta", "definition": "B"},
        ],
    }
    priority = {
        "instructions": "Priority",
        "options": [
            {"id": "PASS", "name": "Pass", "definition": "pass"},
            {"id": "B", "name": "BoostB", "definition": "boost b"},
        ],
    }
    models = {"ollama": {"model": "d3:4b", "base_url": url}}
    replies.append(
        {
            "model": "d3:4b",
            "usage": {"input_tokens": 42, "output_tokens": 0},
            "answers": {
                "question": {"type": "choice", "probabilities": {"Alpha": 0.8, "Beta": 0.2}},
                "priority": {"type": "choice", "probabilities": {"Pass": 0.5, "BoostB": 0.5}},
            },
        }
    )
    result = DuBSSClassifier(spec, priority, policy_rules=None, models=models).classify(
        "Now", history=["Before"]
    )
    assert len(requests) == 1
    assert requests[0][0] == "/v1/systemone"
    assert result["main_ranking"] == ["A", "B"]
    assert result["choice"] == "B"
    assert result["probabilities"] == {"B": 0.6, "A": 0.4}
    assert result["calls"][0]["output_tokens"] == 0


def test_jev_maps_names_to_codes_without_sending_codes_or_labels(model_server, monkeypatch):
    url, replies, requests = model_server
    monkeypatch.setenv("DUBSS_TEST_TOKEN", "test-only")
    settings = {
        "typesafe": {"model": "jev-latest", "base_url": url, "api_key_env": "DUBSS_TEST_TOKEN"}
    }
    engine = DuBSSClassifier(
        models=settings, provider="typesafe", priority_rules=None, policy_rules=None
    )
    options = engine.request("What's left?")["questions"]["question"]["criteria"]
    replies.append(
        {
            "model": "jev-test",
            "usage": {"input_tokens": 25, "output_tokens": 1},
            "answers": {
                "question": {
                    "type": "choice",
                    "probabilities": {name: float(name == "Remaining data") for name in options},
                }
            },
        }
    )
    result = engine.classify("How much data is left?", top_k=2)
    assert result["choice"] == "SI_00077"
    assert result["label_count"] == 91
    assert result["calls"][0]["model"] == "jev-test"
    assert "main_ranking" not in result
    assert set(requests[0][1]) == {"model", "state", "questions"}
    assert set(requests[0][1]["questions"]) == {"question"}
    assert "SI_00077" not in str(requests[0][1])


def test_language_and_emergency_take_precedence_over_policy_in_one_request(model_server):
    url, replies, requests = model_server
    models = {"ollama": {"model": "d3:4b", "base_url": url}}
    policy = {
        "instructions": "Check authorization",
        "options": [
            {"id": "PASS", "name": "Permitted", "definition": "pass"},
            {"id": "BOT_REFUSAL", "name": "Refuse", "definition": "refuse"},
        ],
    }
    engine = DuBSSClassifier(models=models, policy_rules=policy)
    main = engine.request("hi")["questions"]["question"]["criteria"]
    replies.append(
        {
            "answers": {
                "question": {
                    "type": "choice",
                    "probabilities": {name: float(name == "Remaining data") for name in main},
                },
                "policy": {"type": "choice", "probabilities": {"Permitted": 0.1, "Refuse": 0.9}},
                "priority": {
                    "type": "choice",
                    "probabilities": {
                        "English or other": 0.2,
                        "Non-English or mixed": 0.8,
                        "Immediate emergency": 0.0,
                    },
                },
            }
        }
    )
    row = engine.classify("Data?", top_k=3)
    assert len(requests) == 1
    assert set(requests[0][1]["questions"]) == {"question", "priority", "policy"}
    assert row["ranking"] == ["BOT_LANGUAGE", "BOT_REFUSAL", "SI_00077"]
    assert round(row["probabilities"]["BOT_REFUSAL"], 8) == 0.18
