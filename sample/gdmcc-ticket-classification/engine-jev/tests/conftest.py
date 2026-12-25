import json

import pytest


@pytest.fixture
def toy_env(tmp_path):
    labels = [
        ("A", "Alpha", "L1", "specific"),
        ("B", "Beta", "L1", "specific"),
        ("C", "Gamma", "L2", "specific"),
        ("OTHER", "Fallback", "LX", "fallback"),
    ]
    rules = {
        "intent": {
            "instructions": "Classify ticket.",
            "global_rules": [{"id": "G1", "text": "Use description."}],
            "options": [
                {
                    "id": code,
                    "name": name,
                    "definition": f"{name} definition",
                    "include": [f"{name} include"],
                    "exclude": [f"{name} exclude"],
                    "samples": [f"{name} sample"],
                }
                for code, name, _, _ in labels
            ],
        },
        "label_meta": {
            code: {"level1": level, "type": kind} for code, _, level, kind in labels
        },
    }
    models = {
        "ollama": {
            "base_url": "http://127.0.0.1:11434",
            "model": "toy-model",
            "timeout": 10,
            "max_request_bytes": 100000,
        }
    }
    rules_path = tmp_path / "rules.json"
    models_path = tmp_path / "models.json"
    rules_path.write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
    models_path.write_text(json.dumps(models, ensure_ascii=False), encoding="utf-8")
    return rules_path, models_path, rules
