import json

import pytest

from semantic_classifier import Classifier, DecisionError, Prediction


def make_response(probs):
    return {"answers": {"question": {"type": "choice", "probabilities": probs}}}


@pytest.mark.parametrize("bad_k", [False, True, 1.5, "1", 0, -1])
def test_top_k_requires_a_positive_integer(bad_k):
    result = Prediction(("A",), {"A": 1.0})
    with pytest.raises(ValueError, match="top_k"):
        result.to_dict(top_k=bad_k)


def test_prediction_to_dict_contract_and_meta_copy():
    result = Prediction(
        ("B", "A"),
        {"B": 0.7, "A": 0.3},
        model_call_ms=12.5,
        meta={"level1": "x"},
    )
    assert result.choice == "B"
    assert result.to_dict() == {
        "choice": "B",
        "ranking": ["B", "A"],
        "probabilities": {"B": 0.7, "A": 0.3},
        "label_count": 2,
        "model_call_ms": 12.5,
        "meta": {"level1": "x"},
    }
    top1 = result.to_dict(top_k=1)
    assert top1["ranking"] == ["B"]
    assert top1["probabilities"] == {"B": 0.7}
    top1["meta"]["level1"] = "changed"
    assert result.meta == {"level1": "x"}


@pytest.mark.parametrize("bad", [("", {}), (("A", "A"), {"A": 1.0}), (("A",), {"B": 1.0})])
def test_prediction_rejects_inconsistent_ranking(bad):
    with pytest.raises(ValueError):
        Prediction(*bad)


def test_rules_must_be_supplied_explicitly():
    with pytest.raises(ValueError, match="rules"):
        Classifier(None)


def test_request_sends_text_as_plain_string_state(rules_path):
    classifier = Classifier(rules_path)
    text = "User: data?\nAssistant: how much?\nUser: change amount"
    request = classifier.request(text)
    assert set(request) == {"model", "questions", "state"}
    assert request["model"] == "d3:4b"
    assert request["state"] == text
    assert list(request["questions"]) == ["question"]


def test_ranking_maps_codes_and_keeps_declared_tie_order(rules_path):
    classifier = Classifier(rules_path)
    result = classifier.rank(
        make_response({"Buy": 0.2, "Refuse": 0.6, "Urgent": 0.2, "Language": 0.0})
    )
    assert result.choice == "REFUSAL"
    assert result.ranking == ("REFUSAL", "BUY", "URGENT", "LANGUAGE")
    assert result.probabilities == {"REFUSAL": 0.6, "BUY": 0.2, "URGENT": 0.2, "LANGUAGE": 0.0}
    assert result.to_dict()["choice"] == "REFUSAL"
    assert result.meta is None


def test_pass_is_an_ordinary_label_code(tmp_path):
    rules = {
        "instructions": "Moderate content",
        "options": [
            {"id": "PASS", "name": "Pass", "definition": "Approve content"},
            {"id": "REJECT", "name": "Reject", "definition": "Block content"},
        ],
        "label_meta": {"PASS": {"meaning": "approved"}},
    }
    classifier = Classifier(rules)
    result = classifier.rank(make_response({"Pass": 0.8, "Reject": 0.2}))
    assert result.choice == "PASS"
    assert result.to_dict()["meta"] == {"meaning": "approved"}


@pytest.mark.parametrize(
    "issue",
    [
        "empty_spec",
        "legacy_intent",
        "legacy_priority",
        "duplicate",
        "one_distinct_code",
        "empty",
        "typo",
        "string_include",
        "repeat_key",
        "wrong_type",
        "bad_meta_key",
    ],
)
def test_invalid_rules_fail_before_network(tmp_path, issue):
    path = tmp_path / "rules.json"
    a = {"id": "A", "name": "Alpha", "definition": "Alpha label"}
    b = {"id": "B", "name": "Beta", "definition": "Beta label"}
    question = {"instructions": "Decide", "options": [a, b]}
    spec = question.copy()
    match issue:
        case "empty_spec":
            spec = {}
        case "legacy_intent":
            spec = {"intent": question}
        case "legacy_priority":
            spec["priority"] = question
        case "duplicate":
            b["name"] = "Alpha"
        case "one_distinct_code":
            b["id"] = "A"
        case "empty":
            b["definition"] = " "
        case "typo":
            a["inculde"] = ["misspelled"]
        case "string_include":
            a["include"] = "abc"
        case "wrong_type":
            spec["options"] = None
        case "bad_meta_key":
            spec["label_meta"] = {"UNKNOWN": {}}
    path.write_text(
        '{"instructions":"repeated",' + json.dumps(question)[1:]
        if issue == "repeat_key"
        else json.dumps(spec)
    )
    with pytest.raises(ValueError):
        Classifier(path)


@pytest.mark.parametrize("text", ["  ", "", None, 123])
def test_rejects_missing_or_blank_text(rules_path, text):
    with pytest.raises(ValueError, match="text"):
        Classifier(rules_path).request(text)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"answers": None},
        {"answers": {"question": {"type": "score", "probabilities": {}}}},
        {"answers": {"intent": {"type": "choice", "probabilities": {"Buy": 1}}}},
    ],
)
def test_invalid_response_is_not_a_guess(rules_path, bad):
    with pytest.raises(DecisionError):
        Classifier(rules_path).rank(bad)


@pytest.mark.parametrize(
    "settings",
    [
        None,
        {"base_url": "file:///tmp/no-network", "model": "fake"},
        {"base_url": "https://name:pwd@example.org", "model": "fake"},
        {"base_url": "http://not-local.example.org", "model": "fake", "api_key_env": "TEST_TOKEN"},
        {"base_url": "http://localhost:bad", "model": "fake"},
        {"base_url": "https://example.org", "model": ""},
        {"base_url": "https://example.org", "model": "x", "timeout": -1},
        {"base_url": "https://example.org", "model": "x", "api_key": "literal"},
        {"base_url": "https://example.org", "model": "x", "max_request_bytes": 0},
        {"base_url": "https://example.org", "model": "x", "max_request_bytes": True},
        {"base_url": "https://example.org", "model": "x", "max_request_bytes": 10.5},
    ],
)
def test_reject_unsafe_or_invalid_model_settings(rules_path, tmp_path, settings):
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"ollama": settings}))
    with pytest.raises(ValueError):
        Classifier(rules_path, models=models)


def test_unknown_provider(rules_path):
    with pytest.raises(ValueError, match="provider"):
        Classifier(rules_path, provider="other")


def test_provider_and_models_env_fallback(rules_path, tmp_path, monkeypatch):
    models = tmp_path / "custom-models.json"
    models.write_text(
        json.dumps(
            {
                "local-custom": {
                    "base_url": "http://127.0.0.1:9999",
                    "model": "custom-model-a",
                },
                "second": {
                    "base_url": "http://127.0.0.1:9998",
                    "model": "custom-model-b",
                },
            }
        )
    )
    monkeypatch.setenv("SEMANTIC_CLASSIFIER_MODELS", str(models))
    monkeypatch.setenv("SEMANTIC_CLASSIFIER_PROVIDER", "second")
    c = Classifier(rules_path)
    assert c.request("hi")["model"] == "custom-model-b"

    explicit = Classifier(rules_path, provider="local-custom")
    assert explicit.request("hi")["model"] == "custom-model-a"

    models.write_text(
        json.dumps({"only-one": {"base_url": "http://127.0.0.1:9997", "model": "sole"}})
    )
    monkeypatch.delenv("SEMANTIC_CLASSIFIER_PROVIDER")
    assert Classifier(rules_path).request("hi")["model"] == "sole"

    models.write_text(
        json.dumps(
            {
                "a": {"base_url": "http://127.0.0.1:9997", "model": "a"},
                "b": {"base_url": "http://127.0.0.1:9996", "model": "b"},
            }
        )
    )
    with pytest.raises(ValueError, match="provider"):
        Classifier(rules_path)
