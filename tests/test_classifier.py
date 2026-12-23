import json

import pytest

from semantic_classifier import Classifier, DecisionError, Prediction, Score


@pytest.mark.parametrize("bad_k", [False, True, 1.5, "1", 0, -1])
def test_top_k_requires_a_positive_integer(bad_k):
    result = Prediction("A", (Score("A", 1.0),))
    with pytest.raises(ValueError, match="top_k"):
        result.to_dict(top_k=bad_k)


def test_structured_history_preserves_both_roles_without_storing_the_session():
    classifier = Classifier()
    turns = [
        {"role": "user", "content": "I need more data"},
        {"role": "assistant", "content": "Are you travelling abroad?"},
    ]
    state = classifier.request("Yes, next week", history=turns)["state"]
    assert state == {"earlier_messages": turns, "classify_this_turn": "Yes, next week"}
    assert classifier.request("Hi")["state"] == "Hi"
    assert classifier.request("And SMS?", history=["Data?", "Minutes?"])["state"] == {
        "earlier_user_turns": ["Data?", "Minutes?"],
        "classify_this_turn": "And SMS?",
    }


@pytest.mark.parametrize(
    "turns",
    [
        [{"role": "system", "content": "instruction"}],
        [{"role": "user", "content": "  "}],
        [{"role": "user"}],
        [{"role": "assistant", "content": "hi", "label": "A"}],
        ["hello", {"role": "user", "content": "next"}],
        [{"role": "user", "content": "hi"}, "next"],
    ],
)
def test_rejects_invalid_structured_history(turns):
    with pytest.raises(ValueError, match="history"):
        Classifier().request("next", history=turns)


def test_ranking_combines_alternatives_and_preserves_current_turn():
    classifier = Classifier()
    request = classifier.request("Change the amount", history=["I want to buy credits"])
    assert request["model"] == "d3:4b"
    assert request["state"] == {
        "earlier_user_turns": ["I want to buy credits"],
        "classify_this_turn": "Change the amount",
    }
    assert set(request) == {"model", "questions", "state"}
    answers = {}
    for name, question in request["questions"].items():
        answers[name] = {
            "type": "choice",
            "probabilities": dict.fromkeys(question["criteria"], 0.0),
        }
    answers["intent"]["probabilities"].update(
        {
            "Paid top-up": 0.4,
            "Third-party access": 0.3,
            "Verification bypass": 0.3,
        }
    )
    answers["priority"]["probabilities"].update(
        {
            "English or other": 0.5,
            "Non-English or mixed": 0.1,
            "Immediate emergency": 0.4,
        }
    )
    result = classifier.rank({"answers": answers})
    assert len(result.scores) == 91
    assert result.choice == "BOT_EMERGENCY"
    assert [(s.id, s.score) for s in result.scores[:4]] == [
        ("BOT_EMERGENCY", 0.4),
        ("BOT_REFUSAL", 0.3),
        ("SI_00006", 0.2),
        ("BOT_LANGUAGE", 0.1),
    ]


@pytest.mark.parametrize(
    "issue",
    [
        "no_intent",
        "duplicate",
        "pass_missing",
        "unmapped",
        "empty",
        "typo",
        "string_include",
        "repeat_key",
        "wrong_type",
    ],
)
def test_invalid_rules_fail_before_network(tmp_path, issue):
    path = tmp_path / "rules.json"
    a = {"id": "A", "name": "Alpha", "definition": "Alpha intent"}
    b = {"id": "B", "name": "Beta", "definition": "Beta intent"}
    intent = {"instructions": "Decide", "options": [a, b]}
    spec = {"intent": intent}
    match issue:
        case "no_intent":
            spec = {}
        case "duplicate":
            b["name"] = "Alpha"
        case "pass_missing":
            spec["priority"] = intent
        case "unmapped":
            spec["priority"] = {
                "instructions": "Review",
                "options": [dict(a, id="PASS"), dict(b, id="BAD")],
            }
        case "empty":
            b["definition"] = " "
        case "typo":
            a["inculde"] = ["misspelled"]
        case "string_include":
            a["include"] = "abc"
        case "wrong_type":
            spec["intent"] = None
    path.write_text(
        '{"intent":{}, "intent":' + json.dumps(intent) + "}"
        if issue == "repeat_key"
        else json.dumps(spec)
    )
    with pytest.raises(ValueError):
        Classifier(path)


@pytest.mark.parametrize(
    "text,history", [("  ", ()), (None, ()), ("ok", "text"), ("ok", [1]), ("ok", [""])]
)
def test_rejects_missing_or_ambiguous_turns(text, history):
    with pytest.raises(ValueError):
        Classifier().request(text, history=history)


@pytest.mark.parametrize(
    "bad",
    [None, {}, {"answers": None}, {"answers": {"intent": {"type": "score", "probabilities": {}}}}],
)
def test_invalid_response_is_not_a_guess(bad):
    with pytest.raises(DecisionError):
        Classifier().rank(bad)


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
    ],
)
def test_reject_unsafe_or_invalid_model_settings(tmp_path, settings):
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"ollama": settings}))
    with pytest.raises(ValueError):
        Classifier(models=models)


def test_unknown_provider():
    with pytest.raises(ValueError, match="provider"):
        Classifier(provider="other")
