import json

import pytest

from semantic_classifier import Classifier, DecisionError, Prediction


@pytest.fixture
def rules():
    return {
        "instructions": "Classify a support message.",
        "global_rules": [{"text": "Prefer the specific label."}],
        "options": [
            {"id": "A1", "name": "Buy", "definition": "Purchase", "include": ["Order", "Pay"]},
            {"id": "A2", "name": "Cancel", "definition": "Cancel a purchase"},
            {"id": "A3", "name": "Other", "definition": "Other requests"},
        ],
        "label_meta": {"A2": {"private": ["local only"]}},
    }


def test_each_business_code_gets_exactly_one_candidate(rules):
    c = Classifier(rules)
    payload = c.request("hi")
    assert list(payload["questions"]["question"]["criteria"]) == ["Buy", "Cancel", "Other"]
    assert c.labels == ("A1", "A2", "A3")
    assert "A2" not in json.dumps(payload) and "local only" not in json.dumps(payload)
    rules["options"][1]["id"] = "A1"
    with pytest.raises(ValueError, match="duplicate.*id"):
        Classifier(rules)


def llm_models(protocol="openai", **params):
    return {
        "chat": {
            "backend": "llm",
            "protocol": protocol,
            "base_url": "http://localhost:8080",
            "model": "demo",
            "rank_limit": 2,
            **params,
        }
    }


def reply(labels, protocol="openai"):
    msg = {"content": json.dumps({"labels": labels})}
    return {"choices": [{"message": msg}]} if protocol == "openai" else {"message": msg}


@pytest.mark.parametrize("protocol", ["openai", "ollama"])
def test_llm_ranks_names_as_business_codes(rules, protocol):
    c = Classifier(rules, models=llm_models(protocol))
    req = c.request("  My message\n")
    assert req["messages"][-1] == {"role": "user", "content": "  My message\n"}
    prompt = req["messages"][0]["content"]
    assert "Prefer the specific label." in prompt and "Pay" in prompt
    assert "local only" not in json.dumps(req) and "A2" not in json.dumps(req)
    result = c.rank(reply(["Cancel", "Buy"], protocol))
    assert result.choice == "A2" and result.ranking == ("A2", "A1")
    assert result.to_dict(1) == {
        "choice": "A2",
        "ranking": ["A2"],
        "probabilities": None,
        "label_count": 3,
        "model_call_ms": None,
        "meta": {"private": ["local only"]},
    }


def test_llm_cli_validation(rules, tmp_path, capsys):
    from semantic_classifier.cli import main

    rulefile, models = tmp_path / "rules.json", tmp_path / "models.json"
    rulefile.write_text(json.dumps(rules))
    models.write_text(json.dumps(llm_models()))
    assert main(["validate", "--rules", str(rulefile), "--models", str(models)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["backend"] == "llm" and data["rank_limit"] == 2 and data["labels"] == 3


@pytest.mark.parametrize("provider", ["chat", "decision"])
def test_candidate_view_preserves_the_declared_business_codes(rules, provider):
    models = {**llm_models(), "decision": {"base_url": "http://localhost:1000", "model": "d3"}}
    c = Classifier(rules, models=models, provider=provider)
    initial = c.signature
    rules["options"][0]["include"].append("Mutated")
    models[provider]["model"] = "changed"
    c.settings["model"] = "changed"
    c.label_meta["A2"]["private"].clear()
    assert c.signature == initial
    view = c.subset(["A3", "A1"])
    assert view.labels == ("A3", "A1") and view.label_meta == {}
    assert view.backend == c.backend and view.signature != c.signature
    assert "Cancel" not in json.dumps(view.request("x"))
    assert "Pay" in json.dumps(view.request("x"))
    compact = c.project(fields=["definition"])
    assert compact.labels == c.labels and "Pay" not in json.dumps(compact.request("x"))
    assert compact.label_meta["A2"]["private"] == ["local only"]
    assert "Mutated" not in json.dumps(c.request("x"))
    for invalid in (["A1"], ["A1", "A1"], ["bad", "A1"]):
        with pytest.raises(ValueError):
            c.subset(invalid)
    with pytest.raises(ValueError):
        c.project(fields=["definition", "undefined"])


@pytest.mark.parametrize(
    "labels",
    [[], ["Buy", "Buy"], ["unknown"], [None], [1], "Buy", ["A2"], ["Cancel", "Buy", "Other"]],
)
def test_llm_invalid_ranking_is_never_a_guess(rules, labels):
    with pytest.raises(DecisionError):
        Classifier(rules, models=llm_models()).rank(reply(labels))


@pytest.mark.parametrize(
    "content",
    [
        "",
        "no",
        "[]",
        '{"labels":["Buy"],"labels":["Cancel"]}',
        '{"labels":["Buy"],"reason":"text"}',
        'prefix {"labels":["Buy"]}',
        None,
    ],
)
def test_llm_malformed_or_embellished_responses(rules, content):
    c = Classifier(rules, models=llm_models("ollama"))
    with pytest.raises(DecisionError):
        c.rank({"message": {"content": content, "thinking": '{"labels":["Buy"]}'}})


@pytest.mark.parametrize(
    "patch",
    [
        {"rank_limit": 0},
        {"rank_limit": True},
        {"rank_limit": None},
        {"temperature": -1},
        {"temperature": float("nan")},
        {"max_tokens": False},
        {"max_tokens": 0},
        {"num_ctx": 100},
        {"api_key": "secret"},
        {"protocol": "bad"},
        {"response_format": "unknown"},
        {"backend": "other"},
        {"backend": "systemone"},
        {"protocol": "ollama", "reasoning_effort": "low"},
    ],
)
def test_bad_llm_provider_fails_before_network(rules, patch):
    models = llm_models()
    models["chat"].update(patch)
    with pytest.raises(ValueError):
        Classifier(rules, models=models)


def test_schema_and_signature_are_bound_to_effective_backend(rules):
    c = Classifier(rules, models=llm_models(response_format="label_enum"))
    first = c.request("x")
    before = c.signature
    first["response_format"]["json_schema"]["schema"]["properties"]["labels"]["items"][
        "enum"
    ].clear()
    assert c.signature == before
    assert Classifier(rules, models=llm_models("ollama")).signature != before
    assert (
        Classifier(rules, models=llm_models(rank_limit=1, response_format="label_enum")).signature
        != before
    )
    assert (
        Classifier(rules, models=llm_models(temperature=1, response_format="label_enum")).signature
        != before
    )
    p = c.rank(reply(["Cancel"]))
    p.meta["private"].clear()
    assert p.meta == {"private": ["local only"]}


def test_systemone_limit_does_not_apply_to_llm(rules):
    rules.pop("label_meta")
    rules["options"] = [{"name": f"Label {i}", "id": str(i), "definition": "d"} for i in range(256)]
    with pytest.raises(ValueError, match="255"):
        Classifier(rules)
    c = Classifier(rules, models=llm_models())
    assert c.rank(reply(["Label 255"])).label_count == 256


def test_distribution_cannot_mutate_after_validation(rules):
    c = Classifier(rules)
    result = c.rank(
        {
            "answers": {
                "question": {
                    "type": "choice",
                    "probabilities": {"Other": 0.2, "Cancel": 0.4, "Buy": 0.4},
                }
            }
        }
    )
    assert result.choice == "A1"
    with pytest.raises(TypeError):
        result.probabilities["A1"] = 0.1


def test_only_flat_rules_and_no_history_argument(rules):
    for wrapper in ["intent", "question"]:
        with pytest.raises(ValueError):
            Classifier({wrapper: rules})
    with pytest.raises(TypeError):
        Classifier(rules).classify("x", history=["old"])


def test_in_memory_metadata_cannot_collapse_distinct_keys(rules):
    rules["label_meta"] = {"A1": {"nested": {1: "a", "1": "b"}}}
    with pytest.raises(ValueError, match="label_meta"):
        Classifier(rules)


def test_prediction_rejects_inconsistent_distributions():
    for probs in ({"A": 0.2, "B": 0.8}, {"A": 1.000004, "B": 0}, {"A": 0.6, "B": 0.3}):
        with pytest.raises(ValueError):
            Prediction(("A", "B"), probs)
    with pytest.raises(ValueError):
        Prediction(("A",), {"A": 1}, label_count=2)


@pytest.mark.parametrize("protocol", ["openai", "ollama"])
def test_full_ranking_is_explicit_and_enforced_on_both_sides(rules, protocol):
    settings = llm_models(protocol, response_format="label_enum", require_full_ranking=True)
    engine = Classifier(rules, models=settings)
    request = engine.request("Buy")
    schema = (
        request["format"]
        if protocol == "ollama"
        else request["response_format"]["json_schema"]["schema"]
    )
    constraints = schema["properties"]["labels"]
    assert constraints["minItems"] == constraints["maxItems"] == 2
    assert constraints["uniqueItems"] is True
    assert "exactly 2 distinct" in request["messages"][0]["content"]
    with pytest.raises(DecisionError):
        engine.rank(reply(["Buy"], protocol))
    with pytest.raises(DecisionError):
        engine.rank(reply(["Buy", "Buy"], protocol))
    assert engine.rank(reply(["Buy", "Cancel"], protocol)).ranking == ("A1", "A2")
    assert (
        Classifier(rules, models=llm_models(protocol)).rank(reply(["Buy"], protocol)).choice == "A1"
    )


def test_full_ranking_option_requires_boolean(rules):
    with pytest.raises(ValueError, match="require_full_ranking"):
        Classifier(rules, models=llm_models(require_full_ranking=1))
