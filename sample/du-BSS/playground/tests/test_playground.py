"""Single-turn playground behavior, tested against a loopback model."""

import json
from pathlib import Path

import pytest
from dubss_llm import DEFAULT_MODELS, LLMClassifier
from playground.backend.service import Playground


def completion(names, tokens=3705):
    return {
        "id": "test-response",
        "model": "qwen/qwen3.6-27b",
        "provider": "Example",
        "choices": [
            {
                "message": {"role": "assistant", "content": json.dumps({"labels": names})},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": tokens, "completion_tokens": 23, "cost": 0.001},
    }


@pytest.fixture
def local_models(model_server, monkeypatch):
    url, _, _ = model_server
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-openrouter-key")
    models = json.loads(Path(DEFAULT_MODELS).read_text(encoding="utf-8"))
    for provider in ("openrouter", "openrouter-qwen35", "openrouter-qwen36-none"):
        models[provider]["base_url"] = url + "/api/v1"
    return models


def test_rank_rule_and_trace_correspond_to_actual_call(local_models, model_server):
    _, replies, requests = model_server
    reply = completion(
        ["Remaining data", "Roaming balance", "Voice balance", "SMS balance", "Data exhausted"]
    )
    replies.append(reply)
    app = Playground(models=local_models)
    data = app.classify("What's my data balance?")
    assert len(requests) == 1
    path, payload = requests[0]
    assert path == "/api/v1/chat/completions"
    assert payload["model"] == "qwen/qwen3.6-27b"
    assert payload["messages"][1] == {"role": "user", "content": "What's my data balance?"}
    assert data["calls"][0]["request"] == payload
    assert data["calls"][0]["response"] == reply
    assert data["calls"][0]["input_tokens"] == 3705
    assert data["ranking"] == ["SI_00077", "SI_00078", "SI_00076", "SI_00093", "SI_00028"]
    assert data["rules"]["SI_00078"]["name"] == "Roaming balance"
    assert data["rules"]["SI_00078"]["definition"] in payload["messages"][0]["content"]
    assert "dummy-openrouter-key" not in json.dumps(data)


def test_invalid_response_kept_separate_from_successful_retry(local_models, model_server):
    _, replies, requests = model_server
    replies.extend(
        [
            completion(["Voice balance", "Voice balance"]),
            completion(
                [
                    "Voice balance",
                    "Remaining data",
                    "SMS balance",
                    "Roaming balance",
                    "Data exhausted",
                ],
                3744,
            ),
        ]
    )
    app = Playground(models=local_models)
    data = app.classify("Minutes left?")
    assert data["ranking"][0] == "SI_00076"
    assert len(requests) == len(data["calls"]) == 2
    assert [c["ok"] for c in data["calls"]] == [False, True]
    assert [c["input_tokens"] for c in data["calls"]] == [3705, 3744]
    for i, attempt in enumerate(data["calls"]):
        assert attempt["request"] == requests[i][1]
        assert attempt["response"]["id"] == "test-response"
    assert data["calls"][0]["request"]["messages"] != data["calls"][1]["request"]["messages"]
    assert data["calls"][0]["response"] != data["calls"][1]["response"]


def test_normal_engine_calls_remain_metadata_only(local_models, model_server):
    model_server[1].append(completion(["SMS balance"]))
    data = LLMClassifier(provider="openrouter", models=local_models).classify("SMS left?")
    assert "request" not in data["calls"][0]
    assert "response" not in data["calls"][0]


def test_catalog_excludes_multi_turn_rows_and_does_not_call_model(local_models, model_server):
    info = Playground(models=local_models).info()
    assert info["model"] == "qwen/qwen3.6-27b"
    assert len(info["intents"]) == 91
    assert info["intents"]["SI_00077"]["label"] == "流量余额"
    examples = info["examples"]
    assert len(examples) == 486 + 68
    assert all(not c["id"].startswith("M") and "\n" not in c["text"] for c in examples)
    assert model_server[2] == []


@pytest.mark.parametrize("text", ["", "  ", "hello\nagain", "hi\rthere", ["hi"], None])
def test_reject_non_single_messages(text, local_models, model_server):
    with pytest.raises(ValueError):
        Playground(models=local_models).classify(text)
    assert model_server[2] == []


def test_rejections_do_not_manufacture_predictions(local_models, model_server):
    model_server[1].extend([completion(["unknown"]), completion(["unknown"])])
    result = Playground(models=local_models).classify("test")
    assert result["ranking"] == [] and result["rules"] == {}
    assert len(result["calls"]) == 2
    assert result["calls"][1]["response"]["choices"][0]["message"]["content"]
    assert not result["calls"][1]["ok"]


def test_playground_requests_five_distinct_names_even_on_retry(local_models, model_server):
    app = Playground(models=local_models)
    _, replies, requests = model_server
    five = [
        "Flare balance or buying power",
        "Remaining data",
        "Roaming balance",
        "Voice balance",
        "SMS balance",
    ]
    replies.extend([completion([five[0]]), completion(five)])
    result = app.classify("my balance")
    assert len(result["ranking"]) == len(set(result["ranking"])) == 5
    assert len(requests) == 2
    for _, req in requests:
        schema = req["response_format"]["json_schema"]["schema"]["properties"]["labels"]
        assert schema["minItems"] == schema["maxItems"] == 5
        assert len(schema["items"]["enum"]) == 91
        assert "exactly 5 distinct" in req["messages"][0]["content"]


def test_full_ranking_always_keeps_consistent_retry_schema(local_models):
    settings = local_models["openrouter"]
    settings.update(require_full_ranking=True, rank_limit=5)
    engine = LLMClassifier(provider="openrouter", models=local_models)
    request = engine.request("Something")
    retry = engine.retry_request(request)
    assert request["response_format"] == retry["response_format"]
    assert "exactly one label" not in retry["messages"][0]["content"]
