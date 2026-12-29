"""Exercise the same request and prediction interfaces used in evaluation."""

import csv
import json
from pathlib import Path

import pytest
from dubss_llm import LLMClassifier

ROOT = Path(__file__).resolve().parents[2]


def test_llm_has_the_same_codes_and_only_sees_prepared_input():
    with (ROOT / "data/intents.csv").open(encoding="utf-8-sig") as f:
        codes = tuple(row["意图编码"] for row in csv.DictReader(f) if row["绑定识别提示词"] == "是")
    clf = LLMClassifier()
    req = clf.request("And SMS?", history=["Data left?"])
    assert clf.labels == codes
    assert req["model"].startswith("SC117/Qwen4-35B-A3B")
    system, user = req["messages"]
    assert system["role"] == "system"
    assert user == {"role": "user", "content": "Data left?\nAnd SMS?"}
    schema = req["response_format"]["json_schema"]["schema"]["properties"]["labels"]
    assert len(set(schema["items"]["enum"])) == 91
    assert schema["maxItems"] == 10
    assert "PASS" not in schema["items"]["enum"]
    assert "SI_00093" not in json.dumps(req)
    with pytest.raises(ValueError):
        clf.request(" ")


def response(*labels):
    return {
        "model": "local",
        "usage": {"prompt_tokens": 35, "completion_tokens": 7},
        "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps({"labels": labels})}}
        ],
    }


def test_invalid_output_is_retried_and_tracked_without_changing_user_text(model_server):
    url, replies, requests = model_server
    models = {"splash": {**LLMClassifier().main.settings, "base_url": url}}
    replies.extend([response("unknown"), response("SMS balance", "Remaining data")])
    result = LLMClassifier(models=models, retry_top1=False).classify(
        "SMS?", history=["How much data?"]
    )
    assert result["choice"] == "SI_00093"
    assert result["ranking"] == ["SI_00093", "SI_00077"]
    assert result["probabilities"] is None
    assert [c["ok"] for c in result["calls"]] == [False, True]
    assert sum(c["input_tokens"] for c in result["calls"]) == 70
    assert all(p == "/v1/chat/completions" for p, _ in requests)
    assert [r["messages"][1]["content"] for _, r in requests] == ["How much data?\nSMS?"] * 2


def test_invalid_usage_is_not_a_classification_error(model_server):
    url, replies, _ = model_server
    models = {"splash": {**LLMClassifier().main.settings, "base_url": url}}
    replies.append(
        {**response("SMS balance"), "usage": {"prompt_tokens": "unknown", "completion_tokens": -1}}
    )
    result = LLMClassifier(models=models).classify("SMS?")
    assert result["choice"] == "SI_00093"
    assert result["calls"][0]["input_tokens"] is None
    assert result["calls"][0]["output_tokens"] is None


def test_failed_call_distinguishes_repetitions_without_recording_response_text(model_server):
    from dubss.engine import ClassificationFailure

    url, replies, _ = model_server
    models = {"splash": {**LLMClassifier().main.settings, "base_url": url}}
    replies.append(response("Remaining data", "Remaining data"))
    with pytest.raises(ClassificationFailure) as failure:
        LLMClassifier(models=models, max_retries=0).classify("Show data")
    assert len(failure.value.calls) == 1
    assert "duplicate" in failure.value.calls[0]["error"].lower()
    assert "Remaining data" not in str(failure.value.calls)


def test_tuned_retry_constrains_one_choice_and_preserves_next_request(model_server):
    url, replies, requests = model_server
    models = {"splash": {**LLMClassifier().main.settings, "base_url": url}}
    replies.extend([response("SMS balance", "SMS balance"), response("SMS balance")])
    classifier = LLMClassifier(models=models)
    result = classifier.classify("SMS left?")
    assert result["ranking"] == ["SI_00093"]
    assert [
        p["response_format"]["json_schema"]["schema"]["properties"]["labels"]["maxItems"]
        for _, p in requests
    ] == [10, 1]
    assert classifier.request("SMS left?") == requests[0][1]
