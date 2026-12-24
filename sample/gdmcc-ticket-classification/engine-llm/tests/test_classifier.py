import pytest

from engine_llm.classifier import LLMClassifier
from engine_llm.client import ChatResponse
from engine_llm.dataset import TicketCase
from engine_llm.errors import ModelError, SampleFailureError
from engine_llm.prompts import RETRY_FEEDBACK


class FakeClient:
    model = "fake-gen"

    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        item = self.scripted.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def response(text, call_ms=12.5, pt=100, ct=5, model="fake-gen-v2"):
    return ChatResponse(text, pt, ct, model, call_ms)


def case():
    return TicketCase("c1", "标题一", "描述一", "业务甲", "甲类异常")


def test_success_first_attempt():
    client = FakeClient([response('{"labels": ["甲类异常", "others"]}')])
    clf = LLMClassifier(_rules(), client)
    result = clf.predict(case())
    assert result.choice_level2 == "甲类异常"
    assert result.ranked_labels == ["甲类异常", "others"]
    assert result.choice_level1 == "业务甲"
    assert result.raw_label == "甲类异常"
    assert result.attempts == 1
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 5
    assert result.model_call_ms == 12.5
    assert result.sample_ms >= 0
    assert result.model == "fake-gen-v2"


def _rules():
    from engine_llm.rules import load_rules

    return load_rules(
        {
            "intent": {
                "instructions": "分类",
                "global_rules": [],
                "options": [
                    {"id": "甲类异常", "name": "甲类异常", "definition": "定义甲"},
                    {"id": "others", "name": "others", "definition": "兜底"},
                ],
            },
            "label_meta": {
                "甲类异常": {"level1": "业务甲", "type": "specific"},
                "others": {"level1": "兜底", "type": "fallback"},
            },
        }
    )


def test_retry_after_invalid_label_and_fences():
    client = FakeClient(
        [
            response("我觉得应该是甲类异常", call_ms=10.0, pt=90, ct=20),
            response('```json\n{"labels": ["others", "甲类异常"]}\n```', call_ms=8.0, pt=110, ct=6),
        ]
    )
    events = []
    clf = LLMClassifier(_rules(), client, max_retries=1, on_call=events.append)
    result = clf.predict(case())
    assert result.choice_level2 == "others"
    assert result.ranked_labels == ["others", "甲类异常"]
    assert result.choice_level1 == "兜底"
    assert result.attempts == 2
    assert result.prompt_tokens == 200  # failed parse attempts still consume tokens
    assert result.completion_tokens == 26
    assert result.model_call_ms == 18.0
    assert RETRY_FEEDBACK in client.calls[1][1]["content"]
    assert len(events) == 2
    assert [e["ok"] for e in events] == [False, True]


def test_retries_exhausted_never_guesses_label():
    client = FakeClient(
        [
            response("不是 JSON", call_ms=5.0),
            ModelError("HTTP 500", model_call_ms=7.0),
        ]
    )
    clf = LLMClassifier(_rules(), client, max_retries=1)
    with pytest.raises(SampleFailureError) as info:
        clf.predict(case())
    err = info.value
    assert err.attempts == 2
    assert err.attempt_ms == [5.0, 7.0]
    assert err.model_call_ms == 12.0
    assert err.prompt_tokens == 100  # first response reported usage, second did not
    assert "Sample failed after 2 attempt(s)" in str(err)
    assert len(client.calls) == 2


def test_zero_retries_means_single_attempt():
    client = FakeClient([response('{"labels": ["错误标签"]}')])
    clf = LLMClassifier(_rules(), client, max_retries=0)
    with pytest.raises(SampleFailureError) as info:
        clf.predict(case())
    assert info.value.attempts == 1
    assert len(client.calls) == 1


def test_transport_error_then_success():
    client = FakeClient(
        [
            ModelError("connection timeout", model_call_ms=30.0),
            response('{"labels": ["甲类异常"]}', call_ms=11.0),
        ]
    )
    clf = LLMClassifier(_rules(), client, max_retries=2)
    result = clf.predict(case())
    assert result.attempts == 2
    assert result.model_call_ms == 41.0
