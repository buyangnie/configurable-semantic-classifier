import json
import socket
import time

import pytest

from engine_llm.client import ChatClient
from engine_llm.config import endpoint_path, load_json, provider_settings, validate_provider
from engine_llm.errors import ModelError


def base_ollama(**overrides):
    return {
        "backend": "ollama",
        "base_url": "http://127.0.0.1:11434",
        "model": "test-model",
        "temperature": 0,
        "num_predict": 64,
        **overrides,
    }


def base_openai(**overrides):
    return {
        "backend": "openai",
        "base_url": "https://api.example.com/v1",
        "model": "gpt-test",
        "temperature": 0,
        "max_tokens": 64,
        **overrides,
    }


def test_https_required_for_remote_api_key():
    with pytest.raises(ValueError, match="HTTPS"):
        validate_provider(base_openai(base_url="http://remote.example.com/v1", api_key_env="K"), "p")
    for url in (
        "https://remote.example.com/v1",
        "http://localhost:8080/v1",
        "http://127.0.0.1:8080/v1",
        "http://[::1]:8080/v1",
    ):
        assert validate_provider(base_openai(base_url=url, api_key_env="K"))["api_key_env"] == "K"


@pytest.mark.parametrize("key", ["api_key", "token", "Authorization", "APIKEY", "secret"])
def test_literal_credentials_rejected(key):
    with pytest.raises(ValueError, match="credential"):
        validate_provider(base_openai(**{key: "plaintext-secret"}))


@pytest.mark.parametrize(
    "bad",
    [
        {"max_tokens": 32},
        {"response_format": {"type": "json_object"}},
        {"num_ctx": 0},
        {"num_ctx": 100, "seed": -1},
        {"temperature": -0.1},
        {"temperature": 5},
        {"timeout": 0},
        {"num_predict": 0},
        {"base_url": "http://user:pw@127.0.0.1:11434"},
        {"base_url": "http://127.0.0.1:11434?x=1"},
        {"base_url": "ftp://127.0.0.1"},
        {"unknown_field": 1},
    ],
)
def test_ollama_invalid_fields_rejected(bad):
    with pytest.raises(ValueError):
        validate_provider(base_ollama(**bad))


def test_openai_and_ollama_field_isolation():
    with pytest.raises(ValueError):
        validate_provider(base_openai(num_predict=32))
    with pytest.raises(ValueError):
        validate_provider(base_openai(format="json"))
    with pytest.raises(ValueError):
        validate_provider(base_openai(num_ctx=4096))
    settings = validate_provider(base_ollama(format={"type": "object"}))
    assert settings["format"] == {"type": "object"}


def test_endpoint_paths():
    assert endpoint_path(validate_provider(base_ollama())) == "/api/chat"
    assert (
        endpoint_path(validate_provider(base_ollama(base_url="http://h:11434/prefix/")))
        == "/prefix/api/chat"
    )
    assert endpoint_path(validate_provider(base_openai(base_url="https://h/v1"))) == "/v1/chat/completions"
    assert (
        endpoint_path(validate_provider(base_openai(base_url="https://h/gw/v1/")))
        == "/gw/v1/chat/completions"
    )
    assert (
        endpoint_path(validate_provider(base_openai(base_url="https://h")))
        == "/v1/chat/completions"
    )
    assert (
        endpoint_path(
            validate_provider(base_openai(base_url="https://h/custom/chat/completions"))
        )
        == "/custom/chat/completions"
    )


def test_load_json_rejects_duplicate_keys(tmp_path):
    p = tmp_path / "dup.json"
    p.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        load_json(p)


def test_provider_settings_unknown_key():
    with pytest.raises(ValueError, match="Unknown provider"):
        provider_settings({"ollama": base_ollama()}, "nope")


def test_ollama_http_roundtrip_and_tokens(http_server):
    def responder(record, index):
        time.sleep(0.03)
        return 200, {
            "message": {"role": "assistant", "content": '{"label": "乙类办理"}'},
            "model": "actual-ollama-model",
            "prompt_eval_count": 321,
            "eval_count": 12,
            "done": True,
        }

    http_server.responder = responder
    settings = base_ollama(
        base_url=http_server.base_url,
        num_ctx=16384,
        seed=42,
        format={"type": "object"},
    )
    client = ChatClient(settings, "ollama")
    resp = client.complete([{"role": "user", "content": "你好"}])
    assert resp.text == '{"label": "乙类办理"}'
    assert (resp.prompt_tokens, resp.completion_tokens) == (321, 12)
    assert resp.model == "actual-ollama-model"
    assert resp.call_ms >= 20  # includes server body-read delay

    sent = http_server.requests[0]
    assert sent["path"] == "/api/chat"
    assert sent["json"]["stream"] is False
    assert sent["json"]["options"] == {
        "temperature": 0.0,
        "num_predict": 64,
        "num_ctx": 16384,
        "seed": 42,
    }
    assert sent["json"]["format"] == {"type": "object"}


def test_openai_http_bearer_env_and_usage(http_server, monkeypatch):
    secret = "sk-test-super-secret-987654"
    monkeypatch.setenv("MY_TEST_LLM_KEY", secret)

    def responder(record, index):
        return 200, {
            "model": "gpt-actual-2026",
            "choices": [{"message": {"role": "assistant", "content": '{"label": "甲类异常"}'}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 9},
        }

    http_server.responder = responder
    settings = base_openai(
        base_url=f"{http_server.base_url}/proxy/v1",
        api_key_env="MY_TEST_LLM_KEY",
        response_format={"type": "json_object"},
    )
    client = ChatClient(settings, "my-openai-provider")
    resp = client.complete(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]
    )
    assert (resp.prompt_tokens, resp.completion_tokens) == (500, 9)
    assert resp.model == "gpt-actual-2026"

    sent = http_server.requests[0]
    assert sent["path"] == "/proxy/v1/chat/completions"
    assert sent["headers"]["Authorization"] == f"Bearer {secret}"
    assert sent["json"]["max_tokens"] == 64
    assert sent["json"]["response_format"] == {"type": "json_object"}
    assert secret not in repr(client.settings)
    assert secret not in json.dumps(client.settings)


def test_missing_or_invalid_env_key_sends_no_http(http_server, monkeypatch):
    monkeypatch.delenv("MISSING_LLM_KEY", raising=False)
    client = ChatClient(base_openai(base_url=http_server.base_url, api_key_env="MISSING_LLM_KEY"))
    with pytest.raises(ModelError, match="MISSING_LLM_KEY") as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.model_call_ms == 0.0

    monkeypatch.setenv("MISSING_LLM_KEY", "bad token with spaces")
    with pytest.raises(ModelError, match="Invalid bearer token"):
        client.complete([{"role": "user", "content": "x"}])
    assert http_server.requests == []


@pytest.mark.parametrize(
    "status,payload",
    [
        (500, {"error": "internal boom"}),
        (200, b"this is not json"),
        (200, {"message": {"content": ""}}),
        (200, {"done": False, "message": {}}),
    ],
)
def test_ollama_bad_http_or_body_raise_model_error(http_server, status, payload):
    http_server.responder = lambda record, index: (status, payload)
    client = ChatClient(base_ollama(base_url=http_server.base_url))
    with pytest.raises(ModelError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.model_call_ms >= 0


def test_openai_empty_choices_and_ollama_error_field(http_server):
    http_server.responder = lambda r, i: (200, {"choices": []})
    openai_client = ChatClient(base_openai(base_url=http_server.base_url))
    with pytest.raises(ModelError):
        openai_client.complete([{"role": "user", "content": "x"}])

    http_server.responder = lambda r, i: (200, {"error": "model not found"})
    ollama_client = ChatClient(base_ollama(base_url=http_server.base_url))
    with pytest.raises(ModelError, match="model not found"):
        ollama_client.complete([{"role": "user", "content": "x"}])


def test_max_request_bytes_precheck(http_server):
    client = ChatClient(base_ollama(base_url=http_server.base_url, max_request_bytes=20))
    with pytest.raises(ModelError, match="max_request_bytes"):
        client.complete([{"role": "user", "content": "很长" * 50}])
    assert http_server.requests == []


def test_connection_failure_records_elapsed():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = ChatClient(base_ollama(base_url=f"http://127.0.0.1:{port}", timeout=1))
    with pytest.raises(ModelError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert info.value.model_call_ms >= 0
