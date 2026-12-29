"""Same frozen content and output schema, with the OpenRouter transport parameters."""

from dubss_llm import LLMClassifier

from semantic_classifier.client import endpoint_path


def test_openrouter_reuses_frozen_prompt_and_keeps_splash_as_default():
    local = LLMClassifier()
    remote = LLMClassifier(provider="openrouter")
    settings = remote.main.settings
    assert settings["model"] == "qwen/qwen3.6-27b"
    assert settings["base_url"] == "https://openrouter.ai/api/v1"
    assert settings["api_key_env"] == "OPENROUTER_API_KEY"
    assert endpoint_path(settings) == "/api/v1/chat/completions"
    text = "And SMS?"
    before = local.request(text, history=["Data left?"])
    after = remote.request(text, history=["Data left?"])
    assert before["model"].startswith("SC117/Qwen4-35B-A3B")
    assert before["reasoning_effort"] == "low"
    assert after["reasoning"] == {"effort": "low"}
    assert "reasoning_effort" not in after
    assert after["provider"]["require_parameters"] is True
    assert after["messages"] == before["messages"]
    assert after["response_format"] == before["response_format"]
    assert after["temperature"] == before["temperature"] == 0
    assert after["max_tokens"] == before["max_tokens"] == 2048
    assert remote.retry_request(after)["messages"] == local.retry_request(before)["messages"]
