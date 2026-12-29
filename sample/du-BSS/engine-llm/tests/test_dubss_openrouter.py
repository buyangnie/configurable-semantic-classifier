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


def test_qwen35_disables_reasoning_on_both_requests_and_keeps_the_frozen_ranking_rules():
    previous = LLMClassifier(provider="openrouter")
    current = LLMClassifier(provider="openrouter-qwen35")
    model = "qwen/qwen3.5-9b"
    assert current.main.settings == {
        **previous.main.settings,
        "model": model,
        "max_tokens": 8192,
        "reasoning_effort": "none",
    }
    message = "Data left?\nAnd SMS?"
    before, after = previous.request(message), current.request(message)
    changes = {"model": model, "max_tokens": 8192, "reasoning": {"effort": "none"}}
    assert after == {**before, **changes}
    assert current.retry_request(after) == {**previous.retry_request(before), **changes}


def test_qwen36_off_is_a_separate_configuration_matching_qwen35_off():
    small = LLMClassifier(provider="openrouter-qwen35")
    large = LLMClassifier(provider="openrouter-qwen36-none")
    model = "qwen/qwen3.6-27b"
    assert large.main.settings == {**small.main.settings, "model": model}
    a, b = small.request("My balance?"), large.request("My balance?")
    assert b == {**a, "model": model}
    assert large.retry_request(b) == {**small.retry_request(a), "model": model}
    assert b["reasoning"] == {"effort": "none"} and b["max_tokens"] == 8192
    original = LLMClassifier(provider="openrouter").request("My balance?")
    assert original == {**b, "max_tokens": 2048, "reasoning": {"effort": "low"}}


def test_refined_presets_change_only_the_system_criteria():
    from dubss_llm import TUNED_RULES

    assert set(TUNED_RULES) == {"openrouter-qwen35", "openrouter-qwen36-none"}
    for provider, path in TUNED_RULES.items():
        base = LLMClassifier(provider=provider)
        revised = LLMClassifier(provider=provider, rules=path)
        assert base.labels == revised.labels and len(base.labels) == 91
        assert base.main.settings == revised.main.settings
        x = base.request("Data balance?")
        y = revised.request("Data balance?")
        for before, after in [(x, y), (base.retry_request(x), revised.retry_request(y))]:
            assert before["messages"][0]["content"] != after["messages"][0]["content"]
            assert after["messages"][0]["role"] == "system"
            before["messages"][0] = after["messages"][0]
            assert before == after
