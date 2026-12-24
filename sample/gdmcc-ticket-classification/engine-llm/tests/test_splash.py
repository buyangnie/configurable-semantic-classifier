import json
from pathlib import Path

import pytest

from engine_llm import cli
from engine_llm.client import ChatClient
from engine_llm.config import (
    expand_response_format,
    load_json,
    provider_settings,
    validate_provider,
)
from engine_llm.errors import ModelError
from engine_llm.rules import load_rules

ENGINE_ROOT = Path(__file__).resolve().parents[1]


def splash_settings(**overrides):
    return {
        "backend": "openai",
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL",
        "temperature": 0,
        "timeout": 300,
        "max_tokens": 2048,
        **overrides,
    }


def test_default_provider_and_shipped_splash_config():
    parsed = cli._parser().parse_args(["run", "--output", "unused-output-dir"])
    assert parsed.provider == "splash"

    doc = load_json(ENGINE_ROOT / "config" / "models.json")
    settings = provider_settings(doc, "splash")
    assert settings["backend"] == "openai"
    assert settings["base_url"] == "http://127.0.0.1:8000/v1"
    assert settings["model"] == "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL"
    assert "api_key_env" not in settings

    rules = load_rules(ENGINE_ROOT / "config" / "rules.json")
    expanded = expand_response_format(settings, rules.labels)
    rf = expanded["response_format"]
    assert rf["type"] == "json_schema"
    arr = rf["json_schema"]["schema"]["properties"]["labels"]
    assert arr["items"]["enum"] == list(rules.labels)
    assert len(arr["items"]["enum"]) == 243
    assert (arr["minItems"], arr["maxItems"]) == (1, 10)
    assert rf["json_schema"]["schema"]["required"] == ["labels"]


@pytest.mark.parametrize(
    "bad",
    [
        {"reasoning_effort": ""},
        {"reasoning_effort": "   "},
        {"reasoning_effort": 123},
        {"enable_thinking": "false"},
        {"enable_thinking": 1},
        {"response_format": "label_list"},
        {"response_format": ""},
        {"response_format": {}},
        {"response_format": ["label"]},
        {"chat_template_kwargs": "yes"},
    ],
)
def test_reasoning_and_response_format_validation_rejects_bad_types(bad):
    with pytest.raises(ValueError):
        validate_provider(splash_settings(**bad))


def test_label_enum_rejected_on_ollama_and_requires_labels():
    with pytest.raises(ValueError):
        validate_provider(
            {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "m",
                "response_format": "label_enum",
            }
        )
    with pytest.raises(ValueError, match="labels"):
        ChatClient(splash_settings(response_format="label_enum"))


def test_label_enum_forwarded_and_saved_in_manifest(
    http_server, tmp_path, capsys, rules_file, rules, dataset_dir
):
    settings = splash_settings(
        base_url=f"{http_server.base_url}/v1",
        reasoning_effort="low",
        enable_thinking=False,
        chat_template_kwargs={"enable_thinking": False},
        response_format="label_enum",
    )
    http_server.responder = lambda r, i: (
        200,
        {
            "model": "splash-qwen4",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning_content": '思考里提到 {"labels": ["错误干扰"]}',
                        "content": '{"labels": ["甲类异常", "others"]}',
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 15,
                "completion_tokens_details": {"reasoning_tokens": 4},
            },
        },
    )
    models_file = tmp_path / "models.json"
    models_file.write_text(
        json.dumps({"local": settings}, ensure_ascii=False), encoding="utf-8"
    )
    out_dir = tmp_path / "splash-run"
    rc = cli.main(
        [
            "run",
            "--rules",
            str(rules_file),
            "--models",
            str(models_file),
            "--provider",
            "local",
            "--dataset",
            str(dataset_dir),
            "--split",
            "train",
            "--limit",
            "1",
            "--output",
            str(out_dir),
            "--max-retries",
            "0",
        ]
    )
    # 1st sample expected label differs from fixed mock answer -> still complete (1 success)
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["complete"] is True

    sent = http_server.requests[0]
    headers = {k.lower(): v for k, v in sent["headers"].items()}
    assert "authorization" not in headers  # no api_key_env -> no auth header

    body = sent["json"]
    rf = body["response_format"]
    assert rf["type"] == "json_schema"
    arr = rf["json_schema"]["schema"]["properties"]["labels"]
    assert arr["items"]["enum"] == list(rules.labels)
    assert (arr["minItems"], arr["maxItems"]) == (1, 10)
    assert body["reasoning_effort"] == "low"
    assert body["enable_thinking"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] == 2048

    manifest = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    saved_rf = manifest["model_settings"]["response_format"]
    assert saved_rf == rf
    assert manifest["model_settings"]["reasoning_effort"] == "low"
    assert manifest["model_settings"]["enable_thinking"] is False

    pred = json.loads((out_dir / "predictions.jsonl").read_text(encoding="utf-8"))
    assert pred["choice_level2"] == "甲类异常"  # parsed content, NOT reasoning_content JSON
    assert pred["ranked_labels"] == ["甲类异常", "others"]
    assert pred["model"] == "splash-qwen4"
    assert (pred["prompt_tokens"], pred["completion_tokens"]) == (1200, 15)


def test_reasoning_content_only_is_not_used_as_answer(http_server):
    http_server.responder = lambda r, i: (
        200,
        {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": '{"label": "甲类异常"}',
                    }
                }
            ]
        },
    )
    client = ChatClient(splash_settings(base_url=f"{http_server.base_url}/v1"))
    with pytest.raises(ModelError, match="nonempty assistant content"):
        client.complete([{"role": "user", "content": "x"}])
