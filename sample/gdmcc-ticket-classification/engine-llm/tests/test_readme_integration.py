"""Execute the caller-side wrapper snippet verbatim from README.md against a stub server."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from engine_llm.errors import SampleFailureError

README_PATH = Path(__file__).resolve().parents[1] / "README.md"


def load_readme_namespace():
    blocks = re.findall(r"```python\n(.*?)```", README_PATH.read_text(encoding="utf-8"), re.S)
    matches = [block for block in blocks if "class TicketClassifier:" in block]
    assert len(matches) == 1, "expected exactly one TicketClassifier block in README"
    namespace = {"__name__": "readme_example"}
    exec(compile(matches[0], str(README_PATH), "exec"), namespace)
    return namespace


def write_models(tmp_path, base_url):
    path = tmp_path / "models.json"
    path.write_text(
        json.dumps(
            {
                "splash": {
                    "backend": "openai",
                    "base_url": f"{base_url}/v1",
                    "model": "mock-splash",
                    "temperature": 0,
                    "timeout": 10,
                    "max_tokens": 2048,
                    "reasoning_effort": "low",
                    "response_format": "label_enum",
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def openai_reply(labels):
    return (
        200,
        {
            "choices": [
                {"message": {"content": json.dumps({"labels": labels}, ensure_ascii=False)}}
            ],
            "model": "mock-splash",
            "usage": {"prompt_tokens": 500, "completion_tokens": 20},
        },
    )


@pytest.fixture
def readme_env(tmp_path, rules_file, http_server):
    ns = load_readme_namespace()
    models_file = write_models(tmp_path, http_server.base_url)
    http_server.responder = lambda req, idx: openai_reply(
        ["乙类办理", "甲类异常", "others"]
    )
    clf = ns["TicketClassifier"](str(rules_file), str(models_file))
    return ns, clf, http_server


def test_readme_snippet_returns_business_dict_without_leaking_labels(readme_env):
    ns, clf, server = readme_env
    data = ns["classify_or_raise"](clf, "T-001", "流量包未生效", "办理后无法上网")

    assert data == {
        "choice": "乙类办理",
        "level1": "业务乙",
        "candidates": ["乙类办理", "甲类异常", "others"],
        "model_call_ms": data["model_call_ms"],
        "prompt_tokens": 500,
        "completion_tokens": 20,
        "attempts": 1,
    }
    json.dumps(data, ensure_ascii=False)

    sent = server.requests[-1]
    assert sent["path"] == "/v1/chat/completions"
    user_message = sent["json"]["messages"][1]["content"]
    assert user_message == "工单标题：流量包未生效\n工单描述：办理后无法上网"
    assert sent["json"]["response_format"]["type"] == "json_schema"


def test_readme_snippet_validates_blank_inputs_before_http(readme_env):
    _, clf, server = readme_env
    with pytest.raises(ValueError):
        clf.classify_ticket("T-2", "  ", "\n")
    with pytest.raises(ValueError):
        clf.classify_ticket("  ", "title", "desc")
    assert server.requests == []


def test_readme_snippet_wraps_exhausted_retries(readme_env):
    ns, clf, server = readme_env

    def failing(req, idx):
        return 500, {"error": "stub backend down"}

    server.responder = failing
    with pytest.raises(SampleFailureError) as direct_exc:
        clf.classify_ticket("T-3", "title", "desc")
    assert direct_exc.value.attempts == 2
    assert len(server.requests) == 2

    with pytest.raises(RuntimeError) as wrapped_exc:
        ns["classify_or_raise"](clf, "T-3", "title", "desc")
    assert isinstance(wrapped_exc.value.__cause__, SampleFailureError)


def test_readme_snippet_threadpool_concurrency(readme_env):
    _, clf, _ = readme_env
    items = [(f"T-{i}", f"标题{i}", f"描述{i}") for i in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda item: clf.classify_ticket(*item), items))
    assert all(row["choice"] == "乙类办理" for row in results)
