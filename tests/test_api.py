import asyncio
import json
from pathlib import Path

import pytest

from semantic_classifier import Classifier

pytest.importorskip("fastapi")
import httpx

from semantic_classifier.api import create_app


def request(app, path, data=None):
    async def call():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            if data is None:
                return await client.get(path)
            return await client.post(path, json=data)

    return asyncio.run(call())


@pytest.fixture
def app(server, tmp_path):
    providers = tmp_path / "models.json"
    providers.write_text(
        json.dumps(
            {"demo": {"base_url": f"http://127.0.0.1:{server.server_port}", "model": "mock"}}
        )
    )
    classifier = Classifier(models=providers, provider="demo")
    answers = {}
    for key, q in classifier.request("example")["questions"].items():
        p = dict.fromkeys(q["criteria"], 0.0)
        p["Paid top-up" if key == "intent" else "English or other"] = 1.0
        answers[key] = {"type": "choice", "probabilities": p}
    server.body = json.dumps({"answers": answers}).encode()
    return create_app(classifier)


def test_http_classify_one_turn_and_history(app, server):
    first = request(app, "/v1/classify", {"text": "Top up"})
    assert first.status_code == 200
    assert len(first.json()["scores"]) == 91
    assert server.received[2]["state"] == "Top up"
    messages = [
        {"role": "user", "content": "Top up"},
        {"role": "assistant", "content": "How much?"},
    ]
    data = {"text": "Ten", "history": messages, "top_k": 1}
    result = request(app, "/v1/classify", data)
    assert result.status_code == 200
    assert result.json()["choice"] == "SI_00006"
    assert result.json()["scores"] == [{"id": "SI_00006", "score": 1.0}]
    assert result.json()["model_call_ms"] >= 0
    assert server.received[2]["state"] == {
        "earlier_messages": messages,
        "classify_this_turn": "Ten",
    }
    assert (
        request(app, "/v1/classify", {"text": "Ten", "history": ["Buy", "How much?"]}).status_code
        == 200
    )
    assert server.received[2]["state"] == {
        "earlier_user_turns": ["Buy", "How much?"],
        "classify_this_turn": "Ten",
    }


def test_health_and_schema_are_offline(app, server):
    assert request(app, "/health").json() == {"status": "ok"}
    spec = request(app, "/openapi.json").json()
    assert set(spec["paths"]) == {"/health", "/v1/classify"}
    assert set(spec["paths"]["/v1/classify"]["post"]["responses"]) == {
        "200",
        "422",
        "502",
        "503",
        "504",
    }
    assert not hasattr(server, "received")


def test_published_openapi_matches_service_and_examples_work(app):
    path = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema == app.openapi()
    body = schema["paths"]["/v1/classify"]["post"]["requestBody"]
    for example in body["content"]["application/json"]["examples"].values():
        assert request(app, "/v1/classify", example["value"]).status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"text": "  "},
        {"text": "private", "top_k": 0},
        {"text": "private", "top_k": True},
        {"text": "private", "history": "one string"},
        {"text": "private", "history": ["ok", {"role": "assistant", "content": "reply"}]},
        {"text": "private", "history": [{"role": "system", "content": "private"}]},
        {"text": "private", "history": [{"role": "assistant", "content": " "}]},
        {"text": "private", "provider": "typesafe"},
        {"text": "private", "rules": "/tmp/file"},
    ],
)
def test_invalid_body_is_rejected_without_forwarding_text(app, server, body):
    response = request(app, "/v1/classify", body)
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert "private" not in response.text
    assert not hasattr(server, "received")


def test_model_errors_are_sanitized_and_timed(app, server):
    server.status = 500
    server.body = b"private response"
    response = request(app, "/v1/classify", {"text": "private"})
    assert response.status_code == 502
    assert response.json()["error"] == "model_error"
    assert response.json()["model_call_ms"] >= 0
    assert "127.0.0.1" not in response.text and "private" not in response.text


def test_no_key_is_a_service_error_without_network(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    app = create_app(Classifier(provider="typesafe"))
    result = request(app, "/v1/classify", {"text": "hello"})
    assert result.status_code == 503
    assert result.json() == {"error": "provider_unavailable", "model_call_ms": None}


def test_timeout_reports_elapsed_ms(app, monkeypatch):
    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr("socket.create_connection", timeout)
    result = request(app, "/v1/classify", {"text": "hello"})
    assert result.status_code == 504
    assert result.json()["error"] == "model_timeout"
    assert result.json()["model_call_ms"] >= 0


def test_serve_defaults_to_localhost(monkeypatch):
    import uvicorn

    from semantic_classifier.cli import main

    captured = {}

    def capture(app, **kwargs):
        captured.update(kwargs)
        assert "/v1/classify" in app.openapi()["paths"]

    monkeypatch.setattr(uvicorn, "run", capture)
    assert main(["serve"]) == 0
    assert captured == {"host": "127.0.0.1", "port": 8000}
