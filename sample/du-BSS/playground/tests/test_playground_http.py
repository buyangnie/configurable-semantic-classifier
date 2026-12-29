"""Exercise the browser-facing API through real local sockets."""

import json
from http.client import HTTPConnection
from threading import Thread

import pytest
from dubss_llm import DEFAULT_MODELS
from playground.backend.server import make_server
from playground.backend.service import Playground


@pytest.fixture
def server(model_server, monkeypatch):
    url, _, _ = model_server
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-fixture-token")
    models = json.loads(DEFAULT_MODELS.read_text())
    for provider in ("openrouter", "openrouter-qwen35", "openrouter-qwen36-none"):
        models[provider]["base_url"] = url + "/api/v1"
    with make_server(Playground(models=models), port=0) as httpd:
        thread = Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield httpd.server_port
        finally:
            httpd.shutdown()
            thread.join()


def request(port, path="/api/classify", body=None, **headers):
    conn = HTTPConnection("127.0.0.1", port, timeout=4)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(
        "POST" if data else "GET", path, data, {"Content-Type": "application/json", **headers}
    )
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    assert b"secret-fixture-token" not in raw
    return resp.status, raw


def test_http_no_routing_overrides_or_cross_site_requests(server, model_server):
    assert request(server, "/api/info")[0] == 200
    assert request(server, "/../data/uat.jsonl")[0] == 404
    assert request(server, body={"text": "test"}, Origin="https://example.org")[0] == 403
    assert request(server, body={"text": "test"}, Host="example.org")[0] == 403
    assert request(server, body={"text": "test", "history": ["no"]})[0] == 400
    assert request(server, body={"text": "test", "model": "other"})[0] == 400
    assert request(server, body={"text": "test"}, **{"Content-Type": "text/plain"})[0] == 415
    assert model_server[2] == []


@pytest.mark.parametrize("model", [None, "qwen/qwen3.5-9b", "qwen/qwen3.6-27b"])
def test_actual_request_response_and_no_credential_leak(server, model_server, model):
    expected = model or "qwen/qwen3.6-27b"
    reply = {
        "model": expected,
        "choices": [
            {
                "message": {
                    "content": '{"labels":["Remaining data","Voice balance","SMS balance","Roaming balance","Data exhausted"]}'
                }
            }
        ],
        "usage": {"prompt_tokens": 3691, "completion_tokens": 10},
        "debug": "secret-fixture-token",
    }
    model_server[1].append(reply)
    body = {"text": "Data?"}
    if model:
        body["model"] = model
    status, raw = request(server, body=body, Origin=f"http://127.0.0.1:{server}")
    payload = model_server[2][0][1]
    assert payload["model"] == expected
    assert payload["reasoning"] == {"effort": "none"} and payload["max_tokens"] == 8192
    assert status == 200
    result = json.loads(raw)
    assert result["calls"][0]["request"] == model_server[2][0][1]
    assert result["calls"][0]["response"]["usage"]["prompt_tokens"] == 3691
    assert result["ranking"][0] == "SI_00077"


def test_missing_key_never_fires_real_request(server, model_server, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert json.loads(request(server, "/api/info")[1])["ready"] is False
    status, response = request(server, body={"text": "Hello"})
    assert status == 503 and "OPENROUTER_API_KEY" in json.loads(response)["error"]
    assert not model_server[2]


def test_external_navigation_can_open_page_but_not_data(server):
    headers = {"Sec-Fetch-Mode": "navigate", "Sec-Fetch-Site": "cross-site"}
    assert request(server, "/", **headers)[0] == 200
    assert request(server, "/api/info", **headers)[0] == 403
    assert request(server, "/", Host="example.org", **headers)[0] == 403


def test_openrouter_error_json_available_for_each_attempt_without_auth_headers(
    server, model_server
):
    payload = {"error": {"code": 429, "message": "quota exhausted"}}
    model_server[1].extend([(429, payload), (429, payload)])
    status, raw = request(server, body={"text": "test"})
    assert status == 502
    result = json.loads(raw)
    assert result["ranking"] == []
    assert len(result["calls"]) == 2
    for attempt in result["calls"]:
        assert attempt["status"] == 429
        assert attempt["response"] == payload
        assert attempt["input_tokens"] is None
        assert "Authorization" not in str(attempt)


def test_non_object_response_is_traceable_and_retryable(server, model_server):
    model_server[1].extend([["invalid"], ["invalid"]])
    status, body = request(server, body={"text": "Data?"})
    assert status == 502
    assert [c["response"] for c in json.loads(body)["calls"]] == [["invalid"], ["invalid"]]
