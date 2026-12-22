import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from semantic_classifier import Classifier, DecisionError
from semantic_classifier.evaluation import evaluate


@pytest.fixture
def server(monkeypatch):
    # The test server only binds loopback. Avoid a reverse DNS lookup during bind.
    monkeypatch.setattr(socket, "getfqdn", lambda *args: "localhost")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.server.received = (
                self.path,
                self.headers.get("Authorization"),
                json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
            )
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(self.server.body)

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        httpd.status = 200
        httpd.body = json.dumps(
            {"answers": {"intent": {"type": "choice", "probabilities": {"a": 0.3, "b": 0.7}}}}
        ).encode()
        thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            thread.join()


def local(server, tmp_path):
    models = tmp_path / "providers.json"
    models.write_text(
        json.dumps(
            {
                "demo": {
                    "base_url": f"http://127.0.0.1:{server.server_port}",
                    "model": "demo-model",
                    "api_key_env": "MOCK_TOKEN",
                }
            }
        )
    )
    rules = tmp_path / "rules.json"
    rules.write_text(
        json.dumps(
            {
                "intent": {
                    "instructions": "Choose",
                    "options": [
                        {"id": "A", "name": "a", "definition": "Alpha"},
                        {
                            "id": "B",
                            "name": "b",
                            "definition": "Beta",
                            "include": ["Dogs"],
                            "exclude": ["Cats"],
                            "samples": ["Woof"],
                        },
                    ],
                }
            }
        )
    )
    return Classifier(rules, provider="demo", models=models)


def test_custom_rules_and_bearer_auth(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    classifier = local(server, tmp_path)
    pred = classifier.classify("小狗")
    assert pred.choice == "B"
    path, auth, body = server.received
    assert path == "/v1/systemone"
    assert auth == "Bearer fake-key"
    assert body["state"] == "小狗"
    assert body["model"] == "demo-model"
    assert (
        body["questions"]["intent"]["criteria"]["b"] == "Beta Include Dogs Exclude Cats E.g. Woof"
    )


def test_evaluate_jsonl_and_resume(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "local-key")
    c = local(server, tmp_path)
    fixture = tmp_path / "cases.jsonl"
    fixture.write_text('{"id":"x","text":"sample","history":["previous"],"expected":"B"}\n')
    output = tmp_path / "results.jsonl"
    result = evaluate(c, fixture, output)
    assert (result["correct"], result["total"], result["accuracy"]) == (1, 1, 1)
    assert server.received[2]["state"] == {
        "earlier_user_turns": ["previous"],
        "classify_this_turn": "sample",
    }
    assert "sample" not in output.read_text()
    assert "local-key" not in output.read_text()
    server.status = 500
    assert evaluate(c, fixture, output, resume=True) == result
    fixture.write_text(fixture.read_text().replace("sample", "other"))
    with pytest.raises(ValueError, match="mismatch"):
        evaluate(c, fixture, output, resume=True)


@pytest.mark.parametrize(
    "probabilities",
    [
        {"a": 0.5},
        {"a": 0.2, "b": 0.8, "surprise": 0},
        {"a": 0.0, "b": 0.0},
        {"a": 0.1, "b": 0.1},
        {"a": 1.1, "b": -0.1},
        {"a": True, "b": 0},
        {"a": float("nan"), "b": 0.5},
        {"a": 0.0, "b": "1"},
    ],
)
def test_bad_distribution_does_not_produce_scores(server, tmp_path, probabilities):
    with pytest.raises(DecisionError):
        local(server, tmp_path).rank(
            {"answers": {"intent": {"type": "choice", "probabilities": probabilities}}}
        )


def test_missing_token_fails_before_contacting_provider(server, tmp_path, monkeypatch):
    monkeypatch.delenv("MOCK_TOKEN", raising=False)
    with pytest.raises(DecisionError, match="MOCK_TOKEN"):
        local(server, tmp_path).classify("hello")
    assert not hasattr(server, "received")


def test_errors_do_not_expose_remote_body(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "token-secret")
    server.status = 429
    server.body = b"secret message"
    with pytest.raises(DecisionError, match="429") as e:
        local(server, tmp_path).classify("secret message")
    assert "secret" not in str(e.value)


def test_resume_verifies_scores_and_continues_after_interruption(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "token")
    classifier = local(server, tmp_path)
    source = tmp_path / "examples.jsonl"
    source.write_text(
        '{"id":"1","text":"first","expected":"A"}\n{"id":"2","text":"second","expected":"B"}\n'
    )
    output = tmp_path / "predictions.jsonl"
    expected = evaluate(classifier, source, output)
    assert expected["accuracy"] == 0.5
    first = output.read_text().splitlines(keepends=True)[0]
    output.write_text(first)
    progress = []
    assert (
        evaluate(
            classifier,
            source,
            output,
            resume=True,
            progress=lambda n, total: progress.append((n, total)),
        )
        == expected
    )
    assert progress == [(2, 2)]
    record = json.loads(first)
    record["choice"] = "A"
    output.write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="checkpoint"):
        evaluate(classifier, source, output, resume=True)


def test_unknown_expected_label_is_caught_before_inference(server, tmp_path):
    c = local(server, tmp_path)
    source = tmp_path / "sample.jsonl"
    source.write_text('{"id":"row1","text":"a message","expected":"unknown"}\n')
    with pytest.raises(ValueError, match="Unknown expected"):
        evaluate(c, source, tmp_path / "log.jsonl")
    assert not hasattr(server, "received")


def test_bad_key_does_not_leak_header(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "secret-id\nsecond-line")
    with pytest.raises(DecisionError) as err:
        local(server, tmp_path).classify("hello")
    assert "secret-id" not in str(err.value)
    assert not hasattr(server, "received")


def test_malformed_response_has_clear_error(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    server.body = b"bad response"
    with pytest.raises(DecisionError, match="invalid JSON"):
        local(server, tmp_path).classify("hello")
