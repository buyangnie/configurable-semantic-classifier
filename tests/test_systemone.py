import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from semantic_classifier import Classifier, DecisionError
from semantic_classifier.cli import main
from semantic_classifier.evaluation import evaluate


@pytest.fixture
def server(monkeypatch):
    # The test server only binds loopback. Avoid a reverse DNS lookup during bind.
    monkeypatch.setattr(socket, "getfqdn", lambda *args: "localhost")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Keep server access logs out of the CLI's stderr.
            pass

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


def test_cli_and_jsonl_preserve_the_same_structured_history(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    classifier = local(server, tmp_path)
    messages = [
        {"role": "user", "content": "I need help."},
        {"role": "assistant", "content": "Do you need data?"},
    ]
    args = [
        "classify",
        "Yes",
        "--history-json",
        json.dumps(messages),
        "--provider",
        "demo",
        "--models",
        str(tmp_path / "providers.json"),
        "--rules",
        str(tmp_path / "rules.json"),
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["choice"] == "B"
    request = server.received[2]
    assert request["state"] == {"earlier_messages": messages, "classify_this_turn": "Yes"}
    source = tmp_path / "cases.jsonl"
    source.write_text(
        json.dumps({"id": "one", "text": "Yes", "history": messages, "expected": "B"})
    )
    assert evaluate(classifier, source, tmp_path / "results.jsonl")["correct"] == 1
    assert server.received[2] == request


def test_model_call_timing_survives_top_k_but_is_absent_offline(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    clock = iter([2_000_000, 14_345_000])
    monkeypatch.setattr("semantic_classifier.client.perf_counter_ns", lambda: next(clock))
    classifier = local(server, tmp_path)
    result = classifier.classify("hello")
    assert result.model_call_ms == 12.345
    assert result.to_dict(top_k=1)["model_call_ms"] == 12.345
    assert classifier.rank(json.loads(server.body)).model_call_ms is None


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
    with pytest.raises(DecisionError, match="MOCK_TOKEN") as error:
        local(server, tmp_path).classify("hello")
    assert error.value.model_call_ms is None
    assert not hasattr(server, "received")


def test_errors_do_not_expose_remote_body(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "token-secret")
    server.status = 429
    server.body = b"secret message"
    with pytest.raises(DecisionError, match="429") as e:
        local(server, tmp_path).classify("secret message")
    assert "secret" not in str(e.value)
    assert e.value.model_call_ms >= 0
    assert "model_call_ms=" in str(e.value)
    assert "request_bytes=" in str(e.value)


def test_max_request_bytes_blocks_oversized_payload_before_http(
    server, tmp_path, monkeypatch
):
    monkeypatch.setenv("MOCK_TOKEN", "token")
    local(server, tmp_path)
    settings = json.loads((tmp_path / "providers.json").read_text())
    settings["demo"]["max_request_bytes"] = 50
    (tmp_path / "providers.json").write_text(json.dumps(settings))
    limited = Classifier(
        tmp_path / "rules.json", provider="demo", models=tmp_path / "providers.json"
    )
    with pytest.raises(DecisionError, match="max_request_bytes") as exc:
        limited.classify("hello")
    assert exc.value.model_call_ms is None
    assert not hasattr(server, "received")

    settings["demo"]["max_request_bytes"] = 100_000
    (tmp_path / "providers.json").write_text(json.dumps(settings))
    ok = Classifier(tmp_path / "rules.json", provider="demo", models=tmp_path / "providers.json")
    assert ok.classify("hello").choice == "B"
    assert hasattr(server, "received")


def test_connection_timeout_retains_elapsed_time(server, tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise TimeoutError("not included in the user-facing error")

    monkeypatch.setenv("MOCK_TOKEN", "test")
    monkeypatch.setattr(socket, "create_connection", timeout)
    clock = iter([11_000_000_000, 13_530_600_000])
    monkeypatch.setattr("semantic_classifier.client.perf_counter_ns", lambda: next(clock))
    with pytest.raises(DecisionError, match="TimeoutError") as error:
        local(server, tmp_path).classify("hello")
    assert error.value.model_call_ms == 2530.6
    assert not hasattr(server, "received")


def test_resume_verifies_scores_and_continues_after_interruption(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "token")
    clock = iter([0, 1_000_000, 2_000_000, 7_000_000, 10_000_000, 13_000_000])
    monkeypatch.setattr("semantic_classifier.client.perf_counter_ns", lambda: next(clock))
    classifier = local(server, tmp_path)
    source = tmp_path / "examples.jsonl"
    source.write_text(
        '{"id":"1","text":"first","expected":"A"}\n{"id":"2","text":"second","expected":"B"}\n'
    )
    output = tmp_path / "predictions.jsonl"
    expected = evaluate(classifier, source, output)
    assert expected["accuracy"] == 0.5
    assert expected["latency"]["total_ms"] == 6
    first = output.read_text().splitlines(keepends=True)[0]
    assert json.loads(first)["model_call_ms"] == 1
    output.write_text(first)
    progress = []
    resumed = evaluate(
        classifier,
        source,
        output,
        resume=True,
        progress=lambda n, total: progress.append((n, total)),
    )
    assert resumed["latency"] == {
        "count": 2,
        "missing": 0,
        "total_ms": 4,
        "mean_ms": 2,
        "min_ms": 1,
        "p50_ms": 1,
        "p95_ms": 3,
        "p99_ms": 3,
        "max_ms": 3,
        "slowest_id": "2",
    }
    assert {k: v for k, v in resumed.items() if k != "latency"} == {
        k: v for k, v in expected.items() if k != "latency"
    }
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
    with pytest.raises(DecisionError, match="invalid JSON") as err:
        local(server, tmp_path).classify("hello")
    assert err.value.model_call_ms >= 0


def test_live_timings_include_failed_attempt_and_skip_resumed_calls(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    classifier = local(server, tmp_path)
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id":"r1","text":"hello","expected":"A"}\n')
    output = tmp_path / "log.jsonl"
    calls = []
    server.body = b'{"answers": {}}'
    with pytest.raises(DecisionError) as error:
        evaluate(classifier, path, output, on_call=calls.append)
    assert error.value.model_call_ms >= 0
    assert calls == [{"id": "r1", "ok": False, "model_call_ms": error.value.model_call_ms}]
    assert not output.read_text()
    server.body = b'{"answers":{"intent":{"type":"choice","probabilities":{"a":1,"b":0}}}}'
    result = evaluate(classifier, path, output, resume=True, on_call=calls.append)
    assert calls[1] == {"id": "r1", "ok": True, "model_call_ms": result["latency"]["mean_ms"]}
    assert result["latency"]["count"] == 1
    assert evaluate(classifier, path, output, resume=True, on_call=calls.append) == result
    assert len(calls) == 2


def test_cli_includes_timings_without_mixing_progress_with_result(
    server, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    local(server, tmp_path)
    args = [
        "--provider",
        "demo",
        "--rules",
        str(tmp_path / "rules.json"),
        "--models",
        str(tmp_path / "providers.json"),
    ]
    assert main(["classify", "demo input", *args, "--top-k", "1"]) == 0
    single = json.loads(capsys.readouterr().out)
    assert single["model_call_ms"] >= 0
    assert len(single["scores"]) == 1
    source, output = tmp_path / "cases.jsonl", tmp_path / "results.jsonl"
    source.write_text('{"id":"one","text":"private case","expected":"B"}\n')
    command = ["evaluate", str(source), *args, "--output", str(output), "--show-timings"]
    assert main(command) == 0
    capture = capsys.readouterr()
    logged = json.loads(output.read_text())
    assert json.loads(capture.err) == {
        "id": "one",
        "ok": True,
        "model_call_ms": logged["model_call_ms"],
    }
    assert json.loads(capture.out)["latency"]["mean_ms"] == logged["model_call_ms"]
    assert main([*command, "--resume"]) == 0
    resumed = capsys.readouterr()
    assert resumed.err == ""
    assert resumed.out == capture.out
