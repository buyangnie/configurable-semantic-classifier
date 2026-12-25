import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from semantic_classifier import Classifier, DecisionError
from semantic_classifier.cli import main
from semantic_classifier.evaluation import evaluate
from semantic_classifier.predict import iter_predictions


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(socket, "getfqdn", lambda *args: "localhost")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.received.append((self.path, self.headers.get("Authorization"), payload))
            if self.server.fail_texts and any(
                t in payload["state"] for t in self.server.fail_texts
            ):
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"boom")
                return
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(self.server.body)

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        httpd.status = 200
        httpd.received = []
        httpd.fail_texts = set()
        httpd.body = json.dumps(
            {"answers": {"question": {"type": "choice", "probabilities": {"a": 0.3, "b": 0.7}}}}
        ).encode()
        thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            thread.join()


def local(server, tmp_path, with_meta=False):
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
    spec = {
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
    if with_meta:
        spec["label_meta"] = {"B": {"level1": "Pets", "name_zh": "宠物"}}
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps(spec))
    return Classifier(rules, provider="demo", models=models)


def test_custom_rules_and_bearer_auth(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    classifier = local(server, tmp_path)
    pred = classifier.classify("小狗")
    assert pred.choice == "B"
    assert pred.ranking == ("B", "A")
    assert pred.probabilities == {"B": 0.7, "A": 0.3}
    path, auth, body = server.received[-1]
    assert path == "/v1/systemone"
    assert auth == "Bearer fake-key"
    assert body["state"] == "小狗"
    assert body["model"] == "demo-model"
    assert (
        body["questions"]["question"]["criteria"]["b"] == "Beta Include Dogs Exclude Cats E.g. Woof"
    )


def test_classify_dict_and_cli_classify_sources(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    c = local(server, tmp_path, with_meta=True)
    expected = {
        "choice": "B",
        "ranking": ["B"],
        "probabilities": {"B": 0.7},
        "label_count": 2,
        "model_call_ms": c.classify("x").model_call_ms,
        "meta": {"level1": "Pets", "name_zh": "宠物"},
    }
    data = c.classify_dict("hello", top_k=1)
    assert set(data) == set(expected)
    assert data["choice"] == "B" and data["meta"] == expected["meta"]

    common = [
        "--provider",
        "demo",
        "--rules",
        str(tmp_path / "rules.json"),
        "--models",
        str(tmp_path / "providers.json"),
    ]
    assert main(["classify", "pos text", *common, "--top-k", "1"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["choice"] == "B" and out["ranking"] == ["B"]

    assert main(["classify", "--text", "opt text", *common]) == 0
    assert json.loads(capsys.readouterr().out)["ranking"] == ["B", "A"]
    assert server.received[-1][2]["state"] == "opt text"

    monkeypatch.setattr("sys.stdin", io.StringIO("from stdin"))
    assert main(["classify", *common]) == 0
    assert json.loads(capsys.readouterr().out)["choice"] == "B"
    assert server.received[-1][2]["state"] == "from stdin"


def test_model_call_timing_survives_top_k_but_is_absent_offline(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    clock = iter([2_000_000, 14_345_000])
    monkeypatch.setattr("semantic_classifier.client.perf_counter_ns", lambda: next(clock))
    classifier = local(server, tmp_path)
    result = classifier.classify("hello")
    assert result.model_call_ms == 12.345
    assert result.to_dict(top_k=1)["model_call_ms"] == 12.345
    assert classifier.rank(json.loads(server.body)).model_call_ms is None


def test_evaluate_jsonl_and_resume_with_new_record_format(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "local-key")
    c = local(server, tmp_path)
    fixture = tmp_path / "cases.jsonl"
    fixture.write_text('{"id":"x","text":"sample","expected":"B"}\n')
    output = tmp_path / "results.jsonl"
    result = evaluate(c, fixture, output)
    assert (result["correct"], result["total"], result["accuracy"]) == (1, 1, 1)
    record = json.loads(output.read_text())
    assert record["ranking"] == ["B", "A"]
    assert record["probabilities"] == {"B": 0.7, "A": 0.3}
    assert "sample" not in output.read_text()
    server.status = 500
    assert evaluate(c, fixture, output, resume=True) == result
    fixture.write_text(fixture.read_text().replace("sample", "other"))
    with pytest.raises(ValueError, match="Invalid checkpoint"):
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
            {"answers": {"question": {"type": "choice", "probabilities": probabilities}}}
        )


def test_missing_token_fails_before_contacting_provider(server, tmp_path, monkeypatch):
    monkeypatch.delenv("MOCK_TOKEN", raising=False)
    with pytest.raises(DecisionError, match="MOCK_TOKEN") as error:
        local(server, tmp_path).classify("hello")
    assert error.value.model_call_ms is None
    assert not server.received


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


def test_max_request_bytes_blocks_oversized_payload_before_http(server, tmp_path, monkeypatch):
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
    assert not server.received

    settings["demo"]["max_request_bytes"] = 100_000
    (tmp_path / "providers.json").write_text(json.dumps(settings))
    ok = Classifier(tmp_path / "rules.json", provider="demo", models=tmp_path / "providers.json")
    assert ok.classify("hello").choice == "B"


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
    assert not server.received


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
    assert resumed["latency"]["total_ms"] == 4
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
    assert not server.received


def test_bad_key_does_not_leak_header(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "secret-id\nsecond-line")
    with pytest.raises(DecisionError) as err:
        local(server, tmp_path).classify("hello")
    assert "secret-id" not in str(err.value)
    assert not server.received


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
    server.body = b'{"answers":{"question":{"type":"choice","probabilities":{"a":1,"b":0}}}}'
    result = evaluate(classifier, path, output, resume=True, on_call=calls.append)
    assert calls[1] == {"id": "r1", "ok": True, "model_call_ms": result["latency"]["mean_ms"]}
    assert result["latency"]["count"] == 1
    assert evaluate(classifier, path, output, resume=True, on_call=calls.append) == result
    assert len(calls) == 2


def test_cli_evaluate_timings_stay_separate_from_result(server, tmp_path, monkeypatch, capsys):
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


def test_iter_predictions_stream_order_and_per_item_errors(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    server.fail_texts = {"bad-model-input"}
    c = local(server, tmp_path)
    lines = [
        "plain one\n",
        "\n",
        json.dumps({"id": "t2", "text": "trigger bad-model-input"}) + "\n",
        '{"id": "t3", "text": "json three"}\n',
        "{broken json\n",
        "plain {with brace inside\n",
        "plain four\n",
    ]
    results = list(iter_predictions(c, lines, top_k=1, concurrency=3))
    assert [r["id"] for r in results] == [None, "t2", "t3", None, None, None]
    assert results[0]["choice"] == "B" and results[0]["ranking"] == ["B"]
    assert "error" in results[1]
    assert results[2]["choice"] == "B"
    assert "error" in results[3] and "invalid input line" in results[3]["error"]
    assert results[4]["choice"] == "B"
    assert results[5]["choice"] == "B"


def test_cli_predict_streaming_exit_codes(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MOCK_TOKEN", "fake-key")
    server.fail_texts = {"bad-model-input"}
    local(server, tmp_path)
    source = tmp_path / "in.jsonl"
    source.write_text(
        '{"id":"ok1","text":"hello"}\n'
        '{"id":"bad","text":"bad-model-input"}\n'
        '{"id":"ok2","text":"world"}\n'
    )
    args = [
        "--provider",
        "demo",
        "--rules",
        str(tmp_path / "rules.json"),
        "--models",
        str(tmp_path / "providers.json"),
    ]
    assert main(["predict", str(source), *args, "--concurrency", "2", "--top-k", "1"]) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["id"] for r in rows] == ["ok1", "bad", "ok2"]
    assert rows[0]["choice"] == "B" and "error" in rows[1] and rows[2]["choice"] == "B"

    assert main(["predict", str(source), *args, "--fail-fast"]) == 2
    fail_rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert fail_rows[-1]["id"] == "bad" and "error" in fail_rows[-1]
    assert all(r["id"] != "ok2" for r in fail_rows)

    monkeypatch.setattr("sys.stdin", io.StringIO("stdin text\n"))
    assert main(["predict", *args]) == 0
    assert json.loads(capsys.readouterr().out)["id"] is None


@pytest.mark.parametrize(
    "protocol,path", [("openai", "/prefix/v1/chat/completions"), ("ollama", "/prefix/api/chat")]
)
def test_llm_http_and_partial_checkpoint(server, tmp_path, protocol, path):
    c = Classifier(
        Path(__file__).resolve().parents[1] / "config/rules.sample.json",
        models={
            "demo": {
                "backend": "llm",
                "protocol": protocol,
                "model": "test",
                "base_url": f"http://127.0.0.1:{server.server_port}/prefix",
                "rank_limit": 2,
                "response_format": "label_enum",
                "max_tokens": 125,
            }
        },
        provider="demo",
    )
    msg = {"content": json.dumps({"labels": ["Other request", "Payment declined"]})}
    answer = {"message": msg}
    server.body = json.dumps({"choices": [answer]} if protocol == "openai" else answer).encode()
    source, dest = tmp_path / "inputs.jsonl", tmp_path / "log.jsonl"
    source.write_text('{"id":"private","text":"payment issue","expected":"PAYMENT_DECLINED"}\n')
    summary = evaluate(c, source, dest, top_ks=(2, 5))
    assert summary["accuracy"] == 0 and summary["top2"] == 1 and summary["top5"] == 1
    assert evaluate(c, source, dest, resume=True, top_ks=(2, 5)) == summary
    assert len(server.received) == 1
    actual, _, body = server.received[0]
    assert actual == path and "private" not in json.dumps(body)
    assert body["messages"][-1]["content"] == "payment issue"
    if protocol == "openai":
        schema = body["response_format"]["json_schema"]["schema"]
        assert body["max_tokens"] == 125
    else:
        schema = body["format"]
        assert body["options"]["num_predict"] == 125
    assert schema["properties"]["labels"]["maxItems"] == 2
    record = json.loads(dest.read_text())
    assert record["probabilities"] is None and record["label_count"] == 3
    for wrong in (
        {"label_count": 2},
        {"probabilities": {}},
        {"ranking": ["OTHER", "OTHER"]},
        {"ranking": ["OTHER", "unknown"]},
        {"ranking": ["OTHER", "PAYMENT_DECLINED", "MISSING_CREDIT"]},
    ):
        dest.write_text(json.dumps({**record, **wrong}) + "\n")
        with pytest.raises(ValueError, match="checkpoint"):
            evaluate(c, source, dest, resume=True)


def test_open_input_delivers_first_result_before_eof(server, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv("MOCK_TOKEN", "test")
    c = local(server, tmp_path)
    release = threading.Event()

    def lines():
        yield "one\n"
        release.wait(3)
        yield "two\n"

    results = iter_predictions(c, lines())
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(next, results)
        try:
            assert first.result(timeout=1)["choice"] == "B"
        finally:
            release.set()
    assert len(list(results)) == 1


def test_fail_fast_never_sends_after_invalid_line(server, tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_TOKEN", "test")
    c = local(server, tmp_path)
    rows = list(iter_predictions(c, ['{"id":"row1","text":""}', "later"], fail_fast=True))
    assert not server.received
    assert len(rows) == 1 and rows[0]["id"] == "row1" and "error" in rows[0]
    assert "error" in next(iter_predictions(c, ['{"history":["a"],"text":"b"}']))
    with pytest.raises(ValueError, match="top_k"):
        c.classify_dict("x", top_k=0)
    assert not server.received
