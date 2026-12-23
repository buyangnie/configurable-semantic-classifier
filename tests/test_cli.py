import csv
import json
import subprocess
import sys


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "semantic_classifier", *args],
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )


def test_validate_without_model_server():
    run = cli("validate")
    assert run.returncode == 0, run.stderr
    info = json.loads(run.stdout)
    assert info["model"] == "d3:4b"
    assert info["labels"] == 91
    assert info["questions"] == {"intent": 120, "priority": 3}


def test_unknown_provider_exits_cleanly():
    run = cli("classify", "hello", "--provider", "missing")
    assert run.returncode != 0
    assert "provider" in run.stderr
    assert "Traceback" not in run.stderr


def test_invalid_top_k_fails_before_request():
    run = cli("classify", "hello", "--top-k", "0")
    assert run.returncode != 0
    assert "positive" in run.stderr


def test_timings_read_logged_calls_without_a_model_and_export_in_order(tmp_path):
    log = tmp_path / "predictions.jsonl"
    report = tmp_path / "latency.csv"
    records = [{"id": "old", "text": "private message"}] + [
        {"id": f"case-{n}", "model_call_ms": n} for n in range(100, 0, -1)
    ]
    log.write_text("".join(json.dumps(row) + "\n" for row in records))
    run = cli("timings", str(log), "--csv", str(report))
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == {
        "count": 100,
        "missing": 1,
        "total_ms": 5050,
        "mean_ms": 50.5,
        "min_ms": 1,
        "p50_ms": 50,
        "p95_ms": 95,
        "p99_ms": 99,
        "max_ms": 100,
        "slowest_id": "case-100",
    }
    with report.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.reader(file))
    assert rows[:3] == [["id", "model_call_ms"], ["old", ""], ["case-100", "100.000"]]
    assert rows[-1] == ["case-1", "1.000"]
    assert "private message" not in report.read_text()
    assert cli("timings", str(log), "--csv", str(report)).returncode == 2


def test_repeated_turns_cannot_be_combined_with_json():
    run = cli("classify", "Hi", "--history", "One", "--history-json", "[]")
    assert run.returncode == 2
    assert "not allowed" in run.stderr


def test_malformed_json_history_is_not_sent():
    for data in ("null", "invalid", '"one"'):
        run = cli("classify", "Hi", "--history-json", data)
        assert run.returncode == 2
        assert "JSON" in run.stderr


def test_serve_rejects_invalid_port():
    run = cli("serve", "--port", "70000")
    assert run.returncode == 2
    assert "port" in run.stderr
