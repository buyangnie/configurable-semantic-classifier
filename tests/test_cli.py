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
