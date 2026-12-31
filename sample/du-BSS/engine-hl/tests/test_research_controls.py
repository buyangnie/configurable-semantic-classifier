"""Validate the experimental audit tools separately from the model deployment."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "research/audit_b"), str(HERE / "research/experiments/semantic")]


@pytest.fixture(scope="module")
def modules():
    import paired
    import suite

    return suite, paired


def test_data_contracts(modules):
    b, a = modules
    x, _, _ = b.read()
    first, _, _ = b.cases.read()
    assert (len(first), len(x)) == (432, 298)
    assert {b.cases.key(r.text) for r in x}.isdisjoint(b.cases.key(r.text) for r in first)
    assert b.cases.key("HELLO, 123!") == b.cases.key("hello 456")
    assert all(r.expected in b.labels() for r in x)
    assert all(len(s) > 0 for r in x for s in r.text.split("\n"))
    assert len(set(b.cases.key(r.text) for r in x)) == len(x)
    assert not b.calibration.check()


def test_compiled_cli_if_available(tmp_path):
    """A checkout without ignored local weights remains testable."""
    from compiled import save
    from evaluation.records import dataset

    model = tmp_path / "fit.json"
    folder = HERE / "research/experiments/semantic"
    save(model, dataset("dev"))
    result = subprocess.run(
        [
            sys.executable,
            str(folder),
            "--coefficients",
            str(model),
            "--top-k",
            "3",
            "What date will my plan automatically renew?",
        ],
        text=True,
        check=True,
        capture_output=True,
        cwd=tmp_path,
    )
    answer = json.loads(result.stdout)
    assert len(answer["ranking"]) == 3
    assert answer["choice"] == answer["ranking"][0]


def test_ranker_artifact_consistency(modules):
    b, _ = modules
    if not (b.ROOT / "results/ordering/coefficients.json").exists():
        pytest.skip("Rebuild fitted coefficients for a byte-for-byte check")
    from ranker import Ranker

    model = Ranker()
    assert b.verify()["identity"]["size"] == 298
    assert len(model.labels) == 91
    assert len(model.weights) == b.lock.verify()["weight_count"]
    for q in (
        "a new data bundle",
        "Check my SMS usage",
        "thank you",
        "See my payments\nAnd last month?",
    ):
        one = model.classify(q, top_k=1)
        ten = model.classify(q, top_k=10)
        assert ten["choice"] == one["choice"] == ten["ranking"][0]
        assert len(ten["ranking"]) == len(set(ten["ranking"]))
        assert ten["probabilities"] is ten["model_call_ms"] is None
