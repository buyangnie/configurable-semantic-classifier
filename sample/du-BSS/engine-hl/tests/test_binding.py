"""Event-role tests use interchangeable vocabularies and codes, without du-BSS examples."""

import sys
from pathlib import Path

import pytest

DIR = Path(__file__).resolve().parents[1] / "research/experiments/binding"
sys.path.insert(0, str(DIR))
from binding import Grammar  # noqa: E402


def config():
    return {
        "phrase": r"[.;!?]",
        "request": r"\bafter that\b",
        "lex": {
            "title": "book|map",
            "person": "sam|eli",
            "hold": "holds?",
            "borrow": "borrow",
            "returning": "return",
            "blocked": "blocked",
            "there": "there",
        },
        "derive": {
            "holder": ["person >0hold"],
            "previous_holder": ["holder >2title"],
            "destination": ["person <2returning"],
        },
        "history": {"previous": ["LOAN"]},
        "decisions": [
            ["LOAN", 3, "title <1borrow !~1blocked"],
            ["DESK", 5, "person =destination !=holder", "there *previous"],
            ["HISTORY", 7, "previous_holder <1returning"],
        ],
    }


def rules():
    return Grammar(config(), {}, ["LOAN", "HISTORY", "DESK"])


def test_query_requires_a_common_witness():
    g = rules()
    # A return to Sam does not imply that Sam holds the book in Eli's possession.
    text = "return sam and eli holds a map"
    assert "HISTORY" not in g.resolve(text)[0]
    assert "HISTORY" in g.resolve(text, located=False)[0]
    assert "DESK" in g.resolve(text)[0]
    assert "HISTORY" in g.resolve("return sam holds a book")[0]


def test_local_veto_and_reversed_roles():
    g = rules()
    assert "LOAN" in g.resolve("borrow a book. map blocked")[0]
    assert "LOAN" not in g.resolve("borrow blocked book")[0]
    assert "LOAN" not in g.resolve("book to borrow")[0]
    assert "LOAN" not in g.resolve("borrow. book")[0]
    assert "LOAN" not in g.resolve("return it after that borrow a book")[0]


def test_configuration_controls_context():
    g = rules()
    assert g.resolve("there")[0] == {}
    assert "DESK" in g.resolve("there", "LOAN")[0]
    assert g.resolve("there", "HISTORY")[0] == {}


def test_grammar_rejects_unbound_terms_or_codes():
    spec = config()
    with pytest.raises(ValueError, match="Unknown label"):
        Grammar(spec, {}, ["LOAN"])
    spec["derive"]["holder"] = ["person >2missing"]
    with pytest.raises(ValueError, match="Unknown or forward"):
        Grammar(spec, {}, ["LOAN", "HISTORY", "DESK"])


def test_du_bss_classifier_code_remains_replaceable():
    src = (DIR / "binding.py").read_text()
    assert all(prefix not in src for prefix in ("SI_00", "BOT_", "SYS_"))


def test_transparent_evidence_and_consistent_limits():
    root = DIR.parents[2]
    if not (root / "results/ordering/coefficients.json").exists():
        pytest.skip("Requires offline development coefficients")
    import run_binding

    m = run_binding.create()
    for text in ("I would like to have the amount refunded please.", "Please pay my bill", "Hello"):
        a = m.classify(text, explain=True)
        b = m.classify(text, top_k=1)
        assert b["ranking"] == [a["choice"]]
        assert a["probabilities"] is a["model_call_ms"] is None
        if a["reason"] == "binding":
            assert a["proof"]["word"] > 0
