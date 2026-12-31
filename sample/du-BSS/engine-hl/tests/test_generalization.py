"""Audit math and alignment checks, without starting Splash or changing either release."""

import sys
from pathlib import Path

import pytest

from semantic_classifier.evaluation import Case

AUDIT = Path(__file__).resolve().parents[1] / "research/audit"


@pytest.fixture(scope="module")
def analysis():
    sys.path.insert(0, str(AUDIT))
    import comparison

    return comparison


def test_bootstrap_uses_group_units(analysis):
    rows = [
        Case("1", "same", "a"),
        Case("2", "same\nand later", "b"),
        Case("3", "different", "a"),
        Case("4", "other", "c"),
    ]
    ours = {"1": ["a"], "2": ["b"], "3": ["b"], "4": ["a"]}
    theirs = {"1": ["a"], "2": [], "3": ["c"], "4": ["c"]}
    keys = {"1": "A", "2": "A", "3": "B", "4": "C"}
    result = analysis.uncertainty(rows, ours, theirs, keys, 100)
    assert result["groups"] == 3
    assert result["top1_pp"] == 0
    assert result["macro_f1_pp"] == pytest.approx(
        100
        * (
            analysis.summarize(rows, ours)["macro_f1"]
            - analysis.summarize(rows, theirs)["macro_f1"]
        )
    )
    assert result["top1_ci95"][0] < 0 < result["top1_ci95"][1]
    assert analysis.uncertainty(rows, ours, theirs, keys, 100) == result
    assert analysis.changes(rows, ours, theirs) == {
        "both_correct": 1,
        "only_hl": 1,
        "only_other": 1,
        "neither": 1,
    }


def test_family_duplicates_not_independent(analysis):
    rows = [Case("x", "Book", "a"), Case("y", "Cancel", "b")]
    predictions = {"x": ["a"], "y": ["a"]}
    group = {"x": "action", "y": "action"}
    assert analysis.structured(rows, predictions, group) == {
        "pairs": 1,
        "both_correct": 0,
        "same_answer": 1,
    }
    assert "top1_ci95" not in analysis.uncertainty(rows, predictions, predictions, group)


def test_correctly_handles_full_width_and_different_values(analysis):
    assert analysis.clean("History\n Ｎｅｅｄ　２  Credits") == analysis.clean("need 34 credits")


def test_locked_fresh_cases(analysis):
    state = analysis.cases.verify()
    rows, families, sections = analysis.cases.read()
    assert state["identity"]["size"] == len(rows) == len(families) == len(sections) == 432
    assert len({r.expected for r in rows}) == 90
    assert len(set(families.values())) == 182
    assert all(c.text.strip() for c in rows)


def test_coverage_is_strict(analysis):
    rows = [Case("a", "empty", "x")]
    with pytest.raises(ValueError, match="coverage"):
        analysis.validate(rows, {})
    with pytest.raises(ValueError, match="Invalid predicted label"):
        analysis.validate(rows, {"a": ["not-a-code"]})


def test_both_programs_are_frozen(analysis):
    assert analysis.cases.check()["identity"]["sources"]
