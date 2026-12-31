"""Boundary tests for the scoped language operators and fresh C dataset."""

import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "research/experiments"
sys.path[:0] = [str(EXP / "scope"), str(ROOT / "research/audit_c")]

from evaluation.records import labels  # noqa: E402
from scope import Scope  # noqa: E402


@pytest.fixture(scope="module")
def operator():
    with (EXP / "scope/scope.toml").open("rb") as f:
        return Scope(tomllib.load(f), labels())


@pytest.mark.parametrize(
    "statement,expected",
    [
        ("the bank has debited me", "+debit"),
        ("it wasn't debited", "-debit"),
        ("no money has been taken", "-debit"),
        ("i have already booked a ticket", "+possess"),
        ("i haven't booked anything", "-possess"),
        ("i will run out", "?spent_all"),
        ("i've already run out", "+spent_all"),
    ],
)
def test_signed_evidence(operator, statement, expected):
    assert expected in operator.parse(statement)


def test_polarity_does_not_cross_clause_boundary(operator):
    facts = operator.parse("my card wasn't declined but i haven't received the flares")
    assert {"-failed", "-value"} <= facts
    assert "+value" not in facts
    facts = operator.parse("i did not receive any flares but i was charged")
    assert "+debit" in facts and "-debit" not in facts


def test_independent_one_rule_ontology():
    config = {
        "negation": r"\bnot\b",
        "boundary": ";",
        "prospective": "shall",
        "separate": " then ",
        "request": "show",
        "events": {"object": "box", "arrival": "arrived"},
        "rules": [["MISSING", "object -arrival", ["ARRIVED"]]],
    }
    op = Scope(config, ["MISSING", "ARRIVED"])
    state = op.parse("the box has not arrived")
    assert list(op.select(state, ["ARRIVED", "MISSING"])) == ["MISSING"]
    assert list(op.select(state, ["ARRIVED"])) == []
    assert list(op.select(op.parse("the box has arrived"), ["ARRIVED", "MISSING"])) == []


def test_full_audit_boundaries():
    import third

    c, groups, parts = third.read()
    b = third.suite.read()[0]
    a = third.suite.cases.read()[0]
    assert (len(a), len(b), len(c)) == (432, 298, 272)
    assert len(set(groups.values())) == 92
    assert len(set(parts.values())) == 4
    all_rows = [*a, *b, *c]
    assert len({third.suite.cases.key(r.text) for r in all_rows}) == 1002
    if (ROOT / "results/ordering/selection.json").exists():
        assert third.verify()["identity"]["labels"] == 90
