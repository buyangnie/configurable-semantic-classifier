"""Reuse and independence checks. No new dataset is fetched or saved to the classifier."""

import json
import math
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ALT = ROOT / "research/experiments/semantic"
sys.path.insert(0, str(ALT))

from challenger import Challenger  # noqa: E402
from compiled import load, save  # noqa: E402
from evaluation.records import dataset  # noqa: E402
from ridge import fit, predict, solve  # noqa: E402

from semantic_classifier.evaluation import Case  # noqa: E402


def test_positive_definite_solve_and_projection():
    x = [{"a": 1.0, "b": 2.0}, {"a": 2.0, "b": 1.0}]
    gram = [[5, 4], [4, 5]]
    y = [1, -1]
    solution = solve(gram, y, 1.0)
    assert solution == pytest.approx([0.5, -0.5])
    weights = fit(x, y, 1.0)
    assert [predict(weights, row) for row in x] == pytest.approx([0.5, -0.5])
    with pytest.raises(ValueError):
        solve(gram, y, 0)


def test_offline_matches_in_memory_fit_and_has_no_query_dependency(tmp_path, monkeypatch):
    rows = dataset("dev")
    ref = Challenger()
    ref.train(rows)
    target = tmp_path / "model.json"
    save(target, rows)
    info = json.loads(target.read_text())
    assert info["samples"] == 208
    assert all(
        k.isalnum() and len(k) == 20 and math.isfinite(v) for k, v in info["weights"].items()
    )
    assert all(r.text not in info["weights"] for r in rows)

    def no(*_a, **_kw):
        raise AssertionError("Network or training during classification")

    monkeypatch.setattr(socket, "socket", no)
    monkeypatch.setattr(Challenger, "train", no)
    local = load(target)
    for r in rows:
        a = ref.classify(r.text, explain=True)
        b = local.classify(r.text, explain=True)
        assert a == b
        assert b["label_count"] == 91
        assert b["choice"] == local.classify(r.text, top_k=1)["choice"]
        assert len(set(b["ranking"])) == len(b["ranking"])
        assert b["probabilities"] is None and b["model_call_ms"] is None


def test_foreign_codes(tmp_path):
    base = tmp_path / "primary"
    alt = tmp_path / "alternate"
    base.mkdir()
    alt.mkdir()
    original = Challenger()
    remap = {code: f"K{1000 + i}" for i, code in enumerate(original.labels)}
    for folder, dest in [(ROOT / "config", base), (ALT, alt)]:
        for file in folder.iterdir():
            if file.suffix not in (".json", ".toml"):
                continue
            text = file.read_text()
            for old, new in remap.items():
                text = text.replace(old, new)
            (dest / file.name).write_text(text)
    translated = Challenger(base, alt)
    cases = dataset("dev")
    original.train(cases)
    translated.train([Case(r.id, r.text, remap[r.expected]) for r in cases])
    for r in cases:
        assert translated.classify(r.text)["ranking"] == [
            remap[k] for k in original.classify(r.text)["ranking"]
        ]


def test_port_to_loan_requests_using_only_configuration(tmp_path):
    # A small self-authored fixture, unrelated to the mobile vocabulary. These
    # strings test configurable mechanisms only, not real-world loan performance.
    base = tmp_path / "base"
    cfg = tmp_path / "new"
    base.mkdir()
    cfg.mkdir()
    codes = {
        "reserve": "Request an item",
        "extend": "Renew a loan",
        "return": "Return a loan",
        "lookup": "Find a title",
        "deny": "Restricted records",
        "unclear": "No action",
    }
    (base / "rules.json").write_text(
        json.dumps(
            {
                "instructions": "Library routing",
                "options": [
                    {"id": k, "name": title, "definition": title} for k, title in codes.items()
                ],
            }
        )
    )
    (base / "routing.toml").write_text("""
actions = [["reserve","reserve|borrow"],["return","drop off|return"]]
[fallback]
unknown="unclear"
""")
    (base / "roles.toml").write_text("""
links=[['outside','third','record',' (?:borrowing )?']]
decisions=[['deny','outside']]
[signals]
third='their|another reader.s'
record='records|history'
""")
    (cfg / "config.toml").write_text("""
[policy]
reject="deny"
unclear="unclear"
protected=[]
[concepts]
artifact="book|novel|item|title"
request="hold|place|order|keep"
[selection]
control_floor=-0.4
control_margin=0.2
policy_margin=0.95
frame_terms=2
penalty=1.0
[specializations]
reserve=["extend"]
""")
    (cfg / "semantics.toml").write_text("""
[markers]
longer="again|longer|more days"
find="locate|search|find"
[frames]
reserve=["artifact request !longer"]
extend=["artifact longer"]
lookup=["artifact find"]
""")
    (cfg / "controls.toml").write_text("""
[markers]
restricted="confidential"
[frames]
deny=["restricted"]
[direct]
deny=["restricted find"]
""")
    (cfg / "focus.toml").write_text("""
[referents]
"the book"=["reserve","extend"]
[scope]
pronoun='it'
predicate='keep|return'
property='how'
block='^no$'
max_words=12
[properties]
selector='only|how'
reference='it'
when='longer|more days'
[bindings]
reserve=['when extend']
""")
    target = tmp_path / "fitted.json"
    rows = [
        Case("1", "show their history", "deny"),
        Case("2", "place a hold on a novel", "reserve"),
    ]
    save(target, rows, base=base, config=cfg)
    test = load(target, base=base, config=cfg)
    queries = [
        ("Please borrow this", "reserve"),
        ("Place a hold on the book", "reserve"),
        ("Keep my novel longer", "extend"),
        ("Search a title", "lookup"),
        ("Where can I drop off the item?", "return"),
        ("Find confidential records", "deny"),
        ("Can I see another reader's borrowing history?", "deny"),
        ("Reserve the latest novel\nMay I keep it longer?", "extend"),
    ]
    for text, expected in queries:
        assert test.classify(text)["choice"] == expected
    assert test.classify("May I keep it longer?")["choice"] == "unclear"
    with (cfg / "config.toml").open("a") as f:
        f.write("\n# An edit requires rebuilding the fitted weights.\n")
    with pytest.raises(ValueError, match="Rebuild"):
        load(target, base=base, config=cfg)
