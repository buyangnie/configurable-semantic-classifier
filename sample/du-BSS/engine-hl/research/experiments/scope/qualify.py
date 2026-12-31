"""One evaluation of the evidence-scope hypothesis under a prospective test protocol."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "audit_b"))

import suite  # noqa: E402
from comparison import changes, summarize, uncertainty  # noqa: E402
from data import inputs  # noqa: E402
from evaluation.records import data_id, write_json  # noqa: E402
from ranker import Ranker  # noqa: E402
from scope import Interpreter  # noqa: E402

from semantic_classifier.evaluation import Case  # noqa: E402

LOCK = HERE / "scope-freeze.json"
TEST = HERE / "case-freeze.json"


def identity():
    suite.verify()
    return {
        f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
        for f in ("PROTOCOL.md", "scope.py", "scope.toml", "qualify.py", "../ordering/sealed.json")
    }


def contrast():
    rows = []
    groups = {}
    prior = {suite.cases.key(c.text) for c in suite.used() + suite.read()[0]}
    for i, s in enumerate((HERE / "probe.tsv").read_text().splitlines(), 1):
        if not s or s.startswith("#"):
            continue
        name, label, text = s.split("\t")
        item = Case(f"scope-{i}", text.replace(" || ", "\n"), label)
        key = suite.cases.key(item.text)
        if key in prior or not key or item.expected not in suite.labels():
            raise ValueError(f"Invalid or overlapping probe {i}")
        prior.add(key)
        rows.append(item)
        groups[item.id] = name
    return rows, groups


def measure(engine, data, groups):
    a = {}
    b = {}
    for r in data:
        baseline = engine.base.classify(r.text)["ranking"]
        a[r.id] = baseline
        b[r.id] = engine.classify(r.text)["ranking"]
    regressed = sum(
        r.expected in a[r.id][:1]
        and r.expected not in b[r.id][:1]
        and (r.expected in engine.protected or b[r.id][0] in engine.protected)
        for r in data
    )
    return {
        "base": summarize(data, a),
        "new": summarize(data, b),
        "safety_regression": regressed,
        **changes(data, b, a),
        **uncertainty(data, b, a, groups, 5000),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--seal-probes", action="store_true")
    args = parser.parse_args()
    if args.seal:
        if LOCK.exists():
            raise FileExistsError(LOCK)
        Interpreter(Ranker())
        write_json(LOCK, dict(at=datetime.now(UTC).isoformat(), identity=identity()))
        print("Sealed", LOCK)
        return
    if json.loads(LOCK.read_text())["identity"] != identity():
        raise ValueError("Code changed")
    rows, groups = contrast()
    dataset = {
        "samples": data_id(rows),
        "groups": dict(Counter(groups.values())),
        "partition": groups,
    }
    if args.seal_probes:
        if TEST.exists():
            raise FileExistsError(TEST)
        write_json(TEST, dict(at=datetime.now(UTC).isoformat(), identity=dataset))
        print("Sealed", len(rows), "probes in", len(dataset["groups"]), "groups")
        return
    if json.loads(TEST.read_text())["identity"] != dataset:
        raise ValueError("Items changed")
    engine = Interpreter(Ranker())
    result = {"probe": measure(engine, rows, groups)}
    for tag, items in inputs().items():
        if tag in {"development", "pairs"}:
            result[tag] = measure(
                engine, items, {r.id: r.text.split("\n")[0].casefold() for r in items}
            )
    held = result["probe"]
    result["promote"] = (
        held["top1_ci95"][0] > 0
        and held["macro_f1_pp"] > 0
        and max(row["safety_regression"] for row in result.values()) == 0
        and min(result[tag]["top1_pp"] for tag in ("development", "pairs")) >= -2
    )
    write_json(suite.ROOT / "results/scope-test.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
