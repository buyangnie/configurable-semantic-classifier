"""New generalization test after the predeclared polarity experiment."""

import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "audit_b"), str(HERE.parent / "experiments/scope")]
import qualify  # noqa:E402
import suite  # noqa:E402
from evaluation.records import data_id, labels, write_json  # noqa:E402

from semantic_classifier.evaluation import Case  # noqa:E402

LOCK = HERE / "identity.json"


def read():
    rows = []
    groups = {}
    parts = {}
    for part in suite.PARTS:
        for i, line in enumerate((HERE / f"{part}.tsv").read_text().splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            g, label, text = line.split("\t")
            cid = f"c-{part}-{i:03}"
            rows.append(Case(cid, text.replace(" || ", "\n"), label))
            groups[cid] = part + "/" + g
            parts[cid] = part
    return rows, groups, parts


def identity():
    suite.verify()
    if qualify.identity() != json.loads(qualify.LOCK.read_text())["identity"]:
        raise ValueError("Code mismatch")
    probe, g = qualify.contrast()
    if json.loads(qualify.TEST.read_text())["identity"] != {
        "samples": data_id(probe),
        "groups": dict(Counter(g.values())),
        "partition": g,
    }:
        raise ValueError("Unverified qualification data")
    rows, groups, sections = read()
    old = {suite.cases.key(r.text) for r in suite.used() + suite.read()[0] + probe}
    bad = []
    for c in rows:
        key = suite.cases.key(c.text)
        if key in old or c.expected not in labels():
            bad.append((c.id, c.text))
        old.add(key)
    checks = [v for v in groups.values() if v.startswith("counterfactual/")]
    if (
        not checks
        or set(Counter(checks).values()) != {2}
        or any(len({c.expected for c in rows if groups[c.id] == g}) != 2 for g in set(checks))
    ):
        raise ValueError("Malformed pairs")
    return {
        "cases": data_id(rows),
        "size": len(rows),
        "groups": len(set(groups.values())),
        "sections": dict(Counter(sections.values())),
        "labels": len(set(r.expected for r in rows)),
        "fingerprints": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                HERE / "third.py",
                HERE / "README.md",
                qualify.LOCK,
                qualify.TEST,
                *(HERE / f"{n}.tsv" for n in suite.PARTS),
            )
        },
    }, bad


def verify():
    sealed = json.loads(LOCK.read_text())
    state, bad = identity()
    if state != sealed["identity"] or bad:
        raise ValueError("Frozen C inputs changed")
    return sealed


if __name__ == "__main__":
    state, bad = identity()
    print(state, bad)
    if "--freeze" in sys.argv:
        if LOCK.exists() or bad or state["labels"] < 90 or min(state["sections"].values()) < 30:
            raise ValueError("Prior file or invalid inputs")
        write_json(LOCK, {"frozen_utc": datetime.now(UTC).isoformat(), "identity": state})
    if LOCK.exists():
        print("Verified", verify()["frozen_utc"])
