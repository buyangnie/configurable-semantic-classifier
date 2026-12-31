"""Audit B is independent of rank calibration, audit A and their development predecessors."""

import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parents[2]
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "experiments/ordering"), str(HERE.parent / "audit")]
import calibration  # noqa: E402
import cases  # noqa: E402
import lock  # noqa: E402
from evaluation.records import data_id, dataset, labels, write_json  # noqa: E402

from semantic_classifier.evaluation import Case  # noqa: E402

LOCK = HERE / "locked-cases.json"
PARTS = cases.PARTS


def read():
    inventory = labels()
    rows = []
    group = {}
    parts = {}
    for part in PARTS:
        for i, line in enumerate((HERE / (part + ".tsv")).read_text().splitlines(), 1):
            if not line or line.startswith("#"):
                continue
            family, label, text = line.split("\t")
            if not family or label not in inventory:
                raise ValueError("Unknown family or code")
            if " || " not in text and part == "dialogue":
                raise ValueError("Missing history")
            cid = f"b-{part}-{i:03}"
            rows.append(Case(cid, text.replace(" || ", "\n"), label))
            group[cid] = part + "/" + family
            parts[cid] = part
    return rows, group, parts


def used():
    prior = cases.observations() + cases.read()[0] + [r for _, r in calibration.rows()]
    return prior + dataset("uat") + dataset("checks")


def identity():
    record = lock.verify()
    rows, group, parts = read()
    families = Counter(group.values())
    counts = Counter(parts.values())
    history = {cases.key(row.text) for row in used()}
    overlap = []
    for row in rows:
        norm = cases.key(row.text)
        if norm in history:
            overlap.append((row.id, row.text))
        history.add(norm)
    contrast = {g for g in families if g.startswith("counterfactual/")}
    if any(
        families[g] != 2 or len({r.expected for r in rows if group[r.id] == g}) != 2
        for g in contrast
    ):
        raise ValueError("Malformed paired case")
    return {
        "ranker": record["frozen_utc"],
        "size": len(rows),
        "classes": len(set(r.expected for r in rows)),
        "groups": len(families),
        "counts": dict(counts),
        "cases": data_id(rows),
        "files": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [*(HERE / (p + ".tsv") for p in PARTS), HERE / "suite.py"]
        },
    }, overlap


def verify():
    snapshot = json.loads(LOCK.read_text())
    record, conflicts = identity()
    if record != snapshot["identity"] or conflicts:
        raise ValueError("Frozen test changed or overlaps development inputs")
    return snapshot


if __name__ == "__main__":
    record, conflicts = identity()
    print(record)
    if conflicts:
        print("Conflicts", conflicts)
    if "--freeze" in sys.argv:
        if (
            conflicts
            or len(record["counts"]) != 4
            or min(record["counts"].values()) < 30
            or record["size"] < 200
            or LOCK.exists()
        ):
            raise ValueError("Require new, complete non-overlapping families")
        write_json(LOCK, {"frozen_utc": datetime.now(UTC).isoformat(), "identity": record})
    if LOCK.exists():
        print("Locked", verify()["frozen_utc"])
