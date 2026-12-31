"""Reproducible freeze for the second candidate. Independent of the later audit data."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from itertools import chain

from data import HERE, ROOT, inputs  # isort: split

from benchmark import check_lock as verify_primary
from compiled import load, save
from evaluation.metrics import score
from evaluation.records import data_id, dataset, labels, write_json

LOCK = HERE / "release.json"
WEIGHTS = ROOT / "results/semantic-weights.json"
MODEL_FILES = (
    "__main__.py",
    "challenger.py",
    "compiled.py",
    "features.py",
    "frames.py",
    "focus.py",
    "ridge.py",
    "config.toml",
    "controls.toml",
    "semantics.toml",
    "focus.toml",
    "seal.py",
    "GENERALIZATION.md",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_identity():
    verify_primary()
    return {
        "original_freeze": digest(ROOT / "research/freeze.json"),
        "sources": {name: digest(HERE / name) for name in MODEL_FILES},
        "development_sets": {key: data_id(rows) for key, rows in inputs().items()},
    }


def check():
    record = json.loads(LOCK.read_text())
    if record["identity"] != model_identity():
        raise ValueError("Experimental program or development data no longer matches release")
    if not WEIGHTS.exists():
        save(WEIGHTS, dataset("dev"))
    if record["weights"] != digest(WEIGHTS):
        raise ValueError("Weights differ from the frozen study. Run the documented build.")
    return record


def freeze():
    if LOCK.exists():
        raise ValueError("This release has already been sealed")
    identity = model_identity()
    sets = inputs()
    if len(sets["development"]) != 208:
        raise ValueError("Wrong development set")
    save(WEIGHTS, sets["development"])
    model = load(WEIGHTS)
    if model.labels != labels():
        raise ValueError("Wrong inventory")
    sets["added"] = list(chain(sets["compact"], sets["boundaries"], sets["context"]))
    counts = {}
    for group, rows in sets.items():
        ranked = {c.id: model.classify(c.text)["ranking"] for c in rows}
        original = {c.id: model.engine.classify(c.text)["ranking"] for c in rows}
        if len(ranked) != len(rows):
            raise ValueError("Duplicate case identifier")
        counts[group] = {}
        for tag, pred in [("primary", original), ("candidate", ranked)]:
            result = score(rows, pred)
            counts[group][tag] = {k: result[k] for k in ("total", "classes", "hits", "macro_f1")}
        counts[group]["fixed"] = sum(
            original[r.id][0] != r.expected == ranked[r.id][0] for r in rows
        )
        counts[group]["broke"] = sum(
            original[r.id][0] == r.expected != ranked[r.id][0] for r in rows
        )
    if any(counts[group]["broke"] > 0 for group in ("development", "previous", "pairs")):
        raise ValueError("Development regression")
    if counts["added"]["fixed"] <= counts["added"]["broke"]:
        raise ValueError("No paired development improvement")
    write_json(
        LOCK,
        {
            "sealed_utc": datetime.now(UTC).isoformat(),
            "identity": identity,
            "weights": digest(WEIGHTS),
            "selection": "All components retained. Only training and development probes used for selection.",
            "development": counts,
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--freeze", action="store_true")
    if arg.parse_args().freeze:
        freeze()
    state = check()
    print("Frozen", state["sealed_utc"], state["weights"][:12])
    print("Added development probes", state["development"]["added"])
