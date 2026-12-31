"""Independent suite authored after both candidate programs were frozen."""

import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEMANTIC = HERE.parent / "experiments/semantic"
ROOT = HERE.parents[1]
sys.path[:0] = [str(SEMANTIC), str(HERE.parent), str(ROOT / "src"), str(ROOT.parent)]

from combinations import combinations  # noqa: E402
from data import inputs  # noqa: E402
from evaluation.records import data_id, dataset, labels, write_json  # noqa: E402
from seal import check  # noqa: E402
from transforms import edits, transform, typos  # noqa: E402

from semantic_classifier.evaluation import Case  # noqa: E402

PARTS = ("expression", "composition", "dialogue", "counterfactual")
LOCK = HERE / "cases.json"


def normalized(text):
    clean = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    clean = re.sub(r"\d+", "#", clean)
    return " ".join(clean.split())


def key(text):
    return re.sub(r"[\W_]+", " ", normalized(text)).strip()


def observations():
    sets = inputs()
    samples = list(chain.from_iterable(sets.values()))
    # Include variants and the reviewed v1 synthetic bundle in the novelty screen.
    initial = samples[:]
    samples.extend(chain.from_iterable(transform(initial).values()))
    samples.extend(typos(initial))
    samples.extend(chain.from_iterable(edits(initial).values()))
    samples.extend(chain.from_iterable(combinations(reserved=True).values()))
    return samples


def read():
    rows = []
    family = {}
    section = {}
    allowed = set(labels())
    for part in PARTS:
        lines = (HERE / f"{part}.tsv").read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines, 1):
            if not line or line.startswith("#"):
                continue
            group, target, source = line.split("\t")
            case_id = f"{part}-{i:03}"
            text = source.replace(" || ", "\n")
            if not group or target not in allowed or any(not x.strip() for x in text.split("\n")):
                raise ValueError(f"Malformed {case_id}")
            if part == "dialogue" and "\n" not in text:
                raise ValueError(f"Missing context in {case_id}")
            rows.append(Case(case_id, text, target))
            family[case_id] = part + "/" + group
            section[case_id] = part
    return rows, family, section


def details():
    release = check()
    rows, family, section = read()
    old = {key(r.text) for r in chain(observations(), dataset("uat"), dataset("checks"))}
    seen = set()
    overlap = []
    for case in rows:
        canonical = key(case.text)
        if not canonical or canonical in old or canonical in seen:
            overlap.append((case.id, case.text))
        seen.add(canonical)
    pairs = Counter(family[r.id] for r in rows if section[r.id] == "counterfactual")
    if not pairs or set(pairs.values()) != {2}:
        raise ValueError("Expected counterfactual pairs")
    if any(len({r.expected for r in rows if family[r.id] == k}) != 2 for k in pairs):
        raise ValueError("Counterfactual labels must differ")
    record = {
        "release": release["sealed_utc"],
        "counts": dict(Counter(section.values())),
        "size": len(rows),
        "codes": len({r.expected for r in rows}),
        "groups": len(set(family.values())),
        "cases": data_id(rows),
        "files": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in [*(HERE / f"{part}.tsv" for part in PARTS), HERE / "cases.py"]
        },
    }
    return record, overlap


def verify():
    record, overlap = details()
    sealed = json.loads(LOCK.read_text())
    if sealed["identity"] != record or overlap:
        raise ValueError("Frozen inputs, references, or model identity changed")
    return sealed


if __name__ == "__main__":
    meta, conflicts = details()
    print(meta)
    if conflicts:
        print("Duplicates", conflicts)
    if "--freeze" in sys.argv:
        if LOCK.exists() or conflicts or min(meta["counts"].values()) < 30 or meta["size"] < 200:
            raise ValueError("Require a fresh, non-overlapping, complete dataset")
        write_json(LOCK, {"frozen_utc": datetime.now(UTC).isoformat(), "identity": meta})
    if LOCK.exists():
        print("Locked", verify()["frozen_utc"])
