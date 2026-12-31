"""Calibration data and grouped splits. No previous test outcomes are allowed."""

import hashlib
import sys
from collections import Counter
from pathlib import Path

HOME = Path(__file__).resolve().parent
sys.path[:0] = [str(HOME.parent / "projection"), str(HOME.parents[1] / "audit")]
import cases  # noqa: E402

from semantic_classifier.evaluation import Case  # noqa: E402


def rows():
    result = []
    for i, line in enumerate((HOME / "calibration.tsv").read_text().splitlines()):
        if line.startswith("#"):
            continue
        family, label, text = line.split("\t")
        result.append((family, Case(f"cal-{i}", text.replace(" || ", "\n"), label)))
    return result


def fold(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest(), "big") % 6


def check():
    exclude = {cases.key(x.text) for x in cases.observations()}
    exclude.update(cases.key(x.text) for x in cases.read()[0])
    for split in ("uat", "checks"):
        exclude.update(cases.key(x.text) for x in cases.dataset(split))
    seen = set()
    failures = []
    for _family, r in rows():
        t = cases.key(r.text)
        if t in exclude or t in seen:
            failures.append((r.id, r.text))
        seen.add(t)
    return failures


if __name__ == "__main__":
    print("Group counts", Counter(k for k, x in rows()))
    print("Conflicts", check())
