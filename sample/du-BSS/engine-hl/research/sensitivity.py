"""Sensitivity check of a word-pair diagnostic. Never edits a classifier or a reference."""

import re
import sys
import tomllib
from collections import Counter
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "audit_c"))

import third  # noqa:E402
from comparison import clean, get_hl, get_qwen, load_hl, summarize  # noqa:E402
from evaluation.records import dataset, write_json  # noqa:E402


def pairs(spec, rows):
    regexes = [
        {tag: re.compile(r"(?<!\w)(?:" + s + r")(?!\w)") for tag, s in spec[key].items()}
        for key in ("object", "qualifier")
    ]

    def labels(row):
        q = clean(row.text)
        return [[tag for tag, matcher in group.items() if matcher.search(q)] for group in regexes]

    counts = [Counter(), Counter()]
    known = set()
    for row in dataset("dev"):
        left, right = labels(row)
        counts[0].update(left)
        counts[1].update(right)
        known.update(product(left, right))
    return {
        r.id
        for r in rows
        if any(
            counts[0][a] >= 2 and counts[1][b] >= 2 and (a, b) not in known
            for a, b in product(*labels(r))
        )
    }


def main():
    spec = tomllib.loads((HERE / "audit/association.toml").read_text())
    fixed = {**spec, "object": dict(spec["object"])}
    fixed["object"]["rewards"] = fixed["object"]["rewards"].replace("cans?", "cans")
    result = {}
    for split, source, version in [
        ("comparison-2", third.suite.cases, "semantic"),
        ("audit-b", third.suite, "ordering"),
        ("audit-c", third, "scope"),
    ]:
        folder = third.ROOT / "results" / split
        identity = source.verify()
        rows, _, _ = source.read()
        raw = pairs(spec, rows)
        corrected = pairs(fixed, rows)
        ours = get_hl(load_hl(folder, version, identity), "fresh", rows)[0]
        theirs = get_qwen(folder, rows, identity)[0]
        report = {"membership_changes": len(raw ^ corrected)}
        for key, items in [("original", raw), ("remove_modal_can", corrected)]:
            group = [r for r in rows if r.id in items]
            report[key] = {version: summarize(group, ours), "qwen4": summarize(group, theirs)}
            print(
                split,
                key,
                len(group),
                report[key][version]["hits"][1],
                report[key]["qwen4"]["hits"][1],
            )
        result[split] = report
    write_json(OUT, result)


OUT = HERE.parent / "reports/pair-sensitivity.json"
if __name__ == "__main__":
    main()
