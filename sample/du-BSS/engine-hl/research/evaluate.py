"""Development only. Compare algorithms using identical inputs and scoring rules."""

import argparse
import tomllib
from time import perf_counter

from paths import ROOT  # isort: split

from classifier import Classifier
from evaluation.metrics import score
from evaluation.records import dataset, labels

from semantic_classifier.evaluation import Case


def probes():
    data = {}
    for name in ("probes", "challenges", "dialogues", "edges"):
        with (ROOT / "research" / f"{name}.toml").open("rb") as f:
            data.update(tomllib.load(f))
    allowed = set(labels())
    for section, groups in data.items():
        if unknown := set(groups) - allowed:
            raise ValueError(f"Unexpected labels in probes: {unknown}")
        yield (
            section,
            [
                Case(f"{section}/{code}/{i}", text, code)
                for code, items in groups.items()
                for i, text in enumerate(items, start=1)
            ],
        )


def development_sets():
    return {"dev": dataset("dev"), **dict(probes())}


def evaluate(engine, cases):
    start = perf_counter()
    ranks = {c.id: engine.classify(c.text)["ranking"] for c in cases}
    return ranks, (perf_counter() - start) * 1000 / len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical", action="store_true")
    parser.add_argument("--errors", action="store_true")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--transform", action="store_true")
    parser.add_argument("--spelling", action="store_true")
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    engine = Classifier(ROOT / "config/rules.json") if args.lexical else Classifier()
    if engine.labels != labels():
        raise ValueError("Intent table and rules do not match")
    groups = development_sets()
    if args.combine:
        from combinations import combinations

        groups = combinations()
    if args.transform:
        from transforms import transform

        groups = transform([r for rs in groups.values() for r in rs])
    if args.spelling:
        from transforms import edits, typos

        cases = [r for rows in groups.values() for r in rows]
        groups = {"transposition": typos(cases), **edits(cases)}
    for name in args.only or groups:
        cases = groups[name]
        ranks, ms = evaluate(engine, cases)
        result = score(cases, ranks)
        print(
            name, result["total"], result["hits"], round(result["macro_f1"], 4), round(ms, 4), "ms"
        )
        if args.errors:
            for case in cases:
                if case.expected != ranks[case.id][0]:
                    print(case.expected, ranks[case.id][0], case.text.replace("\n", " // "))


if __name__ == "__main__":
    main()
