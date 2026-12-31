"""Calibration comparisons on authorized development families only. No LLM or audit data."""

import argparse
from collections import Counter
from functools import lru_cache
from time import perf_counter

from run_binding import HERE, Ranker, create  # isort: split

import calibration
from data import inputs
from evaluation.metrics import score
from evaluation.records import data_id, write_json

HOME = HERE.parents[2] / "results"


def batches():
    groups = inputs()
    return {
        "calibration": [r for _, r in calibration.rows()],
        "development": groups.pop("development"),
        "pairs": groups.pop("pairs"),
        "previous": groups.pop("previous"),
        "supplement": [r for part in groups.values() for r in part],
    }


def evaluate(part, rows, engines, *, detail=False):
    rankings = {k: {} for k in engines}
    altered = Counter()
    effects = Counter()
    for r in rows:
        original, unbound, bound = [
            engine.classify(r.text, top_k=10, explain=True) for engine in engines.values()
        ]
        for key, answer in zip(engines, [original, unbound, bound], strict=True):
            rankings[key][r.id] = answer["ranking"]
        before = original["choice"]
        after = bound["choice"]
        head = unbound["choice"]
        if before != after:
            key = "fixed" if after == r.expected else "lost" if before == r.expected else "swapped"
            altered[key] += 1
            if detail:
                print(
                    part,
                    key,
                    r.expected,
                    before,
                    after,
                    original["reason"],
                    r.text.replace("\n", " / "),
                    bound.get("proof", {}).get("rule", ""),
                    sep="\t",
                )
        if head != after:
            effects[
                "fixed" if after == r.expected else "lost" if head == r.expected else "swapped"
            ] += 1
    report = {
        "id": data_id(rows),
        "size": len(rows),
        "vs_ranker": dict(altered),
        "vs_flat": dict(effects),
    }
    for key, ranks in rankings.items():
        stats = score(rows, ranks)
        report[key] = {"hits": stats["hits"][1], "macro": stats["macro_f1"]}
    print(
        part,
        len(rows),
        *[f"{k}={report[k]['hits']}/{report[k]['macro']:.4f}" for k in engines],
        "vs base",
        dict(altered),
        "vs flat",
        dict(effects),
        flush=True,
    )
    return report


def qualify(results):
    cal = results["calibration"]
    old = [results[k] for k in ("previous", "supplement")]

    def extra(x):
        return x["bound"]["hits"] - x["ranker"]["hits"]

    return {
        "calibration_accuracy": extra(cal) >= 0.05 * cal["size"],
        "calibration_macro": cal["bound"]["macro"] - cal["ranker"]["macro"] >= 0.05,
        "development": extra(results["development"]) >= -0.01 * results["development"]["size"],
        "pairs": extra(results["pairs"]) >= -0.01 * results["pairs"]["size"],
        "remaining": sum(map(extra, old)) >= -0.02 * sum(x["size"] for x in old),
    }


def study(detail=False, only=False):
    base = Ranker()
    # This cache is local to an untimed development comparison; it never stores labels.
    base.classify = lru_cache(None)(base.classify)
    engines = {"ranker": base, "flat": create(base=base, located=False), "bound": create(base=base)}
    sets = batches()
    if only:
        sets = {"calibration": sets["calibration"]}
    out = {part: evaluate(part, rows, engines, detail=detail) for part, rows in sets.items()}
    if not only:
        requirements = qualify(out)
        print(requirements)
        return {"groups": out, "requirements": requirements, "advanced": all(requirements.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    result = study(args.detail, args.calibration)
    if result:
        write_json(HOME / "binding-dev.json", result)
    print("Seconds", perf_counter() - start)
