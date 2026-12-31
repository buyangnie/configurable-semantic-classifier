"""Closed-form candidate ranking. No candidate-specific parameters and no gradient descent."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import solve

OUT = Path(__file__).resolve().parents[3] / "results/ordering"


def read():
    return [json.loads(line) for line in (OUT / "examples.jsonl").read_text().splitlines()]


def systems(rows):
    models = {}
    for i, row in enumerate(rows):
        feats = row["signals"]
        if row["y"] not in feats:
            continue
        rivals = [np.array(s) for code, s in feats.items() if code != row["y"]]
        if not rivals:
            continue
        target = np.asarray(feats[row["y"]])
        delta = target - np.asarray(rivals)
        weight = np.ones(len(delta))
        weight[:3] = 3
        weight /= sum(weight)
        models[i] = ((delta.T * weight) @ delta, delta.T @ weight)
    return models


def estimate(rows, cs, reg, key=None, held=None):
    systems = [cs[i] for i, row in enumerate(rows) if i in cs and (not key or row[key] != held)]
    normal = sum(g for g, b in systems)
    target = sum(b for g, b in systems)
    return solve(normal + reg * np.eye(len(normal)), target, assume_a="pos")


def rank(r, weights, margin):
    if weights is None or r["source"] == "priority":
        return r["base"]
    keys = list(r["signals"])
    matrix = np.asarray(list(r["signals"].values()))
    scores = matrix @ weights
    best = np.argmax(scores)
    return keys[best] if scores[best] - scores[0] > margin else r["base"]


def metrics(rows, pred):
    actual = Counter(r["y"] for r in rows)
    proposed = Counter(pred)
    if len(pred) != len(rows):
        raise ValueError("Incomplete scores")
    tp = Counter(r["y"] for i, r in enumerate(rows) if r["y"] == pred[i])
    macros = [2 * tp[k] / (actual[k] + proposed[k]) for k in actual]
    return {
        "n": len(rows),
        "hits": sum(tp.values()),
        "accuracy": sum(tp.values()) / len(rows),
        "f1": sum(macros) / len(macros),
        "fixed": sum(r["base"] != r["y"] == pred[i] for i, r in enumerate(rows)),
        "broke": sum(r["base"] == r["y"] != pred[i] for i, r in enumerate(rows)),
    }


def study(use_stability, protect):
    groups = defaultdict(list)
    for r in read():
        if not use_stability:
            r["signals"] = {name: features[:-11] for name, features in r["signals"].items()}
        if protect and r["source"] in {
            "guard",
            "dialogue",
            "relation",
            "carry",
            "referent",
            "direct",
        }:
            r["source"] = "priority"
        groups[r["set"]].append(r)
    cal = groups.pop("calibration")
    cs = systems(cal)
    base = metrics(cal, [r["base"] for r in cal])
    records = []
    for reg in (0.03, 0.3, 3.0, 30.0):
        ensemble = {
            key: [estimate(cal, cs, reg, key, i) for i in range(6)] for key in ("label", "family")
        }
        w = estimate(cal, cs, reg)
        for margin in (0, 0.05, 0.1, 0.2, 0.35, 0.55):
            by = {
                key: metrics(cal, [rank(r, models[r[key]], margin) for r in cal])
                for key, models in ensemble.items()
            }
            by.update(
                {part: metrics(g, [rank(r, w, margin) for r in g]) for part, g in groups.items()}
            )
            wins = (
                by["label"]["hits"] > base["hits"]
                and by["label"]["f1"] > base["f1"]
                and by["family"]["hits"] >= base["hits"]
                and by["family"]["f1"] >= base["f1"]
                and min(by[g]["accuracy"] for g in groups) >= 0.98
            )
            mean = sum(by[k][m] for k in ("label", "family") for m in ("accuracy", "f1")) / 4
            records.append(
                {
                    "stability": use_stability,
                    "protect": protect,
                    "reg": reg,
                    "margin": margin,
                    "eligible": bool(wins),
                    "index": mean,
                    "scores": by,
                    "weights": w.tolist(),
                }
            )
    return records, metrics(cal, [r["base"] for r in cal]), len(cs)


def main():
    records = []
    for stability in (False, True):
        for protect in (False, True):
            batch, base, count = study(stability, protect)
            records.extend(batch)
            best = sorted([r for r in batch if r["eligible"]], key=lambda r: -r["index"])
            print(
                "Stability",
                stability,
                "protect",
                protect,
                "eligible",
                len(best),
                "index",
                best[0]["index"] if best else None,
            )
    ordered = sorted(records, key=lambda r: -r["index"])
    eligible = [r for r in ordered if r["eligible"]]
    print(
        "Base",
        base,
        "examples with no positive in pool",
        base["n"] - count,
        "eligible",
        len(eligible),
    )
    for r in ordered[:1]:
        print(r["reg"], r["margin"], r["scores"])
    if eligible:
        best = eligible[0]
        print("Winner", best["reg"], best["margin"], best["scores"])
        (OUT / "coefficients.json").write_text(json.dumps(best, indent=2) + "\n")
    result = {
        "calibration": base,
        "valid_pairs": count,
        "trials": [{k: v for k, v in r.items() if k != "weights"} for r in ordered],
    }
    (OUT / "selection.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
