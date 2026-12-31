"""Grouped, out-of-fold forecasts for the boundary between rejection and service."""

import hashlib
from collections import Counter

from data import HERE, inputs  # isort: split

from features import Signals
from ridge import fit, predict


def fold(text):
    key = text.split("\n", 1)[0].strip().casefold().encode()
    return int.from_bytes(hashlib.sha256(key).digest(), "big") % 5


def summarize(expected, values, cut=0):
    table = Counter((e > 0, v >= cut) for e, v in zip(expected, values, strict=True))
    n = len(expected)
    good = table[True, True] + table[False, False]
    return f"{good}/{n} (+{table[False, True]} -{table[True, False]})"


def main():
    sig = Signals(HERE / "config.toml")
    sets = inputs()
    observations = {name: [sig.get(c.text) for c in rows] for name, rows in sets.items()}
    targets = {
        name: [1 if c.expected == sig.reject else -1 for c in rows] for name, rows in sets.items()
    }
    group = [fold(r.text) for r in sets["development"]]
    for mode in ("words", "shape", "concepts", "joint"):
        designs = {
            name: [sig.vector(q, t, mode) for q, t in data] for name, data in observations.items()
        }
        x = designs.pop("development")
        y = targets["development"]
        for penalty in (0.35, 1.0, 3.0):
            oof = [None] * len(x)
            for i in range(5):
                train = [j for j, member in enumerate(group) if member != i]
                w = fit([x[j] for j in train], [y[j] for j in train], penalty)
                for j, member in enumerate(group):
                    if member == i:
                        oof[j] = predict(w, x[j])
            coeff = fit(x, y, penalty)
            print(mode, penalty, "dev(oof)", summarize(y, oof), end=" ")
            for name, xx in designs.items():
                print(name, summarize(targets[name], [predict(coeff, v) for v in xx]), end=" ")
            print(flush=True)


if __name__ == "__main__":
    main()
