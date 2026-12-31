"""Development-only paired comparisons. Nonparametric choices see the same inputs as the core."""

import argparse
from collections import Counter

from data import inputs  # isort: split

from challenger import Challenger
from policy_study import fold


def comparisons(model, rows, config=None):
    stats = Counter()
    for row, observed in rows:
        original = observed.ranks[0]
        expected = row.expected
        choice, reason = model.decide(observed, **(config or {}))
        stats["n"] += 1
        stats["base"] += original == expected
        stats["correct"] += choice == expected
        if original != choice:
            if expected == choice:
                stats["fixed"] += 1
            elif expected == original:
                stats["broke"] += 1
            else:
                stats["different_miss"] += 1
            stats[reason] += int(choice == expected) - int(original == expected)
    return dict(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    c = Challenger()
    datasets = inputs()
    dev = datasets["development"]
    configs = {"all": {}}
    if args.all:
        configs.update(
            {
                "ridge_only": dict(frames=False, guards=False, context=False),
                "without_focus": dict(context=False),
                "meaning": dict(stat=False),
                "no_prohibitions": dict(guards=False),
                "no_slots": dict(frames=False),
            }
        )
    for name, rows in datasets.items():
        features = [(r, c.extract(r.text)) for r in rows]
        results = {key: Counter() for key in configs}
        for k in range(5) if name == "development" else [None]:
            c.train([r for r in dev if k is None or fold(r.text) != k])
            subset = [item for item in features if k is None or fold(item[0].text) == k]
            for label, config in configs.items():
                results[label].update(comparisons(c, subset, config))
        for label, r in results.items():
            print(name, label, dict(r))


if __name__ == "__main__":
    main()
