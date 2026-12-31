"""Select a multiclass strategy using only whole-source exclusions and equal family weights."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

WORK = Path(__file__).resolve().parents[3] / "results/projection"


def select():
    trial = json.loads((WORK / "study.json").read_text())
    table = defaultdict(dict)
    for record in trial:
        if record["held"] == "pairs":
            continue
        key = tuple(record[k] for k in ("formula", "penalty", "class_power", "extra_pairs"))
        table[key][record["held"]] = record
    ranking = []
    for (formula, reg, power, extra), records in table.items():
        if set(records) != {"development", "previous", "added"}:
            raise ValueError("Missing source fold")
        acc = mean(r["hits"][0] / r["n"] for r in records.values())
        macro = mean(r["macro_f1"] for r in records.values())
        ranking.append(
            {
                "recipe": formula,
                "penalty": reg,
                "power": power,
                "include_pairs": extra,
                "mean_top1": acc,
                "mean_macro_f1": macro,
                "selection_score": (acc + macro) / 2,
                "folds": records,
            }
        )
    return sorted(ranking, key=lambda x: -x["selection_score"])


if __name__ == "__main__":
    best = select()[0]
    print(best)
    (WORK / "selection.json").write_text(json.dumps(best, indent=2) + "\n")
