"""Generate candidate evidence from the authorized calibration group only."""

import json

from calibration import check, fold, rows  # isort: split

from data import ROOT, inputs
from signals import RankFeatures

WORK = ROOT / "results/ordering"


def main():
    if check():
        raise ValueError("Data overlap")
    model = RankFeatures(WORK)
    datasets = inputs()
    with (WORK / "examples.jsonl").open("w") as f:
        for part, examples in [
            ("calibration", rows()),
            ("development", [("dev", r) for r in datasets["development"]]),
            ("pairs", [("pair", r) for r in datasets["pairs"]]),
        ]:
            for family, r in examples:
                pick, source, score = model.build(r.text)
                # Evidence is fixed before the human reference label is consulted.
                f.write(
                    json.dumps(
                        {
                            "set": part,
                            "family": fold(family),
                            "label": fold(r.expected),
                            "y": r.expected,
                            "base": pick,
                            "source": source,
                            "signals": score,
                        }
                    )
                    + "\n"
                )
    print("Calibration features built")


if __name__ == "__main__":
    main()
