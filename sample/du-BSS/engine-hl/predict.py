"""Use an existing local HL bundle. This entry point neither fits nor calls a service."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "results"
EXP = ROOT / "research" / "experiments"
sys.path[:0] = [
    str(p)
    for p in [
        ROOT / "src",
        ROOT.parent,
        EXP / "ordering",
        EXP / "semantic",
        EXP / "projection",
        EXP / "scope",
    ]
]


class Projection:
    def __init__(self):
        from design import Encoder
        from linear import LinearScores

        self.head = LinearScores(WORK / "projection")
        self.encoder = Encoder(make_engine("semantic"))
        self.labels = self.head.labels

    def classify(self, text, *, top_k=10, history=(), explain=False):
        from dubss import format_input

        from semantic_classifier.prediction import Prediction

        scores = self.head.score(self.encoder.encode(format_input(text, history)))
        order = sorted(scores, key=scores.get, reverse=True)[:10]
        out = Prediction(tuple(order), label_count=len(scores)).to_dict(top_k)
        if explain:
            out["reason"] = "projection"
        return out


def make_engine(name):
    if name == "primary":
        from classifier import Classifier

        return Classifier()
    if name == "semantic":
        from compiled import load

        return load(WORK / "semantic-weights.json")
    if name == "ordering":
        from ranker import Ranker

        return Ranker()
    if name == "projection":
        return Projection()
    if name == "scope":
        from scope import Interpreter

        return Interpreter(make_engine("ordering"))
    raise ValueError("Unknown engine")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=["primary", "semantic", "projection", "ordering", "scope"],
        default="semantic",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--history", action="append", default=[])
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("text", nargs="?")
    args = parser.parse_args()
    try:
        engine = make_engine(args.method)
        answer = engine.classify(
            args.text if args.text is not None else sys.stdin.read(),
            top_k=args.top_k,
            history=args.history,
            explain=args.explain,
        )
    except FileNotFoundError as exc:
        parser.error(f"{exc}. Build the selected method first, see engine-hl/README.md.")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(answer, ensure_ascii=False))


if __name__ == "__main__":
    main()
