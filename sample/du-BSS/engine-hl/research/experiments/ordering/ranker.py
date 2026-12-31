"""Portable inference on compiled coefficients, with no training or label access."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(HERE.parent / "semantic"),
    str(HERE.parent / "projection"),
    str(ROOT / "src"),
    str(ROOT.parent),
]

from dubss import format_input  # noqa: E402
from signals import RankFeatures  # noqa: E402

from semantic_classifier.prediction import Prediction, validate_top_k  # noqa: E402

WORK = ROOT / "results/ordering"


class Ranker:
    def __init__(self, work=WORK):
        self.model = RankFeatures(work)
        self.labels = self.model.labels
        spec = json.loads((work / "coefficients.json").read_text())
        if not spec["eligible"]:
            raise ValueError("Ranker was not selected under the development protocol")
        self.weights = tuple(spec["weights"])
        self.margin = spec["margin"]
        self.stability = spec["stability"]
        self.protected = {"priority"}
        if spec["protect"]:
            self.protected.update(("guard", "dialogue", "relation", "carry", "referent", "direct"))

    def classify(self, text, *, history=(), top_k=10, explain=False):
        validate_top_k(top_k)
        pick, reason, features = self.model.build(
            format_input(text, history), stability=self.stability
        )
        scores = {
            key: sum(a * b for a, b in zip(values, self.weights, strict=True))
            for key, values in features.items()
        }
        order = sorted(scores, key=scores.get, reverse=True)
        if reason in self.protected or scores[order[0]] - scores[pick] <= self.margin:
            order.remove(pick)
            order.insert(0, pick)
        result = Prediction(tuple(order[:10]), label_count=len(self.labels)).to_dict(top_k)
        if explain:
            result["reason"] = "shared_rerank" if order[0] != pick else reason
        return result
