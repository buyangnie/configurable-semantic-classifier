"""Sparse primal classifier. This path contains no training samples or numeric solver."""

import hashlib
import json
import sys
from array import array
from pathlib import Path


def feature_key(value):
    return hashlib.blake2s(value.encode(), digest_size=10).hexdigest()


class LinearScores:
    def __init__(self, folder):
        folder = Path(folder)
        spec = json.loads((folder / "projection.json").read_text())
        self.labels = tuple(spec["labels"])
        self.offsets = spec["offsets"]
        self.recipe = spec["recipe"]
        self.weights = array("f")
        with (folder / "projection.f32").open("rb") as f:
            self.weights.frombytes(f.read())
        if sys.byteorder != "little":
            self.weights.byteswap()
        if len(self.weights) != len(self.labels) * sum(
            len(values) for values in self.offsets.values()
        ):
            raise ValueError("Invalid compiled feature table")

    def score(self, features):
        width = len(self.labels)
        result = [0.0] * width
        for layer, index in self.offsets.items():
            for token, value in features[layer].items():
                pos = index.get(feature_key(token))
                if pos is None:
                    continue
                start = pos * width
                result = [
                    a + value * b
                    for a, b in zip(result, self.weights[start : start + width], strict=True)
                ]
        return dict(zip(self.labels, result, strict=True))
