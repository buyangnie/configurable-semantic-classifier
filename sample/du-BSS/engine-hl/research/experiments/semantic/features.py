"""Generic phrase and structural features. The business vocabulary lives in config.toml."""

import math
import re
import tomllib
from collections import Counter
from itertools import combinations

from algorithms.matching import Compiler
from algorithms.retrieval import normalize
from configuration import CONFIG, Configuration


class Signals:
    def __init__(self, file, base_config=CONFIG):
        with file.open("rb") as f:
            spec = tomllib.load(f)
        data = Configuration(base_config)
        self.compiler = Compiler(data.terms, data.labels)
        self.policy = spec["policy"]
        self.reject = self.compiler.label(self.policy["reject"])
        self.protected = set(map(self.compiler.label, self.policy["protected"]))
        self.patterns = {name: self.compiler.pattern(src) for name, src in spec["concepts"].items()}
        self.vocab = set()
        for o in data.options:
            self.vocab.update(
                re.findall(
                    "[a-z]{3,}", normalize(" ".join([o.definition, o.name, *o.samples, *o.include]))
                )
            )
        for phrases in data.phrases.values():
            for phrase in phrases:
                self.vocab.update(re.findall("[a-z]{3,}", normalize(phrase)))

    def get(self, text):
        q = normalize(text.split("\n")[-1])
        return q, tuple(tag for tag, pattern in self.patterns.items() if pattern.search(q))

    def vector(self, q, signals, mode="joint"):
        masked = re.sub(r"https?://\S+|[0-9a-f]{10,}|[a-z0-9+/=]{18,}|\d+", " # ", q)
        items = re.findall(r"[a-z]+|#", masked)
        features = {"bias": 0.8}

        def unit(key, values, scale):
            counts = Counter(values)
            if counts:
                norm = math.sqrt(sum(k * k for k in counts.values()))
                features.update(
                    (key + feature, scale * count / norm) for feature, count in counts.items()
                )

        if mode in ("words", "joint"):
            unit("w.", items, 1.1)
            unit("b.", [u + "_" + v for u, v in zip(items, items[1:], strict=False)], 0.55)
            unit("c.", [masked[i : i + 3] for i in range(len(masked) - 2)], 0.8)
        if mode in ("shape", "concepts", "joint"):
            known = sum(t in self.vocab for t in items)
            features.update(
                {
                    "length": min(24, len(items)) / 12,
                    "chars": min(160, len(q)) / 110,
                    "rare": min(18, len(items) - known) / 9,
                    "known": min(10, known) / 6,
                    "known_ratio": known / max(1, len(items)),
                    "digits": 0.35 * int("#" in items),
                    "question": 0.4 * int("?" in q),
                    "compound": 0.6 * int("," in q or ";" in q or ":" in q),
                    "markup": 0.6 * int(bool(re.search("[<>/=]", q))),
                    "quote": 0.5 * int('"' in q or "‘" in q),
                }
            )
        if mode in ("concepts", "joint"):
            unit("s.", signals, 1.4)
            unit("p.", [a + "+" + b for a, b in combinations(signals, 2)], 0.9)
        return features
