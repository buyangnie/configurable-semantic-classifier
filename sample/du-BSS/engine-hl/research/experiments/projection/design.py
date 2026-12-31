"""Feature maps for a direct multiclass linear model. No answer lookup at inference."""

import math
import re
from collections import Counter
from itertools import pairwise

from algorithms.retrieval import normalize


def _tokenize(text):
    text = re.sub(r"https?://\S+|[a-z0-9+/=]{18,}", " urltoken ", text)
    text = re.sub(r"\b\d{5,}\b", " longnumber ", text)
    text = re.sub(r"\d+", " n ", text)
    return re.findall(r"[^\W_]+(?:'[a-z]+)?|[!?=<>]", text)


def _scales(layer, features):
    counts = Counter(features)
    weights = {key: 1 + math.log(n) for key, n in counts.items()}
    norm = math.sqrt(sum(value * value for value in weights.values())) or 1
    return {layer + key: value / norm for key, value in weights.items()}


def _char(words):
    for token in words:
        padded = "^" + token + "$"
        for n in (3, 4):
            for i in range(len(padded) - n + 1):
                yield padded[i : i + n]


def _sequence(tokens):
    yield from (a + "." + b for a, b in pairwise(tokens))
    if len(tokens) > 1:
        yield "^" + tokens[0]
        yield tokens[-1] + "$"


class Encoder:
    def __init__(self, grammar):
        self.grammar = grammar

    def _tags(self, q):
        g = self.grammar
        return [
            tag
            for lex in (g.signals.patterns, g.service.patterns, g.control.patterns)
            for tag, pattern in lex.items()
            if pattern.search(q)
        ]

    def encode(self, text):
        turns = [normalize(line) for line in text.split("\n") if line.strip()]
        q = turns[-1]
        words = _tokenize(q)
        tags = self._tags(q)
        # History is deliberately a separate channel. Its signal cannot replace
        # the current question when temperatures/class priors are changed.
        prior = self._tags(turns[-2]) if len(turns) > 1 else []
        intent_words = [
            w
            for w in words
            if w
            not in {
                "my",
                "the",
                "any",
                "a",
                "an",
                "to",
                "me",
                "please",
                "i",
                "do",
                "is",
                "can",
                "how",
                "so",
                "and",
                "it",
                "in",
                "you",
                "your",
            }
        ]
        features = {
            "char": _scales("c:", _char(words)),
            "words": _scales("w:", words),
            "content": _scales("s:", intent_words),
            "context": _scales("h:", prior),
            "tags": _scales("t:", tags),
            "phrases": _scales("p:", _sequence(words)),
            "relations": _scales("r:", self.grammar.engine.relations.extract(q).keys()),
            "shape": {
                "n": min(2, len(words) / 10),
                "q": float("?" in q),
                "m": float(len(turns) > 1),
                "b": 1.0,
            },
        }
        return features
