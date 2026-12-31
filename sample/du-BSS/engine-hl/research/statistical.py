"""Non-neural statistical controls: independent, equal-prior multinomial likelihoods.

All counts come from the rule definitions and configured short phrases. No UAT
labels or messages enter the feature counts. The background distribution makes
the smoothing depend on how common each token is across the full dictionary.
"""

import math
import re
from collections import Counter, defaultdict

from algorithms.retrieval import normalize


def features(text, trigrams=False):
    tokens = re.findall(r"[^\W_]+", normalize(text))
    if trigrams:
        for token in tokens:
            padded = f"^{token}$"
            for i in range(len(token)):
                yield padded[i : i + 3]
    else:
        yield from tokens
        yield from (" ".join(pair) for pair in zip(tokens, tokens[1:], strict=False))


class Bayes:
    def __init__(self, options, phrases, *, trigrams=False, smoothing=100):
        total = Counter()
        counts = {}
        self.trigrams = trigrams
        for opt in options:
            row = Counter()
            for source in [
                opt.name,
                opt.definition,
                *opt.include,
                *opt.samples,
                *phrases.get(opt.id, []),
            ]:
                row.update(features(source, self.trigrams))
            counts[opt.id] = row
            total.update(row)
        self.offsets = {}
        self.postings = defaultdict(list)
        mass = total.total()
        for code, row in counts.items():
            self.offsets[code] = -math.log1p(row.total() / smoothing)
            for token, n in row.items():
                self.postings[token].append(
                    (code, math.log1p(n * mass / (smoothing * total[token])))
                )

    def score(self, text):
        known = [x for x in features(text, self.trigrams) if x in self.postings]
        scores = {code: len(known) * offset for code, offset in self.offsets.items()}
        for x in known:
            for code, weight in self.postings[x]:
                scores[code] += weight
        return scores
