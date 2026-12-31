"""Sparse word and character retrieval against the rulebook, without a training corpus."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

# Function words carry little information about the product being requested.
_STOP = frozenset(
    """
a an the my you your we i me us this that to from in on at for about with of is are
can could would will how what do does it any or and please want need get have has
""".split()
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(text.split())


def _features(text):
    for token in re.findall(r"[^\W_]+", text):
        if token in _STOP or len(token) < 2:
            continue
        yield token
        padded = f"^{token}$"
        for pos in range(len(token)):
            yield "#" + padded[pos : pos + 3]


class Index:
    """Cosine similarity on TF-IDF vectors. Absent words can still share trigrams."""

    def __init__(self, options):
        docs = {}
        df = Counter()
        for opt in options:
            text = " ".join((opt.name, opt.name, opt.definition, *opt.include, *opt.samples))
            counts = Counter(_features(normalize(text)))
            docs[opt.id] = counts
            df.update(counts.keys())
        self.idf = {
            feature: (1 + math.log((1 + len(docs)) / (1 + count)))
            * (0.42 if feature.startswith("#") else 1)
            for feature, count in df.items()
        }
        self.postings = defaultdict(list)
        for code, counts in docs.items():
            for feature, weight in self._vector(counts):
                self.postings[feature].append((code, weight))

    def _vector(self, counts):
        weights = {
            key: self.idf[key] * (1 + math.log(n)) for key, n in counts.items() if key in self.idf
        }
        norm = math.sqrt(sum(x * x for x in weights.values()))
        for key, weight in weights.items():
            yield key, weight / norm

    def score(self, text):
        scores = Counter()
        for key, weight in self._vector(Counter(_features(text))):
            for code, value in self.postings[key]:
                scores[code] += weight * value
        return scores
