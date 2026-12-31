"""Match the strongest short description of each intent, not a concatenation of them."""

import math
import re
from collections import Counter, defaultdict

from .retrieval import normalize

_SKIP = frozenset(
    """
i me my myself the are is was were this that at it a be how to in on off from of
you we your for please so if what which as and about have do did has does any there
them s t ve ll m re d our us they had am an can want would could should need will with
""".split()
)


def words(text):
    for word in re.findall("[a-z]+", text):
        if word in _SKIP:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) >= 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        if len(word) >= 6 and word.endswith(("ed", "ing")):
            word = word.removesuffix("ed").removesuffix("ing")
        if len(word) >= 4 and word.endswith("e"):
            word = word[:-1]
        yield word


class PhraseIndex:
    def __init__(self, phrases):
        self.docs = []
        self.df = Counter()
        self.inv = defaultdict(list)
        for label, alternatives in phrases.items():
            vocabulary = set()
            for phrase in alternatives:
                terms = frozenset(words(normalize(phrase)))
                if not terms:
                    continue
                for term in terms:
                    self.inv[term].append(len(self.docs))
                self.docs.append((label, terms))
                vocabulary.update(terms)
            self.df.update(vocabulary)
        self.idf = {t: 1 + math.log((len(phrases) + 1) / (n + 1)) for t, n in self.df.items()}
        self.norms = [math.fsum(self.idf[t] for t in tokens) for _, tokens in self.docs]

    def score(self, text):
        common = defaultdict(float)
        seen = set()
        for term in words(text):
            if term in seen:
                continue
            seen.add(term)
            for i in self.inv.get(term, ()):
                common[i] += self.idf[term]
        scores = Counter()
        for i, hit in common.items():
            code = self.docs[i][0]
            # Reward rare matches, penalizing the unmatched part of a short phrase.
            scores[code] = max(scores[code], hit * (hit / self.norms[i]) ** 0.6)
        return scores


class RouteTerms:
    """An inverted index of positive rule words, for queries with incomplete evidence.

    Count one vote per condition. A semantically broad rule with hundreds of words
    receives a smaller vote per hit. This never turns a partial match into a guard.
    """

    def __init__(self, groups):
        vocab = defaultdict(Counter)
        for group in groups:
            for code, clauses in group:
                for clause in clauses:
                    for pattern, positive in clause.tests:
                        if positive:
                            # Drop control characters and class syntax before tokenizing.
                            raw = pattern.pattern.replace(r"\w*", "")
                            raw = re.sub(r"\\\w|\[[^\]]*\]|\b\w{1,2}\b", " ", raw)
                            vocab[code].update(set(words(raw)))
        df = Counter(term for row in vocab.values() for term in row)
        self.postings = defaultdict(list)
        for label, row in vocab.items():
            for term, count in row.items():
                if len(term) >= 2:
                    rarity = 1 + math.log((len(vocab) + 1) / (df[term] + 1))
                    weight = (1 + math.log(count)) * rarity / len(row) ** 0.1
                    self.postings[term].append((label, weight))

    def score(self, text):
        scores = Counter()
        for term in dict.fromkeys(words(text)):
            for code, weight in self.postings.get(term, ()):
                scores[code] += weight
        return scores
