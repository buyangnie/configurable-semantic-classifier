"""One local vector per candidate; no business code, input id or string in the learned vector."""

import math
import re
from collections import Counter

from algorithms.retrieval import normalize
from compiled import load
from design import Encoder
from linear import LinearScores


def order(score, labels):
    return sorted(labels, key=score.get, reverse=True)


def head(values):
    top = values[:1]
    return top[0] if top else None


class RankFeatures:
    def __init__(self, work):
        self.semantic = load(work.parent / "semantic-weights.json")
        self.labels = self.semantic.labels
        self.engine = self.semantic.engine
        self.encoder = Encoder(self.semantic)
        self.models = (LinearScores(work.parent / "projection"), LinearScores(work / "lexical"))
        if any(m.labels != self.labels for m in self.models):
            raise ValueError("Projection and symbolic inventories differ")

    def _stability(self, text):
        """Estimate fragility, without assigning labels to the perturbed texts."""
        prefix, sep, last = text.rpartition("\n")
        parts = last.split()
        if len(parts) < 3:
            return []
        # Sample positions across the sentence, including its boundaries.
        indices = sorted({round((len(parts) - 1) * i / 5) for i in range(6)})
        probes = [" ".join(parts[:i] + parts[i + 1 :]) for i in indices]
        probes.append(" ".join(re.findall(r"[\w']+", last)))
        if sep:
            probes.append(last)
        views = list(dict.fromkeys(p for p in probes if p.strip() and (sep or p != last)))
        return [
            self.engine.classify(prefix + sep + p if p != last else p, top_k=3)["ranking"]
            for p in views
        ]

    def build(self, text, *, stability=True):
        ev = self.semantic.extract(text)
        pick, source = self.semantic.decide(ev)
        method = source if source != "base" else ev.source
        primary = head(ev.ranks)
        q = normalize(text.strip().split("\n")[-1])
        vectors = self.encoder.encode(text)
        encoding = [m.score(vectors) for m in self.models]
        # The contents of an expression measure supporting evidence separately from the rule order.
        surfaces = [
            self.engine.index.score(q),
            self.engine.phrases.score(q),
            self.engine.terms.score(q),
        ]
        channels = [dict.fromkeys(self.labels, 0.0) | dict(s) for s in encoding + surfaces]
        orders = [order(s, self.labels) for s in channels]
        pool = list(
            dict.fromkeys(
                [
                    pick,
                    *ev.ranks,
                    *ev.service,
                    *ev.control,
                    *ev.direct,
                    *(c for sorted_keys in orders for c in sorted_keys[:6]),
                ]
            )
        )
        pool = [
            c
            for c in pool
            if c == pick
            or c in ev.ranks
            or (c not in self.engine.exclusive and any(values[c] > 0 for values in channels))
        ]
        by_id = {code: i for i, code in enumerate(ev.ranks, 1)}
        scores = {code: [] for code in pool}
        for j, channel in enumerate(channels):
            ranked = orders[j]
            first = channel[ranked[0]]
            margin = first - channel[ranked[1]]
            # An absent signal gives no vote, even when tie-breaking would rank it first.
            ranks = {key: i for i, key in enumerate(ranked, 1)}
            scale = 3.0 if j < 2 else 1.6 if j == 2 else 0.12
            n = math.sqrt(sum(max(0, v) ** 2 for v in channel.values())) or 1
            for code, x in scores.items():
                v = channel[code]
                pos = ranks[code]
                x.extend(
                    [
                        scale * v,
                        v > 0 and pos == 1,
                        v > 0 and pos <= 3,
                        max(0, v) / n,
                        1 / pos if v > 0 else 0,
                        scale * margin if v > 0 and pos == 1 else 0,
                    ]
                )
        weak = method in {"default", "fallback", "phrase", "topic", "partial", "retrieval"}
        for code, x in scores.items():
            keep = code == pick
            before = code == primary
            in_rank = by_id.get(code, 99)
            # The same confidence and agreement features are used for every intent.
            x.extend(
                [
                    keep,
                    before,
                    keep and before,
                    keep and weak,
                    keep and not weak,
                    keep and "\n" in text,
                    keep and len(q.split()) <= 3,
                    1 / in_rank if in_rank < 99 else 0,
                    in_rank == 2,
                    in_rank == 3,
                    4 <= in_rank <= 10,
                    ev.service.get(code, 0) / 3,
                    ev.control.get(code, 0) / 3,
                    ev.direct.get(code, 0) / 3,
                    ev.completion == code,
                    before and code in ev.service,
                    (code in ev.service) and not keep,
                    (code in ev.control) and not keep,
                ]
            )
            x.extend(
                keep and method == key
                for key in (
                    "action",
                    "guard",
                    "relation",
                    "priority",
                    "carry",
                    "dialogue",
                    "topic",
                    "phrase",
                    "slots",
                    "direct",
                    "control",
                    "partial",
                    "ridge",
                    "referent",
                    "retrieval",
                )
            )
            for j in (0, 1):
                vote = orders[j][0] == code
                v = encoding[j][code]
                x.extend(
                    [
                        vote and keep,
                        vote and weak,
                        vote and before,
                        vote and code in ev.service,
                        vote and code in ev.control,
                        vote and in_rank <= 3,
                        keep * v,
                        v * (code in ev.service),
                    ]
                )
            x.extend([orders[0][0] == code == orders[1][0], orders[0][0] == code == orders[2][0]])
        if stability:
            views = self._stability(text)
            n = max(1, len(views))
            first = Counter(x[0] for x in views)
            any_rank = Counter(key for row in views for key in row)
            second = Counter(key for row in views for key in row[1:2])
            for code, x in scores.items():
                rate = first[code] / n
                support = any_rank[code] / n
                x.extend(
                    [
                        rate,
                        support,
                        second[code] / n,
                        rate * rate,
                        rate * (code == pick),
                        support * (code == pick),
                        rate * (code in ev.service),
                        rate * (weak),
                        rate * (code == primary),
                        rate * (orders[0][0] == code),
                        rate * (orders[1][0] == code),
                    ]
                )
        return pick, method, scores
