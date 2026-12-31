"""Bind ordered spans to roles within one clause.

A fact is supported by a lexical span or by a directed link between two spans.
Links can use previous links (e.g. predicate -> object -> other party). Joining on
the intervening text, not just token co-occurrence, limits false associations.
"""

import re
from bisect import bisect_left
from dataclasses import dataclass


@dataclass(frozen=True)
class Link:
    name: str
    left: str
    right: str
    between: re.Pattern

    def spans(self, text, spans, max_gap):
        left = spans.get(self.left)
        right = spans.get(self.right)
        if not left or not right:
            return
        # A repeated noun should not incur a Cartesian product over the entire message.
        if len(right) > 1:
            right = sorted(right)
        for start, stop in left:
            for i in range(bisect_left(right, (stop,)), len(right)):
                begin, end = right[i]
                if begin - stop > max_gap:
                    break
                if self.between.fullmatch(text, stop, begin):
                    yield start, end


class Relations:
    def __init__(self, compiler, config):
        self.max_gap = config.get("max_gap", 128)
        if type(self.max_gap) is not int or self.max_gap < 0:
            raise ValueError("max_gap must be a nonnegative integer")
        self.signals = {
            name: compiler.pattern(source) for name, source in config.get("signals", {}).items()
        }
        known = set(self.signals)
        self.links = []
        for name, left, right, pattern in config.get("links", []):
            if left not in known or right not in known or name in (left, right):
                raise ValueError(f"Invalid relation {left} -> {right}")
            self.links.append(Link(name, left, right, re.compile(pattern)))
            known.add(name)
        self.rules = []
        for code, *tests in config.get("decisions", []):
            if not tests or any(t.removeprefix("!") not in known for t in tests):
                raise ValueError(f"Invalid relation tests for {code!r}")
            self.rules.append((compiler.label(code), tests))

    def extract(self, text):
        spans = {}
        for name, pattern in self.signals.items():
            hits = [match.span() for match in pattern.finditer(text)]
            if hits:
                spans[name] = hits
        for link in self.links:
            for span in link.spans(text, spans, self.max_gap):
                spans.setdefault(link.name, []).append(span)
        return spans

    def decide(self, text):
        if self.signals:
            facts = self.extract(text)
            for code, tests in self.rules:
                if all((t.removeprefix("!") in facts) != t.startswith("!") for t in tests):
                    yield code
