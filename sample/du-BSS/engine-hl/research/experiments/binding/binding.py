"""Anchor-preserving rules over spans. All lexical and business knowledge is external."""

import bisect
import re
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from algorithms.matching import Compiler
from algorithms.retrieval import normalize
from dubss import format_input

from semantic_classifier.prediction import Prediction, validate_top_k

HERE = Path(__file__).resolve().parent
CONDITION = re.compile(r"(!?)([=*@]|[<>~]\d+)([a-z][a-z0-9_|]*)")
WORD = re.compile(r"\w+")


class Span(NamedTuple):
    begin: int
    end: int
    phrase: int
    request: int

    def linked(self, other, link, gap):
        """Ordered links use the number of intervening tokens, not character distance."""
        if link == "*":
            return True
        if self.phrase != other.phrase:
            return False
        if link == "@":
            return True
        if link == "=":
            return self == other
        if link == "<":
            return 0 <= self.begin - other.end <= gap
        if link == ">":
            return 0 <= other.begin - self.end <= gap
        return max(self.begin - other.end, other.begin - self.end) <= gap


class Test(NamedTuple):
    negative: bool
    link: str
    gap: int
    terms: tuple[str, ...]

    def holds(self, anchor, facts, located):
        found = any(
            not located or anchor.linked(other, self.link, self.gap)
            for key in self.terms
            for other in facts.get(key, ())
        )
        return found != self.negative


class Query:
    """All tests must have the same witness for the first term."""

    def __init__(self, pattern, vocabulary):
        self.source = pattern
        tokens = pattern.split()
        if not tokens:
            raise ValueError("Empty anchor")
        self.terms = tuple(tokens[0].split("|"))
        self.tests = []
        for term in tokens[1:]:
            match = CONDITION.fullmatch(term)
            if not match:
                raise ValueError(f"Invalid condition {term}")
            neg, link, names = match.groups()
            self.tests.append(Test(bool(neg), link[0], int(link[1:] or 0), tuple(names.split("|"))))
        needed = set(self.terms).union(*(t.terms for t in self.tests))
        if needed - vocabulary:
            raise ValueError(f"Unknown or forward reference in {pattern!r}: {needed - vocabulary}")

    def matches(self, facts, located):
        for name in self.terms:
            for anchor in facts.get(name, ()):
                if all(t.holds(anchor, facts, located) for t in self.tests):
                    yield anchor


class Grammar:
    def __init__(self, spec, terms, labels):
        compiler = Compiler(terms, labels)
        self.words = {k: compiler.pattern(v) for k, v in spec["lex"].items()}
        self.breaks = re.compile(spec["phrase"])
        self.restart = re.compile(spec["request"])
        if self.breaks.search("") or self.restart.search(""):
            raise ValueError("Separators must consume text")
        self.previous = {
            name: set(map(compiler.label, group)) for name, group in spec.get("history", {}).items()
        }
        if self.words.keys() & self.previous.keys():
            raise ValueError("Duplicate history fact")
        names = set(self.words) | set(self.previous)
        self.infer = {}
        for name, patterns in spec.get("derive", {}).items():
            if name in names or not patterns or not isinstance(patterns, list):
                raise ValueError(f"Invalid relation {name}")
            self.infer[name] = [Query(p, names) for p in patterns]
            names.add(name)
        self.vocabulary = names
        self.routes = []
        for label, priority, *patterns in spec["decisions"]:
            if type(priority) is not int or not patterns:
                raise ValueError("A priority and at least one condition are required")
            self.routes.extend((compiler.label(label), priority, Query(p, names)) for p in patterns)
        self.global_labels = set(map(compiler.label, spec.get("global", [])))

    def observe(self, text, previous):
        starts = [m.start() for m in WORD.finditer(text)]
        phrases = [m.end() for m in self.breaks.finditer(text)]
        requests = [m.end() for m in self.restart.finditer(text)]
        facts = defaultdict(set)
        for name, pattern in self.words.items():
            for match in pattern.finditer(text):
                start, end = match.span()
                first = bisect.bisect_left(starts, start)
                last = max(first + 1, bisect.bisect_left(starts, end))
                phrase = bisect.bisect_right(phrases, start)
                request = bisect.bisect_right(requests, start)
                facts[name].add(Span(first, last, phrase, request))
        for name, group in self.previous.items():
            if previous in group:
                facts[name].add(Span(-1, 0, -1, -1))
        return facts

    def resolve(self, text, previous=None, *, located=True):
        facts = self.observe(text, previous)
        for name, queries in self.infer.items():
            for query in queries:
                for anchor in query.matches(facts, located):
                    facts[name].add(anchor)
        choices = {}
        for label, priority, query in self.routes:
            for anchor in query.matches(facts, located):
                if anchor.request > 0 and label not in self.global_labels:
                    continue
                proof = (priority, -anchor.begin, query.source)
                if label not in choices or proof > choices[label]:
                    choices[label] = proof
        return choices, facts


class BoundClassifier:
    """Resolve competing evidence without changing any previous classifier."""

    def __init__(self, base, terms, path=HERE / "knowledge.toml", *, located=True, focus=None):
        self.focus = focus
        self.base = base
        self.labels = base.labels
        self.located = located
        spec = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        self.grammar = Grammar(spec, terms, self.labels)
        self.locked = set(spec["locked"])
        self.review = set(spec["review"])
        self.preserve = set(spec.get("preserve", []))
        self.hazards = set(spec["hazards"])
        if (self.locked | self.review | self.preserve) - set(
            self.labels
        ) or self.hazards - self.grammar.vocabulary:
            raise ValueError("Unknown guard or control")
        self.overrule = spec["overrule"]
        self.detached = spec["detached"]
        self.history_limit = spec["history_limit"]
        self.minimum = spec["minimum"]
        self.depth = spec["depth"]
        self.trusted = frozenset(spec["trusted"])
        self.prior = spec["prior"]
        if any(
            type(x) is not int or x < 0
            for x in [
                self.overrule,
                self.depth,
                self.history_limit,
                self.detached,
                self.prior,
                *self.minimum.values(),
            ]
        ):
            raise ValueError("Expected nonnegative integer settings")

    def choose(self, choices, facts, rank, source):
        primary = rank[0]
        if primary in self.locked:
            return primary
        protected = primary in self.review
        hazards = facts.keys() & self.hazards
        eligible = {}
        for label, (strength, _, _) in choices.items():
            if label != primary:
                if label not in self.grammar.global_labels:
                    if primary in self.preserve and primary not in choices:
                        continue
                    if protected and (
                        source in self.trusted or hazards or strength < self.overrule
                    ):
                        continue
                    if strength < self.minimum.get(source, 0):
                        continue
                    if (
                        label not in rank[: self.depth]
                        and strength < self.detached
                        and source in self.minimum
                    ):
                        continue
            eligible[label] = strength + (self.prior if label == primary else 0)
        if not eligible:
            return primary
        top = max(eligible.values())
        winners = [k for k, v in eligible.items() if v == top]
        return winners[0] if len(winners) == 1 else primary

    def classify(self, text, *, top_k=10, history=(), explain=False):
        validate_top_k(top_k)
        whole = format_input(text, history)
        original = self.base.classify(whole, top_k=10, explain=True)
        rank = original["ranking"]
        source = original["reason"]
        past, _, latest = whole.rstrip().rpartition("\n")
        q = normalize(latest)
        previous = None
        if past.strip() and len(q.split()) <= self.history_limit:
            previous = self.base.classify(past, top_k=1)["choice"]
        parts = self.focus(q) if self.focus else [q]
        choices, facts = self.grammar.resolve(parts[0], previous, located=self.located)
        # Global rules still apply to secondary requests. Ordinary facts never cross requests.
        for part in parts[1:]:
            extra, flags = self.grammar.resolve(part, previous, located=self.located)
            for k, proof in extra.items():
                if k in self.grammar.global_labels and (k not in choices or choices[k] < proof):
                    choices[k] = proof
            for hazard in self.hazards & flags.keys():
                facts[hazard] = flags[hazard]
        winner = self.choose(choices, facts, rank, source)
        labels = tuple(dict.fromkeys([winner, *rank]))[:10]
        out = Prediction(labels, label_count=len(self.labels)).to_dict(top_k)
        if explain:
            out["reason"] = "binding" if winner != rank[0] else source
            if winner in choices:
                strength, offset, query = choices[winner]
                out["proof"] = {"word": -offset + 1, "strength": strength, "rule": query}
        return out
