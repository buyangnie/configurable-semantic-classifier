"""Interpret scoped, signed observations without using an intent-specific parser."""

import re
import tomllib
from pathlib import Path

from algorithms.retrieval import normalize
from dubss import format_input

from semantic_classifier.prediction import Prediction, validate_top_k


class Scope:
    def __init__(self, spec, labels):
        self.negate = re.compile(spec["negation"])
        self.reset = re.compile(spec["boundary"])
        self.forward = re.compile(spec["prospective"])
        self.separate = re.compile(spec["separate"])
        self.request = re.compile(spec["request"])
        self.events = {
            key: re.compile(r"(?<!\w)(?:" + source + r")(?!\w)")
            for key, source in spec["events"].items()
        }
        self.rules = []
        vocab = set(self.events)
        for label, pattern, allowed in spec["rules"]:
            if label not in labels or set(allowed) - set(labels):
                raise ValueError(f"Unbound code in {label}")
            terms = pattern.split()
            if not terms or any(token.lstrip("!+-?") not in vocab for token in terms):
                raise ValueError(f"Unknown fact in {pattern}")
            self.rules.append((label, terms, set(allowed)))

    def parse(self, text):
        """+ asserts, - denies and ? proposes an event. Bare names mean it was mentioned."""
        facts = set()
        for part in self.reset.split(text):
            neg = [m.end() for m in self.negate.finditer(part)]
            future = [m.end() for m in self.forward.finditer(part)]
            for kind, pattern in self.events.items():
                for hit in pattern.finditer(part):
                    prefix = part[: hit.start()]
                    polarity = "+"
                    if any(p <= hit.start() and len(prefix[p:].split()) <= 4 for p in neg):
                        polarity = "-"
                    elif any(p <= hit.start() and len(prefix[p:].split()) <= 6 for p in future):
                        polarity = "?"
                    facts.add(polarity + kind)
                    facts.add(kind)
        return facts

    def select(self, flags, rank):
        for outcome, conditions, applicable in self.rules:
            if rank[0] not in applicable or outcome not in rank:
                continue
            if all(
                (value.removeprefix("!") in flags) != value.startswith("!") for value in conditions
            ):
                yield outcome

    def requests(self, text):
        return [part.strip(" ,.:;!?") for part in self.separate.split(text) if part.strip()]


DEFAULT = Path(__file__).with_name("scope.toml")


class Interpreter:
    def __init__(self, engine, path=DEFAULT):
        with path.open("rb") as f:
            spec = tomllib.load(f)
        self.base = engine
        self.labels = engine.labels
        self.syntax = Scope(spec, self.labels)
        self.protected = set(spec["protected"])
        self.open = set(spec["orders"])
        if (self.protected | self.open) - set(self.labels):
            raise ValueError("Unknown label family")

    def classify(self, text, *, history=(), top_k=10, explain=False):
        validate_top_k(top_k)
        whole = format_input(text, history)
        result = self.base.classify(whole, explain=True)
        current = normalize(whole.rstrip().split("\n")[-1])
        head = result["choice"]
        rank = result["ranking"]
        reason = result["reason"]
        if head not in self.protected:
            these = self.syntax.requests(current)
            if len(these) > 1:
                standalone = [self.base.classify(p, top_k=1)["choice"] for p in these]
                protected = next((p for p in standalone if p in self.protected and p in rank), None)
                if protected:
                    head, reason = protected, "high_priority"
                elif (
                    self.syntax.request.search(these[0])
                    and all(k in self.open for k in standalone[:2])
                    and standalone[0] in rank
                    and self.syntax.request.search(these[1])
                ):
                    head, reason = standalone[0], "chronology"
            else:
                facts = self.syntax.parse(current)
                choices = set(self.syntax.select(facts, rank))
                if len(choices) == 1:
                    head, reason = choices.pop(), "signed_event"
        ordered = tuple(dict.fromkeys([head, *rank]))
        output = Prediction(ordered, label_count=len(self.labels)).to_dict(top_k)
        if explain:
            output["reason"] = reason
        return output
