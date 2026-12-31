"""Recover a missing action from the preceding turn only on an explicit transition."""

import re
from dataclasses import dataclass

from .matching import Clause


@dataclass(frozen=True)
class Transition:
    target: str
    origins: frozenset[str]
    current: Clause
    previous: Clause | None

    def resolve(self, origin, previous, current):
        if (self.origins and origin not in self.origins) or not self.current.matches(current):
            return None
        if self.previous and not self.previous.matches(previous):
            return None
        return origin if self.target == "=" else self.target


class Dialogue:
    def __init__(self, compiler, config):
        self.separator = re.compile(config["separate"]) if "separate" in config else None
        if self.separator and (self.separator.groups or self.separator.search("")):
            raise ValueError("The separator must consume text and have no capturing groups")
        self.focus = [
            (re.compile(pattern), replacement) for pattern, replacement in config.get("focus", [])
        ]
        self.transitions = []
        groups = config.get("groups", {})
        for new, origins, tests, *prior in config.get("transitions", []):
            if isinstance(origins, str) and origins != "*":
                if origins not in groups:
                    raise ValueError(f"Unknown origin group {origins!r}")
                origins = groups[origins]
            if len(prior) > 1 or not origins or (origins != "*" and not isinstance(origins, list)):
                raise ValueError("Invalid transition")
            self.transitions.append(
                Transition(
                    compiler.label(new) if new != "=" else new,
                    frozenset() if origins == "*" else frozenset(map(compiler.label, origins)),
                    compiler.clause(tests),
                    compiler.clause(prior[0]) if prior else None,
                )
            )

        self.carry = []
        for origins, test in config.get("carry", []):
            if isinstance(origins, str):
                if origins not in groups:
                    raise ValueError(f"Unknown origin group {origins!r}")
                origins = groups[origins]
            if not isinstance(origins, list) or not origins:
                raise ValueError("A carry rule needs a nonempty list of origins")
            self.carry.append((set(map(compiler.label, origins)), compiler.clause(test)))

    def inherits(self, origin, current):
        return any(origin in sources and test.matches(current) for sources, test in self.carry)

    def followup(self, origin, previous, current):
        for transition in self.transitions:
            code = transition.resolve(origin, previous, current)
            if code is not None:
                return code
        return None

    def parts(self, text):
        focused = text
        for pattern, replacement in self.focus:
            focused = pattern.sub(replacement, focused)
        focused = focused.strip() or text
        return self.separator.split(focused) if self.separator else [focused]


class Utterance:
    """Normalize typography and optional greetings, retaining a standalone greeting."""

    def __init__(self, spec):
        self.prefix = re.compile(spec["prefix"]) if "prefix" in spec else None
        self.suffix = re.compile(spec["suffix"]) if "suffix" in spec else None
        self.substitutions = [
            (re.compile(regex), replacement.replace("’", "'"))
            for regex, replacement in spec.get("substitutions", [])
        ]

    def clean(self, text):
        for pattern, replacement in self.substitutions:
            text = pattern.sub(replacement, text)
        original = text
        if self.prefix:
            text = self.prefix.sub("", text, count=1)
        if self.suffix:
            text = self.suffix.sub("", text, count=1)
        return text.strip() or original
