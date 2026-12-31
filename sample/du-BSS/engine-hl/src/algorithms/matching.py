"""Compile ordered alternatives and shared terms into word-boundary tests."""

import re
from dataclasses import dataclass

_REFERENCE = re.compile(r"\{([a-z_]+)\}")


@dataclass(frozen=True, slots=True)
class Clause:
    tests: tuple[tuple[re.Pattern, bool], ...]

    def matches(self, text):
        for regex, positive in self.tests:
            if (regex.search(text) is not None) != positive:
                return False
        return True


class Compiler:
    def __init__(self, terms, labels):
        self.terms = terms
        self.labels = set(labels)

    def label(self, code):
        if code not in self.labels:
            raise ValueError(f"Unknown label {code!r}")
        return code

    def _expand(self, match):
        name = match[1]
        if name not in self.terms:
            raise ValueError(f"Unknown term {name!r}")
        return f"(?:{self.terms[name]})"

    def pattern(self, source):
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Expected a nonempty pattern")
        pattern = _REFERENCE.sub(self._expand, source)
        if pattern.startswith("~"):
            # A character class (e.g. script detection) may match inside a word.
            body = pattern[1:]
        else:
            body = r"(?<!\w)(?:" + pattern + r")(?!\w)"
        try:
            regex = re.compile(body)
        except re.error as exc:
            raise ValueError(f"Invalid pattern {source!r}: {exc}") from exc
        if regex.search(""):
            raise ValueError(f"Empty match in {source!r}")
        return regex

    def clause(self, conditions):
        if isinstance(conditions, str):
            conditions = [conditions]
        if not isinstance(conditions, list) or not conditions:
            raise ValueError("A clause needs at least one condition")
        tests = []
        for condition in conditions:
            if not isinstance(condition, str):
                raise ValueError("A condition must be a string")
            regex = self.pattern(condition.removeprefix("!"))
            tests.append((regex, not condition.startswith("!")))
        return Clause(tuple(tests))

    def group(self, rules):
        rows = []
        for row in rules:
            if not isinstance(row, list) or len(row) < 2:
                raise ValueError("Expected a label and nonempty alternatives")
            code, *alternatives = row
            rows.append((self.label(code), tuple(self.clause(row) for row in alternatives)))
        return tuple(rows)


def matches(group, text):
    for code, alternatives in group:
        for clause in alternatives:
            if clause.matches(text):
                yield code
                break
