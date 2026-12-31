"""Load the editable intent catalog and optional local decision tables."""

import math
import re
import tomllib
from pathlib import Path

from semantic_classifier.rules import read_rules

CONFIG = Path(__file__).resolve().parents[1] / "config"


def _join_lines(value):
    """A long regular expression may wrap after an alternation separator."""
    if isinstance(value, str):
        return re.sub(r"\|\n[ \t]*", "|", value)
    if isinstance(value, list):
        return [_join_lines(v) for v in value]
    if isinstance(value, dict):
        return {k: _join_lines(v) for k, v in value.items()}
    return value


def _table(folder, name, keys):
    path = folder / f"{name}.toml"
    if not path.exists():
        return {}
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if extra := data.keys() - set(keys):
        raise ValueError(f"{path}: unknown keys {sorted(extra)}")
    return _join_lines(data)


class Configuration:
    """A directory is a complete bundle. A single JSON file uses retrieval alone."""

    def __init__(self, path):
        location = Path(path)
        folder = location.is_dir()
        self.options = read_rules(location / "rules.json" if folder else location).options
        self.labels = tuple(option.id for option in self.options)

        def table(name, *keys):
            return _table(location, name, keys) if folder else {}

        self.lexicon = table("lexicon", "normalization", "terms", "phrases")
        guards = table("guards", "whole_turn", "guards")
        self.priority = guards.get("whole_turn", [])
        self.guards = guards.get("guards", [])
        self.routes = table("routing", "actions", "topics", "unknown", "fallback")
        self.roles = table("roles", "max_gap", "signals", "links", "decisions")
        self.dialogue = table("dialogue", "groups", "separate", "focus", "transitions", "carry")
        self.terms = self.lexicon.get("terms", {})
        self.phrases = self.lexicon.get("phrases", {})
        self.normalization = self.lexicon.get("normalization", {})
        self.fallback = self.routes.get("fallback", {})
        self._validate()

    def _validate(self):
        for name, section in (
            ("terms", self.terms),
            ("phrases", self.phrases),
            ("fallback", self.fallback),
            ("normalization", self.normalization),
            ("groups", self.dialogue.get("groups", {})),
            ("signals", self.roles.get("signals", {})),
        ):
            if not isinstance(section, dict):
                raise ValueError(f"{name} must be a table")
        if self.normalization.keys() - {"prefix", "suffix", "substitutions", "correct_spelling"}:
            raise ValueError("Unknown normalization setting")
        restricted = self.fallback.get("context_only", [])
        if (
            not isinstance(restricted, list)
            or any(not isinstance(k, str) for k in restricted)
            or set(restricted).issuperset(self.labels)
        ):
            raise ValueError("context_only must leave at least one ordinary label")
        for key, values in self.dialogue.get("groups", {}).items():
            if (
                not isinstance(values, list)
                or not values
                or any(v not in self.labels for v in values)
            ):
                raise ValueError(f"Unknown or missing labels in dialogue group {key}")
        for key, value in self.terms.items():
            if not re.fullmatch("[a-z_]+", key) or not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid term {key}")
        for label, phrases in self.phrases.items():
            if label not in self.labels:
                raise ValueError(f"Unknown phrase label {label}")
            if not isinstance(phrases, list) or not all(
                isinstance(p, str) and p.strip() for p in phrases
            ):
                raise ValueError(f"{label}: expected a list of phrases")
        thresholds = {"without_topic", "with_topic", "rule_weight", "min_score", "min_ratio"}
        if self.fallback.keys() - thresholds - {"context_only", "unknown"}:
            raise ValueError("Unknown fallback setting")
        for key in thresholds:
            value = self.fallback.get(key, 0)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key}: expected a finite nonnegative threshold")
        if self.fallback.get("min_ratio", 1) < 1:
            raise ValueError("min_ratio must be at least 1")
        if type(self.normalization.get("correct_spelling", False)) is not bool:
            raise ValueError("correct_spelling must be a boolean")

    def vocabulary(self):
        descriptions = [
            (o.name, o.definition, o.include, o.exclude, o.samples) for o in self.options
        ]
        return (
            descriptions,
            self.lexicon,
            self.priority,
            self.guards,
            self.routes,
            self.dialogue,
            self.roles,
        )
