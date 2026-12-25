"""Single-string classification with provider-independent business codes."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path

from .backends.llm import LLM
from .backends.systemone import SystemOne
from .client import DecisionError, decide
from .config import read_provider
from .prediction import Prediction, validate_top_k
from .rules import Rules, read_rules


class Classifier:
    """Load rules and model settings once. Requests share no conversation state."""

    def __init__(
        self,
        rules: str | Path | Mapping,
        *,
        provider: str | None = None,
        models: str | Path | Mapping | None = None,
    ):
        self._rules = read_rules(rules)
        self._settings = read_provider(models, provider)
        engine = LLM if self.backend == "llm" else SystemOne
        self._engine = engine(self._rules, self._settings)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(opt.id for opt in self._rules.options)

    @property
    def label_meta(self) -> dict[str, dict]:
        return deepcopy(self._rules.label_meta)

    @property
    def settings(self) -> dict:
        return deepcopy(self._settings)

    @property
    def backend(self) -> str:
        return self._settings["backend"]

    @property
    def rank_limit(self) -> int:
        return self._engine.rank_limit

    @property
    def signature(self) -> str:
        """Bind checkpoints to the actual template, ordered codes and local metadata."""
        parts = [
            "v2",
            self.backend,
            self._settings.get("protocol"),
            self._settings["base_url"],
            self.request("signature"),
            self.labels,
            json.dumps(self._rules.label_meta, sort_keys=True),
        ]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def _derive(self, rules: Rules) -> "Classifier":
        # Reuse the resolved settings, even if the environment or file later changes.
        child = copy(self)
        child._rules = rules
        child._engine = type(self._engine)(rules, self._settings)
        return child

    def subset(self, codes: Sequence[str]) -> "Classifier":
        """Restrict the candidates in the given order, which is also the tie order."""
        if (
            not isinstance(codes, Sequence)
            or isinstance(codes, (str, bytes))
            or len(codes) < 2
            or any(not isinstance(c, str) for c in codes)
            or len(set(codes)) != len(codes)
        ):
            raise ValueError("subset requires at least two distinct label codes")
        options = {opt.id: opt for opt in self._rules.options}
        if set(codes) - options.keys():
            raise ValueError("subset contains an unknown label code")
        meta = self._rules.label_meta
        return self._derive(
            replace(
                self._rules,
                options=tuple(options[c] for c in codes),
                label_meta={c: meta[c] for c in codes if c in meta},
            )
        )

    def project(self, *, fields: Sequence[str]) -> "Classifier":
        """Keep the requested criterion fields for every label."""
        optional = {"include", "exclude", "samples"}
        if (
            not isinstance(fields, Sequence)
            or isinstance(fields, (str, bytes))
            or not all(isinstance(f, str) for f in fields)
            or "definition" not in fields
            or set(fields) - optional - {"definition"}
        ):
            raise ValueError(
                "fields must contain definition and optionally include, exclude, samples"
            )
        omit = {name: () for name in optional.difference(fields)}
        options = tuple(replace(opt, **omit) for opt in self._rules.options)
        return self._derive(replace(self._rules, options=options))

    def classify(self, text: str) -> Prediction:
        response, elapsed = decide(self._settings, self.request(text))
        try:
            return self._rank(response, elapsed)
        except DecisionError as exc:
            exc.model_call_ms = elapsed
            raise

    def classify_dict(self, text: str, *, top_k: int | None = None) -> dict:
        validate_top_k(top_k)
        return self.classify(text).to_dict(top_k)

    def request(self, text: str) -> dict:
        """Build an independent wire payload without performing any I/O."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a nonempty string")
        return self._engine.request(text)

    def rank(self, response: dict) -> Prediction:
        """Validate and map a raw response from the configured backend offline."""
        return self._rank(response, None)

    def _rank(self, response: dict, elapsed: float | None) -> Prediction:
        if not isinstance(response, dict) or response.get("error"):
            raise DecisionError("Invalid model response")
        ranking, probs = self._engine.parse(response)
        try:
            return Prediction(
                ranking,
                probs,
                model_call_ms=elapsed,
                meta=self._rules.label_meta.get(ranking[0]),
                label_count=len(self._rules.options),
            )
        except ValueError as exc:
            raise DecisionError(str(exc)) from exc
