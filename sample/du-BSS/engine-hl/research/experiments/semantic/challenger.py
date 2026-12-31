"""Composition and ridge alternative. No labels, test records or services at inference."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from algorithms.retrieval import normalize
from classifier import Classifier as Core
from configuration import CONFIG
from dubss import format_input
from features import Signals
from focus import Focus
from frames import FrameSet
from ridge import fit, predict

from semantic_classifier.prediction import validate_top_k

DEFAULT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Evidence:
    source: str
    ranks: tuple
    completion: str | None
    features: dict
    service: dict
    control: dict
    direct: dict


class Challenger:
    def __init__(self, base=CONFIG, config=DEFAULT):
        config = Path(config)
        self.engine = Core(base)
        self.labels = self.engine.labels
        self.signals = Signals(config / "config.toml", base)
        self.service = FrameSet(self.signals, config / "semantics.toml")
        self.control = FrameSet(self.signals, config / "controls.toml", self.service.patterns)
        self.direct = FrameSet(
            self.signals, config / "controls.toml", self.service.patterns, "direct"
        )
        with (config / "config.toml").open("rb") as f:
            spec = tomllib.load(f)
        self.specific = {
            self.signals.compiler.label(key): tuple(self.signals.compiler.label(v) for v in vals)
            for key, vals in spec.get("specializations", {}).items()
        }
        self.parameters = spec["selection"]
        for key in ("control_floor", "control_margin", "policy_margin", "penalty", "frame_terms"):
            if type(self.parameters.get(key)) not in (int, float):
                raise ValueError(f"Missing or invalid selector {key}")
        if self.parameters["penalty"] <= 0 or self.parameters["frame_terms"] < 1:
            raise ValueError("Ridge penalty and required evidence must be positive")
        self.weights = {}
        self.key = None
        self.focus = Focus(self.signals.compiler, config / "focus.toml")

    def train(self, rows):
        vectors = [self.signals.vector(*self.signals.get(c.text)) for c in rows]
        targets = [1 if c.expected == self.signals.reject else -1 for c in rows]
        self.key = None
        self.weights = fit(vectors, targets, self.parameters["penalty"])

    def extract(self, text):
        result = self.engine.classify(text, top_k=10, explain=True)
        q = normalize(next(turn for turn in reversed(text.split("\n")) if turn.strip()))
        if self.engine.spelling:
            q = self.engine.spelling.correct(q)
        q, keys = self.signals.get(q)
        cleaned = self.engine.utterance.clean(q)
        parts = self.engine.dialogue.parts(cleaned)
        primary = parts[0]
        if primary != q:
            query, markers = self.signals.get(primary)
        else:
            query, markers = q, keys
        facts, service = self.service.match(query, markers)
        tags, control = self.control.match(query, facts)
        direct = self.direct.resolve(tags)
        for other in parts[1:]:
            _, weak = self.signals.get(other)
            context, _ = self.service.match(other, weak)
            extra, high = self.control.match(other, context)
            control.update(high)
            direct.update(self.direct.resolve(extra))
        completion = None
        history, _, _last = text.rstrip().rpartition("\n")
        if (
            history.strip()
            and result["reason"] not in ("priority", "guard", "relation")
            and len(cleaned.split()) <= self.focus.length
        ):
            prior = self.engine.classify(history, top_k=1)["choice"]
            completion = self.focus.propose(self.engine, prior, cleaned)
        return Evidence(
            result["reason"],
            tuple(result["ranking"]),
            completion,
            self.signals.vector(query, markers),
            service,
            control,
            direct,
        )

    def decide(self, e, *, frames=True, stat=True, guards=True, context=True):
        matched_service = e.service if frames else {}
        active_controls = e.control if guards else {}
        explicit_controls = e.direct if guards else {}
        primary = e.ranks[0]
        sig = self.signals
        weak = e.source in {"phrase", "topic", "partial", "fallback", "default", "retrieval"}
        baseline = (primary, "base")
        if (
            context
            and e.completion in self.focus.clarifies.get(primary, ())
            and not explicit_controls
            and not active_controls
        ):
            return e.completion, "clarified"
        if e.source in ("priority", "carry", "dialogue", "relation"):
            return baseline
        if explicit_controls:
            return next(iter(explicit_controls)), "direct"
        if e.source == "guard" or (primary in sig.protected and not weak):
            return baseline
        risk = 0.0
        if stat and self.weights:
            features = (
                e.features if self.key is None else {self.key(k): v for k, v in e.features.items()}
            )
            risk = predict(self.weights, features)
        supported = matched_service.get(primary, 0) >= 2
        if active_controls:
            candidate = next(iter(active_controls))
            if candidate == sig.reject:
                if (
                    weak and risk >= self.parameters["control_floor"] and not supported
                ) or risk >= self.parameters["control_margin"]:
                    return candidate, "control"
            elif weak and primary not in sig.protected:
                return candidate, "protected"
        if (
            context
            and e.completion
            and not active_controls
            and ((weak and not supported) or primary == sig.policy["unclear"])
        ):
            return e.completion, "referent"
        if stat and weak and not matched_service and risk >= self.parameters["policy_margin"]:
            return sig.reject, "ridge"
        if matched_service and not (primary == sig.reject and stat and risk >= 0):
            allowed = self.specific.get(primary, ())
            best = max(matched_service.values())
            options = [code for code, n in matched_service.items() if n == best]
            if (
                best >= self.parameters["frame_terms"]
                and len(options) == 1
                and primary not in options
            ):
                if (weak and not supported) or options[0] in allowed:
                    return options[0], "slots"
        return baseline

    def classify(self, text, *, history=(), top_k=10, explain=False):
        validate_top_k(top_k)
        e = self.extract(format_input(text, history))
        head, source = self.decide(e)
        ranks = list(dict.fromkeys([head, *e.ranks]))[: min(top_k or 10, 10)]
        result = {
            "choice": head,
            "ranking": ranks,
            "probabilities": None,
            "label_count": len(self.labels),
            "model_call_ms": None,
        }
        if explain:
            result["reason"] = e.source if source == "base" else source
        return result
