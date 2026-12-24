"""Build a single decision request and turn the answer into a ranked distribution."""

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, TypedDict

from .client import DecisionError, decide
from .config import Question, load_rules, read_provider, read_rules


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


History = Sequence[str] | Sequence[Message]


def validate_history(history: History) -> None:
    if isinstance(history, (str, bytes)) or not isinstance(history, Sequence):
        raise ValueError("history must be a sequence of user turns or role messages")
    if all(isinstance(turn, str) and turn.strip() for turn in history):
        return
    for message in history:
        if (
            not isinstance(message, dict)
            or message.keys() != {"role", "content"}
            or message["role"] not in ("user", "assistant")
            or not isinstance(message["content"], str)
            or not message["content"].strip()
        ):
            raise ValueError(
                "history must contain only nonempty strings or only user/assistant messages"
            )


@dataclass(frozen=True, slots=True)
class Score:
    id: str
    score: float


@dataclass(frozen=True, slots=True)
class Prediction:
    choice: str
    scores: tuple[Score, ...]
    model_call_ms: float | None = field(default=None, compare=False)

    def to_dict(self, top_k: int | None = None) -> dict:
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        return {
            "choice": self.choice,
            "model_call_ms": self.model_call_ms,
            "scores": [{"id": s.id, "score": s.score} for s in self.scores[:top_k]],
        }


def _distribution(question: Question, answer: object) -> Counter[str]:
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        raise DecisionError("Missing Choice answer")
    probs = answer.get("probabilities")
    if not isinstance(probs, dict) or probs.keys() != question.codes.keys():
        raise DecisionError("Returned options differ from the requested criteria")
    totals: Counter[str] = Counter()
    for option, code in question.codes.items():
        value = probs[option]
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise DecisionError("Probabilities must be finite numbers in [0, 1]")
        totals[code] += value
    if not math.isclose(totals.total(), 1.0, abs_tol=1e-5):
        raise DecisionError("Probabilities do not sum to one")
    return totals


class Classifier:
    """Reusable stateless classifier. Supply history explicitly for each session."""

    def __init__(
        self,
        rules: str | Path | Mapping,
        *,
        provider: str = "ollama",
        models: str | Path | None = None,
    ):
        spec = load_rules(rules)
        self._rules = read_rules(spec)
        self._label_meta = deepcopy(spec.get("label_meta", {}))
        self._settings = read_provider(models, provider)

    @property
    def labels(self) -> tuple[str, ...]:
        """Distinct output codes in their configured order."""
        return tuple(dict.fromkeys(self._rules["intent"].codes.values()))

    @property
    def label_meta(self) -> dict[str, dict]:
        """Local-only metadata keyed by intent output code; never sent to the model."""
        return deepcopy(self._label_meta)

    @property
    def signature(self) -> str:
        """Pin request semantics, option order, output mapping, label metadata and endpoint."""
        parts = [self._settings["base_url"], self._settings["model"]]
        for name, rule in self._rules.items():
            parts.extend([name, rule.payload(), rule.codes])
        if self._label_meta:
            parts.append(json.loads(json.dumps(self._label_meta, sort_keys=True)))
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def classify(self, text: str, *, history: History = ()) -> Prediction:
        """Classify a single user turn through the configured decision provider."""
        response, elapsed = decide(self._settings, self.request(text, history=history))
        try:
            prediction = self.rank(response)
        except DecisionError as exc:
            exc.model_call_ms = elapsed
            raise
        return replace(prediction, model_call_ms=elapsed)

    def request(self, text: str, *, history: History = ()) -> dict:
        """Return the wire payload. Local output codes never enter the prompt."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a nonempty string")
        validate_history(history)
        state: str | dict = text
        if history:
            # Keep the original user-only payload unchanged for existing integrations.
            if isinstance(history[0], str):
                state = {"earlier_user_turns": list(history), "classify_this_turn": text}
            else:
                state = {
                    "earlier_messages": [dict(turn) for turn in history],
                    "classify_this_turn": text,
                }
        return {
            "model": self._settings["model"],
            "state": state,
            "questions": {name: question.payload() for name, question in self._rules.items()},
        }

    def rank(self, response: dict) -> Prediction:
        """Map choice probabilities to scores, keeping declared order on ties."""
        if not isinstance(response, dict) or not isinstance(response.get("answers"), dict):
            raise DecisionError("Missing answers in System One response")
        answers = response["answers"]
        scores = _distribution(self._rules["intent"], answers.get("intent"))
        if "priority" in self._rules:
            priority = _distribution(self._rules["priority"], answers.get("priority"))
            for code, value in scores.items():
                scores[code] = priority["PASS"] * value + priority[code]

        ranked = tuple(Score(code, value) for code, value in scores.most_common())
        return Prediction(ranked[0].id, ranked)
