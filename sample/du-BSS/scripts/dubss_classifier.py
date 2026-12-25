"""du-BSS sample wrapper: multi-turn concatenation and optional priority fusion.

Core ``Classifier`` only handles one question over one prepared string. This sample keeps
the historical du-BSS behavior outside core:
- multi-turn context is concatenated with newlines ahead of the current user turn;
- an optional ``priority`` question is sent in the same System One request and merged as
  ``S(c) = P_priority(PASS) * M(c) + P_priority(c)``.
"""

from collections.abc import Iterable
from pathlib import Path

from semantic_classifier import Classifier, DecisionError, Prediction
from semantic_classifier.client import decide

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RULES = ROOT / "config" / "rules.json"
DEFAULT_PRIORITY = ROOT / "config" / "priority.json"


def format_input(text: str, history: Iterable[str] = ()) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    if isinstance(history, (str, bytes)):
        raise ValueError("history must be an iterable of user turn strings")
    turns = list(history)
    if any(not isinstance(turn, str) or not turn.strip() for turn in turns):
        raise ValueError("each history turn must be a nonempty string")
    return "\n".join([*turns, text])


class DuBSSClassifier:
    def __init__(
        self,
        rules: str | Path = DEFAULT_RULES,
        priority_rules: str | Path | None = DEFAULT_PRIORITY,
        *,
        provider: str | None = None,
        models: str | Path | None = None,
    ):
        self.main = Classifier(rules, provider=provider, models=models)
        self.priority = (
            Classifier(priority_rules, provider="main", models={"main": self.main.settings})
            if priority_rules is not None
            else None
        )
        if self.priority is not None:
            if self.main.backend != "systemone":
                raise ValueError(
                    "Priority fusion requires System One. Use priority_rules=None for LLM"
                )
            targets = set(self.priority.labels)
            if (
                "PASS" in self.labels
                or "PASS" not in targets
                or targets - {"PASS"} - set(self.labels)
            ):
                raise ValueError(
                    "Priority must use PASS and existing main labels. PASS is priority-only"
                )

    @property
    def labels(self) -> tuple[str, ...]:
        return self.main.labels

    def request(self, text: str, *, history: Iterable[str] = ()) -> dict:
        state = format_input(text, history)
        payload = self.main.request(state)
        if self.priority is not None:
            payload["questions"]["priority"] = self.priority.request(state)["questions"]["question"]
        return payload

    def classify(self, text: str, *, history: Iterable[str] = (), top_k: int | None = None) -> dict:
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        if self.priority is None:
            return self.main.classify_dict(format_input(text, history), top_k=top_k)
        response, elapsed = decide(self.main.settings, self.request(text, history=history))
        try:
            primary = self.main.rank(response)
            priority = self.priority.rank(
                {"answers": {"question": response["answers"].get("priority")}}
            )
        except DecisionError as exc:
            exc.model_call_ms = elapsed
            raise
        main_probs, prio_probs = primary.probabilities, priority.probabilities
        if main_probs is None or prio_probs is None:
            raise DecisionError("Priority fusion requires probabilities", model_call_ms=elapsed)
        merged = {
            code: prio_probs["PASS"] * main_probs[code] + prio_probs.get(code, 0.0)
            for code in self.labels
        }
        ranking = tuple(sorted(merged, key=merged.__getitem__, reverse=True))
        result = Prediction(
            ranking, merged, model_call_ms=elapsed, meta=self.main.label_meta.get(ranking[0])
        )
        return result.to_dict(top_k)

    def classify_dict(self, text: str, *, top_k: int | None = None) -> dict:
        return self.classify(text, top_k=top_k)
