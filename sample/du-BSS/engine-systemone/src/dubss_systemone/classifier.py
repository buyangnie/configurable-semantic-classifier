"""Rank 91 intents and merge optional routing questions in a single System One request."""

from collections.abc import Iterable
from pathlib import Path

from dubss.engine import Engine

from semantic_classifier import Classifier, DecisionError, Prediction

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS = ROOT / "config" / "models.json"
BASELINE_RULES = ROOT / "config" / "rules-v02-baseline.json"
DEFAULT_RULES = ROOT / "config" / "rules.json"
DEFAULT_PRIORITY = ROOT / "config" / "priority.json"
DEFAULT_POLICY = ROOT / "config" / "policy.json"


class DuBSSClassifier(Engine):
    def __init__(
        self,
        rules=DEFAULT_RULES,
        priority_rules=DEFAULT_PRIORITY,
        *,
        policy_rules=DEFAULT_POLICY,
        provider: str | None = None,
        models=None,
    ):
        self.main = Classifier(rules, provider=provider, models=models or DEFAULT_MODELS)
        if self.main.backend != "systemone":
            raise ValueError("Use dubss_llm for generative models")
        if "PASS" in self.labels:
            raise ValueError("PASS is a routing signal, not an intent")
        self.policy = self._route(policy_rules)
        self.priority = self._route(priority_rules)
        self.routes = {
            key: route
            for key, route in (("policy", self.policy), ("priority", self.priority))
            if route is not None
        }

    def _route(self, rules):
        if rules is None:
            return None
        route = Classifier(rules, provider="main", models={"main": self.main.settings})
        targets = set(route.labels)
        if "PASS" not in targets or targets - {"PASS"} - set(self.labels):
            raise ValueError("A routing question must use PASS and existing main labels")
        return route

    def request(self, text: str, *, history: Iterable[str] = ()) -> dict:
        payload = super().request(text, history=history)
        for key, route in self.routes.items():
            payload["questions"][key] = route.request(payload["state"])["questions"]["question"]
        return payload

    def rank(self, response: dict, top_k: int | None) -> dict:
        primary = self.main.rank(response)
        if not self.routes:
            return primary.to_dict(top_k)
        scores = primary.probabilities
        # Inner to outer: priority (language and emergency) has final precedence.
        for key, route in self.routes.items():
            answer = response["answers"].get(key)
            weights = route.rank({"answers": {"question": answer}}).probabilities
            if scores is None or weights is None:
                raise DecisionError("Routing requires probabilities")
            scores = {c: weights["PASS"] * scores[c] + weights.get(c, 0.0) for c in self.labels}
        ranking = tuple(sorted(scores, key=scores.__getitem__, reverse=True))
        result = Prediction(ranking, scores, meta=self.main.label_meta.get(ranking[0]))
        return {**result.to_dict(top_k), "main_ranking": list(primary.ranking[:top_k])}
