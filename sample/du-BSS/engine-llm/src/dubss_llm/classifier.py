"""One ranked completion over all active du-BSS intents."""

import json
from pathlib import Path

from dubss.engine import Engine

from semantic_classifier import Classifier, DecisionError

from . import prompts

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS = ROOT / "config" / "models.json"
DEFAULT_RULES = ROOT / "config" / "rules.json"
TUNED_RULES = {
    "openrouter-qwen35": DEFAULT_RULES.with_name("rules-direct.json"),
    "openrouter-qwen36-none": DEFAULT_RULES.with_name("rules-direct.json"),
}


class LLMClassifier(Engine):
    def __init__(
        self,
        rules=DEFAULT_RULES,
        *,
        models=DEFAULT_MODELS,
        provider="splash",
        max_retries=1,
        retry_top1=True,
    ):
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("Expected a non-negative retry limit")
        self.provider = provider
        self.max_retries = max_retries
        self.main = Classifier(rules, models=models, provider=provider)
        self.retry_top1 = retry_top1 and not self.main.settings.get("require_full_ranking", False)
        if self.main.backend != "llm":
            raise ValueError("Expected an LLM provider")

    def request(self, text: str, *, history=()) -> dict:
        request = super().request(text, history=history)
        if self.provider == "openrouter" or self.provider.startswith("openrouter-"):
            # OpenRouter routes the same model across several inference providers.
            request["provider"] = {"require_parameters": True}
            effort = request.pop("reasoning_effort", None)
            if effort is not None:
                request["reasoning"] = {"effort": effort}
        return request

    def retry_request(self, request: dict) -> dict:
        return prompts.retry_request(request, top1=self.retry_top1)

    def rank(self, response: dict, top_k: int | None) -> dict:
        try:
            return super().rank(response, top_k)
        except DecisionError as exc:
            # Diagnose malformed lists only after the core has rejected the response.
            # Keep the diagnosis, never the model text or its reasoning.
            try:
                message = (
                    response["choices"][0]["message"]
                    if "choices" in response
                    else response["message"]
                )
                names = json.loads(message["content"])["labels"]
            except (IndexError, KeyError, TypeError, ValueError, RecursionError):
                raise exc from None
            if isinstance(names, list) and all(isinstance(n, str) for n in names):
                if not names or len(names) > self.main.rank_limit:
                    raise DecisionError("Incorrect candidate count") from exc
                if len(names) != len(set(names)):
                    raise DecisionError("Duplicate candidate names") from exc
            raise
