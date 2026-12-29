"""One transport path for both engines. Keep actual usage per HTTP attempt."""

import math
from collections.abc import Iterable

from semantic_classifier import Classifier, DecisionError
from semantic_classifier.client import decide
from semantic_classifier.prediction import validate_top_k

from . import format_input


class ClassificationFailure(DecisionError):
    def __init__(self, cause: DecisionError, calls: list[dict]):
        self.calls = calls
        super().__init__(str(cause), model_call_ms=round(sum(c["ms"] for c in calls), 3))


def usage(response: dict) -> dict:
    data = response.get("usage")
    if not isinstance(data, dict):
        data = {}

    def tokens(key, alias):
        value = data.get(key, data.get(alias))
        return value if type(value) is int and value >= 0 else None

    result = {
        "model": response.get("model") if isinstance(response.get("model"), str) else None,
        "input_tokens": tokens("input_tokens", "prompt_tokens"),
        "output_tokens": tokens("output_tokens", "completion_tokens"),
    }
    provider = response.get("provider")
    if isinstance(provider, str) and provider:
        result["provider"] = provider
        choices = response.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish = choices[0].get("finish_reason")
            if finish in ("stop", "length", "error", "content_filter", "tool_calls"):
                result["finish_reason"] = finish
        cost = data.get("cost")
        if type(cost) in (float, int) and math.isfinite(cost) and cost >= 0:
            result["cost"] = cost
        details = data.get("completion_tokens_details")
        if isinstance(details, dict):
            n = details.get("reasoning_tokens")
            if type(n) is int and n >= 0:
                result["reasoning_tokens"] = n
    return result


class Engine:
    main: Classifier
    max_retries = 0

    @property
    def labels(self) -> tuple[str, ...]:
        return self.main.labels

    def request(self, text: str, *, history: Iterable[str] = ()) -> dict:
        return self.main.request(format_input(text, history))

    def rank(self, response: dict, top_k: int | None) -> dict:
        return self.main.rank(response).to_dict(top_k)

    def retry_request(self, request: dict) -> dict:
        return request

    def classify(
        self,
        text: str,
        *,
        history: Iterable[str] = (),
        top_k: int | None = None,
        capture: bool = False,
    ) -> dict:
        """Only the interactive playground opts into request/response bodies."""
        validate_top_k(top_k)
        request = self.request(text, history=history)
        calls = []
        for attempt in range(1 + self.max_retries):
            payload = self.retry_request(request) if attempt else request
            trace = {}
            response = {}
            elapsed = None
            try:
                response, elapsed = decide(
                    self.main.settings, payload, trace=trace if capture else None
                )
                result = self.rank(response, top_k)
            except DecisionError as exc:
                # Local configuration failures never reached a model.
                if elapsed is None and exc.model_call_ms is None:
                    raise
                ms = elapsed if elapsed is not None else exc.model_call_ms
                calls.append({"ok": False, "ms": ms, "error": str(exc), **usage(response), **trace})
                if attempt == self.max_retries:
                    raise ClassificationFailure(exc, calls) from exc
            else:
                calls.append({"ok": True, "ms": elapsed, **usage(response), **trace})
                result["model_call_ms"] = round(sum(c["ms"] for c in calls), 3)
                result["calls"] = calls
                return result

    def classify_dict(self, text: str, *, top_k: int | None = None) -> dict:
        return self.classify(text, top_k=top_k)
