"""Single-sample LLM classification with contract validation and bounded retries."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter_ns

from .client import ChatClient
from .dataset import TicketCase
from .errors import ModelError, OutputParseError, SampleFailureError
from .prompts import (
    RETRY_FEEDBACK,
    build_system_prompt,
    build_user_prompt,
    parse_ranked_labels,
)
from .rules import Rules


@dataclass(frozen=True, slots=True)
class PredictionResult:
    choice_level2: str
    choice_level1: str
    raw_label: str
    ranked_labels: list[str]
    attempts: int
    attempt_details: list[dict]
    prompt_tokens: int | None
    completion_tokens: int | None
    model: str
    model_call_ms: float
    sample_ms: float


def _sum_tokens(values: list[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


class LLMClassifier:
    def __init__(
        self,
        rules: Rules,
        client: ChatClient,
        *,
        mode: str = "full",
        max_retries: int = 1,
        on_call: Callable[[dict], None] | None = None,
    ):
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        self.rules = rules
        self.client = client
        self.mode = mode
        self.max_retries = max_retries
        self.system_prompt = build_system_prompt(rules, mode)
        self.on_call = on_call

    def _emit(self, case_id: str, detail: dict) -> None:
        if self.on_call is not None:
            self.on_call(
                {
                    "event": "model_call",
                    "id": case_id,
                    **detail,
                }
            )

    def predict(self, case: TicketCase) -> PredictionResult:
        start = perf_counter_ns()
        base_user = build_user_prompt(case)
        details: list[dict] = []
        max_attempts = self.max_retries + 1

        for attempt in range(1, max_attempts + 1):
            user = base_user if attempt == 1 else f"{base_user}\n\n{RETRY_FEEDBACK}"
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user},
            ]
            try:
                response = self.client.complete(messages)
            except ModelError as exc:
                detail = {
                    "attempt": attempt,
                    "ok": False,
                    "model_call_ms": exc.model_call_ms,
                    "prompt_tokens": exc.prompt_tokens,
                    "completion_tokens": exc.completion_tokens,
                    "model": exc.response_model or self.client.model,
                    "error": str(exc)[:300],
                }
                details.append(detail)
                self._emit(case.id, detail)
                continue

            try:
                ranked = parse_ranked_labels(response.text, self.rules.labels)
            except OutputParseError as exc:
                detail = {
                    "attempt": attempt,
                    "ok": False,
                    "model_call_ms": response.call_ms,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "model": response.model,
                    "error": str(exc),
                }
                details.append(detail)
                self._emit(case.id, detail)
                continue

            detail = {
                "attempt": attempt,
                "ok": True,
                "model_call_ms": response.call_ms,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "model": response.model,
            }
            details.append(detail)
            self._emit(case.id, detail)
            sample_ms = round((perf_counter_ns() - start) / 1_000_000, 3)
            label = ranked[0]
            return PredictionResult(
                choice_level2=label,
                choice_level1=self.rules.level_map[label],
                raw_label=label,
                ranked_labels=ranked,
                attempts=len(details),
                attempt_details=details,
                prompt_tokens=_sum_tokens([d["prompt_tokens"] for d in details]),
                completion_tokens=_sum_tokens([d["completion_tokens"] for d in details]),
                model=response.model,
                model_call_ms=round(sum(d["model_call_ms"] for d in details), 3),
                sample_ms=sample_ms,
            )

        model_call_ms = round(sum(d["model_call_ms"] for d in details), 3)
        sample_ms = round((perf_counter_ns() - start) / 1_000_000, 3)
        last_error = details[-1]["error"] if details else "unknown error"
        raise SampleFailureError(
            f"Sample failed after {len(details)} attempt(s): {last_error}",
            attempt_details=details,
            prompt_tokens=_sum_tokens([d["prompt_tokens"] for d in details]),
            completion_tokens=_sum_tokens([d["completion_tokens"] for d in details]),
            model_call_ms=model_call_ms,
            sample_ms=sample_ms,
            response_model=details[-1]["model"] if details else self.client.model,
        )
