"""Exception types shared by HTTP, parsing and batch execution."""


class ModelError(RuntimeError):
    """One model request or response failed; carries timing and usage if known."""

    def __init__(
        self,
        message: str,
        *,
        model_call_ms: float = 0.0,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        response_model: str | None = None,
    ):
        super().__init__(message)
        self.model_call_ms = round(float(model_call_ms), 3)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.response_model = response_model


class OutputParseError(ModelError):
    """Model text was returned but did not satisfy the label JSON contract."""


class SampleFailureError(RuntimeError):
    """All attempts for one ticket failed after applying the retry policy."""

    def __init__(
        self,
        message: str,
        *,
        attempt_details: list[dict],
        prompt_tokens: int | None,
        completion_tokens: int | None,
        model_call_ms: float,
        sample_ms: float,
        response_model: str | None = None,
    ):
        super().__init__(message)
        self.attempt_details = attempt_details
        self.attempts = len(attempt_details)
        self.attempt_ms = [d["model_call_ms"] for d in attempt_details]
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.model_call_ms = model_call_ms
        self.sample_ms = sample_ms
        self.response_model = response_model
