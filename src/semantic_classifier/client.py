"""System One HTTP transport. Credentials are read only for the selected endpoint."""

import http.client
import json
import os
from time import perf_counter_ns
from urllib.parse import urlsplit


class DecisionError(RuntimeError):
    """Failed System One request or invalid model response."""

    def __init__(self, message: str, *, model_call_ms: float | None = None):
        super().__init__(message)
        self.model_call_ms = model_call_ms

    def __str__(self) -> str:
        if self.model_call_ms is None:
            return super().__str__()
        return f"{super().__str__()} (model_call_ms={self.model_call_ms:.3f})"


def _elapsed_ms(start: int) -> float:
    return round((perf_counter_ns() - start) / 1_000_000, 3)


def decide(settings: dict, payload: dict) -> tuple[dict, float]:
    """Time one HTTP exchange, excluding request encoding and response parsing."""
    url = urlsplit(settings["base_url"])
    headers = {"Content-Type": "application/json"}
    if env := settings.get("api_key_env"):
        token = os.environ.get(env, "").strip()
        if not token:
            raise DecisionError(f"Set {env} before calling this provider")
        if not token.isascii() or not token.isprintable() or " " in token:
            raise DecisionError(f"Invalid bearer token in {env}")
        headers["Authorization"] = f"Bearer {token}"
    path = url.path.rstrip("/") + "/v1/systemone"
    body = json.dumps(payload, ensure_ascii=False).encode()
    limit = settings.get("max_request_bytes")
    if limit is not None and len(body) > limit:
        raise DecisionError(
            f"Request body is {len(body)} bytes, exceeding max_request_bytes={limit} "
            f"for {url.hostname}"
        )
    transport = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = transport(url.hostname, url.port, timeout=settings.get("timeout", 90))
    start = perf_counter_ns()
    try:
        conn.request("POST", path, body, headers)
        response = conn.getresponse()
        raw = response.read()
        elapsed = _elapsed_ms(start)
    except (OSError, http.client.HTTPException) as exc:
        raise DecisionError(
            f"System One connection to {url.hostname} failed: {type(exc).__name__}",
            model_call_ms=_elapsed_ms(start),
        ) from exc
    finally:
        conn.close()
    if response.status != 200:
        raise DecisionError(
            f"System One returned HTTP {response.status} from {url.hostname} "
            f"(request_bytes={len(body)})",
            model_call_ms=elapsed,
        )
    try:
        return json.loads(raw), elapsed
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise DecisionError("System One returned invalid JSON", model_call_ms=elapsed) from exc
