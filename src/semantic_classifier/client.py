"""HTTP transport for single model calls. Credentials are read only for the selected endpoint."""

import http.client
import json
import os
from time import perf_counter_ns
from urllib.parse import urlsplit

from .config import unique_keys


class DecisionError(RuntimeError):
    """Failed model request or invalid model response."""

    def __init__(self, message: str, *, model_call_ms: float | None = None):
        super().__init__(message)
        self.model_call_ms = model_call_ms

    def __str__(self) -> str:
        if self.model_call_ms is None:
            return super().__str__()
        return f"{super().__str__()} (model_call_ms={self.model_call_ms:.3f})"


def _elapsed_ms(start: int) -> float:
    return round((perf_counter_ns() - start) / 1_000_000, 3)


def endpoint_path(settings: dict) -> str:
    prefix = urlsplit(settings["base_url"]).path.rstrip("/")
    if settings.get("backend", "systemone") == "systemone":
        root, route = "/v1", "/systemone"
    elif settings["protocol"] == "ollama":
        root, route = "/api", "/chat"
    else:
        root, route = "/v1", "/chat/completions"
    if prefix.endswith(root + route) or (route == "/chat/completions" and prefix.endswith(route)):
        return prefix
    return prefix + ("" if prefix.endswith(root) else root) + route


def decide(settings: dict, payload: dict, *, trace: dict | None = None) -> tuple[dict, float]:
    """Measure HTTP time and optionally retain bodies for a request-local inspector.

    No headers are included. Ordinary inference and evaluation do not retain bodies.
    """
    url = urlsplit(settings["base_url"])
    headers = {"Content-Type": "application/json"}
    if env := settings.get("api_key_env"):
        token = os.environ.get(env, "").strip()
        if not token:
            raise DecisionError(f"Set {env} before calling this provider")
        if not token.isascii() or not token.isprintable() or " " in token:
            raise DecisionError(f"Invalid bearer token in {env}")
        headers["Authorization"] = f"Bearer {token}"
    path = endpoint_path(settings)
    body = json.dumps(payload, ensure_ascii=False).encode()
    limit = settings.get("max_request_bytes")
    if limit is not None and len(body) > limit:
        raise DecisionError(
            f"Request body is {len(body)} bytes, exceeding max_request_bytes={limit} "
            f"for {url.hostname}"
        )
    if trace is not None:
        trace.update(request=payload, status=None, response=None)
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
            f"Model connection to {url.hostname} failed: {type(exc).__name__}",
            model_call_ms=_elapsed_ms(start),
        ) from exc
    finally:
        conn.close()
    if trace is not None:
        trace["status"] = response.status
    try:
        data = json.loads(raw, object_pairs_hook=unique_keys)
    except (ValueError, RecursionError) as exc:
        if trace is not None:
            trace["response"] = raw.decode("utf-8", errors="replace")
        if response.status == 200:
            raise DecisionError("Model returned invalid JSON", model_call_ms=elapsed) from exc
    else:
        if trace is not None:
            trace["response"] = data
        if response.status == 200:
            if not isinstance(data, dict):
                raise DecisionError("Expected a JSON response object", model_call_ms=elapsed)
            return data, elapsed
    raise DecisionError(
        f"Model returned HTTP {response.status} from {url.hostname} (request_bytes={len(body)})",
        model_call_ms=elapsed,
    )
