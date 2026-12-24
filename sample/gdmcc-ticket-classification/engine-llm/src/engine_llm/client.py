"""Stdlib HTTP chat clients for Ollama native and OpenAI-compatible endpoints."""

import http.client
import json
import os
from dataclasses import dataclass
from time import perf_counter_ns
from urllib.parse import urlsplit

from .config import endpoint_path, expand_response_format, validate_provider
from .errors import ModelError


@dataclass(frozen=True, slots=True)
class ChatResponse:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    model: str
    call_ms: float


def _elapsed_ms(start_ns: int) -> float:
    return round((perf_counter_ns() - start_ns) / 1_000_000, 3)


def _usage_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def post_json(settings: dict, path: str, body: bytes, headers: dict) -> tuple[int, bytes, float]:
    """POST JSON and return (status, body, client round-trip ms), timing failures too."""
    url = urlsplit(settings["base_url"])
    timeout = settings["timeout"]
    transport = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = transport(url.hostname, url.port, timeout=timeout)
    start = perf_counter_ns()
    try:
        conn.request("POST", path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        elapsed = _elapsed_ms(start)
        status = response.status
    except (OSError, http.client.HTTPException) as exc:
        raise ModelError(
            f"Connection to {url.hostname} failed: {type(exc).__name__}",
            model_call_ms=_elapsed_ms(start),
        ) from exc
    finally:
        conn.close()
    return status, raw, elapsed


class ChatClient:
    def __init__(self, settings: dict, provider: str = "provider", labels=None):
        normalized = validate_provider(settings, provider)
        self.settings = expand_response_format(normalized, labels or ())
        self.provider = provider
        self.model = self.settings["model"]
        self.path = endpoint_path(self.settings)

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        env_name = self.settings.get("api_key_env")
        if env_name:
            token = os.environ.get(env_name, "").strip()
            if not token:
                raise ModelError(f"Environment variable {env_name} is not set")
            if not token.isascii() or not token.isprintable() or " " in token:
                raise ModelError(f"Invalid bearer token in environment variable {env_name}")
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def _payload(self, messages: list[dict]) -> dict:
        s = self.settings
        if s["backend"] == "ollama":
            options = {
                "temperature": s["temperature"],
                "num_predict": s["num_predict"],
            }
            for opt_key in ("num_ctx", "seed"):
                if opt_key in s:
                    options[opt_key] = s[opt_key]
            payload = {
                "model": s["model"],
                "stream": False,
                "messages": messages,
                "options": options,
            }
            if "format" in s:
                payload["format"] = s["format"]
            return payload

        payload = {
            "model": s["model"],
            "messages": messages,
            "temperature": s["temperature"],
            "max_tokens": s["max_tokens"],
        }
        if "response_format" in s:
            payload["response_format"] = s["response_format"]
        for key in ("reasoning_effort", "enable_thinking", "chat_template_kwargs"):
            if key in s:
                payload[key] = s[key]
        return payload

    def complete(self, messages: list[dict]) -> ChatResponse:
        s = self.settings
        headers = self._headers()
        body = json.dumps(self._payload(messages), ensure_ascii=False).encode("utf-8")
        limit = s.get("max_request_bytes")
        if limit is not None and len(body) > limit:
            raise ModelError(
                f"Request body is {len(body)} bytes, exceeding max_request_bytes={limit}"
            )

        status, raw, call_ms = post_json(s, self.path, body, headers)
        response_model = self.model
        prompt_tokens = None
        completion_tokens = None

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelError("Endpoint returned invalid JSON body", model_call_ms=call_ms) from exc

        if isinstance(data, dict):
            response_model = data.get("model") if isinstance(data.get("model"), str) else self.model
            usage = data.get("usage")
            if s["backend"] == "ollama":
                prompt_tokens = _usage_int(data.get("prompt_eval_count"))
                completion_tokens = _usage_int(data.get("eval_count"))
            elif isinstance(usage, dict):
                prompt_tokens = _usage_int(usage.get("prompt_tokens"))
                completion_tokens = _usage_int(usage.get("completion_tokens"))

        if status != 200:
            snippet = raw.decode("utf-8", errors="replace").replace("\n", " ")[:300]
            raise ModelError(
                f"Endpoint returned HTTP {status}: {snippet}",
                model_call_ms=call_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                response_model=response_model,
            )
        if not isinstance(data, dict):
            raise ModelError("Endpoint JSON response must be an object", model_call_ms=call_ms)

        if s["backend"] == "ollama":
            if data.get("error"):
                raise ModelError(
                    f"Ollama returned error: {str(data['error'])[:300]}",
                    model_call_ms=call_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    response_model=response_model,
                )
            message = data.get("message")
            text = message.get("content") if isinstance(message, dict) else None
        else:
            choices = data.get("choices")
            first = choices[0] if isinstance(choices, list) and choices else None
            message = first.get("message") if isinstance(first, dict) else None
            text = message.get("content") if isinstance(message, dict) else None

        if not isinstance(text, str) or not text.strip():
            raise ModelError(
                "Endpoint response has no nonempty assistant content",
                model_call_ms=call_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                response_model=response_model,
            )
        return ChatResponse(text, prompt_tokens, completion_tokens, response_model, call_ms)
