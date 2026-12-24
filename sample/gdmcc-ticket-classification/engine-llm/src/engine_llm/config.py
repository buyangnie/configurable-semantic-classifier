"""Offline validation for models.json; credentials live only in environment variables."""

import json
import math
import re
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
FORBIDDEN_CREDENTIAL_KEYS = {
    "api_key",
    "apikey",
    "authorization",
    "key",
    "password",
    "secret",
    "token",
}
ALLOWED_PROVIDER_KEYS = {
    "backend",
    "model",
    "base_url",
    "api_key_env",
    "timeout",
    "temperature",
    "num_ctx",
    "seed",
    "num_predict",
    "max_tokens",
    "format",
    "response_format",
    "reasoning_effort",
    "enable_thinking",
    "chat_template_kwargs",
    "max_request_bytes",
}


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: str | Path) -> dict:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"Cannot read JSON file {path}: {exc}") from exc
    try:
        doc = json.loads(text, object_pairs_hook=_unique)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return doc


def _nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _number_in_range(value: object, name: str, low: float, high: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number between {low} and {high}")
    return float(value)


def _positive_number(value: object, name: str) -> int | float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


def validate_provider(settings: object, provider: str = "provider") -> dict:
    if not isinstance(settings, dict):
        raise ValueError(f"Provider {provider}: settings must be a JSON object")
    lowered = {str(k).lower(): k for k in settings}
    leaked = FORBIDDEN_CREDENTIAL_KEYS.intersection(lowered)
    if leaked:
        raise ValueError(
            f"Provider {provider}: literal credential fields {sorted(leaked)} are forbidden; "
            "use api_key_env (environment variable name) only"
        )
    extra = settings.keys() - ALLOWED_PROVIDER_KEYS
    if extra:
        raise ValueError(f"Provider {provider}: unsupported fields {sorted(extra)}")

    backend = settings.get("backend", "ollama" if provider == "ollama" else "openai")
    if backend not in ("ollama", "openai"):
        raise ValueError(f"Provider {provider}: backend must be 'ollama' or 'openai'")
    if backend == "ollama" and "max_tokens" in settings:
        raise ValueError(f"Provider {provider}: ollama backend uses num_predict, not max_tokens")
    if backend == "openai" and "num_predict" in settings:
        raise ValueError(f"Provider {provider}: openai backend uses max_tokens, not num_predict")
    if backend == "ollama" and "response_format" in settings:
        raise ValueError(f"Provider {provider}: response_format is only for openai backend")
    if backend == "openai" and "format" in settings:
        raise ValueError(f"Provider {provider}: format is only for ollama backend")
    if backend == "ollama" and any(
        k in settings for k in ("reasoning_effort", "enable_thinking", "chat_template_kwargs")
    ):
        raise ValueError(
            f"Provider {provider}: reasoning_effort/enable_thinking are only for openai backend"
        )
    if backend == "openai" and ("num_ctx" in settings or "seed" in settings):
        raise ValueError(f"Provider {provider}: num_ctx and seed are only for ollama backend")

    base_url = _nonempty_str(settings.get("base_url"), f"{provider}.base_url").rstrip("/")
    if any(c.isspace() for c in base_url):
        raise ValueError(f"Provider {provider}: base_url must not contain whitespace")
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError as exc:
        raise ValueError(f"Provider {provider}: invalid base_url: {exc}") from exc
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or port == 0
    ):
        raise ValueError(
            f"Provider {provider}: base_url must be HTTP(S) without credentials, query or fragment"
        )

    model = _nonempty_str(settings.get("model"), f"{provider}.model")
    temperature = _number_in_range(settings.get("temperature", 0), f"{provider}.temperature", 0, 2)
    timeout = _positive_number(settings.get("timeout", 180), f"{provider}.timeout")

    normalized: dict = {
        "backend": backend,
        "base_url": base_url,
        "model": model,
        "temperature": temperature,
        "timeout": timeout,
    }

    if "api_key_env" in settings:
        env_name = _nonempty_str(settings["api_key_env"], f"{provider}.api_key_env")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env_name):
            raise ValueError(f"{provider}.api_key_env must be a valid environment variable name")
        if url.scheme != "https" and (url.hostname or "").lower() not in LOCAL_HOSTS:
            raise ValueError(
                f"Provider {provider}: remote endpoints using api_key_env must use HTTPS"
            )
        normalized["api_key_env"] = env_name

    if backend == "ollama":
        num_predict = settings.get("num_predict", 128)
        if type(num_predict) is not int or num_predict < 1:
            raise ValueError(f"{provider}.num_predict must be a positive integer")
        normalized["num_predict"] = num_predict
        if "num_ctx" in settings:
            num_ctx = settings["num_ctx"]
            if type(num_ctx) is not int or num_ctx < 1:
                raise ValueError(f"{provider}.num_ctx must be a positive integer")
            normalized["num_ctx"] = num_ctx
        if "seed" in settings:
            seed = settings["seed"]
            if type(seed) is not int or seed < 0:
                raise ValueError(f"{provider}.seed must be a non-negative integer")
            normalized["seed"] = seed
        if "format" in settings and settings["format"] is not None:
            fmt = settings["format"]
            if fmt != "json" and not isinstance(fmt, dict):
                raise ValueError(f"{provider}.format must be 'json' or a JSON schema object")
            normalized["format"] = fmt
    else:
        max_tokens = settings.get("max_tokens", 128)
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError(f"{provider}.max_tokens must be a positive integer")
        normalized["max_tokens"] = max_tokens
        if "response_format" in settings and settings["response_format"] is not None:
            fmt = settings["response_format"]
            if fmt != "label_enum" and not isinstance(fmt, dict):
                raise ValueError(
                    f"{provider}.response_format must be a JSON object or 'label_enum'"
                )
            if isinstance(fmt, dict) and not fmt:
                raise ValueError(f"{provider}.response_format must not be an empty object")
            normalized["response_format"] = fmt
        if "reasoning_effort" in settings and settings["reasoning_effort"] is not None:
            normalized["reasoning_effort"] = _nonempty_str(
                settings["reasoning_effort"], f"{provider}.reasoning_effort"
            )
        if "enable_thinking" in settings and settings["enable_thinking"] is not None:
            if type(settings["enable_thinking"]) is not bool:
                raise ValueError(f"{provider}.enable_thinking must be a boolean")
            normalized["enable_thinking"] = settings["enable_thinking"]
        if "chat_template_kwargs" in settings and settings["chat_template_kwargs"] is not None:
            if not isinstance(settings["chat_template_kwargs"], dict):
                raise ValueError(f"{provider}.chat_template_kwargs must be a JSON object")
            normalized["chat_template_kwargs"] = settings["chat_template_kwargs"]

    if "max_request_bytes" in settings:
        limit = settings["max_request_bytes"]
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{provider}.max_request_bytes must be a positive integer")
        normalized["max_request_bytes"] = limit

    return normalized


def provider_settings(models_doc: dict, provider: str) -> dict:
    if provider not in models_doc:
        raise ValueError(f"Unknown provider {provider!r} in models config")
    return validate_provider(models_doc[provider], provider)


def expand_response_format(settings: dict, labels: Iterable[str]) -> dict:
    """Expand the 'label_enum' marker into a concrete JSON Schema response_format."""
    result = dict(settings)
    if result.get("response_format") != "label_enum":
        return result
    label_list = list(labels)
    if not label_list:
        raise ValueError("label_enum requires a nonempty list of labels")
    result["response_format"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "ticket_label_ranking",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "labels": {
                        "type": "array",
                        "items": {"type": "string", "enum": label_list},
                        "minItems": 1,
                        "maxItems": 10,
                    }
                },
                "required": ["labels"],
            },
        },
    }
    return result


def endpoint_path(settings: dict) -> str:
    base_path = urlsplit(settings["base_url"]).path.rstrip("/")
    if settings["backend"] == "ollama":
        if base_path.endswith("/api/chat"):
            return base_path
        return f"{base_path}/api/chat"
    if base_path.endswith("/chat/completions"):
        return base_path
    if base_path.endswith("/v1"):
        return f"{base_path}/chat/completions"
    return f"{base_path}/v1/chat/completions"
