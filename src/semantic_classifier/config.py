"""Strict JSON loading and provider configuration."""

import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit


def unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: str | Path | None, default: str | None = None) -> dict:
    if path is None:
        if default is None:
            raise ValueError("rules path is required")
        package = Path(__file__).resolve().parent
        path = package / "configure" / default
        if not path.is_file():  # Editable source tree
            path = package.parents[1] / "config" / default
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return doc


def _text(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: expected a nonempty string")
    return value


def read_provider(path: str | Path | Mapping | None, provider: str | None = None) -> dict:
    if path is None:
        env_models = os.environ.get("SEMANTIC_CLASSIFIER_MODELS", "").strip()
        if env_models:
            path = Path(env_models)
    if path is not None and not isinstance(path, (Mapping, Path, str)):
        raise ValueError("models must be a JSON file path or a mapping")
    doc = path if isinstance(path, Mapping) else load_json(path, "models.json")
    name = provider or os.environ.get("SEMANTIC_CLASSIFIER_PROVIDER", "").strip()
    if not name:
        if "ollama" in doc:
            name = "ollama"
        elif len(doc) == 1:
            name = next(iter(doc))
        else:
            raise ValueError("provider is required when models config has no ollama default")
    _text(name, "provider")
    settings = doc.get(name)
    if not isinstance(settings, Mapping):
        raise ValueError(f"Unknown or invalid provider: {name}")
    settings = dict(settings)
    backend = settings.setdefault("backend", "systemone")
    allowed = {"backend", "model", "base_url", "timeout", "api_key_env", "max_request_bytes"}
    if backend == "llm":
        allowed.update(_llm_fields(settings))
    elif backend != "systemone":
        raise ValueError("backend must be systemone or llm")
    if settings.keys() - allowed:
        raise ValueError("Unsupported provider field. Use api_key_env for credentials")
    _text(settings.get("model"), "model")
    base = _text(settings.get("base_url"), "base_url")
    url = urlsplit(base)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.port == 0
        or not base.isascii()
        or not base.isprintable()
        or any(c.isspace() for c in base)
    ):
        raise ValueError("base_url must be an HTTP(S) base without credentials, query or fragment")
    if "api_key_env" in settings:
        env = _text(settings["api_key_env"], "api_key_env")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
            raise ValueError("api_key_env must be an environment variable name")
        if url.scheme != "https" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Use HTTPS for remote endpoints with credentials")
    timeout = settings.get("timeout", 90)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    if "max_request_bytes" in settings:
        limit = settings["max_request_bytes"]
        if type(limit) is not int or limit < 1:
            raise ValueError("max_request_bytes must be a positive integer")
    return settings


def load_rules(source: str | Path | Mapping) -> dict:
    if isinstance(source, Mapping):
        return dict(source)
    if source is None or not isinstance(source, (str, Path)):
        raise ValueError("rules must be a JSON file path or a mapping")
    return load_json(source)


def _llm_fields(settings: dict) -> set[str]:
    protocol = settings.setdefault("protocol", "openai")
    fields = {"protocol", "rank_limit", "temperature", "max_tokens", "response_format"}
    fields.add("require_full_ranking")
    if not isinstance(settings.get("require_full_ranking", False), bool):
        raise ValueError("require_full_ranking must be a boolean")
    if protocol == "openai":
        fields.add("reasoning_effort")
        if "reasoning_effort" in settings:
            _text(settings["reasoning_effort"], "reasoning_effort")
    elif protocol == "ollama":
        fields.update({"num_ctx", "seed"})
        if "seed" in settings and type(settings["seed"]) is not int:
            raise ValueError("seed must be an integer")
    else:
        raise ValueError("llm protocol must be openai or ollama")
    settings.setdefault("rank_limit", 10)
    for key in ("rank_limit", "max_tokens", "num_ctx"):
        if key in settings and (type(settings[key]) is not int or settings[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    temp = settings.setdefault("temperature", 0)
    if type(temp) not in (int, float) or not 0 <= temp <= 2:
        raise ValueError("temperature must be in [0, 2]")
    if settings.get("response_format") not in (None, "json_object", "label_enum"):
        raise ValueError("response_format must be json_object or label_enum")
    return fields
