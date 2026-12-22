"""Read editable semantic options and compile them into Choice criteria."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: str | Path | None, default: str) -> dict:
    if path is None:
        package = Path(__file__).resolve().parent
        path = package / "configure" / default
        if not path.is_file():  # Editable source tree
            path = package.parents[1] / "configure" / default
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return doc


def _text(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path}: expected a nonempty string")
    return value


def read_provider(path: str | Path | None, provider: str) -> dict:
    settings = load_json(path, "models.json").get(provider)
    if not isinstance(settings, dict):
        raise ValueError(f"Unknown or invalid provider: {provider}")
    if settings.keys() - {"model", "base_url", "timeout", "api_key_env"}:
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
        or any(c.isspace() for c in base)
    ):
        raise ValueError("base_url must be an HTTP(S) base without credentials, query or fragment")
    if "api_key_env" in settings:
        _text(settings["api_key_env"], "api_key_env")
        if url.scheme != "https" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Use HTTPS for remote endpoints with credentials")
    timeout = settings.get("timeout", 90)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    return settings


@dataclass
class Question:
    instructions: str
    criteria: dict[str, str]
    codes: dict[str, str]

    def payload(self) -> dict:
        return {
            "type": "choice",
            "instructions": self.instructions,
            "criteria": self.criteria.copy(),
        }


_EXPANSIONS = {"include": "Include ", "exclude": "Exclude ", "samples": "E.g. "}


def _question(name: str, data: dict) -> Question:
    if not isinstance(data, dict) or data.keys() != {"instructions", "options"}:
        raise ValueError(f"{name}: expected instructions and options")
    options = data["options"]
    if not isinstance(options, list) or not 2 <= len(options) <= 255:
        raise ValueError(f"{name}: expected 2 to 255 options")
    instruction = _text(data["instructions"], f"{name}.instructions")
    question = Question(instruction, {}, {})
    for i, option in enumerate(options):
        path = f"{name}.options[{i}]"
        if not isinstance(option, dict) or option.keys() - {
            "name",
            "id",
            "definition",
            *_EXPANSIONS,
        }:
            raise ValueError(f"{path}: invalid option or unsupported fields")
        label = _text(option.get("name"), f"{path}.name")
        if label in question.codes:
            raise ValueError(f"{path}: duplicate option name {label}")
        question.codes[label] = _text(option.get("id"), f"{path}.id")
        parts = [_text(option.get("definition"), f"{path}.definition")]
        for key, prefix in _EXPANSIONS.items():
            items = option.get(key, [])
            if not isinstance(items, list):
                raise ValueError(f"{path}.{key}: expected a list")
            parts.extend(prefix + _text(item, f"{path}.{key}") for item in items)
        question.criteria[label] = " ".join(parts)
    return question


def read_rules(path: str | Path | None) -> dict[str, Question]:
    spec = load_json(path, "rules.json")
    if "intent" not in spec or spec.keys() - {"intent", "priority"}:
        raise ValueError("Rules must contain intent and optionally priority")
    rules = {key: _question(key, data) for key, data in spec.items()}
    codes = set(rules["intent"].codes.values())
    if len(codes) < 2 or "PASS" in codes:
        raise ValueError("intent needs two or more distinct codes, excluding reserved PASS")
    if "priority" in rules:
        priority = set(rules["priority"].codes.values())
        if "PASS" not in priority or len(priority) < 2 or priority - {"PASS"} - codes:
            raise ValueError("priority must map to PASS and one or more existing intent codes")
    return rules
