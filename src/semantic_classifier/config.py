"""Read editable semantic options and compile them into Choice criteria."""

import json
import math
from collections.abc import Mapping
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


def load_json(path: str | Path | None, default: str | None = None) -> dict:
    if path is None:
        if default is None:
            raise ValueError("rules path is required")
        package = Path(__file__).resolve().parent
        path = package / "configure" / default
        if not path.is_file():  # Editable source tree
            path = package.parents[1] / "config" / default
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
    if settings.keys() - {
        "model", "base_url", "timeout", "api_key_env", "max_request_bytes"
    }:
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
    if "max_request_bytes" in settings:
        limit = settings["max_request_bytes"]
        if type(limit) is not int or limit < 1:
            raise ValueError("max_request_bytes must be a positive integer")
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


def load_rules(source: str | Path | Mapping) -> dict:
    if isinstance(source, Mapping):
        return dict(source)
    if source is None or not isinstance(source, (str, Path)):
        raise ValueError("rules must be a JSON file path or a mapping")
    return load_json(source)


def _instructions(name: str, data: Mapping) -> str:
    base = _text(data["instructions"], f"{name}.instructions")
    rules = data.get("global_rules", [])
    if not isinstance(rules, list):
        raise ValueError(f"{name}.global_rules: expected a list")
    seen_ids = set()
    rendered = []
    for i, item in enumerate(rules):
        path = f"{name}.global_rules[{i}]"
        if (
            not isinstance(item, Mapping)
            or "text" not in item
            or item.keys() - {"id", "title", "text", "examples"}
        ):
            raise ValueError(f"{path}: expected text with optional id, title, examples")
        parts = []
        if "id" in item:
            rule_id = _text(item["id"], f"{path}.id")
            if rule_id in seen_ids:
                raise ValueError(f"{path}: duplicate rule id {rule_id}")
            seen_ids.add(rule_id)
            parts.append(rule_id)
        if "title" in item:
            parts.append(_text(item["title"], f"{path}.title"))
        parts.append(_text(item["text"], f"{path}.text"))
        examples = item.get("examples", [])
        if not isinstance(examples, list):
            raise ValueError(f"{path}.examples: expected a list")
        parts.extend("E.g. " + _text(ex, f"{path}.examples") for ex in examples)
        rendered.append(" ".join(parts))
    return base if not rendered else base + "\n" + "\n".join(rendered)


def _question(name: str, data: Mapping) -> Question:
    if (
        not isinstance(data, Mapping)
        or "instructions" not in data
        or "options" not in data
        or data.keys() - {"instructions", "options", "global_rules"}
    ):
        raise ValueError(
            f"{name}: expected instructions and options, with optional global_rules"
        )
    options = data["options"]
    if not isinstance(options, list) or not 2 <= len(options) <= 255:
        raise ValueError(f"{name}: expected 2 to 255 options")
    question = Question(_instructions(name, data), {}, {})
    for i, option in enumerate(options):
        path = f"{name}.options[{i}]"
        if not isinstance(option, Mapping) or option.keys() - {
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


def _validate_label_meta(spec: Mapping, codes: set[str]) -> None:
    meta = spec.get("label_meta", {})
    if not isinstance(meta, Mapping):
        raise ValueError("label_meta: expected an object")
    for code, value in meta.items():
        if not isinstance(code, str) or code not in codes:
            raise ValueError(f"label_meta: unknown intent code {code!r}")
        if not isinstance(value, Mapping):
            raise ValueError(f"label_meta.{code}: expected a JSON object")
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"label_meta.{code}: value must be JSON-serializable") from exc


def read_rules(source: str | Path | Mapping) -> dict[str, Question]:
    spec = load_rules(source)
    if "intent" not in spec or spec.keys() - {"intent", "priority", "label_meta"}:
        raise ValueError("Rules must contain intent and optionally priority or label_meta")
    rules = {
        key: _question(key, data)
        for key, data in spec.items()
        if key in ("intent", "priority")
    }
    codes = set(rules["intent"].codes.values())
    if len(codes) < 2 or "PASS" in codes:
        raise ValueError("intent needs two or more distinct codes, excluding reserved PASS")
    if "priority" in rules:
        priority = set(rules["priority"].codes.values())
        if "PASS" not in priority or len(priority) < 2 or priority - {"PASS"} - codes:
            raise ValueError("priority must map to PASS and one or more existing intent codes")
    _validate_label_meta(spec, codes)
    return rules
