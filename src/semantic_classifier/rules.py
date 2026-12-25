"""Validate one ordered collection of business labels, independent of model protocol."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .config import _text, load_rules, unique_keys


@dataclass(frozen=True, slots=True)
class Option:
    id: str
    name: str
    definition: str
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    samples: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Rules:
    instructions: str
    options: tuple[Option, ...]
    label_meta: dict[str, dict]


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


def _label_meta(spec: Mapping, codes: set[str]) -> dict[str, dict]:
    meta = spec.get("label_meta", {})
    if not isinstance(meta, Mapping):
        raise ValueError("label_meta: expected an object")
    snapshot = {}
    for code, value in meta.items():
        if not isinstance(code, str) or code not in codes:
            raise ValueError(f"label_meta: unknown label code {code!r}")
        if not isinstance(value, Mapping):
            raise ValueError(f"label_meta.{code}: expected a JSON object")
        try:
            # Validate and detach nested mappings before the caller can mutate them.
            encoded = json.dumps(dict(value), allow_nan=False)
            snapshot[code] = json.loads(encoded, object_pairs_hook=unique_keys)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError(
                f"label_meta.{code}: expected a JSON object with distinct keys"
            ) from exc
    return snapshot


def _option(item: object, path: str) -> Option:
    if not isinstance(item, Mapping) or item.keys() - {
        "name",
        "id",
        "definition",
        "include",
        "exclude",
        "samples",
    }:
        raise ValueError(f"{path}: invalid option or unsupported fields")

    def strings(key: str) -> tuple[str, ...]:
        values = item.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"{path}.{key}: expected a list")
        return tuple(_text(v, f"{path}.{key}") for v in values)

    return Option(
        _text(item.get("id"), f"{path}.id"),
        _text(item.get("name"), f"{path}.name"),
        _text(item.get("definition"), f"{path}.definition"),
        strings("include"),
        strings("exclude"),
        strings("samples"),
    )


def read_rules(source: str | Path | Mapping) -> Rules:
    spec = load_rules(source)
    if "instructions" not in spec or spec.keys() - {
        "instructions",
        "global_rules",
        "options",
        "label_meta",
    }:
        raise ValueError(
            "Expected top-level instructions and options, optional global_rules and label_meta. "
            "Move fields out of any question/intent wrapper and use one option per id."
        )
    raw = spec.get("options")
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError("options: expected at least 2 labels")
    options = []
    names, codes = set(), set()
    for i, item in enumerate(raw):
        opt = _option(item, f"options[{i}]")
        if opt.id in codes:
            raise ValueError(f"options[{i}]: duplicate id {opt.id!r}. Use one option per id")
        if opt.name in names:
            raise ValueError(f"options[{i}]: duplicate name {opt.name!r}")
        names.add(opt.name)
        codes.add(opt.id)
        options.append(opt)
    meta = _label_meta(spec, codes)
    return Rules(_instructions("rules", spec), tuple(options), meta)
