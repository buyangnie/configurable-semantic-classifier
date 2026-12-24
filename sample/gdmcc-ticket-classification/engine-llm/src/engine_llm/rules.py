"""Load and validate self-contained rules.json without reading YAML."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import load_json


@dataclass(frozen=True, slots=True)
class Rules:
    instructions: str
    global_rules: tuple[dict[str, Any], ...]
    options: tuple[dict[str, Any], ...]
    labels: tuple[str, ...]
    level_map: dict[str, str]
    label_types: dict[str, str]
    fallbacks: tuple[str, ...]
    redirect_label: str


def _string_list(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) or not v.strip() for v in value):
        raise ValueError(f"{field} must be a list of nonempty strings")
    return list(value)


def load_rules(source: str | Path | dict) -> Rules:
    doc = source if isinstance(source, dict) else load_json(source)
    intent = doc.get("intent")
    if not isinstance(intent, dict):
        raise ValueError("rules.intent must be an object")
    instructions = intent.get("instructions")
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("rules.intent.instructions must be a nonempty string")

    raw_global = intent.get("global_rules", [])
    if not isinstance(raw_global, list):
        raise ValueError("rules.intent.global_rules must be a list")
    global_rules: list[dict] = []
    seen_rule_ids: set[str] = set()
    for i, item in enumerate(raw_global):
        field = f"global_rules[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{field} must be an object")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{field}.text must be a nonempty string")
        normalized: dict[str, Any] = {"text": text}
        if "id" in item:
            rid = item["id"]
            if not isinstance(rid, str) or not rid.strip() or rid in seen_rule_ids:
                raise ValueError(f"{field}.id missing or duplicate: {rid!r}")
            seen_rule_ids.add(rid)
            normalized["id"] = rid
        if "title" in item:
            if not isinstance(item["title"], str) or not item["title"].strip():
                raise ValueError(f"{field}.title must be a nonempty string")
            normalized["title"] = item["title"]
        if "examples" in item:
            normalized["examples"] = _string_list(item["examples"], f"{field}.examples")
        global_rules.append(normalized)

    raw_options = intent.get("options")
    if not isinstance(raw_options, list) or not raw_options:
        raise ValueError("rules.intent.options must be a nonempty list")
    label_meta = doc.get("label_meta")
    if not isinstance(label_meta, dict):
        raise ValueError("rules.label_meta must be an object")

    options: list[dict] = []
    labels: list[str] = []
    ids: set[str] = set()
    level_map: dict[str, str] = {}
    label_types: dict[str, str] = {}
    used_meta_keys: set[str] = set()
    for i, item in enumerate(raw_options):
        field = f"intent.options[{i}]"
        if not isinstance(item, dict):
            raise ValueError(f"{field} must be an object")
        option_id = item.get("id")
        name = item.get("name")
        if not isinstance(option_id, str) or not option_id.strip():
            raise ValueError(f"{field}.id must be a nonempty string")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{field}.name must be a nonempty string")
        if option_id in ids or name in labels:
            raise ValueError(f"{field}: duplicate option id/name {name!r}")
        definition = item.get("definition")
        if not isinstance(definition, str) or not definition.strip():
            raise ValueError(f"{field}.definition must be a nonempty string")
        option = {
            "id": option_id,
            "name": name,
            "definition": definition,
            "include": _string_list(item.get("include", []), f"{field}.include"),
            "exclude": _string_list(item.get("exclude", []), f"{field}.exclude"),
            "samples": _string_list(item.get("samples", []), f"{field}.samples"),
        }
        meta_key = name if name in label_meta else option_id
        meta = label_meta.get(meta_key)
        if not isinstance(meta, dict):
            raise ValueError(f"{field}: missing label_meta entry for {name!r}")
        used_meta_keys.add(meta_key)
        level1 = meta.get("level1")
        label_type = meta.get("type", "specific")
        if not isinstance(level1, str) or not level1.strip():
            raise ValueError(f"label_meta[{name}].level1 must be a nonempty string")
        if not isinstance(label_type, str) or not label_type.strip():
            raise ValueError(f"label_meta[{name}].type must be a nonempty string")
        ids.add(option_id)
        labels.append(name)
        level_map[name] = level1
        label_types[name] = label_type
        options.append(option)

    known = set(labels)
    unknown_meta = set(label_meta) - used_meta_keys
    if unknown_meta:
        raise ValueError(f"label_meta contains keys absent from options: {sorted(unknown_meta)[:5]}")

    redirect_label = doc.get("redirect_label", "redirect_to_human")
    if not isinstance(redirect_label, str) or not redirect_label.strip():
        raise ValueError("redirect_label must be a nonempty string")
    if redirect_label in known or "redirect_to_human" in known:
        raise ValueError("redirect_to_human is reserved and cannot be a classification option")

    fallbacks = tuple(label for label in labels if label_types[label] == "fallback")
    if not fallbacks and "others" in known:
        fallbacks = ("others",)

    return Rules(
        instructions=instructions,
        global_rules=tuple(global_rules),
        options=tuple(options),
        labels=tuple(labels),
        level_map=level_map,
        label_types=label_types,
        fallbacks=fallbacks,
        redirect_label=redirect_label,
    )
