"""Derive in-memory stage rule dictionaries from one maintained rules.json."""

from collections.abc import Mapping, Sequence
from copy import deepcopy

_STAGE_FIELDS = {"definition", "include", "exclude", "samples"}


def core_rules(source: Mapping) -> dict:
    """Adapt archived ticket rules without rewriting the frozen JSON files."""
    if "intent" not in source:
        return dict(source)
    if source.keys() - {"intent", "label_meta"} or not isinstance(source["intent"], Mapping):
        raise ValueError("Expected ticket intent and optional label_meta")
    return {**source["intent"], "label_meta": source.get("label_meta", {})}


def validate_stage1_fields(fields: Sequence[str]) -> tuple[str, ...]:
    result = tuple(dict.fromkeys(fields))
    if not result or "definition" not in result or set(result) - _STAGE_FIELDS:
        raise ValueError(
            "stage1 fields must include definition and only use definition/include/exclude/samples"
        )
    return result


def label_levels(rules: Mapping) -> dict[str, str]:
    intent = rules.get("intent", {})
    meta = rules.get("label_meta", {})
    levels: dict[str, str] = {}
    for option in intent.get("options", []):
        code = option["id"]
        value = meta.get(code)
        if not isinstance(value, dict) or not isinstance(value.get("level1"), str):
            raise ValueError(f"label_meta.{code} must provide a string level1")
        if not value["level1"].strip():
            raise ValueError(f"label_meta.{code}.level1 cannot be empty")
        previous = levels.get(code)
        if previous is not None and previous != value["level1"]:
            raise ValueError(f"conflicting level1 mapping for {code}")
        levels[code] = value["level1"]
    return levels


def fallback_codes(rules: Mapping) -> tuple[str, ...]:
    meta = rules.get("label_meta", {})
    seen: list[str] = []
    for option in rules["intent"]["options"]:
        code = option["id"]
        if meta.get(code, {}).get("type") == "fallback" and code not in seen:
            seen.append(code)
    return tuple(seen)


def _base_intent(rules: Mapping) -> dict:
    source = rules["intent"]
    intent = {"instructions": source["instructions"]}
    if "global_rules" in source:
        intent["global_rules"] = deepcopy(source["global_rules"])
    return intent


def build_stage1_rules(rules: Mapping, fields: Sequence[str]) -> dict:
    selected_fields = validate_stage1_fields(fields)
    options = []
    for option in rules["intent"]["options"]:
        compact = {
            "id": option["id"],
            "name": option["name"],
            "definition": option["definition"],
        }
        for field in selected_fields:
            if field != "definition" and field in option:
                compact[field] = deepcopy(option[field])
        options.append(compact)
    intent = _base_intent(rules)
    intent["options"] = options
    return {"intent": intent}


def validate_stage2_fields(fields: Sequence[str] | None) -> tuple[str, ...] | None:
    if fields is None:
        return None
    result = tuple(dict.fromkeys(fields))
    if not result or "definition" not in result or set(result) - _STAGE_FIELDS:
        raise ValueError(
            "stage2 fields must include definition and only use definition/include/exclude/samples"
        )
    return result


def build_stage2_rules(
    rules: Mapping,
    candidate_codes: Sequence[str],
    *,
    instructions: str | None = None,
    preserve_order: bool = False,
    fields: Sequence[str] | None = None,
) -> dict:
    selected_fields = validate_stage2_fields(fields)
    wanted = set(candidate_codes)
    if preserve_order:
        ordered_ids = list(dict.fromkeys(code for code in candidate_codes if code in wanted))
        by_id = {o["id"]: o for o in rules["intent"]["options"]}
        selected = [deepcopy(by_id[code]) for code in ordered_ids if code in by_id]
    else:
        selected = [
            deepcopy(option)
            for option in rules["intent"]["options"]
            if option["id"] in wanted
        ]
    if selected_fields is not None:
        allowed = {"id", "name", *selected_fields}
        for opt in selected:
            for key in list(opt):
                if key not in allowed:
                    del opt[key]
    codes = {option["id"] for option in selected}
    if len(selected) < 2 or len(codes) < 2:
        raise ValueError("stage2 subset needs at least two options and two output codes")
    intent = _base_intent(rules)
    if instructions is not None:
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError("stage2 instructions must be a nonempty string")
        intent["instructions"] = instructions
    intent["options"] = selected
    return {"intent": intent}
