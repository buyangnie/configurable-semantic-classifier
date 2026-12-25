"""Load labeled tickets without exposing labels or metadata to the model."""

import json
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TicketCase:
    id: str
    title: str
    description: str
    level1: str
    level2: str

    @property
    def text(self) -> str:
        return format_ticket_text(self.title, self.description)


def format_ticket_text(title: str, description: str) -> str:
    if not isinstance(title, str) or not isinstance(description, str):
        raise ValueError("ticket title and description must be strings")
    if not (title.strip() or description.strip()):
        raise ValueError("ticket title and description cannot both be empty")
    return f"工单标题：{title}\n工单描述：{description}"


def load_cases(
    dataset_dir: Path,
    split: str = "test",
    *,
    label_levels: Mapping[str, str] | None = None,
) -> list[TicketCase]:
    if not isinstance(split, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", split):
        raise ValueError("invalid dataset split name")
    path = Path(dataset_dir) / f"{split}.jsonl"
    cases: list[TicketCase] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {n}: expected a JSON object")
            case_id = row.get("id")
            inp = row.get("input")
            label = row.get("label")
            if not isinstance(case_id, str) or not case_id.strip() or case_id in seen_ids:
                raise ValueError(f"line {n}: missing or duplicate case id")
            if not isinstance(inp, dict) or not isinstance(label, dict):
                raise ValueError(f"line {n}: input and label objects are required")
            title = inp.get("title")
            desc = inp.get("description")
            level1 = label.get("level1")
            level2 = label.get("level2")
            if not all(isinstance(v, str) for v in (title, desc, level1, level2)):
                raise ValueError(f"line {n}: title, description, level1 and level2 must be strings")
            if not level2.strip() or not level1.strip():
                raise ValueError(f"line {n}: level1 and level2 must be nonempty")
            if label_levels is not None:
                if level2 not in label_levels:
                    raise ValueError(f"case {case_id}: unknown level2 label {level2}")
                if label_levels[level2] != level1:
                    raise ValueError(f"case {case_id}: level1 does not match spec mapping")
            format_ticket_text(title, desc)
            seen_ids.add(case_id)
            cases.append(TicketCase(case_id, title, desc, level1, level2))
    if not cases:
        raise ValueError(f"empty dataset file: {path}")
    return cases


def select_cases(cases: list[TicketCase], limit: int | None, seed: int = 42) -> list[TicketCase]:
    if limit is None:
        return list(cases)
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    if limit >= len(cases):
        return list(cases)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(cases)), limit))
    return [cases[i] for i in indices]


def read_ids_file(path: str | Path) -> list[str]:
    ids: list[str] = []
    text = Path(path).read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError(f"ids file is empty: {path}")
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError(f"ids JSON array expected in {path}")
        for item in parsed:
            value = item.get("id") if isinstance(item, dict) else item
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"invalid id entry in {path}: {item!r}")
            ids.append(value)
        return list(dict.fromkeys(ids))
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{"):
            row = json.loads(line)
            value = row.get("id") if isinstance(row, dict) else None
        else:
            value = line
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"invalid id entry in {path}: {line!r}")
        ids.append(value)
    result = list(dict.fromkeys(ids))
    if not result:
        raise ValueError(f"no case ids found in {path}")
    return result


def select_cases_by_ids(cases: list[TicketCase], ids: list[str]) -> list[TicketCase]:
    wanted = set(ids)
    selected = [case for case in cases if case.id in wanted]
    found = {case.id for case in selected}
    missing = [case_id for case_id in ids if case_id not in found]
    if missing:
        raise ValueError(f"{len(missing)} ids not found in split (first: {missing[0]})")
    if not selected:
        raise ValueError("selected case set is empty")
    return selected
