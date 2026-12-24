"""Dataset loading and sampling; only title and description ever reach prompt builders."""

import hashlib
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


def format_ticket_text(title: str, description: str) -> str:
    if not isinstance(title, str) or not isinstance(description, str):
        raise ValueError("ticket title and description must be strings")
    if not (title.strip() or description.strip()):
        raise ValueError("ticket title and description cannot both be empty")
    return f"工单标题：{title}\n工单描述：{description}"


def load_cases(
    dataset_dir: str | Path,
    split: str = "test",
    *,
    label_levels: Mapping[str, str] | None = None,
) -> list[TicketCase]:
    if not isinstance(split, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", split):
        raise ValueError(f"invalid dataset split name: {split!r}")
    path = Path(dataset_dir) / f"{split}.jsonl"
    cases: list[TicketCase] = []
    seen_ids: set[str] = set()
    try:
        stream = path.open(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"Cannot read dataset file {path}: {exc}") from exc
    with stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: invalid JSON: {exc}") from exc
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
            if label_levels is not None:
                if level2 not in label_levels:
                    raise ValueError(f"case {case_id}: unknown level2 label {level2!r}")
                if label_levels[level2] != level1:
                    raise ValueError(f"case {case_id}: level1 does not match rules mapping")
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


def load_id_list(path: str | Path) -> list[str]:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"Cannot read ids file {p}: {exc}") from exc
    ids: list[str] = []
    for n, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{n}: invalid JSON line: {exc}") from exc
            if not isinstance(obj, dict) or not isinstance(obj.get("id"), str) or not obj["id"].strip():
                raise ValueError(f"{p}:{n}: expected a JSON object with a nonempty string id")
            ids.append(obj["id"])
        else:
            ids.append(stripped)
    if not ids:
        raise ValueError(f"ids file is empty: {p}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"ids file contains duplicate IDs: {p}")
    return ids


def select_by_ids(cases: list[TicketCase], ids: list[str]) -> list[TicketCase]:
    wanted = set(ids)
    known = {c.id for c in cases}
    missing = sorted(wanted - known)
    if missing:
        raise ValueError(
            f"ids file specifies {len(missing)} ID(s) absent from dataset split: {missing[:5]}"
        )
    return [c for c in cases if c.id in wanted]


def cases_fingerprint(cases: list[TicketCase]) -> str:
    payload = json.dumps(
        [[c.id, c.level1, c.level2] for c in cases], ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_bands(spec: str) -> list[tuple[int, int]]:
    bands: list[tuple[int, int]] = []
    for part in spec.split(","):
        piece = part.strip()
        if not piece:
            continue
        try:
            thr_s, q_s = piece.split(":")
            thr, q = int(thr_s), int(q_s)
        except ValueError as exc:
            raise ValueError(f"Invalid band {part!r}; expected threshold:quota") from exc
        if thr < 0 or q < 1:
            raise ValueError(f"Band {part!r} requires threshold >= 0 and quota >= 1")
        bands.append((thr, q))
    if not bands:
        raise ValueError("band spec is empty")
    bands.sort(key=lambda b: -b[0])
    if bands[-1][0] != 0 or len({b[0] for b in bands}) != len(bands):
        raise ValueError("band spec must have unique thresholds and include a 0:quota catch-all")
    return bands


def stratified_quota_select(
    cases: list[TicketCase], band_spec: str, seed: int = 42
) -> tuple[list[TicketCase], dict]:
    """Deterministic per-class quota sampling ordered back into original dataset order."""
    from collections import Counter

    bands = parse_bands(band_spec)
    by_label: dict[str, list[TicketCase]] = {}
    for c in cases:
        by_label.setdefault(c.level2, []).append(c)

    chosen_ids: set[str] = set()
    for label in sorted(by_label):
        group = by_label[label]
        quota = min(len(group), next(q for thr, q in bands if len(group) >= thr))
        picked = list(group)
        random.Random(f"{seed}:{label}").shuffle(picked)
        chosen_ids.update(c.id for c in picked[:quota])

    selected = [c for c in cases if c.id in chosen_ids]
    support = Counter(c.level2 for c in selected)
    meta = {
        "band_spec": band_spec,
        "seed": seed,
        "pool_size": len(cases),
        "selected_count": len(selected),
        "distinct_labels_selected": len(support),
        "eligible_by_min_support": {
            str(t): sum(1 for v in support.values() if v >= t) for t in (1, 3, 5, 10, 20)
        },
    }
    return selected, meta
