"""Load test tickets from ticket-data-clean-labeled.xlsx and taxonomy from engine-llm."""

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from engine_llm.rules import load_rules
from openpyxl import load_workbook

MODULE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = MODULE_ROOT.parent

LABEL_HEADERS = ("一级分类", "二级分类")


@dataclass(frozen=True)
class ProjectPaths:
    excel_path: Path = PROJECT_ROOT / "data" / "ticket-data-clean-labeled.xlsx"
    test_jsonl_path: Path = PROJECT_ROOT / "data" / "dataset" / "test.jsonl"
    rules_path: Path = PROJECT_ROOT / "engine-llm" / "config" / "rules.json"
    models_path: Path = PROJECT_ROOT / "engine-llm" / "config" / "models.json"


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def load_test_inputs(test_jsonl_path: Path) -> dict[str, dict]:
    cases: dict[str, dict] = {}
    with Path(test_jsonl_path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            cid = row.get("id")
            if not isinstance(cid, str) or not cid:
                raise ValueError("test.jsonl contains a row without id")
            cases[cid] = {
                "title": str(row["input"]["title"]),
                "description": str(row["input"]["description"]),
            }
    return cases


def load_tickets(
    excel_path: Path, test_jsonl_path: Path
) -> list[dict]:
    """Return tickets in Excel row order filtered to the test split."""
    test_inputs = load_test_inputs(test_jsonl_path)
    wb = load_workbook(excel_path, read_only=True, data_only=True)
    try:
        ws = wb.active
        rows = ws.iter_rows(values_only=True)
        headers = [_cell_text(h).strip() for h in next(rows)]
        tickets: list[dict] = []
        seen: set[str] = set()
        for values in rows:
            row_map = {headers[i]: _cell_text(v) for i, v in enumerate(values) if i < len(headers)}
            cid = row_map.get("工单号", "")
            if cid not in test_inputs or cid in seen:
                continue
            seen.add(cid)
            fields = {k: v for k, v in row_map.items() if k not in LABEL_HEADERS}
            tickets.append(
                {
                    "id": cid,
                    "ai_level1": row_map.get("一级分类", ""),
                    "ai_level2": row_map.get("二级分类", ""),
                    "title": row_map.get("标题", ""),
                    "description": row_map.get("工单描述", ""),
                    "model_title": test_inputs[cid]["title"],
                    "model_description": test_inputs[cid]["description"],
                    "fields": fields,
                }
            )
    finally:
        wb.close()

    missing = set(test_inputs) - {t["id"] for t in tickets}
    if missing:
        sample = sorted(missing)[:5]
        raise ValueError(f"{len(missing)} test IDs not found in {excel_path.name}, e.g. {sample}")
    return tickets


def load_taxonomy(rules_path: Path) -> dict:
    rules = load_rules(rules_path)
    tree: dict[str, list[str]] = {}
    for label in rules.labels:
        level1 = rules.level_map[label]
        tree.setdefault(level1, []).append(label)
    return {
        "level1_list": list(tree.keys()),
        "tree": tree,
        "level2_labels": list(rules.labels),
        "level_map": {label: rules.level_map[label] for label in rules.labels},
    }
