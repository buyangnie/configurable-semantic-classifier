"""Read/write measurements without storing ticket text, prompts, or credentials."""

import csv
import hashlib
import json
import math
from pathlib import Path

from semantic_classifier.config import unique_keys
from semantic_classifier.evaluation import read_cases

from .metrics import development

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OPENROUTER_PROFILES = {
    "qwen36": "openrouter",
    "qwen35": "openrouter-qwen35",
    "qwen36-none": "openrouter-qwen36-none",
    "qwen35-tuned": "openrouter-qwen35",
    "qwen36-tuned": "openrouter-qwen36-none",
}
MODELS = ("d3", "jev", "qwen4-base", "qwen4", *OPENROUTER_PROFILES)
SPLITS = ("uat", "checks")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def labels() -> tuple[str, ...]:
    with (DATA / "intents.csv").open(encoding="utf-8-sig") as f:
        codes = tuple(row["意图编码"] for row in csv.DictReader(f) if row["绑定识别提示词"] == "是")
    if len(codes) != 91 or len(set(codes)) != 91:
        raise ValueError("Expected 91 distinct active business codes")
    return codes


def dataset(split: str, limit: int | None = None):
    if split not in (*SPLITS, "dev") or (
        limit is not None and (type(limit) is not int or limit < 1)
    ):
        raise ValueError("Invalid dataset selection")
    source = "uat" if split == "dev" else split
    cases = [c for c in read_cases(DATA / f"{source}.jsonl") if split != "dev" or development(c)][
        :limit
    ]
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Dataset must contain unique ids")
    if {c.expected for c in cases} - set(labels()):
        raise ValueError("Unknown expected business code")
    return cases


def data_id(cases) -> str:
    return digest([(c.id, c.text, c.expected) for c in cases])


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def check_row(row, expected, codes, manifest):
    if not isinstance(row, dict) or row["run_id"] != digest(manifest):
        raise ValueError("Unrelated prediction")
    if row["expected"] != expected[row["id"]]:
        raise ValueError("Mismatched reference label")
    if (
        type(row["start_ns"]) is not int
        or type(row["end_ns"]) is not int
        or row["end_ns"] < row["start_ns"]
        or not isinstance(row["session"], str)
        or not row["session"]
    ):
        raise ValueError("Invalid request timing")
    if (
        type(row["ok"]) is not bool
        or not isinstance(row["calls"], list)
        or not 1 <= len(row["calls"]) <= 1 + manifest["max_retries"]
        or row["calls"][-1]["ok"] != row["ok"]
        or any(c["ok"] for c in row["calls"][:-1])
    ):
        raise ValueError("Invalid call history")
    for call in row["calls"]:
        if type(call["ok"]) is not bool or (
            call["model"] is not None and not isinstance(call["model"], str)
        ):
            raise ValueError("Invalid response metadata")
        if type(call["ms"]) not in (int, float) or not math.isfinite(call["ms"]) or call["ms"] < 0:
            raise ValueError("Invalid latency")
        if "provider" in call and not isinstance(call["provider"], str):
            raise ValueError("Invalid inference provider")
        if "cost" in call:
            cost = call["cost"]
            if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
                raise ValueError("Invalid cost")
        for field in ("input_tokens", "output_tokens", "reasoning_tokens"):
            n = call.get(field) if field == "reasoning_tokens" else call[field]
            if n is not None and (type(n) is not int or n < 0):
                raise ValueError("Invalid token count")
    if round(sum(c["ms"] for c in row["calls"]), 3) != row["model_call_ms"]:
        raise ValueError("Inconsistent model time")
    if row["ok"]:
        if row["label_count"] != len(codes):
            raise ValueError("Inconsistent class count")
        rankings = [row["ranking"]]
        if manifest["priority"]:
            rankings.append(row["main_ranking"])
        for ranking in rankings:
            if (
                not isinstance(ranking, list)
                or not 1 <= len(ranking) <= 10
                or len(set(ranking)) != len(ranking)
                or set(ranking) - codes
            ):
                raise ValueError("Invalid ranking")
        if row["choice"] != row["ranking"][0]:
            raise ValueError("Inconsistent choice")


def load_records(directory: Path, manifest: dict, cases) -> list[dict]:
    """Validate all lines. A later attempt may replace a failure, never a success."""
    expected = {c.id: c.expected for c in cases}
    codes = set(labels())
    if manifest["dataset"] != data_id(cases) or manifest["labels"] != digest(labels()):
        raise ValueError(f"{directory}: dataset or taxonomy changed")
    rows = []
    done = set()
    path = directory / "predictions.jsonl"
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_keys)
                check_row(row, expected, codes, manifest)
                if not line.endswith("\n") or row["id"] in done:
                    raise ValueError("Duplicate or truncated prediction")
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid checkpoint ({exc})") from exc
            if row["ok"]:
                done.add(row["id"])
            rows.append(row)
    return rows
