"""Read evaluation inputs without giving expected labels to the model."""

import hashlib
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from .classifier import Classifier, Message, validate_history
from .client import DecisionError
from .timing import CallTimings


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    text: str
    history: tuple[str, ...] | tuple[Message, ...]
    expected: str


def _xlsx_cases(path: Path) -> Iterator[Case]:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ValueError("Install the xlsx extra to evaluate Excel files") from exc

    try:
        book = load_workbook(path, read_only=True, data_only=True)
    except BadZipFile as exc:
        raise ValueError("Expected a readable XLSX file") from exc
    try:
        for title, prefix in (("单轮", "S"), ("多轮", "M")):
            if title not in book.sheetnames:
                continue
            rows = book[title].iter_rows(max_col=2, values_only=True)
            if next(rows, None) != ("语料", "预期意图"):
                raise ValueError(f"{title}: expected headers 语料 and 预期意图")
            previous = []
            for number, (text, expected) in enumerate(rows, 2):
                key = f"{prefix}{number}"
                if text is None or not str(text).strip():
                    if expected is not None:
                        raise ValueError(f"{key}: missing input text")
                    previous.clear()
                    continue
                text = str(text)
                if expected is not None and str(expected).strip():
                    yield Case(key, text, tuple(previous), str(expected).strip())
                if prefix == "M":
                    previous.append(text)
    finally:
        book.close()


def read_cases(path: Path) -> Iterator[Case]:
    if path.suffix.lower() == ".xlsx":
        yield from _xlsx_cases(path)
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            for n, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                data = json.loads(line)
                if not isinstance(data, dict) or not all(
                    isinstance(data.get(k), str) and data[k].strip()
                    for k in ("id", "text", "expected")
                ):
                    raise ValueError(f"line {n}: id, text and expected must be nonempty strings")
                history = data.get("history", [])
                try:
                    validate_history(history)
                except ValueError as exc:
                    raise ValueError(f"line {n}: {exc}") from exc
                yield Case(data["id"], data["text"], tuple(history), data["expected"])
    else:
        raise ValueError("Expected .xlsx or .jsonl input")


def _resume(
    output: Path, cases: list[Case], run_id: str, labels: set[str], timings: CallTimings
) -> tuple[int, int, int]:
    start = hits = top3 = 0
    with output.open(encoding="utf-8") as existing:
        for n, line in enumerate(existing):
            try:
                item = json.loads(line)
                if (
                    n >= len(cases)
                    or item["run_id"] != run_id
                    or item["id"] != cases[n].id
                    or item["expected"] != cases[n].expected
                ):
                    raise ValueError("Checkpoint mismatch: check provider, rules and input")
                codes = [entry["id"] for entry in item["scores"]]
                scores = [entry["score"] for entry in item["scores"]]
                if (
                    not line.endswith("\n")
                    or set(codes) != labels
                    or len(codes) != len(labels)
                    or codes[0] != item["choice"]
                    or scores != sorted(scores, reverse=True)
                    or any(type(s) not in (int, float) or not 0 <= s <= 1 for s in scores)
                    or not math.isclose(sum(scores), 1, abs_tol=3e-5)
                ):
                    raise ValueError(f"Invalid checkpoint scores on line {n + 1}")
            except (TypeError, KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid checkpoint on line {n + 1}") from exc
            timings.add(cases[n].id, item.get("model_call_ms"))
            hits += codes[0] == cases[n].expected
            top3 += cases[n].expected in codes[:3]
            start += 1
    return start, hits, top3


def evaluate(
    classifier: Classifier,
    source: Path,
    output: Path,
    *,
    resume: bool = False,
    progress: Callable[[int, int], None] | None = None,
    on_call: Callable[[dict], None] | None = None,
) -> dict:
    """Persist successes. Emit timings only for requests attempted by this invocation."""
    cases = list(read_cases(source))
    if not cases or len({c.id for c in cases}) != len(cases):
        raise ValueError("Expected a nonempty dataset with unique ids")
    labels = set(classifier.labels)
    for case in cases:
        if case.expected not in labels:
            raise ValueError(f"Unknown expected label for case {case.id}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    run_id = f"{classifier.signature}:{digest}"
    output.parent.mkdir(parents=True, exist_ok=True)
    timings = CallTimings()
    start = hits = top3 = 0
    if resume and output.exists():
        start, hits, top3 = _resume(output, cases, run_id, labels, timings)
    with output.open("a" if resume else "x", encoding="utf-8") as dest:
        for index, case in enumerate(cases[start:], start + 1):
            try:
                result = classifier.classify(case.text, history=case.history)
            except DecisionError as exc:
                if on_call and exc.model_call_ms is not None:
                    on_call({"id": case.id, "ok": False, "model_call_ms": exc.model_call_ms})
                raise
            record = {
                "run_id": run_id,
                "id": case.id,
                "expected": case.expected,
                **result.to_dict(),
            }
            dest.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            dest.flush()
            timings.add(case.id, result.model_call_ms)
            if on_call:
                on_call({"id": case.id, "ok": True, "model_call_ms": result.model_call_ms})
            hits += result.choice == case.expected
            top3 += any(s.id == case.expected for s in result.scores[:3])
            if progress:
                progress(index, len(cases))
    return {
        "total": len(cases),
        "correct": hits,
        "accuracy": hits / len(cases),
        "top3": top3 / len(cases),
        "latency": timings.summary(),
    }
