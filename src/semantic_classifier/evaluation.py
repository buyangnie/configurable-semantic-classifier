"""Read evaluation inputs without giving expected labels to the model."""

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .classifier import Classifier
from .client import DecisionError
from .config import unique_keys
from .prediction import Prediction
from .timing import CallTimings


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    text: str
    expected: str


def read_cases(path: Path) -> Iterator[Case]:
    if path.suffix.lower() != ".jsonl":
        raise ValueError("Expected .jsonl input")
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            data = json.loads(line, object_pairs_hook=unique_keys)
            if not isinstance(data, dict) or not all(
                isinstance(data.get(k), str) and data[k].strip() for k in ("id", "text", "expected")
            ):
                raise ValueError(f"line {n}: id, text and expected must be nonempty strings")
            if "history" in data:
                raise ValueError(
                    f"line {n}: history is not supported; concatenate context into text"
                )
            yield Case(data["id"], data["text"], data["expected"])


def _record_hits(hits: dict[int, int], case: Case, result: Prediction) -> None:
    for k in hits:
        hits[k] += case.expected in result.ranking[:k]


def _resume(
    output: Path,
    cases: list[Case],
    run_id: str,
    classifier: Classifier,
    timings: CallTimings,
    hits: dict[int, int],
) -> int:
    labels = classifier.labels
    known = set(labels)
    count = 0
    with output.open(encoding="utf-8") as existing:
        for n, line in enumerate(existing):
            try:
                item = json.loads(line, object_pairs_hook=unique_keys)
                if (
                    not isinstance(item, dict)
                    or n >= len(cases)
                    or item["run_id"] != run_id
                    or item["id"] != cases[n].id
                    or item["expected"] != cases[n].expected
                    or not line.endswith("\n")
                    or item["label_count"] != len(labels)
                    or (item["probabilities"] is None) != (classifier.backend == "llm")
                ):
                    raise ValueError("mismatch")
                result = Prediction(
                    item["ranking"],
                    item["probabilities"],
                    label_count=item["label_count"],
                    model_call_ms=item.get("model_call_ms"),
                )
                if (
                    item["choice"] != result.choice
                    or len(result.ranking) > classifier.rank_limit
                    or not known.issuperset(result.ranking)
                ):
                    raise ValueError("invalid ranking")
                if result.probabilities is not None and result.ranking != tuple(
                    sorted(labels, key=result.probabilities.__getitem__, reverse=True)
                ):
                    raise ValueError("invalid tie order")
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid checkpoint on line {n + 1}") from exc
            timings.add(cases[n].id, result.model_call_ms)
            _record_hits(hits, cases[n], result)
            count += 1
    return count


def evaluate(
    classifier: Classifier,
    source: Path,
    output: Path,
    *,
    resume: bool = False,
    top_ks: tuple[int, ...] = (),
    progress: Callable[[int, int], None] | None = None,
    on_call: Callable[[dict], None] | None = None,
) -> dict:
    """Persist successes. Emit timings only for requests attempted by this invocation."""
    if any(type(k) is not int or k < 1 for k in top_ks):
        raise ValueError("top_ks must contain positive integers")
    hits = dict.fromkeys((1, 3, *top_ks), 0)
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
    start = 0
    if resume and output.exists():
        start = _resume(output, cases, run_id, classifier, timings, hits)
    with output.open("a" if resume else "x", encoding="utf-8") as dest:
        for index, case in enumerate(cases[start:], start + 1):
            try:
                result = classifier.classify(case.text)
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
            _record_hits(hits, case, result)
            if progress:
                progress(index, len(cases))
    return {
        "total": len(cases),
        "correct": hits[1],
        "accuracy": hits[1] / len(cases),
        **{f"top{k}": total / len(cases) for k, total in hits.items()},
        "latency": timings.summary(),
    }
