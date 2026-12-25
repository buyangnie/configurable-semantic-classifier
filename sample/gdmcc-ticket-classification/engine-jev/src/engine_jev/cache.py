"""Resumable Stage 1 score cache for offline K sweeps and cheap Stage 2 reruns."""

import json
import math
from collections.abc import Callable
from pathlib import Path

from semantic_classifier import DecisionError

from .classifier import Stage1Result
from .dataset import TicketCase


def _read_records(path: Path, labels: set[str]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    if not path.exists():
        return records
    content = path.read_text(encoding="utf-8")
    if content and not content.endswith("\n"):
        raise ValueError(f"incomplete last line in stage1 cache: {path}")
    for n, line in enumerate(content.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError(f"invalid stage1 cache row on line {n}")
        case_id = row["id"]
        if case_id in records:
            raise ValueError(f"duplicate id in stage1 cache on line {n}")
        scores = row.get("scores")
        if not isinstance(scores, list) or len(scores) != len(labels):
            raise ValueError(f"unexpected stage1 score count on line {n}")
        codes = []
        values = []
        for item in scores:
            if (
                not isinstance(item, list)
                or len(item) != 2
                or not isinstance(item[0], str)
                or type(item[1]) not in (int, float)
                or not 0 <= item[1] <= 1
            ):
                raise ValueError(f"invalid score entry on line {n}")
            codes.append(item[0])
            values.append(item[1])
        if set(codes) != labels or not math.isclose(sum(values), 1.0, abs_tol=3e-5):
            raise ValueError(f"stage1 distribution invalid on line {n}")
        records[case_id] = row
    return records


def run_stage1_cache(
    predict: Callable[[TicketCase], Stage1Result],
    cases: list[TicketCase],
    cache_dir: Path,
    manifest: dict,
    *,
    resume: bool = False,
    on_call: Callable[[dict], None] | None = None,
    progress: Callable[[int, int], None] | None = None,
    max_consecutive_errors: int = 20,
) -> dict:
    expected = {case.id: case for case in cases}
    if not expected or len(expected) != len(cases):
        raise ValueError("expected a nonempty list of cases with unique ids")
    if type(max_consecutive_errors) is not int or max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be a positive integer")
    labels = set(manifest["labels"])

    meta_file = cache_dir / "stage1.json"
    data_file = cache_dir / "stage1.jsonl"
    err_file = cache_dir / "errors.jsonl"
    if resume:
        if not meta_file.is_file():
            raise ValueError(f"cannot resume without {meta_file}")
        if json.loads(meta_file.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Stage1 cache manifest mismatch: rerun without --resume")
    else:
        if cache_dir.exists() and any(cache_dir.iterdir()):
            raise ValueError(f"Output directory is not empty: {cache_dir}")
        cache_dir.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    done = _read_records(data_file, labels)
    for case_id, row in done.items():
        if case_id not in expected:
            raise ValueError(f"cached id {case_id} is outside the selected cases")
        if row.get("expected_level2") != expected[case_id].level2:
            raise ValueError(f"cached label mismatch for {case_id}")

    consecutive_errors = 0
    with (
        data_file.open("a", encoding="utf-8") as out,
        err_file.open("a", encoding="utf-8") as err_out,
    ):
        for case in cases:
            if case.id in done:
                continue
            try:
                result = predict(case)
                values = [score for _, score in result.scores]
                if (
                    {code for code, _ in result.scores} != labels
                    or not math.isclose(sum(values), 1.0, abs_tol=3e-5)
                ):
                    raise DecisionError("Stage1 predictor returned an invalid distribution")
            except DecisionError as exc:
                consecutive_errors += 1
                event = {
                    "id": case.id,
                    "ok": False,
                    "error": str(exc),
                    "model_call_ms": exc.model_call_ms,
                }
                err_out.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                err_out.flush()
                if on_call:
                    on_call(event)
                if consecutive_errors >= max_consecutive_errors:
                    break
                continue

            consecutive_errors = 0
            row = {
                "id": case.id,
                "expected_level2": case.level2,
                "scores": [[code, score] for code, score in result.scores],
                "model_call_ms": round(result.model_call_ms, 3),
            }
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            out.flush()
            done[case.id] = row
            if on_call:
                on_call(
                    {"id": case.id, "ok": True, "model_call_ms": row["model_call_ms"]}
                )
            if progress:
                progress(len(done), len(cases))

    missing = len(cases) - len(done)
    return {
        "cached": len(done),
        "expected_total": len(cases),
        "missing": missing,
        "complete": missing == 0,
    }


def load_stage1_cache(
    cache_dir: Path,
    *,
    expected_stage1_signature: str,
    expected_dataset_sha256: str,
) -> dict[str, Stage1Result]:
    meta = json.loads((cache_dir / "stage1.json").read_text(encoding="utf-8"))
    if meta.get("stage1_signature") != expected_stage1_signature:
        raise ValueError("Stage1 cache was built with different stage1 rules; rebuild the cache")
    if meta.get("dataset_sha256") != expected_dataset_sha256:
        raise ValueError("Stage1 cache was built from a different dataset file")
    labels = set(meta["labels"])
    records = _read_records(cache_dir / "stage1.jsonl", labels)
    result = {}
    for case_id, row in records.items():
        scores = tuple((code, float(value)) for code, value in row["scores"])
        result[case_id] = Stage1Result(
            choice=scores[0][0],
            scores=scores,
            model_call_ms=float(row["model_call_ms"]),
        )
    return result


def sweep_shortlist_recall(cache_dir: Path, ks: list[int]) -> dict:
    meta = json.loads((cache_dir / "stage1.json").read_text(encoding="utf-8"))
    records = _read_records(cache_dir / "stage1.jsonl", set(meta["labels"]))
    if not records:
        raise ValueError("stage1 cache has no completed records")
    rows = []
    for k in sorted(set(ks)):
        if type(k) is not int or k < 1 or k > len(meta["labels"]):
            raise ValueError(f"invalid K for sweep: {k}")
        hits = sum(
            row["expected_level2"] in [code for code, _ in row["scores"][:k]]
            for row in records.values()
        )
        rows.append({"k": k, "hits": hits, "recall": hits / len(records)})
    top1_hits = sum(
        row["scores"][0][0] == row["expected_level2"] for row in records.values()
    )
    return {
        "total": len(records),
        "stage1_top1": top1_hits / len(records),
        "recall_by_k": rows,
    }
