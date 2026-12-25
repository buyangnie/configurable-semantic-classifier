"""Resumable, append-only batch runner with per-case error isolation."""

import json
from collections.abc import Callable
from pathlib import Path

from semantic_classifier import DecisionError

from .classifier import PlanBResult
from .dataset import TicketCase
from .metrics import summarize
from .reporting import write_category_tables

STAGE1_TOP_LOG = 50


def _check_result(pred: PlanBResult, *, require_shortlist_subset: bool = True) -> None:
    if not pred.stage2_scores or pred.choice_level2 != pred.stage2_scores[0][0]:
        raise RuntimeError("predictor returned inconsistent stage2 scores")
    if not pred.shortlist or not pred.candidates:
        raise RuntimeError("predictor returned an invalid shortlist/candidates relation")
    if require_shortlist_subset and not set(pred.shortlist) <= set(pred.candidates):
        raise RuntimeError("predictor returned an invalid shortlist/candidates relation")
    if not require_shortlist_subset and {item[0] for item in pred.stage2_scores} != set(pred.candidates):
        raise RuntimeError("stage2_scores must cover exactly the final candidates")
    if pred.stage1_ms < 0 or pred.stage2_ms < 0:
        raise RuntimeError("predictor returned negative latency")


def _read_predictions(path: Path, expected: dict[str, TicketCase]) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    content = path.read_text(encoding="utf-8")
    if content and not content.endswith("\n"):
        raise ValueError(f"incomplete last line in checkpoint: {path}")
    for n, line in enumerate(content.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("id") not in expected:
            raise ValueError(f"unexpected case id on checkpoint line {n}")
        case_id = row["id"]
        case = expected[case_id]
        if case_id in done:
            raise ValueError(f"duplicate case id on checkpoint line {n}")
        if row.get("expected_level1") != case.level1 or row.get("expected_level2") != case.level2:
            raise ValueError(f"label mismatch on checkpoint line {n}")
        if row.get("choice_level2") not in case_level2_keys(row):
            raise ValueError(f"invalid choice on checkpoint line {n}")
        done[case_id] = row
    return done


def case_level2_keys(row: dict) -> set[str]:
    scores = row.get("stage2_scores")
    if not isinstance(scores, list) or not scores:
        return set()
    return {item.get("id") for item in scores if isinstance(item, dict)}


def _make_record(case: TicketCase, pred: PlanBResult) -> dict:
    rank = next(
        (i for i, (code, _) in enumerate(pred.stage1_scores, 1) if code == case.level2),
        None,
    )
    return {
        "id": case.id,
        "expected_level1": case.level1,
        "expected_level2": case.level2,
        "choice_level2": pred.choice_level2,
        "choice_level1": pred.choice_level1,
        "stage1_choice": pred.stage1_choice,
        "stage1_expected_rank": rank,
        "stage1_top": [
            {"id": code, "score": score} for code, score in pred.stage1_scores[:STAGE1_TOP_LOG]
        ],
        "shortlist": list(pred.shortlist),
        "candidates": list(pred.candidates),
        "stage2_scores": [
            {"id": code, "score": score} for code, score in pred.stage2_scores
        ],
        "stage1_ms": round(pred.stage1_ms, 3),
        "stage2_ms": round(pred.stage2_ms, 3),
    }


def _write_summary(output_dir: Path, summary: dict) -> None:
    path = output_dir / "summary.json"
    temp = output_dir / "summary.json.tmp"
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_evaluation(
    predict: Callable[[TicketCase], PlanBResult],
    cases: list[TicketCase],
    output_dir: Path,
    manifest: dict,
    *,
    resume: bool = False,
    progress: Callable[[int, int, dict], None] | None = None,
    on_call: Callable[[dict], None] | None = None,
    max_consecutive_errors: int = 20,
    require_shortlist_subset: bool = True,
) -> dict:
    if not cases:
        raise ValueError("expected a nonempty case list")
    if type(max_consecutive_errors) is not int or max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be a positive integer")

    expected = {case.id: case for case in cases}
    if len(expected) != len(cases):
        raise ValueError("case ids must be unique")

    run_file = output_dir / "run.json"
    pred_file = output_dir / "predictions.jsonl"
    err_file = output_dir / "errors.jsonl"

    if resume:
        if not run_file.is_file():
            raise ValueError(f"cannot resume without {run_file}")
        saved_manifest = json.loads(run_file.read_text(encoding="utf-8"))
        if saved_manifest != manifest:
            raise ValueError("Checkpoint manifest mismatch: check rules, model, K and dataset")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError(f"Output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        run_file.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    done = _read_predictions(pred_file, expected)
    fallback_labels = tuple(manifest.get("fallback_labels", ()))

    categories = manifest.get("categories")

    def finish() -> dict:
        ordered = [done[c.id] for c in cases if c.id in done]
        summary = summarize(
            ordered, fallback_labels=fallback_labels, categories=categories
        )
        summary["expected_total"] = len(cases)
        summary["missing"] = len(cases) - len(ordered)
        summary["complete"] = summary["missing"] == 0
        _write_summary(output_dir, summary)
        write_category_tables(output_dir, summary["per_category"])
        return summary

    pending = [c for c in cases if c.id not in done]
    consecutive_errors = 0
    with (
        pred_file.open("a", encoding="utf-8") as pred_stream,
        err_file.open("a", encoding="utf-8") as err_stream,
    ):
        for case in pending:
            try:
                pred = predict(case)
                _check_result(pred, require_shortlist_subset=require_shortlist_subset)
            except DecisionError as exc:
                consecutive_errors += 1
                event = {
                    "id": case.id,
                    "ok": False,
                    "error": str(exc),
                    "model_call_ms": exc.model_call_ms,
                }
                err_stream.write(
                    json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n"
                )
                err_stream.flush()
                if on_call:
                    on_call(event)
                if consecutive_errors >= max_consecutive_errors:
                    finish()
                    raise RuntimeError(
                        f"Aborted after {consecutive_errors} consecutive model failures"
                    ) from exc
                continue

            consecutive_errors = 0
            record = _make_record(case, pred)
            pred_stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            pred_stream.flush()
            done[case.id] = record
            if on_call:
                on_call(
                    {
                        "id": case.id,
                        "ok": True,
                        "stage1_ms": record["stage1_ms"],
                        "stage2_ms": record["stage2_ms"],
                    }
                )
            if progress:
                progress(len(done), len(cases), record)

    return finish()
