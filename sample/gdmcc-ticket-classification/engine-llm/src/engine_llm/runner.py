"""Append-only, resumable batch runner with strict checkpoint verification."""

import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .dataset import TicketCase
from .errors import ModelError, SampleFailureError
from .metrics import build_summary, write_per_category_files

FALLBACK_DEFAULT = ("others",)


def _write_json_atomic(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def _read_jsonl_strict(path: Path) -> list[dict]:
    if not path.exists():
        return []
    content = path.read_text(encoding="utf-8")
    if content and not content.endswith("\n"):
        raise ValueError(f"Incomplete last line (missing newline) in {path}")
    rows = []
    for n, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Blank line {n} in {path}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {n} of {path}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Line {n} of {path} is not a JSON object")
        rows.append(row)
    return rows


def _is_nonneg_number(value: object) -> bool:
    return type(value) in (int, float) and value >= 0


def _validate_row_labels(row: dict, label_map: dict, source: str) -> None:
    choice = row.get("choice_level2")
    if not isinstance(choice, str) or choice not in label_map:
        raise ValueError(f"{source}: invalid choice_level2 {choice!r}")
    if row.get("choice_level1") != label_map[choice]:
        raise ValueError(f"{source}: choice_level1 does not match label_map")
    ranked = row.get("ranked_labels")
    if (
        not isinstance(ranked, list)
        or not ranked
        or len(ranked) > 10
        or ranked[0] != choice
        or any(not isinstance(x, str) or x not in label_map for x in ranked)
    ):
        raise ValueError(f"{source}: invalid ranked_labels list (expected 1..10 ranked v2 labels)")
    if not _is_nonneg_number(row.get("model_call_ms")) or not _is_nonneg_number(row.get("sample_ms")):
        raise ValueError(f"{source}: missing or invalid timing fields")
    attempt_ms = row.get("attempt_ms")
    if not isinstance(attempt_ms, list) or not all(_is_nonneg_number(v) for v in attempt_ms):
        raise ValueError(f"{source}: attempt_ms must be a list of non-negative numbers")


def load_checkpoint(
    run_dir: Path,
    manifest: dict,
    *,
    cases: list[TicketCase] | None = None,
) -> tuple[dict[str, dict], set[str]]:
    label_map = manifest.get("label_map")
    if not isinstance(label_map, dict) or not label_map:
        raise ValueError("run.json is missing a valid label_map")
    expected_by_id = {c.id: c for c in cases} if cases is not None else None
    manifest_ids = manifest.get("case_ids")
    allowed_ids = set(manifest_ids) if isinstance(manifest_ids, list) else None
    if expected_by_id is not None and allowed_ids is not None and set(expected_by_id) != allowed_ids:
        raise ValueError("Dataset selection does not match case_ids stored in run.json")

    done: dict[str, dict] = {}
    for n, row in enumerate(_read_jsonl_strict(run_dir / "predictions.jsonl"), 1):
        source = f"predictions.jsonl line {n}"
        case_id = row.get("id")
        if not isinstance(case_id, str) or (allowed_ids is not None and case_id not in allowed_ids):
            raise ValueError(f"{source}: unexpected case id {case_id!r}")
        if case_id in done:
            raise ValueError(f"{source}: duplicate case id {case_id!r}")
        if expected_by_id is not None:
            case = expected_by_id[case_id]
            if row.get("expected_level1") != case.level1 or row.get("expected_level2") != case.level2:
                raise ValueError(f"{source}: expected labels do not match dataset")
        elif (
            row.get("expected_level2") not in label_map
            or label_map.get(row.get("expected_level2")) != row.get("expected_level1")
        ):
            raise ValueError(f"{source}: expected labels are inconsistent with label_map")
        _validate_row_labels(row, label_map, source)
        done[case_id] = row

    error_ids: set[str] = set()
    for n, row in enumerate(_read_jsonl_strict(run_dir / "errors.jsonl"), 1):
        source = f"errors.jsonl line {n}"
        case_id = row.get("id")
        if not isinstance(case_id, str) or (allowed_ids is not None and case_id not in allowed_ids):
            raise ValueError(f"{source}: unexpected case id {case_id!r}")
        if expected_by_id is not None:
            case = expected_by_id[case_id]
            if row.get("expected_level1") != case.level1 or row.get("expected_level2") != case.level2:
                raise ValueError(f"{source}: expected labels do not match dataset")
        error_ids.add(case_id)
    return done, error_ids


def _make_record(case: TicketCase, pred, level_map: dict[str, str]) -> dict:
    ranked = getattr(pred, "ranked_labels", None)
    if (
        pred.choice_level2 not in level_map
        or pred.choice_level1 != level_map[pred.choice_level2]
        or not isinstance(ranked, list)
        or not ranked
        or ranked[0] != pred.choice_level2
    ):
        raise RuntimeError("predictor returned an inconsistent choice/ranked_labels result")
    attempt_ms = [d["model_call_ms"] for d in pred.attempt_details]
    return {
        "id": case.id,
        "expected_level1": case.level1,
        "expected_level2": case.level2,
        "choice_level2": pred.choice_level2,
        "choice_level1": pred.choice_level1,
        "raw_label": pred.raw_label,
        "ranked_labels": list(pred.ranked_labels),
        "attempts": pred.attempts,
        "model": pred.model,
        "prompt_tokens": pred.prompt_tokens,
        "completion_tokens": pred.completion_tokens,
        "model_call_ms": round(pred.model_call_ms, 3),
        "attempt_ms": [round(v, 3) for v in attempt_ms],
        "sample_ms": round(pred.sample_ms, 3),
        "attempt_details": pred.attempt_details,
    }


def _make_error_event(case: TicketCase, exc: Exception) -> dict:
    if isinstance(exc, SampleFailureError):
        return {
            "id": case.id,
            "ok": False,
            "expected_level1": case.level1,
            "expected_level2": case.level2,
            "error": str(exc),
            "attempts": exc.attempts,
            "attempt_ms": exc.attempt_ms,
            "model_call_ms": exc.model_call_ms,
            "sample_ms": exc.sample_ms,
            "prompt_tokens": exc.prompt_tokens,
            "completion_tokens": exc.completion_tokens,
            "model": exc.response_model,
            "attempt_details": exc.attempt_details,
        }
    call_ms = exc.model_call_ms if isinstance(exc, ModelError) else 0.0
    return {
        "id": case.id,
        "ok": False,
        "expected_level1": case.level1,
        "expected_level2": case.level2,
        "error": str(exc)[:500],
        "attempts": 1,
        "attempt_ms": [call_ms],
        "model_call_ms": call_ms,
        "sample_ms": call_ms,
        "prompt_tokens": exc.prompt_tokens if isinstance(exc, ModelError) else None,
        "completion_tokens": exc.completion_tokens if isinstance(exc, ModelError) else None,
        "model": exc.response_model if isinstance(exc, ModelError) else None,
        "attempt_details": [
            {
                "attempt": 1,
                "ok": False,
                "model_call_ms": call_ms,
                "error": str(exc)[:300],
            }
        ],
    }


def _work_item(predict, case: TicketCase, level_map: dict[str, str]):
    try:
        pred = predict(case)
        record = _make_record(case, pred, level_map)
        return record, None
    except (SampleFailureError, ModelError) as exc:
        return None, _make_error_event(case, exc)


def run_evaluation(
    predict: Callable[[TicketCase], object],
    cases: list[TicketCase],
    output_dir: Path,
    manifest: dict,
    *,
    level_map: dict[str, str],
    resume: bool = False,
    progress: Callable[[int, int, dict], None] | None = None,
    max_consecutive_errors: int = 20,
    concurrency: int | None = None,
) -> dict:
    if not cases:
        raise ValueError("expected a nonempty case list")
    expected = {c.id: c for c in cases}
    if len(expected) != len(cases):
        raise ValueError("case ids must be unique")
    if type(max_consecutive_errors) is not int or max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be a positive integer")
    if concurrency is None:
        concurrency = int(manifest.get("concurrency", 1))
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")

    run_file = output_dir / "run.json"
    pred_file = output_dir / "predictions.jsonl"
    err_file = output_dir / "errors.jsonl"
    summary_file = output_dir / "summary.json"

    if resume:
        if not run_file.is_file():
            raise ValueError(f"Cannot resume without existing manifest: {run_file}")
        try:
            saved_manifest = json.loads(run_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise ValueError(f"Cannot read saved run.json: {exc}") from exc
        if saved_manifest != manifest:
            raise ValueError(
                "Checkpoint manifest mismatch: rules, prompt, model settings, dataset or "
                "selection changed"
            )
        done, error_ids = load_checkpoint(output_dir, manifest, cases=cases)
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError(f"Output directory is not empty: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(run_file, manifest)
        done = {}
        error_ids: set[str] = set()

    fallbacks = tuple(manifest.get("fallback_labels", FALLBACK_DEFAULT))
    expected_ids = [c.id for c in cases]

    def finish(*, aborted: bool = False, abort_reason: str | None = None) -> dict:
        ordered = [done[c.id] for c in cases if c.id in done]
        summary = build_summary(
            ordered,
            expected_total=len(cases),
            failed_ids=error_ids,
            expected_ids=expected_ids,
            labels=list(level_map),
            fallback_labels=fallbacks,
            concurrency=concurrency,
            aborted=aborted,
            abort_reason=abort_reason,
        )
        _write_json_atomic(summary_file, summary)
        write_per_category_files(output_dir, summary)
        return summary

    pending = [c for c in cases if c.id not in done]
    consecutive_errors = 0
    aborted = False
    abort_reason = None

    def result_stream() -> Iterable[tuple[dict | None, dict | None]]:
        if concurrency == 1:
            for case in pending:
                yield _work_item(predict, case, level_map)
            return
        chunk_size = max(concurrency * 4, 1)
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for start in range(0, len(pending), chunk_size):
                chunk = pending[start : start + chunk_size]
                yield from pool.map(lambda c: _work_item(predict, c, level_map), chunk)

    with (
        pred_file.open("a", encoding="utf-8") as pred_stream,
        err_file.open("a", encoding="utf-8") as err_stream,
    ):
        for record, error_event in result_stream():
            if record is not None:
                pred_stream.write(
                    json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
                )
                pred_stream.flush()
                done[record["id"]] = record
                error_ids.discard(record["id"])
                consecutive_errors = 0
            else:
                err_stream.write(
                    json.dumps(error_event, ensure_ascii=False, allow_nan=False) + "\n"
                )
                err_stream.flush()
                error_ids.add(error_event["id"])
                consecutive_errors += 1
            if progress is not None:
                progress(len(done), len(cases), record or error_event)
            if consecutive_errors >= max_consecutive_errors:
                aborted = True
                abort_reason = (
                    f"Aborted after {consecutive_errors} consecutive sample failures"
                )
                break

    return finish(aborted=aborted, abort_reason=abort_reason)


def summarize_run_dir(run_dir: Path) -> dict:
    run_file = run_dir / "run.json"
    if not run_file.is_file():
        raise ValueError(f"Missing manifest: {run_file}")
    try:
        manifest = json.loads(run_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Cannot read run.json: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("run.json must contain a JSON object")
    if type(manifest.get("case_count")) is not int or manifest["case_count"] < 0:
        raise ValueError("run.json is missing a valid case_count")

    done, error_ids = load_checkpoint(run_dir, manifest)
    case_ids = manifest.get("case_ids")
    records = (
        [done[cid] for cid in case_ids if cid in done]
        if isinstance(case_ids, list)
        else list(done.values())
    )
    summary = build_summary(
        records,
        expected_total=manifest["case_count"],
        failed_ids=error_ids,
        expected_ids=case_ids,
        labels=list(manifest["label_map"]),
        fallback_labels=tuple(manifest.get("fallback_labels", FALLBACK_DEFAULT)),
        concurrency=manifest.get("concurrency", 1),
        aborted=False,
    )
    _write_json_atomic(run_dir / "summary.json", summary)
    write_per_category_files(run_dir, summary)
    return summary
