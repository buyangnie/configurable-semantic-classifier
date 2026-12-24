"""Offline level-2 Top-1/5/10 and per-category metrics (no level1 scoring)."""

import csv
import io
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path


def _rate(part: int, total: int) -> float | None:
    return part / total if total else None


def _latency(values: Iterable[float]) -> dict:
    measured = sorted(values)
    count = len(measured)
    if not count:
        return {
            "count": 0,
            "total_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
        }

    def percentile(p: int) -> float:
        return round(measured[math.ceil(count * p / 100) - 1], 3)

    total = math.fsum(measured)
    return {
        "count": count,
        "total_ms": round(total, 3),
        "mean_ms": round(total / count, 3),
        "min_ms": round(measured[0], 3),
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "p99_ms": percentile(99),
        "max_ms": round(measured[-1], 3),
    }


def _token_stats(records: Sequence[dict]) -> dict:
    prompts = [r["prompt_tokens"] for r in records if r.get("prompt_tokens") is not None]
    completions = [
        r["completion_tokens"] for r in records if r.get("completion_tokens") is not None
    ]
    both = [
        r["prompt_tokens"] + r["completion_tokens"]
        for r in records
        if r.get("prompt_tokens") is not None and r.get("completion_tokens") is not None
    ]
    return {
        "prompt_samples": len(prompts),
        "completion_samples": len(completions),
        "prompt_tokens": sum(prompts) if prompts else None,
        "completion_tokens": sum(completions) if completions else None,
        "total_tokens": sum(both) if len(both) == len(records) and records else None,
        "mean_prompt_tokens": round(sum(prompts) / len(prompts), 3) if prompts else None,
        "mean_completion_tokens": (
            round(sum(completions) / len(completions), 3) if completions else None
        ),
    }


def _ranked_of(record: dict) -> list[str]:
    ranked = record.get("ranked_labels")
    if isinstance(ranked, list) and ranked:
        return ranked[:10]
    return [record["choice_level2"]]


def summarize(
    records: Sequence[dict],
    *,
    labels: Sequence[str] = (),
    fallback_labels: Sequence[str] = ("others",),
    top_confusions: int = 30,
) -> dict:
    n = len(records)
    top1_hits = sum(r["choice_level2"] == r["expected_level2"] for r in records)
    top5_hits = sum(r["expected_level2"] in _ranked_of(r)[:5] for r in records)
    top10_hits = sum(r["expected_level2"] in _ranked_of(r)[:10] for r in records)

    all_labels = list(dict.fromkeys(labels)) or sorted({r["expected_level2"] for r in records})
    per_category = {}
    for code in all_labels:
        group = [r for r in records if r["expected_level2"] == code]
        support = len(group)
        top1_correct = sum(r["choice_level2"] == code for r in group)
        top5_correct = sum(code in _ranked_of(r)[:5] for r in group)
        top10_correct = sum(code in _ranked_of(r)[:10] for r in group)
        predicted = sum(r["choice_level2"] == code for r in records)
        per_category[code] = {
            "support": support,
            "correct": top1_correct,
            "predicted": predicted,
            "accuracy": _rate(top1_correct, support),
            "top1_correct": top1_correct,
            "top1_accuracy": _rate(top1_correct, support),
            "top5_correct": top5_correct,
            "top5_accuracy": _rate(top5_correct, support),
            "top10_correct": top10_correct,
            "top10_accuracy": _rate(top10_correct, support),
            "predicted_top1": predicted,
        }

    supported = [v["accuracy"] for v in per_category.values() if v["support"] > 0]
    macro_accuracy = sum(supported) / len(supported) if supported else None
    categories_with_support = len(supported)
    threshold_90 = 0.9 - 1e-12
    categories_ge_90_top1 = sum(1 for acc in supported if acc >= threshold_90)
    categories_ge_90_by_min_support = {}
    for min_support in (1, 3, 5, 10, 20):
        group = [v for v in per_category.values() if v["support"] >= min_support]
        met = sum(
            1 for v in group if v["accuracy"] is not None and v["accuracy"] >= threshold_90
        )
        categories_ge_90_by_min_support[str(min_support)] = {
            "eligible": len(group),
            "met_90": met,
            "ratio": _rate(met, len(group)),
        }

    fallbacks = {}
    for code in dict.fromkeys(fallback_labels):
        entry = per_category.get(code)
        if entry is not None:
            fallbacks[code] = {
                "support": entry["support"],
                "correct": entry["correct"],
                "recall": entry["accuracy"],
                "predicted": entry["predicted"],
                "precision": _rate(entry["correct"], entry["predicted"]),
            }
            continue
        support = sum(r["expected_level2"] == code for r in records)
        predicted = sum(r["choice_level2"] == code for r in records)
        correct = sum(
            r["expected_level2"] == code and r["choice_level2"] == code for r in records
        )
        fallbacks[code] = {
            "support": support,
            "correct": correct,
            "recall": _rate(correct, support),
            "predicted": predicted,
            "precision": _rate(correct, predicted),
        }

    confusions: Counter[tuple[str, str]] = Counter(
        (r["expected_level2"], r["choice_level2"])
        for r in records
        if r["choice_level2"] != r["expected_level2"]
    )
    ranked = sorted(confusions.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))

    return {
        "total": n,
        "top1": _rate(top1_hits, n) or 0.0,
        "top5": _rate(top5_hits, n) or 0.0,
        "top10": _rate(top10_hits, n) or 0.0,
        "level2_correct": top1_hits,
        "level2_accuracy": _rate(top1_hits, n) or 0.0,
        "top1_correct": top1_hits,
        "top5_correct": top5_hits,
        "top10_correct": top10_hits,
        "per_category": per_category,
        "categories_with_support": categories_with_support,
        "macro_category_accuracy": macro_accuracy,
        "categories_ge_90_top1": categories_ge_90_top1,
        "categories_ge_90_by_min_support": categories_ge_90_by_min_support,
        "fallbacks": fallbacks,
        "top_confusions": [
            {"expected": exp, "predicted": pred, "count": count}
            for (exp, pred), count in ranked[:top_confusions]
        ],
        "latency_ms": {
            "request": _latency(ms for r in records for ms in r.get("attempt_ms", [])),
            "model_call": _latency(r["model_call_ms"] for r in records),
            "sample_end_to_end": _latency(r["sample_ms"] for r in records),
        },
        "tokens": _token_stats(records),
    }


def build_summary(
    records: Sequence[dict],
    *,
    expected_total: int,
    failed_ids: Iterable[str] = (),
    expected_ids: Iterable[str] | None = None,
    labels: Sequence[str] = (),
    fallback_labels: Sequence[str] = ("others",),
    top_confusions: int = 30,
    concurrency: int = 1,
    aborted: bool = False,
    abort_reason: str | None = None,
) -> dict:
    summary = summarize(
        records,
        labels=labels,
        fallback_labels=fallback_labels,
        top_confusions=top_confusions,
    )
    done_ids = {r["id"] for r in records}
    expected_set = set(expected_ids) if expected_ids is not None else None
    unresolved = set(failed_ids) - done_ids
    if expected_set is not None:
        unresolved &= expected_set
    missing = max(0, expected_total - summary["total"])
    failed = min(missing, len(unresolved))

    summary.update(
        {
            "expected_total": expected_total,
            "missing": missing,
            "failed": failed,
            "unattempted": missing - failed,
            "complete": missing == 0,
            "accuracy_basis": "level-2 metrics on successful predictions only (denominator = total)",
            "concurrency": concurrency,
            "aborted": aborted,
        }
    )
    if concurrency != 1:
        summary["concurrency_note"] = (
            "Concurrent execution was enabled; per-request latency is not directly comparable "
            "to serial runs on the same model server."
        )
    if abort_reason is not None:
        summary["abort_reason"] = abort_reason
    return summary


def _atomic_write_text(path: Path, text: str, encoding: str) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(text.encode(encoding))
    temp.replace(path)


CSV_COLUMNS = (
    "level2",
    "support",
    "top1_correct",
    "top1_accuracy",
    "top5_correct",
    "top5_accuracy",
    "top10_correct",
    "top10_accuracy",
    "predicted_top1",
)


def write_per_category_files(run_dir: Path, summary: dict) -> None:
    """Write all-label Top1/5/10 CSV (utf-8-sig) and supported-class Markdown table."""
    per = summary.get("per_category", {})

    def csv_value(value):
        return "" if value is None else value

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for label, row in per.items():
        writer.writerow(
            [
                label,
                row["support"],
                row["top1_correct"],
                csv_value(row["top1_accuracy"]),
                row["top5_correct"],
                csv_value(row["top5_accuracy"]),
                row["top10_correct"],
                csv_value(row["top10_accuracy"]),
                row["predicted_top1"],
            ]
        )
    _atomic_write_text(Path(run_dir) / "per_category.csv", buf.getvalue(), "utf-8-sig")

    supported_rows = [(k, v) for k, v in per.items() if v["support"] > 0]
    supported_rows.sort(key=lambda kv: (kv[1]["top1_accuracy"], -kv[1]["support"], kv[0]))
    lines = [
        "# 二级分类逐类 Top-1 / Top-5 / Top-10 准确度（support > 0）",
        "",
        f"全量标签数：{len(per)}；有样本类别数：{len(supported_rows)}。"
        "排序：top1_accuracy 从低到高，同分按 support 降序。准确率列保留 4 位小数，完整原值见 CSV/JSON。",
        "",
        "| level2 | support | top1_correct | top1_accuracy | top5_correct | top5_accuracy "
        "| top10_correct | top10_accuracy | predicted_top1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in supported_rows:
        safe_label = label.replace("|", "\\|")
        lines.append(
            f"| {safe_label} | {row['support']} | {row['top1_correct']} "
            f"| {row['top1_accuracy']:.4f} | {row['top5_correct']} | {row['top5_accuracy']:.4f} "
            f"| {row['top10_correct']} | {row['top10_accuracy']:.4f} | {row['predicted_top1']} |"
        )
    _atomic_write_text(
        Path(run_dir) / "per_category.md", "\n".join(lines) + "\n", "utf-8"
    )
