"""Offline metrics for two-stage ticket predictions."""

import math
from collections import Counter
from collections.abc import Iterable, Sequence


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
        return measured[math.ceil(count * p / 100) - 1]

    total = math.fsum(measured)
    return {
        "count": count,
        "total_ms": round(total, 3),
        "mean_ms": round(total / count, 3),
        "min_ms": round(measured[0], 3),
        "p50_ms": round(percentile(50), 3),
        "p95_ms": round(percentile(95), 3),
        "p99_ms": round(percentile(99), 3),
        "max_ms": round(measured[-1], 3),
    }


def _stage1_ids(record: dict) -> list[str]:
    top = record.get("stage1_top")
    if top:
        return [item["id"] for item in top]
    return [record["stage1_choice"]]


def summarize(
    records: Sequence[dict],
    *,
    fallback_labels: Sequence[str] = (),
    categories: Sequence[str] | None = None,
    top_confusions: int = 30,
) -> dict:
    n = len(records)
    l2_hits = sum(r["choice_level2"] == r["expected_level2"] for r in records)
    top3_hits = sum(
        r["expected_level2"] in [item["id"] for item in r["stage2_scores"][:3]] for r in records
    )
    top5_hits = sum(
        r["expected_level2"] in [item["id"] for item in r["stage2_scores"][:5]] for r in records
    )
    top10_hits = sum(
        r["expected_level2"] in [item["id"] for item in r["stage2_scores"][:10]] for r in records
    )
    s1_hits = sum(r["stage1_choice"] == r["expected_level2"] for r in records)
    s1_top5_hits = sum(r["expected_level2"] in _stage1_ids(r)[:5] for r in records)
    s1_top10_hits = sum(r["expected_level2"] in _stage1_ids(r)[:10] for r in records)
    k_recall = sum(r["expected_level2"] in r["shortlist"] for r in records)
    candidate_recall = sum(r["expected_level2"] in r["candidates"] for r in records)

    both_correct = sum(
        r["stage1_choice"] == r["expected_level2"] and r["choice_level2"] == r["expected_level2"]
        for r in records
    )
    fixed = sum(
        r["stage1_choice"] != r["expected_level2"] and r["choice_level2"] == r["expected_level2"]
        for r in records
    )
    broke = sum(
        r["stage1_choice"] == r["expected_level2"] and r["choice_level2"] != r["expected_level2"]
        for r in records
    )
    both_wrong = n - both_correct - fixed - broke

    fallbacks = {}
    for code in dict.fromkeys(fallback_labels):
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

    if categories is None:
        ordered_categories = sorted(
            {r["expected_level2"] for r in records} | {r["choice_level2"] for r in records}
        )
    else:
        ordered_categories = list(dict.fromkeys(categories))
    per_category = {}
    for code in ordered_categories:
        expected_rows = [r for r in records if r["expected_level2"] == code]
        support = len(expected_rows)
        top1_correct = sum(
            code in [item["id"] for item in r["stage2_scores"][:1]]
            for r in expected_rows
        )
        top5_correct = sum(
            code in [item["id"] for item in r["stage2_scores"][:5]]
            for r in expected_rows
        )
        top10_correct = sum(
            code in [item["id"] for item in r["stage2_scores"][:10]]
            for r in expected_rows
        )
        correct = sum(
            r["expected_level2"] == code and r["choice_level2"] == code for r in records
        )
        predicted = sum(r["choice_level2"] == code for r in records)
        per_category[code] = {
            "support": support,
            "correct": correct,
            "predicted": predicted,
            "accuracy": _rate(correct, support),
            "top1_correct": top1_correct,
            "top1_accuracy": _rate(top1_correct, support),
            "top5_correct": top5_correct,
            "top5_accuracy": _rate(top5_correct, support),
            "top10_correct": top10_correct,
            "top10_accuracy": _rate(top10_correct, support),
            "predicted_top1": predicted,
        }
    supported_entries = [
        entry for entry in per_category.values() if entry["support"] > 0
    ]
    supported_accs = [entry["accuracy"] for entry in supported_entries]
    macro_acc = (
        sum(supported_accs) / len(supported_accs) if supported_accs else None
    )
    threshold_90 = 0.9 - 1e-12
    ge_90_top1 = sum(
        entry["accuracy"] >= threshold_90 for entry in supported_entries
    )
    by_min_support = {}
    for min_s in (1, 3, 5, 10, 20):
        eligible = sum(
            entry["support"] >= min_s for entry in per_category.values()
        )
        met = sum(
            entry["support"] >= min_s and entry["accuracy"] >= threshold_90
            for entry in per_category.values()
        )
        by_min_support[str(min_s)] = {
            "eligible": eligible,
            "met_90": met,
            "ratio": (met / eligible) if eligible else None,
        }
    pool_mean = (
        sum(len(r["candidates"]) for r in records) / n if n else 0.0
    )

    confusions: Counter[tuple[str, str]] = Counter(
        (r["expected_level2"], r["choice_level2"])
        for r in records
        if r["choice_level2"] != r["expected_level2"]
    )

    return {
        "total": n,
        "level2_correct": l2_hits,
        "top1": _rate(l2_hits, n) or 0.0,
        "top5": _rate(top5_hits, n) or 0.0,
        "top10": _rate(top10_hits, n) or 0.0,
        "candidate_pool_mean": pool_mean,
        "level2_accuracy": _rate(l2_hits, n) or 0.0,
        "level2_top3": _rate(top3_hits, n) or 0.0,
        "stage1_top1": _rate(s1_hits, n) or 0.0,
        "stage1_top5": _rate(s1_top5_hits, n) or 0.0,
        "stage1_top10": _rate(s1_top10_hits, n) or 0.0,
        "per_category": per_category,
        "categories_with_support": len(supported_accs),
        "macro_category_accuracy": macro_acc,
        "categories_ge_90_top1": ge_90_top1,
        "categories_ge_90_by_min_support": by_min_support,
        "stage1_k_recall": _rate(k_recall, n) or 0.0,
        "candidate_recall": _rate(candidate_recall, n) or 0.0,
        "pairwise": {
            "both_correct": both_correct,
            "stage2_fixed": fixed,
            "stage2_broke": broke,
            "both_wrong": both_wrong,
        },
        "fallbacks": fallbacks,
        "top_confusions": [
            {"expected": exp, "predicted": pred, "count": count}
            for (exp, pred), count in confusions.most_common(top_confusions)
        ],
        "latency_ms": {
            "stage1": _latency(r["stage1_ms"] for r in records),
            "stage2": _latency(r["stage2_ms"] for r in records),
            "total_model": _latency(r["stage1_ms"] + r["stage2_ms"] for r in records),
        },
    }
