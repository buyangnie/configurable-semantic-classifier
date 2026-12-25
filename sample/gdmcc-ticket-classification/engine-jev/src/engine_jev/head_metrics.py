"""Head-category (full-train support tier) metrics on top-1/5/10 predictions."""

from collections.abc import Sequence


def compute_head_metrics(
    records: Sequence[dict],
    *,
    head50: Sequence[str],
    head30: Sequence[str],
    strong_head: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
) -> dict:
    def block(codes: Sequence[str]) -> dict:
        allowed = set(codes)
        rows = [r for r in records if r["expected_level2"] in allowed]
        n = len(rows)
        t1 = sum(r["choice_level2"] == r["expected_level2"] for r in rows)
        t5 = sum(
            r["expected_level2"] in [x["id"] for x in r["stage2_scores"][:5]]
            for r in rows
        )
        t10 = sum(
            r["expected_level2"] in [x["id"] for x in r["stage2_scores"][:10]]
            for r in rows
        )
        return {
            "classes": len(allowed),
            "eval_total": n,
            "top1_correct": t1,
            "top1": t1 / n if n else 0.0,
            "top5": t5 / n if n else 0.0,
            "top10": t10 / n if n else 0.0,
        }

    head50_set = set(head50)
    by_cat: dict[str, list[dict]] = {}
    for r in records:
        if r["expected_level2"] in head50_set:
            by_cat.setdefault(r["expected_level2"], []).append(r)

    th = 0.9 - 1e-12
    ge90_ge15 = 0
    elig_ge15 = 0
    ge90_ge10 = 0
    elig_ge10 = 0
    for code in head50:
        rs = by_cat.get(code, [])
        sup = len(rs)
        acc = (sum(r["choice_level2"] == code for r in rs) / sup) if sup else None
        if sup >= 15:
            elig_ge15 += 1
            if acc is not None and acc >= th:
                ge90_ge15 += 1
        if sup >= 10:
            elig_ge10 += 1
            if acc is not None and acc >= th:
                ge90_ge10 += 1

    if strong_head is None:
        strong_codes = [
            code for code in head50
            if by_cat.get(code)
            and sum(r["choice_level2"] == code for r in by_cat[code]) / len(by_cat[code]) >= 0.75 - 1e-12
        ]
    else:
        strong_codes = list(strong_head)

    universe = list(categories) if categories is not None else sorted({r["expected_level2"] for r in records})
    covered = {r["expected_level2"] for r in records}
    return {
        "head50": block(head50),
        "head30": block(head30),
        "strong_head": block(strong_codes),
        "strong_head_labels": list(strong_codes),
        "head50_ge90_min15": {"met_90": ge90_ge15, "eligible": elig_ge15},
        "head50_ge90_min10": {"met_90": ge90_ge10, "eligible": elig_ge10},
        "head50_per_class": {
            code: {
                "eval_support": len(by_cat.get(code, [])),
                "top1_correct": sum(r["choice_level2"] == code for r in by_cat.get(code, [])),
                "top1_accuracy": (
                    sum(r["choice_level2"] == code for r in by_cat.get(code, [])) / len(by_cat[code])
                    if by_cat.get(code) else None
                ),
            }
            for code in head50
        },
        "strong_head_candidates_ge75": {
            "count": len(strong_codes),
            "labels": list(strong_codes),
        },
        "all_classes_covered": len(covered & set(universe)),
        "zero_support_labels": sorted(label for label in universe if label not in covered),
    }
