from engine_llm.metrics import build_summary, summarize

LEVEL1_FOR = {
    "甲": "A",
    "乙": "B",
    "丙": "B",
    "丁": "C",
    "戊": "C",
    "己": "D",
    "庚": "D",
    "辛": "E",
    "壬": "E",
    "癸": "F",
    "others": "F",
    "零支持类": "Z",
}


def rec(cid, exp2, ranked, *, attempt_ms=(10.0,), model_call_ms=10.0, sample_ms=12.0,
        pt=100, ct=5):
    pred1 = LEVEL1_FOR.get(ranked[0], "M")
    exp1 = LEVEL1_FOR.get(exp2, "M")
    return {
        "id": cid,
        "expected_level1": exp1,
        "expected_level2": exp2,
        "choice_level2": ranked[0],
        "choice_level1": pred1,
        "ranked_labels": list(ranked),
        "attempt_ms": list(attempt_ms),
        "model_call_ms": model_call_ms,
        "sample_ms": sample_ms,
        "prompt_tokens": pt,
        "completion_tokens": ct,
    }


ALL_LABELS = list(LEVEL1_FOR)


def test_top1_top5_top10_and_per_category_metrics():
    records = [
        rec("1", "甲", ["甲", "乙", "丙"]),
        rec("2", "乙", ["甲", "丙", "乙", "丁"]),
        rec("3", "丙", ["甲", "乙", "丁", "戊", "己", "庚", "丙", "辛", "壬", "癸"]),
        rec("4", "others", ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"]),
        rec("5", "戊", ["戊"]),
    ]
    s = summarize(records, labels=ALL_LABELS, fallback_labels=("others", "零支持类"))

    assert s["total"] == 5
    assert s["top1"] == 0.4
    assert s["top5"] == 0.6
    assert s["top10"] == 0.8
    assert s["level2_accuracy"] == s["top1"]
    assert s["level2_correct"] == 2

    assert set(s["per_category"]) == set(ALL_LABELS)
    a = s["per_category"]["甲"]
    assert (a["support"], a["top1_correct"], a["predicted_top1"], a["top1_accuracy"]) == (1, 1, 4, 1.0)
    b = s["per_category"]["乙"]
    assert b["support"] == 1 and b["top1_correct"] == 0 and b["top1_accuracy"] == 0.0
    assert b["top5_correct"] == 1 and b["top5_accuracy"] == 1.0  # 乙 在第 3 位候选里
    assert s["per_category"]["others"]["support"] == 1
    assert s["per_category"]["others"]["accuracy"] == 0.0
    z = s["per_category"]["零支持类"]
    assert z["support"] == 0 and z["top1_accuracy"] is None and z["top5_accuracy"] is None
    assert z["top10_accuracy"] is None
    assert s["categories_with_support"] == 5
    assert s["categories_ge_90_top1"] == 2  # 甲 and 戊 both accuracy 1.0
    # supported accuracies: 甲=1, 乙=0, 丙=0, others=0, 戊=1 -> mean = 2/5
    assert s["macro_category_accuracy"] == 0.4

    f = s["fallbacks"]["others"]
    assert f == {
        "support": 1,
        "correct": 0,
        "recall": 0.0,
        "predicted": 0,
        "precision": None,
    }
    assert "level1_accuracy" not in s
    assert "by_level1" not in s
    assert s["fallbacks"]["零支持类"]["recall"] is None


def test_short_ranked_list_only_counts_returned_items():
    # expected appears at position 2 of a 2-item list -> top5/top10 true, not padded
    s = summarize([rec("1", "乙", ["甲", "乙"])], labels=ALL_LABELS)
    assert (s["top1"], s["top5"], s["top10"]) == (0.0, 1.0, 1.0)


def test_nearest_rank_percentiles_and_token_stats():
    values = list(range(1, 101))
    records = [
        rec(
            str(i),
            "甲",
            ["甲"],
            attempt_ms=(float(v),),
            model_call_ms=float(v),
            sample_ms=float(v * 2),
            pt=100,
            ct=10,
        )
        for i, v in enumerate(values, 1)
    ]
    records[0]["attempt_ms"] = [50.0, 50.0]
    s = summarize(records, labels=ALL_LABELS)
    lat = s["latency_ms"]["model_call"]
    assert (lat["min_ms"], lat["p50_ms"], lat["p95_ms"], lat["p99_ms"], lat["max_ms"]) == (
        1.0,
        50.0,
        95.0,
        99.0,
        100.0,
    )
    assert lat["count"] == 100
    assert lat["total_ms"] == 5050.0
    req = s["latency_ms"]["request"]
    assert req["count"] == 101
    assert req["min_ms"] == 2.0

    assert s["tokens"]["mean_prompt_tokens"] == 100
    assert s["tokens"]["prompt_tokens"] == 10000
    assert s["tokens"]["completion_tokens"] == 1000
    assert s["tokens"]["total_tokens"] == 11000
    assert s["tokens"]["mean_completion_tokens"] == 10.0

    partial = records[:2] + [rec("x", "甲", ["甲"], pt=None, ct=None)]
    sp = summarize(partial, labels=ALL_LABELS)
    assert sp["tokens"]["prompt_tokens"] == 200
    assert sp["tokens"]["mean_prompt_tokens"] == 100.0
    assert sp["tokens"]["total_tokens"] is None


def test_build_summary_denominator_and_missing_accounting():
    records = [rec("1", "甲", ["甲"]), rec("2", "甲", ["乙", "甲"])]
    s = build_summary(
        records,
        expected_total=5,
        failed_ids=["3", "3", "4"],
        expected_ids=["1", "2", "3", "4", "5"],
        labels=ALL_LABELS,
        concurrency=4,
        aborted=True,
        abort_reason="too many failures",
    )
    assert s["total"] == 2
    assert s["top1"] == 0.5
    assert s["top5"] == 1.0
    assert s["top10"] == 1.0
    assert s["expected_total"] == 5
    assert s["missing"] == 3
    assert s["failed"] == 2
    assert s["unattempted"] == 1
    assert s["complete"] is False
    assert s["aborted"] is True
    assert s["abort_reason"] == "too many failures"
    assert "concurrency_note" in s

    empty = summarize([], labels=ALL_LABELS, fallback_labels=("others",))
    assert empty["total"] == 0
    assert (empty["top1"], empty["top5"], empty["top10"]) == (0.0, 0.0, 0.0)
    assert empty["macro_category_accuracy"] is None
    assert empty["categories_with_support"] == 0
    assert empty["latency_ms"]["request"]["p95_ms"] is None


def test_categories_ge_90_and_min_support_thresholds():
    records = []
    # A: support 10, 9 correct -> exactly 0.9 (must pass with 1e-12 tolerance)
    for i in range(10):
        ranked = ["A90"] if i < 9 else ["B90"]
        records.append(rec(f"a{i}", "A90", ranked + ["others"]))
    # B: support 5, 5 correct -> 1.0
    for i in range(5):
        records.append(rec(f"b{i}", "B90", ["B90"]))
    # C: support 3, 2 correct -> 0.6667 (< 0.9)
    for i in range(3):
        records.append(rec(f"c{i}", "C60", ["C60" if i < 2 else "A90"]))
    # D: support 1, 0 correct -> 0.0
    records.append(rec("d0", "D00", ["A90"]))

    s = summarize(records, labels=["A90", "B90", "C60", "D00"])
    assert s["per_category"]["A90"]["accuracy"] == 0.9
    assert s["categories_ge_90_top1"] == 2
    assert s["categories_ge_90_by_min_support"] == {
        "1": {"eligible": 4, "met_90": 2, "ratio": 0.5},
        "3": {"eligible": 3, "met_90": 2, "ratio": 2 / 3},
        "5": {"eligible": 2, "met_90": 2, "ratio": 1.0},
        "10": {"eligible": 1, "met_90": 1, "ratio": 1.0},
        "20": {"eligible": 0, "met_90": 0, "ratio": None},
    }
