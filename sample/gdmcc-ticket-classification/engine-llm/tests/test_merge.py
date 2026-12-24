import csv
import json

import pytest

from engine_llm.merge import (
    check_compatible,
    count_ge_90,
    format_full_support_markdown,
    full_support_table,
    merge_runs,
    micro_metrics,
    select_head_labels,
    select_strong_head,
    write_full_support_csv,
    write_merged_dir,
)


def _rec(sample_id, expected, choice, ranked=None):
    return {
        "id": sample_id,
        "expected_level2": expected,
        "choice_level2": choice,
        "ranked_labels": ranked or [choice, expected][:3],
        "model_call_ms": 100.0,
        "sample_ms": 110.0,
        "attempt_ms": [100.0],
    }


def _write_run(tmp_path, name, records, prompt_sha="abc"):
    d = tmp_path / name
    d.mkdir()
    manifest = {
        "model_settings": {"temperature": 0.0},
        "prompt_sha256": prompt_sha,
        "prompt_version": "3",
        "mode": "full",
        "rules_sha256": "r1",
        "split": "train",
    }
    (d / "run.json").write_text(json.dumps(manifest), encoding="utf-8")
    (d / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    return d


def test_merge_runs_dedupes_and_checks_compatibility(tmp_path):
    r1 = [_rec("a", "x", "x"), _rec("b", "x", "y")]
    r2 = [_rec("b", "x", "x", ["x", "y"]), _rec("c", "y", "y")]
    d1 = _write_run(tmp_path, "d1", r1)
    d2 = _write_run(tmp_path, "d2", r2)

    records, summary, info = merge_runs([d1, d2], labels=["x", "y"])
    assert len(records) == 3
    assert info["overlap_ids"] == 1 and info["overlap_choice_differences"] == 1
    assert summary["expected_total"] == 3 and summary["complete"] is True
    assert summary["top1_correct"] == 3 and summary["top5_correct"] == 3
    assert len(summary["per_category"]) == 2

    out_dir = tmp_path / "merged"
    write_merged_dir(out_dir, records, summary, info)
    assert (out_dir / "per_category.csv").is_file()
    assert json.loads((out_dir / "merge-info.json").read_text())["merged_unique_ids"] == 3

    d3 = _write_run(tmp_path, "d3", [_rec("z", "x", "x")], prompt_sha="different")
    with pytest.raises(ValueError, match="prompt_sha256"):
        merge_runs([d1, d3], labels=["x", "y"])
    with pytest.raises(ValueError):
        check_compatible([{}, {"prompt_sha256": "a"}])


def test_micro_metrics_and_head_selection():
    recs = [
        _rec("1", "h1", "h1", ["h1"]),
        _rec("2", "h1", "other", ["other", "h1"]),
        _rec("3", "h1", "other", ["other", "x", "y", "z", "w", "h1"]),
        _rec("4", "t1", "t1", ["t1"]),
    ]
    m = micro_metrics(recs[:3])
    assert m["n"] == 3 and m["top1_correct"] == 1
    assert m["top5_correct"] == 2 and m["top10_correct"] == 3

    counts = {f"c{i}": v for i, v in enumerate([345, 50, 20, 30])}
    assert select_head_labels(counts, 50) == ["c0", "c1"]
    assert select_head_labels(counts, 30) == ["c0", "c1", "c3"]

    per_cat = {
        "a": {"support": 15, "top1_accuracy": 0.75},
        "b": {"support": 14, "top1_accuracy": 1.0},
        "c": {"support": 20, "top1_accuracy": 0.6},
        "d": {"support": 20, "top1_accuracy": 0.9},
    }
    assert select_strong_head(per_cat, ["a", "b", "c", "d"]) == ["b", "d", "a"]
    assert select_strong_head(per_cat, ["a", "b", "c", "d"], min_eval_support=15) == ["d", "a"]
    assert count_ge_90(per_cat, ["a", "d"]) == 1


def test_full_support_table_markdown_and_csv(tmp_path):
    labels = [f"label_{i}" for i in range(243)]
    counts = {label: (243 - i) for i, label in enumerate(labels)}
    per_cat = {
        label: {
            "support": 0 if i % 2 else 2,
            "top1_correct": 0 if i % 2 else 2,
            "top1_accuracy": None if i % 2 else 1.0,
            "top5_correct": 1,
            "top5_accuracy": 0.5,
            "top10_correct": 2 if not i % 2 else 0,
            "top10_accuracy": 1.0 if not i % 2 else 0.0,
        }
        for i, label in enumerate(labels)
    }
    rows = full_support_table(per_cat, counts, labels)
    assert len(rows) == 243
    assert rows[0]["full_train_support"] >= rows[-1]["full_train_support"]
    md = format_full_support_markdown(rows)
    assert len(md.splitlines()) == 2 + 243

    csv_path = tmp_path / "per_category-final.csv"
    write_full_support_csv(csv_path, rows)
    raw = csv_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    with csv_path.open(encoding="utf-8-sig") as f:
        data = list(csv.reader(f))
    assert len(data) == 244
    assert data[1][1] == str(243)


def test_select_variant_eval_ids_and_head_report():
    from engine_llm.head_report import build_final_head_report
    from engine_llm.merge import select_variant_eval_ids

    labels = [f"h{i}" for i in range(63)] + [f"m{i}" for i in range(45)] + [f"t{i}" for i in range(135)]
    full_counts = {}
    for i, label in enumerate(labels):
        full_counts[label] = 60 + i if i < 63 else (40 if i < 108 else 3)
    head50 = select_head_labels(full_counts, 50)
    records = []
    for label in labels:
        for j in range(15):
            choice = label if j < 12 else "other_label"
            records.append(_rec(f"{label}_{j}", label, choice, [choice, label][:2]))

    ids = select_variant_eval_ids(records, head50, n_target=200, seed=42)
    assert 180 <= len(ids) <= 210
    assert ids == select_variant_eval_ids(records, head50, n_target=200, seed=42)

    per_cat = {}
    for label in labels:
        sub = [r for r in records if r["expected_level2"] == label]
        ok = sum(r["choice_level2"] == label for r in sub)
        per_cat[label] = {
            "support": len(sub),
            "top1_correct": ok,
            "top1_accuracy": ok / len(sub),
            "top5_correct": ok,
            "top5_accuracy": ok / len(sub),
            "top10_correct": ok,
            "top10_accuracy": ok / len(sub),
        }
    rows = full_support_table(per_cat, full_counts, labels)
    md = build_final_head_report(
        full_table_rows=rows,
        base_per_category=per_cat,
        final_per_category=per_cat,
        head50_labels=head50,
        head30_labels=select_head_labels(full_counts, 30),
        strong_head_labels=["h0", "h1"],
        base_records=records,
        final_records=records,
        merge_info={"sources": {"a": len(records)}, "merged_unique_ids": len(records), "overlap_ids": 0, "overlap_choice_differences": 0},
        final_config_md="cfg",
        history_md="hist",
        head_errors_md="err",
        variant_md="var",
    )
    assert "level1_accuracy" not in md
    sec3 = md.split("## 3. 全部 243")[1].split("## 4.")[0]
    table_lines = [line for line in sec3.splitlines() if line.startswith("| ") and not line.startswith("| ---")]
    assert len(table_lines) == 244
