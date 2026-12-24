import csv

from engine_llm.metrics import build_summary, write_per_category_files
from engine_llm.reporting import COLUMNS, build_run_report_markdown, write_run_report


def _records():
    return [
        {
            "id": "1",
            "expected_level1": "A",
            "expected_level2": "甲",
            "choice_level2": "甲",
            "choice_level1": "A",
            "ranked_labels": ["甲", "乙"],
            "attempt_ms": [10.0],
            "model_call_ms": 10.0,
            "sample_ms": 11.0,
            "prompt_tokens": 100,
            "completion_tokens": 10,
        },
        {
            "id": "2",
            "expected_level1": "B",
            "expected_level2": "乙",
            "choice_level2": "丙",
            "choice_level1": "C",
            "ranked_labels": ["丙", "乙"],
            "attempt_ms": [20.0],
            "model_call_ms": 20.0,
            "sample_ms": 21.0,
            "prompt_tokens": 120,
            "completion_tokens": 12,
        },
    ]


def test_train_markdown_and_csv_topk_columns(tmp_path):
    summary = build_summary(
        _records(), expected_total=2, labels=["甲", "乙", "丙", "零支持类"]
    )
    manifest = {
        "rules_sha256": "abc",
        "prompt_mode": "full",
        "prompt_version": "3",
        "prompt_sha256": "def",
        "model_settings": {"model": "m", "temperature": 0.0, "max_tokens": 128, "base_url": "http://127.0.0.1"},
        "concurrency": 1,
        "split": "train",
        "limit": None,
        "seed": None,
    }
    md = build_run_report_markdown(
        summary, manifest, title="Train 评估报告（N=2）", notes=["样本来源：data/dataset/train.jsonl"]
    )
    assert "level1_accuracy" not in md and "一级分类准确率" not in md
    expected_header = "| " + " | ".join(COLUMNS) + " |"
    assert expected_header in md
    # supported rows: only 甲 and 乙 have expected support=1; 丙 and 零支持类 have support=0
    section4 = md.split("## 4.")[1]
    assert "| 甲 |" in section4 and "| 乙 |" in section4
    assert "| 丙 |" not in section4 and "零支持类 |" not in section4
    section4_rows = [
        line
        for line in section4.splitlines()
        if line.startswith("| ") and not line.startswith(("| level2", "| ---"))
    ]
    assert len(section4_rows) == 2
    assert "样本来源：data/dataset/train.jsonl" in md

    write_per_category_files(tmp_path, summary)
    write_run_report(tmp_path / "train-report.md", summary, manifest, title="Train")
    assert (tmp_path / "train-report.md").exists()
    with (tmp_path / "per_category.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4  # includes zero-support category
    zero = next(r for r in rows if r["level2"] == "零支持类")
    assert zero["top1_accuracy"] == "" and zero["support"] == "0"
    yi = next(r for r in rows if r["level2"] == "乙")
    assert yi["top1_correct"] == "0" and yi["top5_correct"] == "1" and yi["top5_accuracy"] == "1.0"
