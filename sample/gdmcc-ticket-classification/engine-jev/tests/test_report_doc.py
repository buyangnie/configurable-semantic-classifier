from engine_jev.metrics import summarize
from engine_jev.report_doc import render_official_report


def _make_rows(n: int = 12) -> list[dict]:
    rows = []
    for i in range(n):
        label = "A" if i % 2 == 0 else "B"
        wrong = i % 4 == 0
        scores = [
            {"id": "B" if label == "A" else "A", "score": 0.6},
            {"id": label, "score": 0.4},
            {"id": "Z", "score": 0.0},
        ] if wrong else [
            {"id": label, "score": 0.8},
            {"id": "Z", "score": 0.2},
        ]
        choice = "B" if (label == "A" and wrong) else ("A" if (label == "B" and wrong) else label)
        rows.append({
            "id": f"r{i}",
            "expected_level2": label,
            "choice_level2": choice,
            "shortlist": ["A", "B", "Z"],
            "candidates": ["A", "B", "Z"],
            "stage2_scores": scores,
            "stage1_top": [{"id": label, "score": 0.5}],
            "stage1_choice": label,
            "stage1_ms": 10.0,
            "stage2_ms": 20.0,
        })
    return rows


def test_render_official_report_embeds_all_243_and_no_level1():
    cats = ["A", "B", "Z"] + [f"C{i}" for i in range(240)]
    assert len(cats) == 243
    rows = _make_rows(12)
    s = summarize(rows, fallback_labels=("Z",), categories=cats)
    s["expected_total"] = 12
    s["missing"] = 0
    s["complete"] = True
    md = render_official_report(
        s,
        {"split": "train", "candidate_k": 32, "stage1_fields": ["definition", "include"]},
        rows,
        title="测试报告标题",
        full_train_support={c: (100 - i) for i, c in enumerate(cats)},
        head50=[c for c in cats if c.startswith("C")][:63],
        head30=[c for c in cats if c.startswith("C")][:100],
        reference={"top1": 0.5, "top5": 0.8, "top10": 0.9},
    )
    data_rows = [
        line for line in md.splitlines()
        if line.startswith("| ") and line.count("|") == 11
        and not line.startswith(("| ---", "| level2 |"))
    ]
    assert len(data_rows) == 243
    assert any("| C239 |" in line and "| — |" in line for line in data_rows)
    assert "level1_accuracy" not in md
    assert "## 5. 全部 243 个二级类别" in md
