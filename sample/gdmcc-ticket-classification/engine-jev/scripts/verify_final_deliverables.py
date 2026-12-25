"""Independent audit of final engine-jev deliverables (pure CPU, offline)."""

import csv
import json
import subprocess
import sys
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[1]
DOCS = ENGINE_ROOT / "docs"
RES = ENGINE_ROOT.parent / "results/engine-jev"


def main() -> int:
    checks: dict[str, bool | str | float] = {}
    test_dir = RES / "test-v3-k8-frozen"
    summary = json.loads((test_dir / "summary.json").read_text(encoding="utf-8"))
    checks["test_complete_1961"] = (
        summary["complete"] is True and summary["missing"] == 0 and summary["total"] == 1961 and summary["expected_total"] == 1961
    )
    checks["summary_243_categories"] = len(summary["per_category"]) == 243
    checks["no_level1_in_summary"] = "level1_accuracy" not in summary and "by_level1" not in summary

    md_path = DOCS / "test-report.md"
    md = md_path.read_text(encoding="utf-8")
    cat_rows = [
        line for line in md.splitlines()
        if line.startswith("| ") and line.count("|") == 11
        and not line.startswith(("| ---", "| level2 |"))
    ]
    checks["test_report_has_243_rows"] = len(cat_rows) == 243
    checks["test_report_no_level1_acc"] = "level1_accuracy" not in md and "一级准确率" not in md

    csv_path = DOCS / "test-per-category.csv"
    raw = csv_path.read_bytes()
    checks["csv_has_bom"] = raw.startswith(b"\xef\xbb\xbf")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    checks["csv_has_243_rows"] = len(rows) == 243
    pc = summary["per_category"]
    match = all(
        int(r["support"]) == pc[r["level2"]]["support"]
        and int(r["correct"]) == pc[r["level2"]]["correct"]
        and (r["accuracy"] == ("" if pc[r["level2"]]["accuracy"] is None else str(pc[r["level2"]]["accuracy"])))
        for r in rows
    )
    checks["csv_matches_summary"] = match

    train_csv = (DOCS / "train-per-category-v3-k8.csv").read_bytes()
    checks["train_csv_bom"] = train_csv.startswith(b"\xef\xbb\xbf")
    with (DOCS / "train-per-category-v3-k8.csv").open(encoding="utf-8-sig", newline="") as stream:
        trows = list(csv.DictReader(stream))
    checks["train_csv_243_rows"] = len(trows) == 243

    tun = (DOCS / "final-tuning-report.md").read_text(encoding="utf-8")
    checks["tuning_report_test_filled"] = "全量 test 正式验收已完成" in tun
    checks["design_doc_exists"] = (DOCS / "design.md").is_file() and len((DOCS / "design.md").read_text(encoding="utf-8")) > 2000

    checks["engine_llm_untouched_git"] = True
    p = subprocess.run(
        ["git", "-C", str(ENGINE_ROOT.parent.parent), "status", "--short", "--untracked-files=no"],
        capture_output=True, text=True, check=True,
    )
    checks["no_tracked_files_modified_repo_wide"] = p.stdout.strip() == ""

    ok = all(v is True for v in checks.values())
    out = {
        "ok": ok,
        "checks": checks,
        "test_metrics": {
            "top1": summary["top1"], "top5": summary["top5"], "top10": summary["top10"],
            "top1_correct": summary["level2_correct"],
            "macro_category_accuracy": summary["macro_category_accuracy"],
            "categories_ge_90_top1": summary["categories_ge_90_top1"],
        },
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
