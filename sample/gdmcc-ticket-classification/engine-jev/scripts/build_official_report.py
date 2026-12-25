"""Offline builder for a formal 243-class Top-1/5/10 Markdown report + UTF-8 CSV."""

import argparse
import json
import shutil
from pathlib import Path

from engine_jev.dataset import load_cases
from engine_jev.metrics import summarize
from engine_jev.report_doc import render_official_report
from engine_jev.reporting import write_category_tables

ENGINE_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = ENGINE_ROOT.parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out-md", type=Path, required=True)
    p.add_argument("--csv-out", type=Path)
    p.add_argument("--title", required=True)
    p.add_argument("--reference-summary", type=Path)
    p.add_argument("--note", action="append", default=[])
    p.add_argument("--dataset", type=Path, default=SAMPLE_ROOT / "data" / "dataset")
    p.add_argument("--rules", type=Path, default=ENGINE_ROOT / "config" / "rules.json")
    args = p.parse_args()

    manifest = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (args.run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw_rules = json.loads(args.rules.read_text(encoding="utf-8"))
    categories = list(manifest.get("categories") or [o["id"] for o in raw_rules["intent"]["options"]])
    fallback_labels = tuple(manifest.get("fallback_labels") or ("others",))

    summary = summarize(records, fallback_labels=fallback_labels, categories=categories)
    expected_total = manifest.get("case_count", len(records))
    summary["expected_total"] = expected_total
    summary["missing"] = max(0, expected_total - len(records))
    summary["complete"] = summary["missing"] == 0
    (args.run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_category_tables(args.run_dir, summary["per_category"])

    train_cases = load_cases(args.dataset, "train")
    full_support: dict[str, int] = {}
    for c in train_cases:
        full_support[c.level2] = full_support.get(c.level2, 0) + 1
    head50 = sorted([k for k, v in full_support.items() if v >= 50], key=lambda k: (-full_support[k], k))
    head30 = sorted([k for k, v in full_support.items() if v >= 30], key=lambda k: (-full_support[k], k))

    ref_summary = None
    ref_head = None
    if args.reference_summary:
        ref_full = json.loads(args.reference_summary.read_text(encoding="utf-8"))
        ref_summary = ref_full
        rh = ref_full.get("head50") or ref_full.get("head50_metrics")
        ref_head = {"head50": rh} if rh else None

    md = render_official_report(
        summary,
        manifest,
        records,
        title=args.title,
        full_train_support=full_support,
        head50=head50,
        head30=head30,
        notes=args.note,
        reference=ref_summary,
        reference_head=ref_head,
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    if args.csv_out:
        shutil.copyfile(args.run_dir / "per_category.csv", args.csv_out)
    print(json.dumps({
        "out_md": str(args.out_md),
        "total": summary["total"],
        "missing": summary["missing"],
        "top1": summary["top1"],
        "top5": summary["top5"],
        "top10": summary["top10"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
