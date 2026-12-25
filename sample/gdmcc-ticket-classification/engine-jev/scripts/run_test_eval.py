"""Frozen-configuration test evaluation orchestrator (resumable S1 cache + S2 run + report)."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from engine_jev.dataset import load_cases
from engine_jev.metrics import summarize
from engine_jev.report_doc import render_official_report
from engine_jev.reporting import write_category_tables

ENGINE_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = ENGINE_ROOT.parent
CLI_BIN = Path(sys.prefix) / "bin" / "engine-jev"


def _run_cli(args: list[str], log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(f"\n$ {' '.join(args)}\n")
        stream.flush()
        proc = subprocess.run([str(CLI_BIN), *args], cwd=ENGINE_ROOT, stdout=stream, stderr=subprocess.STDOUT)
    return proc.returncode


def build_or_resume_s1_cache(cache_dir: Path, common: list[str], total_expected: int, max_attempts: int = 15) -> None:
    log = cache_dir.parent / f"{cache_dir.name}.console.log"
    for attempt in range(1, max_attempts + 1):
        extra = ["--resume"] if (cache_dir / "stage1.json").is_file() else []
        rc = _run_cli(["stage1", *common, "--output", str(cache_dir), *extra], log)
        jsonl = cache_dir / "stage1.jsonl"
        lines = len(jsonl.read_text(encoding="utf-8").splitlines()) if jsonl.is_file() else 0
        print(f"S1 cache attempt={attempt} rc={rc} rows={lines}/{total_expected}", flush=True)
        if lines >= total_expected:
            return
        # small backoff before retry
        import time
        time.sleep(5)
    raise RuntimeError(f"Stage 1 test cache incomplete after {max_attempts} attempts: {lines}/{total_expected}")


def run_or_resume_s2(out_dir: Path, common: list[str], k: int, extra_flags: list[str], max_attempts: int = 15) -> None:
    log = out_dir.parent / f"{out_dir.name}.console.log"
    for attempt in range(1, max_attempts + 1):
        extra = ["--resume"] if (out_dir / "run.json").is_file() else []
        rc = _run_cli(
            ["run", *common, "--candidate-k", str(k), "--output", str(out_dir), *extra, *extra_flags],
            log,
        )
        summary_file = out_dir / "summary.json"
        complete = False
        if summary_file.is_file():
            complete = json.loads(summary_file.read_text(encoding="utf-8")).get("complete") is True
        print(f"S2 run attempt={attempt} rc={rc} complete={complete} at {out_dir.name}", flush=True)
        if complete:
            return
        import time
        time.sleep(5)
    raise RuntimeError(f"Test S2 run incomplete after {max_attempts} attempts: {out_dir}")


def write_official_outputs(
    run_dir: Path,
    out_md: Path,
    out_csv: Path,
    title: str,
    notes: list[str],
    reference_summary: Path | None,
) -> dict:
    manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    records = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw_rules = json.loads((ENGINE_ROOT / "config" / "rules.json").read_text(encoding="utf-8"))
    categories = list(manifest.get("categories") or [o["id"] for o in raw_rules["intent"]["options"]])
    fallback_labels = tuple(manifest.get("fallback_labels") or ("others",))

    summary = summarize(records, fallback_labels=fallback_labels, categories=categories)
    expected_total = manifest.get("case_count", len(records))
    summary["expected_total"] = expected_total
    summary["missing"] = max(0, expected_total - len(records))
    summary["complete"] = summary["missing"] == 0
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_category_tables(run_dir, summary["per_category"])

    full_support: dict[str, int] = {}
    for c in load_cases(SAMPLE_ROOT / "data" / "dataset", "train"):
        full_support[c.level2] = full_support.get(c.level2, 0) + 1
    head50 = sorted([k for k, v in full_support.items() if v >= 50], key=lambda k: (-full_support[k], k))
    head30 = sorted([k for k, v in full_support.items() if v >= 30], key=lambda k: (-full_support[k], k))

    ref_summary = None
    ref_head = None
    if reference_summary and reference_summary.is_file():
        ref_summary = json.loads(reference_summary.read_text(encoding="utf-8"))
        if ref_summary.get("head50"):
            ref_head = {"head50": ref_summary["head50"]}

    md = render_official_report(
        summary,
        manifest,
        records,
        title=title,
        full_train_support=full_support,
        head50=head50,
        head30=head30,
        notes=notes,
        reference=ref_summary,
        reference_head=ref_head,
    )
    out_md.write_text(md, encoding="utf-8")
    shutil.copyfile(run_dir / "per_category.csv", out_csv)

    data_rows = [
        line for line in md.splitlines()
        if line.startswith("| ") and line.count("|") == 11
        and not line.startswith(("| ---", "| level2 |"))
    ]
    raw_csv = out_csv.read_bytes()
    assert raw_csv.startswith(b"\xef\xbb\xbf"), "per-category CSV must have UTF-8 BOM"
    assert len(raw_csv.decode("utf-8-sig").splitlines()) == len(categories) + 1
    assert len(data_rows) == len(categories), f"expected {len(categories)} rows in md, got {len(data_rows)}"
    assert "level1_accuracy" not in md
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rules", type=Path, default=ENGINE_ROOT / "docs/rule_snapshots/rules-v3-65fed0e9.json")
    p.add_argument("--models", type=Path, default=ENGINE_ROOT / "config/models.json")
    p.add_argument("--stage1-fields", default="definition")
    p.add_argument("--candidate-k", type=int, default=8)
    p.add_argument("--tag", required=True, help="run name suffix under results/engine-jev/test-<tag>")
    p.add_argument("--s2-inst-file", type=Path)
    p.add_argument("--preserve-order", action="store_true")
    p.add_argument("--s2-instructions-literal")
    p.add_argument("--fallback-max-rank", type=int)
    p.add_argument("--out-md", type=Path, default=ENGINE_ROOT / "docs/test-report.md")
    p.add_argument("--csv-out", type=Path, default=ENGINE_ROOT / "docs/test-per-category.csv")
    p.add_argument("--reference-summary", type=Path, default=ENGINE_ROOT.parent / "results/engine-jev/engine-llm-test-reference.json")
    args = p.parse_args()

    results_dir = ENGINE_ROOT.parent / "results/engine-jev"
    cache_dir = results_dir / f"test-s1-{args.stage1_fields.replace(',', '-')}"
    run_dir = results_dir / f"test-{args.tag}"

    common = [
        "--split", "test",
        "--rules", str(args.rules.resolve()),
        "--models", str(args.models.resolve()),
        "--stage1-fields", args.stage1_fields,
    ]
    build_or_resume_s1_cache(cache_dir, common, total_expected=1961)

    s2_common = [
        "--split", "test",
        "--rules", str(args.rules.resolve()),
        "--models", str(args.models.resolve()),
        "--stage1-fields", args.stage1_fields,
        "--stage1-cache", str(cache_dir.resolve()),
    ]
    extra_flags: list[str] = []
    if args.s2_inst_file:
        extra_flags += ["--stage2-instructions", "@" + str(args.s2_inst_file.resolve())]
    if args.s2_instructions_literal:
        extra_flags += ["--stage2-instructions", args.s2_instructions_literal]
    if args.preserve_order:
        extra_flags.append("--stage2-preserve-order")
    if args.fallback_max_rank is not None:
        extra_flags += ["--fallback-max-rank", str(args.fallback_max_rank)]

    run_or_resume_s2(run_dir, s2_common, args.candidate_k, extra_flags)
    notes = [
        "- **数据与来源**：`data/dataset/test.jsonl` 全量 **1,961 条** test 样本；调优与规则/参数挑选仅在 train 上完成，冻结后才运行本验收批次。",
        f"- **配置冻结**：规则快照 `{args.rules}`（SHA-256 见 `run.json` 的 `rules_sha256`），`candidate_k={args.candidate_k}`，Stage 1 字段 `{args.stage1_fields}`。",
    ]
    summary = write_official_outputs(run_dir, args.out_md, args.csv_out, "engine-jev 正式测试集验收报告（test）", notes, args.reference_summary)
    print(json.dumps({k: summary[k] for k in ("total", "expected_total", "missing", "complete", "top1", "top5", "top10")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
