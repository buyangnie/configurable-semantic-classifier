"""Write per-category CSV and Markdown tables from summary data."""

import csv
import json
from pathlib import Path


def _pct(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def write_category_tables(output_dir: str | Path, per_category: dict) -> None:
    out = Path(output_dir)
    csv_path = out / "per_category.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "level2",
                "support",
                "correct",
                "predicted",
                "accuracy",
                "top1_correct",
                "top1_accuracy",
                "top5_correct",
                "top5_accuracy",
                "top10_correct",
                "top10_accuracy",
                "predicted_top1",
            ]
        )
        for code, entry in per_category.items():
            writer.writerow(
                [
                    code,
                    entry["support"],
                    entry["correct"],
                    entry["predicted"],
                    "" if entry["accuracy"] is None else entry["accuracy"],
                    entry.get("top1_correct", entry["correct"]),
                    "" if entry.get("top1_accuracy", entry["accuracy"]) is None else entry.get("top1_accuracy", entry["accuracy"]),
                    entry.get("top5_correct", 0),
                    "" if entry.get("top5_accuracy") is None else entry["top5_accuracy"],
                    entry.get("top10_correct", 0),
                    "" if entry.get("top10_accuracy") is None else entry["top10_accuracy"],
                    entry.get("predicted_top1", entry["predicted"]),
                ]
            )

    supported = [
        (code, entry)
        for code, entry in per_category.items()
        if entry["support"] > 0
    ]
    supported.sort(key=lambda item: (-item[1]["support"], item[0]))
    lines = [
        "# 二级类别逐类准确度（support > 0）",
        "",
        f"- 共 {len(supported)} 个有支持样本的二级类别；全量 {len(per_category)} 类见 `per_category.csv` 与 `summary.json`。",
        "- Top-K 基于 Stage 2 `stage2_scores` 精排候选排序；`topK_accuracy = topK_correct / support`（仅评二级）。",
        "",
        "| level2 | support | top1_correct | top1_accuracy | top5_correct | top5_accuracy | top10_correct | top10_accuracy | predicted_top1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for code, entry in supported:
        lines.append(
            f"| {code} | {entry['support']} "
            f"| {entry.get('top1_correct', entry['correct'])} | {_pct(entry.get('top1_accuracy', entry['accuracy']))} "
            f"| {entry.get('top5_correct', 0)} | {_pct(entry.get('top5_accuracy'))} "
            f"| {entry.get('top10_correct', 0)} | {_pct(entry.get('top10_accuracy'))} "
            f"| {entry.get('predicted_top1', entry['predicted'])} |"
        )
    (out / "per_category.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_split_report_markdown(
    run_dir: str | Path,
    *,
    title: str,
    subtitle_lines: list[str],
) -> str:
    """Render a human-readable test report embedding support>0 Top-1/5/10 rows."""
    out = Path(run_dir)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    manifest_path = out / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    lat = summary["latency_ms"]
    lines = [
        f"# {title}",
        "",
        *subtitle_lines,
        "",
        "## 运行与配置",
        "",
        f"- split：`{manifest.get('split')}`，K = `{manifest.get('candidate_k')}`，`stage1_fields` = `{manifest.get('stage1_fields')}`",
        f"- rules_sha256：`{manifest.get('rules_sha256')}`",
        f"- full_rules_signature：`{manifest.get('full_rules_signature')}`",
        f"- stage1_signature：`{manifest.get('stage1_signature')}`",
        f"- 模型：`{manifest.get('model_settings', {}).get('model')}`，timeout={manifest.get('model_settings', {}).get('timeout')}，max_request_bytes={manifest.get('model_settings', {}).get('max_request_bytes')}",
        f"- `expected_total={summary.get('expected_total')}`，`total={summary['total']}`，`missing={summary.get('missing')}`，`complete={summary.get('complete')}`",
        "",
        "## 总体二级指标（只评二级，不评一级）",
        "",
        "| 指标 | 数值 | 口径 |",
        "| --- | ---: | --- |",
        f"| Top-1 | {summary['top1']:.4f} | Stage 2 `stage2_scores` 第 1 名（候选池内） |",
        f"| Top-5 | {summary['top5']:.4f} | 真值进入 Stage 2 前 5 名（候选池内） |",
        f"| Top-10 | {summary['top10']:.4f} | 真值进入 Stage 2 前 10 名（候选池内） |",
        f"| Stage 1 Top-1（参考） | {summary['stage1_top1']:.4f} | 全 243 类粗筛第 1 名 |",
        f"| Stage 1 Top-5（参考） | {summary['stage1_top5']:.4f} | 全 243 类粗筛前 5 名 |",
        f"| Stage 1 Top-10（参考） | {summary['stage1_top10']:.4f} | 全 243 类粗筛前 10 名 |",
        f"| 粗筛 Top-K 召回 `stage1_k_recall` | {summary['stage1_k_recall']:.4f} | 真值进入 shortlist |",
        f"| 候选覆盖率 `candidate_recall` | {summary['candidate_recall']:.4f} | 真值进入含强制兜底的 Stage 2 候选池 |",
        f"| 平均候选池大小 `candidate_pool_mean` | {summary['candidate_pool_mean']:.3f} | K + 强制兜底；Stage 2 Top-10 受池子上限约束 |",
        f"| `macro_category_accuracy` | {summary['macro_category_accuracy']} | 仅 support>0 类别的 Top-1 简单平均 |",
        f"| `categories_ge_90_top1` | {summary['categories_ge_90_top1']} | 有样本类别中 Top-1 >= 90% 的类数 |",
        "",
        "### 时延（ms，当前并发负载下测量，不作为无争用基准）",
        "",
        "| 阶段 | mean | p50 | p95 | max |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Stage 1 | {lat['stage1']['mean_ms']} | {lat['stage1']['p50_ms']} | {lat['stage1']['p95_ms']} | {lat['stage1']['max_ms']} |",
        f"| Stage 2 | {lat['stage2']['mean_ms']} | {lat['stage2']['p50_ms']} | {lat['stage2']['p95_ms']} | {lat['stage2']['max_ms']} |",
        f"| 两阶段合计 | {lat['total_model']['mean_ms']} | {lat['total_model']['p50_ms']} | {lat['total_model']['p95_ms']} | {lat['total_model']['max_ms']} |",
        "",
        "### `others` 切片与 Top 混淆对",
        "",
        f"- `fallbacks`：`{json.dumps(summary.get('fallbacks', {}), ensure_ascii=False)}`",
        f"- 高频混淆 Top 10：`{json.dumps(summary.get('top_confusions', [])[:10], ensure_ascii=False)}`",
        "",
        "## 逐二级类别 Top-1 / Top-5 / Top-10（仅列 support > 0）",
        "",
        f"- 共 {summary['categories_with_support']} 个 support>0 类别；全部 {len(summary['per_category'])} 类（含 support=0）见 `{out / 'per_category.csv'}`、`{out / 'per_category.md'}` 与 `summary.json` 的 `per_category`。",
        "- 口径：对真值为该类的 `support` 条样本，统计真值进入 Stage 2 `stage2_scores` 前 K 名的 `topK_correct`，`topK_accuracy = topK_correct / support`。",
        "",
        "| level2 | support | top1_correct | top1_accuracy | top5_correct | top5_accuracy | top10_correct | top10_accuracy | predicted_top1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = [
        (code, entry)
        for code, entry in summary["per_category"].items()
        if entry["support"] > 0
    ]
    rows.sort(key=lambda item: (-item[1]["support"], item[0]))
    for code, entry in rows:
        lines.append(
            f"| {code} | {entry['support']} "
            f"| {entry['top1_correct']} | {_pct(entry['top1_accuracy'])} "
            f"| {entry['top5_correct']} | {_pct(entry['top5_accuracy'])} "
            f"| {entry['top10_correct']} | {_pct(entry['top10_accuracy'])} "
            f"| {entry['predicted_top1']} |"
        )
    return "\n".join(lines) + "\n"
