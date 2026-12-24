"""Human-readable level-2 Top-1/5/10 Markdown run reports (no level1 scoring)."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

COLUMNS = (
    "level2",
    "support",
    "top1_correct",
    "top1_accuracy",
    "top5_correct",
    "top5_accuracy",
    "top10_correct",
    "top10_accuracy",
    "predicted_top1",
)


def _fmt_rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def build_run_report_markdown(
    summary: dict,
    manifest: dict,
    *,
    title: str,
    notes: Iterable[str] = (),
) -> str:
    ms = manifest.get("model_settings", {})
    rf = ms.get("response_format")
    rf_sha = (
        hashlib.sha256(
            json.dumps(rf, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if rf is not None
        else None
    )
    total = summary["total"]
    expected_total = summary.get("expected_total", total)
    missing = summary.get("missing", expected_total - total)
    per = summary.get("per_category", {})
    supported = [(k, v) for k, v in per.items() if v["support"] > 0]
    supported.sort(key=lambda kv: (-kv[1]["support"], kv[0]))

    lines = [
        f"# {title}",
        "",
        "## 1. 总体指标（仅二级分类，不含一级准确率）",
        "",
        f"- **Top-1 准确率**：`{summary['top1']:.4f}`（{_pct(summary['top1'])}，"
        f"命中 {summary.get('top1_correct', summary.get('level2_correct'))}/{total}）",
        f"- **Top-5 准确率**：`{summary['top5']:.4f}`（{_pct(summary['top5'])}，"
        f"命中 {summary.get('top5_correct', 0)}/{total}）",
        f"- **Top-10 准确率**：`{summary['top10']:.4f}`（{_pct(summary['top10'])}，"
        f"命中 {summary.get('top10_correct', 0)}/{total}）",
        f"- **样本口径**：`total`（成功预测样本数）= **{total}**，`expected_total` = **{expected_total}**，"
        f"`missing` = **{missing}**，`failed` = **{summary.get('failed', 0)}**，"
        f"`unattempted` = **{summary.get('unattempted', 0)}**，`complete` = **{summary['complete']}**。"
        + (
            " 以上 Top-1/5/10 分母均为成功样本 `total`；有缺失样本时不能仅看子集准确率下结论。"
            if missing
            else " 本次无缺失样本，分母即全部预期样本。"
        ),
        f"- **类别层面（Top-1 口径）**：有样本类别数 `categories_with_support` = "
        f"{summary.get('categories_with_support')}；`macro_category_accuracy` = "
        f"{_fmt_rate(summary.get('macro_category_accuracy'))}；`categories_ge_90_top1` = "
        f"{summary.get('categories_ge_90_top1')}（其中含大量小 support 类全对，详见分档表）。",
        "",
        "### ≥90% 类别分档统计（Top-1，容差 0.9 - 1e-12）",
        "",
        "| 最低 support 门槛 | eligible 类别数 | met_90 类别数 | ratio |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in ("1", "3", "5", "10", "20"):
        row = summary.get("categories_ge_90_by_min_support", {}).get(
            key, {"eligible": 0, "met_90": 0, "ratio": None}
        )
        lines.append(
            f"| {key} | {row['eligible']} | {row['met_90']} | {_fmt_rate(row['ratio'])} |"
        )

    fb = summary.get("fallbacks", {}).get("others")
    if fb is not None:
        lines.extend(
            [
                "",
                "### `others` 兜底类（Top-1 口径）",
                "",
                f"- `support` = {fb['support']}，`correct` = {fb['correct']}，"
                f"召回率 `recall` = {_fmt_rate(fb['recall'])}，`predicted` = {fb['predicted']}，"
                f"精确率 `precision` = {_fmt_rate(fb['precision'])}。",
            ]
        )

    tok = summary.get("tokens", {})
    lat_req = summary.get("latency_ms", {}).get("request", {})
    lat_e2e = summary.get("latency_ms", {}).get("sample_end_to_end", {})
    conc = manifest.get("concurrency", summary.get("concurrency", 1))
    lines.extend(
        [
            "",
            "## 2. 重试、Token 与延迟（延迟仅供记录，注明负载条件）",
            "",
            f"- 并发设置：`concurrency = {conc}`"
            + ("（非串行运行，单请求延迟受并发排队影响，不与串行基准直接比较）" if conc != 1 else ""),
            f"- Token 总量：prompt_tokens = {tok.get('prompt_tokens')}，"
            f"completion_tokens = {tok.get('completion_tokens')}（含模型 reasoning token），"
            f"total_tokens = {tok.get('total_tokens')}；"
            f"样本均值：prompt = {tok.get('mean_prompt_tokens')}，"
            f"completion = {tok.get('mean_completion_tokens')}。",
            f"- 单次请求往返 `latency_ms.request`（ms）：mean={lat_req.get('mean_ms')}、"
            f"p50={lat_req.get('p50_ms')}、p95={lat_req.get('p95_ms')}、"
            f"min={lat_req.get('min_ms')}、max={lat_req.get('max_ms')}。",
            f"- 单样本端到端 `latency_ms.sample_end_to_end`（ms）：mean={lat_e2e.get('mean_ms')}、"
            f"p50={lat_e2e.get('p50_ms')}、p95={lat_e2e.get('p95_ms')}。",
            "",
            "## 3. 冻结配置与指纹（复现凭据）",
            "",
            f"- 模型：`{ms.get('model')}`，`base_url`：`{ms.get('base_url')}`，`backend`：`{ms.get('backend')}`",
            f"- 生成参数：`temperature={ms.get('temperature')}`、`max_tokens={ms.get('max_tokens')}`、"
            f"`reasoning_effort={ms.get('reasoning_effort')}`、`enable_thinking={ms.get('enable_thinking')}`、"
            f"`timeout={ms.get('timeout')}`",
            f"- `response_format` 类型：`{rf.get('type') if isinstance(rf, dict) else rf}`"
            + (f"，完整对象 SHA-256：`{rf_sha}`" if rf_sha else ""),
            f"- 规则文件 SHA-256：`{manifest.get('rules_sha256')}`",
            f"- Prompt 模式与版本：`{manifest.get('prompt_mode')}` / `PROMPT_VERSION={manifest.get('prompt_version')}`，"
            f"`prompt_sha256`：`{manifest.get('prompt_sha256')}`",
            f"- 数据集划分与抽样：`split={manifest.get('split')}`，`limit={manifest.get('limit')}`，"
            f"`seed={manifest.get('seed')}`，`dataset_sha256={manifest.get('dataset_sha256')}`",
            f"- 样本指纹：`cases_fingerprint={manifest.get('cases_fingerprint')}`",
        ]
    )
    extra = list(notes)
    if extra:
        lines.extend(["", "## 运行说明与负载备注", ""])
        lines.extend(f"- {note}" for note in extra)

    header = "| " + " | ".join(COLUMNS) + " |"
    sep = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    lines.extend(
        [
            "",
            f"## 4. 逐二级类别 Top-1 / Top-5 / Top-10 完整表（support > 0，共 {len(supported)} 类）",
            "",
            f"`per_category` 与 `per_category.csv` 包含全部 {len(per)} 个二级标签（含 support=0 的类）；"
            "下表嵌入全部 `support > 0` 类别，按 support 降序排列。准确率列为 `correct / support` 的 4 位小数（原值见 JSON/CSV）。",
            "",
            header,
            sep,
        ]
    )
    for label, row in supported:
        safe = label.replace("|", "\\|")
        lines.append(
            f"| {safe} | {row['support']} | {row['top1_correct']} | {_fmt_rate(row['top1_accuracy'])} "
            f"| {row['top5_correct']} | {_fmt_rate(row['top5_accuracy'])} "
            f"| {row['top10_correct']} | {_fmt_rate(row['top10_accuracy'])} | {row['predicted_top1']} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_run_report(
    path: Path,
    summary: dict,
    manifest: dict,
    *,
    title: str,
    notes: Iterable[str] = (),
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        build_run_report_markdown(summary, manifest, title=title, notes=notes),
        encoding="utf-8",
    )
