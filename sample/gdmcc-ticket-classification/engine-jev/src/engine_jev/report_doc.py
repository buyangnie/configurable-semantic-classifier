"""Render formal level2-only Markdown scorecards (Top-1/5/10 for all 243 categories)."""

from collections.abc import Mapping, Sequence

from .head_metrics import compute_head_metrics


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def _pp(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:+.2f} pp"


def render_official_report(
    summary: Mapping,
    manifest: Mapping,
    records: Sequence[dict],
    *,
    title: str,
    full_train_support: Mapping[str, int],
    head50: Sequence[str],
    head30: Sequence[str],
    notes: Sequence[str] = (),
    reference: Mapping | None = None,
    reference_head: Mapping | None = None,
) -> str:
    per_cat = summary["per_category"]
    n = summary["total"]
    expected = summary.get("expected_total", n)
    missing = summary.get("missing", max(0, expected - n))
    complete = summary.get("complete", missing == 0)

    head = compute_head_metrics(
        records,
        head50=head50,
        head30=head30,
        categories=list(per_cat),
    )
    h50 = head["head50"]
    h30 = head["head30"]

    lines = [
        f"# {title}",
        "",
        "- **评估对象**：仅评 243 个二级分类（一级分类由本地 `label_meta` 映射带出，不参与任何准度指标）。",
        "- **逐类准确度口径**：`topK_accuracy = topK_correct / support`，其中 `topK_correct` 为真值进入 Stage 2 `stage2_scores` 前 K 名的样本数，`top1` 与 `choice_level2` 一致。",
        *notes,
        "",
        "## 1. 验收结论与总体成绩单",
        "",
        f"- 样本完成情况：`expected_total = {expected}`，`total（成功） = {n}`，`missing = {missing}`，`complete = {complete}`。",
        f"- 二级 Top-1 = **{_pct(summary['top1'])}**（{summary['level2_correct']}/{n}），Top-5 = **{_pct(summary['top5'])}**（{round(summary['top5'] * n)}/{n}），Top-10 = **{_pct(summary['top10'])}**（{round(summary['top10'] * n)}/{n}）。",
        "",
        "| 指标 | 本引擎 | 参考基线(engine-llm) | 差值 | 口径说明 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    ref_rows = [
        ("top1", "二级 Top-1", "Stage 2 `stage2_scores` 第 1 名"),
        ("top5", "二级 Top-5", "真值进入 Stage 2 前 5 名（候选池内）"),
        ("top10", "二级 Top-10", "真值进入 Stage 2 前 10 名（候选池内）"),
    ]
    for key, label, desc in ref_rows:
        v = summary[key]
        rv = reference.get(key) if reference else None
        delta = (v - rv) if rv is not None else None
        lines.append(f"| {label} | {_pct(v)} | {_pct(rv)} | {_pp(delta)} | {desc} |")

    lines += [
        f"| 逐类 Top-1 宏平均 `macro_category_accuracy` | {_pct(summary.get('macro_category_accuracy'))} | {_pct(reference.get('macro_category_accuracy')) if reference else '—'} | — | 仅对 support>0 的 {summary['categories_with_support']} 个类取算术平均 |",
        f"| Top-1 ≥90% 类别数 `categories_ge_90_top1` | {summary['categories_ge_90_top1']} | {reference.get('categories_ge_90_top1') if reference else '—'} | — | 分母为 support>0 的 {summary['categories_with_support']} 类 |",
        f"| 全 243 类粗筛 Top-1（参考） | {_pct(summary['stage1_top1'])} | — | — | Stage 1 在全部 243 类中的第 1 名 |",
        f"| 全 243 类粗筛 Top-5（参考） | {_pct(summary['stage1_top5'])} | — | — | Stage 1 在全部 243 类中的前 5 名 |",
        f"| 全 243 类粗筛 Top-10（参考） | {_pct(summary['stage1_top10'])} | — | — | Stage 1 在全部 243 类中的前 10 名 |",
        f"| 粗筛 Top-{manifest.get('candidate_k')} 查全率 `stage1_k_recall` | {_pct(summary['stage1_k_recall'])} | — | — | 真值进入 Top-K 短名单的比例（精排理论上限） |",
        f"| 候选池覆盖率 `candidate_recall` | {_pct(summary['candidate_recall'])} | — | — | 真值进入含兜底规则的 Stage 2 候选池比例 |",
        "",
        "> 候选池与 Top-5/Top-10 口径说明：Stage 2 精排候选池由 `shortlist`（Top-K）与兜底候选规则组成，本次 `candidate_pool_mean = "
        f"{summary['candidate_pool_mean']:.2f}`。Stage 2 的 Top-5/Top-10 在该候选池内计算，不等同于全 243 类自排序前 5/前 10（表中已另列全 243 类粗筛 Top-K 供对照）。",
        "",
        "### 1.1 达到 Top-1 ≥90% 的类别数分档统计",
        "",
        "| 最低 support 门槛 | 达标类数 / 可评类数 | 占比 |",
        "| ---: | ---: | ---: |",
    ]
    for min_s, entry in summary["categories_ge_90_by_min_support"].items():
        ratio = entry["ratio"]
        lines.append(
            f"| {min_s} | {entry['met_90']} / {entry['eligible']} | {_pct(ratio)} |"
        )

    lines += [
        "",
        "## 2. 头部类别专区（按全量 train support 划档）",
        "",
        "| 头部集合 | 类数 | 本 split 样本数 | Top-1 | Top-5 | Top-10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| `head50`（train support≥50） | {h50['classes']} | {h50['eval_total']} | {_pct(h50['top1'])} | {_pct(h50['top5'])} | {_pct(h50['top10'])} |",
        f"| `head30`（train support≥30） | {h30['classes']} | {h30['eval_total']} | {_pct(h30['top1'])} | {_pct(h30['top5'])} | {_pct(h30['top10'])} |",
    ]
    rh50 = (reference_head or {}).get("head50")
    if rh50:
        lines.append(
            f"| 参考 engine-llm `head50` | {rh50.get('classes', 63)} | {rh50.get('eval_total', '—')} | {_pct(rh50.get('top1'))} | {_pct(rh50.get('top5'))} | {_pct(rh50.get('top10'))} |"
        )
    lines.append("")

    ge90_h50 = [
        code
        for code in head50
        if per_cat[code]["support"] > 0
        and per_cat[code]["accuracy"] is not None
        and per_cat[code]["accuracy"] >= 0.9 - 1e-12
    ]
    ge90_min15 = head["head50_ge90_min15"]
    lines += [
        f"- `head50` 中 Top-1 ≥90% 的类（全部有支持样本，分母 {h50['classes']}）：**{len(ge90_h50)} 个**；其中 `eval_support>=15` 口径下达标 **{ge90_min15['met_90']} / {ge90_min15['eligible']}** 个。",
        "- 达标头部类名单：" + ("、".join(ge90_h50) if ge90_h50 else "无"),
        "",
        "## 3. `others` 兜底切片、高频混淆与时延",
        "",
    ]
    fb = summary.get("fallbacks", {}).get("others")
    if fb:
        lines.append(
            f"- `others`：真实样本 {fb['support']} 条，首选判为 `others` 共 {fb['predicted']} 条，正确 {fb['correct']} 条；召回率 = {_pct(fb['recall'])}，精确率 = {_pct(fb['precision'])}。"
        )
    confs = summary.get("top_confusions", [])[:15]
    if confs:
        lines += [
            "",
            "| 预期类别 | 预测类别 | 次数 |",
            "| --- | --- | ---: |",
        ]
        for c in confs:
            lines.append(f"| {c['expected']} | {c['predicted']} | {c['count']} |")

    lat = summary.get("latency_ms", {})
    if lat:
        lines += [
            "",
            "时延（毫秒，含当前负载影响，非无争用基准）：",
            "",
            "| 阶段 | mean | p50 | p95 | max |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| Stage 1 | {lat['stage1']['mean_ms']} | {lat['stage1']['p50_ms']} | {lat['stage1']['p95_ms']} | {lat['stage1']['max_ms']} |",
            f"| Stage 2 | {lat['stage2']['mean_ms']} | {lat['stage2']['p50_ms']} | {lat['stage2']['p95_ms']} | {lat['stage2']['max_ms']} |",
        ]

    lines += [
        "",
        "## 4. 冻结配置与可复现信息",
        "",
        f"- split：`{manifest.get('split')}`，`candidate_k` = {manifest.get('candidate_k')}，`stage1_fields` = `{manifest.get('stage1_fields')}`",
        f"- `rules_sha256`：`{manifest.get('rules_sha256')}`",
        f"- `stage1_signature`：`{manifest.get('stage1_signature')}`",
        f"- `full_rules_signature`：`{manifest.get('full_rules_signature')}`",
        f"- 模型：`{manifest.get('model_settings', {}).get('model')}`，`base_url` = `{manifest.get('model_settings', {}).get('base_url')}`，`max_request_bytes` = {manifest.get('model_settings', {}).get('max_request_bytes')}",
        f"- Stage 2 附加参数：`stage2_preserve_order={manifest.get('stage2_preserve_order', False)}`，`fallback_max_rank={manifest.get('fallback_max_rank')}`，自定义 `stage2_instructions` = {('是' if manifest.get('stage2_instructions') else '否')}",
        "",
        "## 5. 全部 243 个二级类别 Top-1 / Top-5 / Top-10 明细表",
        "",
        f"- 下表覆盖规则内**全部 {len(per_cat)} 个二级类别**，按全量 train 真实样本数 `full_train_support` 降序排列；其中 `support > 0` 的类别共 {summary['categories_with_support']} 个。",
        "- `full_train_support` 为该标签在全量 train 集中的样本总数；`support` 为本次评估集中的真实样本数；support 为 0 时准确率以 `—` 表示。",
        f"- 同目录 `per_category.csv`（UTF-8 BOM，{len(per_cat)} 行数据）与 `summary.json` 的 `per_category` 含完整机器可读数值。",
        "",
        "| level2 | full_train_support | support | top1_correct | top1_accuracy | top5_correct | top5_accuracy | top10_correct | top10_accuracy | predicted_top1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ordered = sorted(
        per_cat.items(),
        key=lambda kv: (-full_train_support.get(kv[0], 0), -kv[1]["support"], kv[0]),
    )
    for code, e in ordered:
        lines.append(
            f"| {code} | {full_train_support.get(code, 0)} | {e['support']} "
            f"| {e['top1_correct']} | {_pct(e['top1_accuracy'])} "
            f"| {e['top5_correct']} | {_pct(e['top5_accuracy'])} "
            f"| {e['top10_correct']} | {_pct(e['top10_accuracy'])} "
            f"| {e.get('predicted_top1', e['predicted'])} |"
        )
    return "\n".join(lines) + "\n"
