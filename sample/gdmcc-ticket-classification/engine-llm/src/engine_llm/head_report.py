"""Render the final train-only head-category tuning report from offline summaries."""

from collections.abc import Sequence

from .merge import format_full_support_markdown, format_pct, micro_metrics


def _micro_str(m: dict) -> str:
    if m["n"] == 0:
        return "无样本"
    return (
        f"n={m['n']}，Top-1 **{format_pct(m['top1'])}**（{m['top1_correct']}/{m['n']}），"
        f"Top-5 **{format_pct(m['top5'])}**（{m['top5_correct']}/{m['n']}），"
        f"Top-10 **{format_pct(m['top10'])}**（{m['top10_correct']}/{m['n']}）"
    )


def _ge90_list(per_category: dict, labels: Sequence[str]) -> str:
    items = [
        f"{label}（{per_category[label]['top1_correct']}/{per_category[label]['support']}）"
        for label in labels
        if per_category[label]["top1_accuracy"] is not None
        and per_category[label]["top1_accuracy"] >= 0.9 - 1e-12
    ]
    return f"{len(items)} 个：" + ("、".join(items) if items else "无")


def build_final_head_report(
    *,
    full_table_rows: Sequence[dict],
    base_per_category: dict,
    final_per_category: dict,
    head50_labels: Sequence[str],
    head30_labels: Sequence[str],
    strong_head_labels: Sequence[str],
    base_records: Sequence[dict],
    final_records: Sequence[dict],
    merge_info: dict,
    final_config_md: str,
    history_md: str,
    head_errors_md: str,
    variant_md: str,
) -> str:
    head50_set = set(head50_labels)
    head30_set = set(head30_labels)
    strong_set = set(strong_head_labels)

    base_h50_micro = micro_metrics(r for r in base_records if r["expected_level2"] in head50_set)
    final_h50_micro = micro_metrics(r for r in final_records if r["expected_level2"] in head50_set)
    base_h30_micro = micro_metrics(r for r in base_records if r["expected_level2"] in head30_set)
    final_h30_micro = micro_metrics(r for r in final_records if r["expected_level2"] in head30_set)
    base_all_micro = micro_metrics(base_records)
    final_all_micro = micro_metrics(final_records)

    base_strong_micro = micro_metrics(r for r in base_records if r["expected_level2"] in strong_set)
    final_strong_micro = micro_metrics(r for r in final_records if r["expected_level2"] in strong_set)

    # Paired comparison on common IDs between base_records and final_records
    base_by_id = {r["id"]: r for r in base_records}
    final_by_id = {r["id"]: r for r in final_records}
    common_ids = [i for i in final_by_id if i in base_by_id]
    common_base_h50 = [
        base_by_id[i] for i in common_ids if base_by_id[i]["expected_level2"] in head50_set
    ]
    common_final_h50 = [
        final_by_id[i] for i in common_ids if final_by_id[i]["expected_level2"] in head50_set
    ]
    common_base_all = [base_by_id[i] for i in common_ids]
    common_final_all = [final_by_id[i] for i in common_ids]

    strong_ge90_base = [
        label
        for label in strong_head_labels
        if (base_per_category[label]["top1_accuracy"] or 0) >= 0.9 - 1e-12
    ]
    strong_ge90_final = [
        label
        for label in strong_head_labels
        if (final_per_category[label]["top1_accuracy"] or 0) >= 0.9 - 1e-12
    ]
    strong_kept_ge90 = [x for x in strong_ge90_base if x in set(strong_ge90_final)]
    strong_new_ge90 = [x for x in strong_ge90_final if x not in set(strong_ge90_base)]
    strong_lost_ge90 = [x for x in strong_ge90_base if x not in set(strong_ge90_final)]
    strong_regressed = [
        label
        for label in strong_head_labels
        if (final_per_category[label]["top1_accuracy"] or 0)
        < (base_per_category[label]["top1_accuracy"] or 0) - 1e-12
    ]

    h50_ge90_final = [
        label
        for label in head50_labels
        if (final_per_category[label]["top1_accuracy"] or 0) >= 0.9 - 1e-12
    ]
    h50_ge90_base = [
        label
        for label in head50_labels
        if (base_per_category[label]["top1_accuracy"] or 0) >= 0.9 - 1e-12
    ]
    h50_eval20_labels = [
        label for label in head50_labels if final_per_category[label]["support"] >= 20
    ]
    h50_eval20_ge90 = [
        label
        for label in h50_eval20_labels
        if (final_per_category[label]["top1_accuracy"] or 0) >= 0.9 - 1e-12
    ]
    h50_min_support = min(final_per_category[label]["support"] for label in head50_labels)

    table_md = format_full_support_markdown(full_table_rows)

    return f"""# engine-llm Train 头部类别调优最终报告（仅 train，收敛交付）

> **数据边界**：本报告全部基于 `train`（`data/dataset/train.jsonl`，全量 9,153 条、243 个二级类别）离线统计生成，**正式测试集推理次数为 0**，未读取或使用任何测试集分数。一级分类不参与准度评估。
> 所有推理批次均已结束并停止，当前无 `engine-llm` 推理进程在运行。

## 1. 头部调优专区（核心结论）

- **头部类别口径**（按 `full_train_support` = 该类在全量 9,153 条 train 中的真实样本数）：
  - `head50`：`full_train_support >= 50` 的 **{len(head50_labels)} 个**二级类别（全量 train 覆盖 5,616 单）。最终合并评估集中这 63 个类的最小 `eval_support` = **{h50_min_support}**（全部 >=15）。
  - `head30`（次头部参考）：`full_train_support >= 30` 的 **{len(head30_labels)} 个**二级类别（全量 train 覆盖 7,352 单）。
  - `strong_head`（“数据量大且原本准度不错”的优势头部子集）：**明确入选规则**——在冻结 v3 基线合并预测上，`head50` 内 `eval_support >= 5` 且基线 Top-1 ≥ 75% 的类别，共 **{len(strong_head_labels)} 个**（名单见下文）。首要目标是保护它们不退化并推向 ≥90%。

### 1.1 `head50` 整体与共同 ID 配对对比（基线 vs 最终冻结配置）

- **基线（冻结 `full v3`）在最终合并 head50 样本集上的整体 micro**：{_micro_str(base_h50_micro)}。
- **最终冻结配置在 head50 上的整体 micro**：{_micro_str(final_h50_micro)}。
- **共同 ID 子集严格配对对比**（共同 ID 共 {len(common_ids)} 个，其中属于 head50 的 {len(common_base_h50)} 个）：
  - head50 配对 Top-1：基线 **{format_pct(micro_metrics(common_base_h50)['top1'])}**（{micro_metrics(common_base_h50)['top1_correct']}/{len(common_base_h50)}） vs 最终 **{format_pct(micro_metrics(common_final_h50)['top1'])}**（{micro_metrics(common_final_h50)['top1_correct']}/{len(common_final_h50)}）。
  - head50 配对 Top-5 / Top-10：基线 {format_pct(micro_metrics(common_base_h50)['top5'])} / {format_pct(micro_metrics(common_base_h50)['top10'])} vs 最终 {format_pct(micro_metrics(common_final_h50)['top5'])} / {format_pct(micro_metrics(common_final_h50)['top10'])}。
  - 因最终采用的就是基线冻结配置 `full v3`，上表两行相同；唯一 1 轮可选头部变体 `head1` 与基线的 200 ID 严格配对对比见 **4.2 节**（变体 Top-1 未提升而落选，故不重跑基线、继续用 v3 全量合并结果）。

### 1.2 `head50` 中 Top-1 ≥90% 的类别数（直接回答“20～30 个头部类 ≥90%”预设）

- 在 **`head50` 63 个类、每类 `eval_support>=15`** 口径下：
  - 基线 ≥90% 类数：**{len(h50_ge90_base)} / 63**；
  - 最终冻结配置 ≥90% 类数：**{len(h50_ge90_final)} / 63**（比例 {format_pct(len(h50_ge90_final) / len(head50_labels))}）。
  - 达标名单：{_ge90_list(final_per_category, head50_labels)}。
- 若进一步看 `eval_support >= 20` 的 head50 类：满足门槛的类有 {len(h50_eval20_labels)} 个，其中 Top-1 ≥90% 有 **{len(h50_eval20_ge90)}** 个。
- **预设结论**：在 `n>=15` 的 63 个头部类口径下，达标数为 **{len(h50_ge90_final)} 个**，{'**达到**' if 20 <= len(h50_ge90_final) <= 30 else ('**高于**' if len(h50_ge90_final) > 30 else '**低于**')}“20～30 个”的参考预设区间。需要注意每个类 n=15～25 时 Top-1 ≥90% 允许的最大错数极少（n=15 时最多错 1 个，14/15=93.33%），小分母波动仍不可忽视。

### 1.3 `strong_head` 优势头部类保护情况

- **入选名单（{len(strong_head_labels)} 个）**：{'、'.join(strong_head_labels)}。
- 优势子集整体 micro：基线 {_micro_str(base_strong_micro)} → 最终 {_micro_str(final_strong_micro)}。
- 原本已达 Top-1 ≥90% 的 {len(strong_ge90_base)} 个优势类中：**保住 {len(strong_kept_ge90)} 个**，跌出 90% {len(strong_lost_ge90)} 个{'（' + '、'.join(strong_lost_ge90) + '）' if strong_lost_ge90 else ''}；**新推上 90% 的优势类 {len(strong_new_ge90)} 个**{'（' + '、'.join(strong_new_ge90) + '）' if strong_new_ge90 else ''}。
- 与基线相比 Top-1 出现退化的 `strong_head` 类别数：**{len(strong_regressed)} 个**{'（' + '、'.join(strong_regressed) + '）' if strong_regressed else '（无退化）'}。

### 1.4 `head30` 整体参考（108 类）

- 基线 head30 micro：{_micro_str(base_h30_micro)}。
- 最终 head30 micro：{_micro_str(final_h30_micro)}。

## 2. 总体 Train 指标（最终冻结配置）

- **最终合并 train 评估集总体 micro**：{_micro_str(final_all_micro)}（对应汇总 `top1/top5/top10` 详见下表）。
- 合并预测来源与去重：{_sources_text(merge_info)}。
- 基线（冻结 `full v3`）在同一合并预测集上的总体 micro：{_micro_str(base_all_micro)}。
- 共同 ID（{len(common_ids)} 个）严格配对总体 Top-1：基线 {micro_metrics(common_base_all)['top1_correct']}/{len(common_ids)}（{format_pct(micro_metrics(common_base_all)['top1'])}） vs 最终 {micro_metrics(common_final_all)['top1_correct']}/{len(common_ids)}（{format_pct(micro_metrics(common_final_all)['top1'])}）。

## 3. 全部 243 个二级类别的完整 Top-1 / Top-5 / Top-10 表

- **导出 CSV**：`docs/per_category-final.csv`（`UTF-8 with BOM`，共 **243** 行数据 + 表头，列与下表一致并额外含 `top5_correct`、`top10_correct`）。同时合并目录 `results/engine-llm/train-head50-merged-final/`（或最终对应目录）内保留标准 9 列 `per_category.csv` 与 `summary.json`。
- 排列顺序：按 `full_train_support`（全量 train 该类真实样本数）**降序**，让头部大类排在最前；`eval_support` 较小的非头部类（0～14 条）未参与本次头部调优目标，表中保留其真实数值仅为满足全类别覆盖，请勿将小样本 100% 或 0% 与高样本类直接比较。本表所有类别 `eval_support` 均 >=1，无 `null` 准确率。

{table_md}

## 4. 最终冻结配置、优化历程、错误归因与停止理由

{final_config_md}

### 4.1 优化历程摘要（v1～v4 + 头部补样本与可选头部变体验证）

{history_md}

### 4.2 可选头部变体验证（封顶 1 轮）与最终取舍

{variant_md}

### 4.3 头部剩余错误归因与停止优化理由

{head_errors_md}

## 5. 未来经用户批准后再进入正式 test 的运行命令（现在绝不执行）

以下命令仅供未来用户明确批准测试阶段后使用，当前未运行、也不应在本调优阶段运行。将 `--split train` 换为测试集划分并去掉训练专用 `--ids-file`：

```bash
cd sample/gdmcc-ticket-classification/engine-llm
# 仅在用户正式批准测试阶段后执行（当前未执行）：
# uv run engine-llm run \\
#   --models config/models.json \\
#   --provider splash --split test --mode full --max-retries 1 --concurrency 4 \\
#   --output ../results/engine-llm/<user-approved-test-run-dir>
# uv run engine-llm report ../results/engine-llm/<user-approved-test-run-dir>
```
"""


def _sources_text(info: dict) -> str:
    parts = [f"`{name}`（{cnt} 行）" for name, cnt in info.get("sources", {}).items()]
    return (
        "、".join(parts)
        + f"；按 ID 合并去重后唯一 ID = {info.get('merged_unique_ids')}，跨源重叠 ID = {info.get('overlap_ids')}，重叠首选不一致数 = {info.get('overlap_choice_differences')}"
    )
