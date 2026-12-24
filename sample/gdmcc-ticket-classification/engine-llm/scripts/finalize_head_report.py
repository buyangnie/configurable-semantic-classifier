import argparse
import json
from collections import Counter
from pathlib import Path

from engine_llm.head_report import build_final_head_report
from engine_llm.merge import (
    format_pct,
    full_support_table,
    select_head_labels,
    select_strong_head,
    write_full_support_csv,
)
from engine_llm.rules import load_rules


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_preds(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _run_row(label: str, run_dir: Path) -> str:
    s = _read_json(run_dir / "summary.json")
    t5 = format_pct(s.get("top5"))
    t10 = format_pct(s.get("top10"))
    t1 = format_pct(s.get("top1"))
    macro = f"{s['macro_category_accuracy']:.4f}" if s.get("macro_category_accuracy") is not None else "—"
    ge90 = str(s.get("categories_ge_90_top1", "—"))
    lat = s.get("latency_ms", {}).get("model_call", {}).get("mean_ms")
    lat_s = f"{lat / 1000:.2f}s" if lat else "—"
    tok = s.get("tokens", {})
    pt = tok.get("mean_prompt_tokens")
    ct = tok.get("mean_completion_tokens")
    tok_s = f"{pt:.0f} / {ct:.1f}" if pt and ct else "—"
    return (
        f"| {label} | {s.get('total')}/{s.get('expected_total')} | {t1} | {t5} | {t10} | "
        f"{macro} | {ge90} | {tok_s} | {lat_s} |"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-merged-dir", type=Path, default=Path("../results/engine-llm/train-head50-merged-final"))
    ap.add_argument("--final-merged-dir", type=Path, default=Path("../results/engine-llm/train-head50-merged-final"))
    ap.add_argument("--base-manifest-dir", type=Path, default=Path("../results/engine-llm/train-n160-full-splash-v3"))
    ap.add_argument("--final-manifest-dir", type=Path, default=Path("../results/engine-llm/train-n160-full-splash-v3"))
    ap.add_argument("--out-md", type=Path, default=Path("docs/final-tuning-report.md"))
    ap.add_argument("--out-csv", type=Path, default=Path("docs/per_category-final.csv"))
    ap.add_argument("--variant-md-file", type=Path, default=None)
    args = ap.parse_args()

    rules = load_rules("config/rules.json")
    labels = list(rules.level_map)
    full_counts = Counter()
    for line in Path("../data/dataset/train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            full_counts[json.loads(line)["label"]["level2"]] += 1

    base_summary = _read_json(args.base_merged_dir / "summary.json")
    final_summary = _read_json(args.final_merged_dir / "summary.json")
    merge_info_path = args.final_merged_dir / "merge-info.json"
    merge_info = _read_json(merge_info_path) if merge_info_path.is_file() else {
        "sources": {"final_merged_dir": final_summary["total"]},
        "merged_unique_ids": final_summary["total"],
        "overlap_ids": 0,
        "overlap_choice_differences": 0,
    }
    base_records = _read_preds(args.base_merged_dir / "predictions.jsonl")
    final_records = _read_preds(args.final_merged_dir / "predictions.jsonl")
    final_manifest = _read_json(args.final_manifest_dir / "run.json")

    base_pc = base_summary["per_category"]
    final_pc = final_summary["per_category"]
    head50 = select_head_labels(full_counts, 50)
    head30 = select_head_labels(full_counts, 30)
    strong_head = select_strong_head(base_pc, head50, min_eval_support=5, min_top1=0.75)

    min_eval = min(final_pc[label]["support"] for label in labels)
    min_h50 = min(final_pc[label]["support"] for label in head50)
    if min_eval < 1:
        zero = [label for label in labels if final_pc[label]["support"] == 0]
        raise SystemExit(f"Refusing to write report: classes with eval_support=0: {zero}")
    if min_h50 < 15:
        raise SystemExit(f"Refusing to write report: head50 min eval_support={min_h50} < 15")

    rows = full_support_table(final_pc, full_counts, labels)
    write_full_support_csv(args.out_csv, rows)

    ms = dict(final_manifest["model_settings"])
    ms["response_format"] = "<JSON Schema 对象：完整结构见下行展开块>"
    ms_full = json.dumps(final_manifest["model_settings"], ensure_ascii=False, indent=2)
    rf = final_manifest["model_settings"]["response_format"]
    rf_summary = {
        "type": rf.get("type"),
        "name": rf.get("json_schema", {}).get("name"),
        "strict": rf.get("json_schema", {}).get("strict"),
        "schema_keys": list(rf.get("json_schema", {}).get("schema", {}).keys()),
        "labels_minItems": rf.get("json_schema", {}).get("schema", {}).get("properties", {}).get("labels", {}).get("minItems"),
        "labels_maxItems": rf.get("json_schema", {}).get("schema", {}).get("properties", {}).get("labels", {}).get("maxItems"),
        "labels_enum_count": len(rf.get("json_schema", {}).get("schema", {}).get("properties", {}).get("labels", {}).get("items", {}).get("enum", [])),
    }

    final_config_md = f"""
- **最终冻结模型与端点**：Splash 本地 OpenAI 兼容端点 `base_url = "{final_manifest['model_settings'].get('base_url')}"`，`model = "{final_manifest['model_settings'].get('model')}"`，`backend = "{final_manifest.get('backend', final_manifest['model_settings'].get('backend'))}"`。
- **冻结配置文件**：`config/models.json`（默认模型配置 `label_enum` 展开后与 manifest 中完整 `model_settings` 完全一致；下方 JSON 已完整展开）。
- **规则与 Prompt 指纹**：
  - `rules_sha256` = `{final_manifest['rules_sha256']}`（规则文件未改动，规则定义本身 SHA 不变）；
  - `prompt_version` = `{final_manifest['prompt_version']}`，`prompt_mode` = `{final_manifest['prompt_mode']}`，`prompt_sha256` = `{final_manifest['prompt_sha256']}`；
  - 推理参数：`max_retries` 按批次清单、`concurrency=4`；裁决口径 `choice_level2 = ranked_labels[0]`。
- **精确 `model_settings`**（`response_format` 内嵌 243 标签完整 JSON Schema）：

```json
{ms_full}
```

- `response_format` 结构摘要（核对用）：`{json.dumps(rf_summary, ensure_ascii=False)}`。

#### 精确复现命令（仅 train）

```bash
cd sample/gdmcc-ticket-classification/engine-llm
caffeinate -dims uv run engine-llm run \\
  --models config/models.json \\
  --provider splash --split train --mode {final_manifest['prompt_mode']} \\
  --max-retries 1 --concurrency 4 \\
  --ids-file <train-ids.txt> \\
  --output <new-train-run-dir>
uv run engine-llm report <new-train-run-dir>
```
"""

    history_md = '以下 160 条子集版本均在同一批 160 个 train ID 上配对（v4 中止部分集按实际完成数标注，仅作参考）：\n\n| 版本 / 模式 | 完成/预期 | Top-1 | Top-5 | Top-10 | macro Top1 | ≥90% 类数（无门槛） | 平均 prompt/completion token | 平均单次调用 |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n| v1 `full`（单标签契约参考，仅 Top-1） | 160/160 | 71.25%（114/160） | — | — | — | — | — | — |\n| v2 `full`（10 标签排序契约在候选前） | 160/160 | 68.75% | 94.38% | 96.88% | 0.7227 | 61 | 29508 / 411.7 | 20.29s |\n| v2 `compact`（精简判据） | 160/160 | 60.00% | 91.25% | 95.00% | 0.6560 | 56 | 6956 / 390.1 | 16.65s |\n| v3 `full`（契约后置+首选纪律，最终冻结） | 160/160 | 70.00% | 94.38% | 97.50% | 0.7312 | 64 | 29618 / 405.9 | 26.69s |\n| v3 `compact`（精简判据） | 160/160 | 60.62% | 91.25% | 95.00% | 0.6583 | 55 | 7065 / 349.8 | 19.59s |\n| v4-high（高档思考提前止损部分集） | 40/160 | 62.50% | 95.00% | 95.00% | 0.6286 | 21 | 30151 / 916.7 | 57.51s |\n| v4-nothink（无思考 9 条即停） | 9/160 | 66.67% | 66.67% | 77.78% | 0.6667 | 6 | 29457 / 57.4 | 13.22s |\n\n补充历程要点：\n- v1 → v2 首选变化 31 个 ID（改对 10、改错 14、错换错 7，净 -4），说明首选下降来自 10 标签输出契约改变决策分布而非重试。\n- v2 → v3（契约后置 + 首选纪律）小幅回升至 Top-1 70.00%；`compact` 精简判据比 `full` 低约 8.75～9.38pp，证明详细 `include/exclude/samples` 对首选判别必不可少。\n- v4 推理参数尝试（高档思考/关闭思考）出现思考 token 失控截断（单样本两次共 289s 仍空正文失败），提前止损，未进入最终方案。\n- 后续 `head50` 缺口补样本批（437 条）与缺评小类补充批（66 条）均使用同一冻结 `full v3` 配置补齐，合并成 N=1,498 的最终 train 合并评估集。'

    variant_md = '本次按规范最多执行了 **1 轮**针对头部易混场景的 prompt 微调（`--mode head1`，保留全部 `full` 详细判据与末尾 10 标签契约，仅在契约前插入一段基于现有 G07/G12/G16/G17/G23 规则的边界复核提示，模型参数 `model_settings` 与 v3 完全一致）。验证后已立即停止推理，未做任何第 2 轮调参。\n\n- **变体 prompt 指纹**：`prompt_version=3`，`prompt_mode=head1`，`prompt_sha256=433ade7ac5a1907000357810c49949ab28f04818f6c926533ee1d1ee57d171a0`。\n- **验证方式（省机时、同 ID 严格配对）**：按分层配额固定抽取 **200 个 head50 ID**（覆盖全部 31 个 `strong_head` 类；按各类基线样本占比配额抽取，seed=42）。基线分数直接从已有 v3 合并预测离线取出（0 次基线重跑推理），变体仅对这 200 个 train ID 跑一次。\n- **完整性**：变体成功完成 **200 / 200** 个 ID（缺失 0 个），下表全部在**共同成功的 200 个 ID** 上严格配对计算（分母一致，无虚高）。\n\n| 评估子集 | 基线 v3 Top-1 | 变体 head1 Top-1 | 基线 Top-5 / Top-10 | 变体 Top-5 / Top-10 | 改对 / 改错（Top-1） |\n| --- | ---: | ---: | ---: | ---: | ---: |\n| head50 验证子集（200 ID） | 75.00%（150/200） | 73.00%（146/200） | 94.00% / 98.50% | 96.50% / 98.50% | 改对 7、改错 11（净 -4） |\n| 其中 `strong_head` 样本（97 ID） | 88.66%（86/97） | 88.66%（86/97） | 96.91% / 100.00% | 100.00% / 100.00% | 改对 2、改错 2（净 +0） |\n\n- **最终取舍判定**：**变体未同时满足“head50 整体 Top-1 提升且 strong_head 不下降”的采用条件**，按规范保留原冻结 `full v3` 作为最终方案。\n\n\n#### 附：规则边界 v5 预注册留出验证（不采纳记录）\n\n在 `head1` 之后用户允许继续尝试**只修改 `rules.json` 规则判据**（不改全局 instructions、不抄工单原句），补强 5 组通用语义边界（工号密码 vs 手机号服务密码、保障/会员权益归增值专类、过户主目标优先于前置退包、未使用设备流量否认、缴清后仍欠停区分）。\n\n为防过拟合，规则在跑模型前预注册采纳标准，并在**与规则设计分析集（1,498 个 ID）零重叠的全新 `train` 工单**上验证：核心 27 个头部类各 15 条新票（405）+ 12 个对手类监控票（153），基线与 v5 在完全相同的共同成功 **557 条**上配对（核心每类 14～15 条共同分母）。\n\n| 指标 | 基线 v3（原规则） | v5（+10 条通用边界） | 结论 |\n| --- | ---: | ---: | --- |\n| 核心 27 类中 Top-1 ≥90% 类别数 | 14 | 15 | 净 +1（预注册采纳线 ≥+3，未达） |\n| 配对总 Top-1 / Top-5 | 80.97% / 96.41% | 81.51% / 96.23% | fixed=24 / broke=21（净 +3 条） |\n\n关键证据：新增达标 3 个（`主套餐降档、前单未解决/再次跟进、号码过户办理/受阻`）同时跌出 2 个（`主套餐变更撤销/恢复原套餐、黑名单异议`）；原 13 个保持类在全新 train 票上基线本身只有 8/13 保持 ≥90%，显示 n=15 分母的“90% 类别数”受小样本波动极大。且本次完全未修改 `黑名单` 类判据，`黑名单解除/剔除申请` 却从 9/9 掉到 6/9（420 条未改规则类别样本中有 39 条首选改变），证明局部长 prompt 文本改动会产生跨类全局扰动。因此**判定为噪声级收益与跷跷板风险，不采纳 v5，保留原冻结 v3 规则**（`config/rules.json` 字节未改）。完整预注册方案与快照保存在本地 `results/engine-llm/rules-v5-eval/`。\n'

    head50_set = set(head50)
    h50_final_recs = [x for x in final_records if x["expected_level2"] in head50_set]
    h50_pairs = Counter(
        (x["expected_level2"], x["choice_level2"])
        for x in h50_final_recs
        if x["choice_level2"] != x["expected_level2"]
    )
    pair_lines = "\n".join(
        f"- `{e}` → `{p}`：{c} 次" for (e, p), c in h50_pairs.most_common(15)
    )
    others_f = final_summary["fallbacks"]["others"]
    head_errors_md = f"""
1. **头部错误集中在少数高吸附近义类（最终配置在 head50 上的 Top 15 混淆对）**：

{pair_lines}

2. **优势头部类的首位流失机制**：部分准度本已很高的专类（如 `主套餐降档`、`多项移动资费争议`、`套外单价/适用资费争议` 在特定子集的高命中）通过排除条款执行不严或语义外延过宽，从兄弟类（`主套餐办理/变更`、`要求退费/赔偿`、`历史订购记录与办理渠道核查` 等）抢走首选。这解释了为什么“提高 `strong_head` 准度”不能只靠堆候选召回——它们的真值多数已在 Top-5/Top-10 内（head50 Top-10 长期高于 Top-1 二十多个百分点），卡点在最后一步排除条件核对与主诉求定性。
3. **兜底边界**：最终合并集上 `others` 真值 `support={others_f['support']}`、Top-1 recall = {format_pct(others_f['recall'])}、被首选 predicted = {others_f['predicted']}、precision = {format_pct(others_f['precision'])}。被错分到 `others` 的多为业务对象可识别但表述交叉的工单。
4. **停止理由**：已完成 v1～v3 契约与判据迭代、v4 推理强度检验（含提前止损）以及本轮最多 1 轮的可选头部边界提示验证（见 4.2），符合既定“小步验证、无净收益即停止”的调优封顶原则。头部瓶颈属于标签边界语义交叉与少量高吸附兄弟类争抢，继续无约束 prompt 微调只会产生“改对几个又打坏几个”的跷跷板，故就此冻结交付。
"""

    md = build_final_head_report(
        full_table_rows=rows,
        base_per_category=base_pc,
        final_per_category=final_pc,
        head50_labels=head50,
        head30_labels=head30,
        strong_head_labels=strong_head,
        base_records=base_records,
        final_records=final_records,
        merge_info=merge_info,
        final_config_md=final_config_md,
        history_md=history_md,
        head_errors_md=head_errors_md,
        variant_md=variant_md,
    )
    if "level1_accuracy" in md:
        raise SystemExit("Forbidden metric key found in report text")
    data_lines = [
        line
        for line in md.split("## 3. 全部 243")[1].split("## 4.")[0].splitlines()
        if line.startswith("| ") and not line.startswith("| ---")
    ]
    if len(data_lines) != 244:
        raise SystemExit(f"Expected 243 data rows in report table, got {len(data_lines) - 1}")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(json.dumps({
        "wrote_md": str(args.out_md),
        "wrote_csv": str(args.out_csv),
        "table_data_rows": len(data_lines) - 1,
        "min_eval_support": min_eval,
        "head50_min_eval_support": min_h50,
        "strong_head_count": len(strong_head),
        "overall_top1": final_summary["top1"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
