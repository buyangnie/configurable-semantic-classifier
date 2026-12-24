# engine-llm：本地生成式大模型工单分类方案

基于本地 Splash 常驻大模型（Qwen4-35B-A3B）的 243 个二级工单分类引擎。本包是**独立的生成式 LLM 实现**：不依赖根包 `semantic_classifier`，也不调用根包的 System One `Classifier` / `/v1/systemone` `choice` 接口，而是直接通过 OpenAI 兼容的 `/chat/completions` 接口生成 JSON 排序标签；仅与核心包共享 `rules.json` 规则格式和工单数据集评测口径。

## 文档

- [设计文档](docs/design.md)：架构、数据边界、Prompt 与输出契约、断点续跑与指标口径。
- [最终调优报告](docs/final-tuning-report.md)：唯一正式调优交付件，包含头部调优结果、优化历程与收敛停止依据、以及全部 243 个二级类别的 Top-1 / Top-5 / Top-10 表。
- [全 243 类逐类明细 CSV](docs/per_category-final.csv)：UTF-8 BOM 编码，可直接用 Excel 打开。
- [正式测试报告](docs/test-report.md)与[逐类测试明细 CSV](docs/test-per-category.csv)：全量 1,961 条 test 冻结验收结果（只评二级分类）。

## 运行环境与本地模型

- Python 3.11+，使用 [uv](https://docs.astral.sh/uv/) 管理环境（运行时零第三方依赖，HTTP 走标准库）。
- 本机已启动 Splash 应用并加载模型 `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL`（默认端点 `http://127.0.0.1:8000/v1`，无需 API Key，数据不出本机）。

初始化环境并做离线自检（不连接模型）：

```bash
cd sample/gdmcc-ticket-classification/engine-llm
uv sync
uv run engine-llm validate
uv run pytest -q
```

## 配置

- `config/rules.json`：最终冻结规则（243 个二级选项、23 条全局规则、`label_meta`）。运行时只读取该 JSON，不读取或转换 `taxonomy/spec.yaml`。
- `config/models.json`：唯一的模型配置文件，只包含本地 `splash` provider（`temperature=0`、`reasoning_effort="low"`、`max_tokens=2048`、`response_format="label_enum"`）。其中 `backend: "openai"` 仅指通信报文采用 OpenAI 兼容格式，实际请求发往本机 `127.0.0.1:8000`。

## 常用命令

所有命令默认只传工单标题和描述给模型，不传标签或 metadata。

### 离线预览（不发模型请求）

```bash
# 打印 train 样本实际拼出的 system/user prompt 统计，也可去掉 --summary-only 看全文
uv run engine-llm preview --split train --mode full --limit 2 --summary-only
```

### 批量运行与断点续跑

`--output` 指定一个新的运行目录（默认拒绝覆盖非空目录）。建议调优使用 `--split train`，`test` 仅在正式批准后的验收阶段使用。

```bash
# 在 train 上串行跑 100 条抽样（默认 --mode full、--provider splash、--models config/models.json）
caffeinate -dims uv run engine-llm run \
  --split train --limit 100 --seed 42 \
  --mode full --max-retries 1 --concurrency 1 \
  --output ../results/engine-llm/my-train-run

# 中断后断点续跑（严格校验 run.json 指纹，只补未成功样本）
caffeinate -dims uv run engine-llm run \
  --split train --limit 100 --seed 42 \
  --mode full --max-retries 1 --concurrency 1 \
  --output ../results/engine-llm/my-train-run --resume
```

也可使用 `--ids-file FILE` 指定精确样本 ID 列表（每行一个 ID 或含 `id` 的 JSONL；与 `--limit` 互斥），用于在不同规则或参数版本之间做同 ID 严格配对对比。比较不同配置的准确率时应使用完全相同的 ID 集合，且只在共同成功样本或完整成功批次上比较。

### 离线汇总与报告复算

```bash
# 从某个批次目录离线重算 summary.json 与逐类 CSV（不调用模型）
uv run engine-llm report <run_dir>

# 离线重建交付件 docs/final-tuning-report.md 与 docs/per_category-final.csv
# （只读取本地已落盘的最终合并预测与基线清单）
uv run python scripts/finalize_head_report.py
```

## 指标说明（仅二级分类）

- 模型返回按可能性从高到低排列的有序候选列表 `ranked_labels`；首选 `choice` 为 `ranked_labels[0]`。
- `top1`、`top5`、`top10`：首选命中与前 5 / 前 10 候选命中率；`per_category` 与 `per_category-final.csv` 给出每个二级类别的 Top-1 / Top-5 / Top-10 准度及样本量 `support`。
- 报告始终同时列出 `total`、`expected_total` 和 `missing`：模型请求或解析失败不会被当作正确，也不会静默剔除后虚报全量准确率。一级分类不参与准度评估。

## 目录结构

```text
engine-llm/
├── README.md
├── pyproject.toml / uv.lock
├── config/
│   ├── models.json             # 本地 Splash 模型配置
│   └── rules.json              # 最终冻结规则
├── docs/
│   ├── design.md               # 设计文档
│   ├── final-tuning-report.md  # 最终调优报告（含全 243 类表）
│   ├── per_category-final.csv  # 全 243 类逐类 CSV（train）
│   ├── test-report.md          # 正式测试报告（全量 test 1,961 条）
│   └── test-per-category.csv   # 全 243 类逐类测试 CSV
├── scripts/
│   └── finalize_head_report.py # 离线报告重建脚本
├── src/engine_llm/             # 核心包源码
└── tests/                      # 离线单元测试（pytest）
```

本地实验运行日志位于仓库相邻的 `results/engine-llm/` 目录（已被 Git 忽略），其中保留了最终合并预测和关键对比实验的原始记录，便于离线复核报告中的数字。工单原文可能含客户信息，本地结果目录请按原始工单权限管理。
