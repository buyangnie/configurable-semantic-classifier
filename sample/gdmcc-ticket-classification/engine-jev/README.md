# engine-jev（本地 d3:4b，方案 B）

面向广东移动工单分类的两阶段分类引擎。复用仓库根目录的通用包 `semantic_classifier`（通过 `uv` editable 依赖引用），模型只打**本地 Ollama `d3:4b`**，工单数据不出本机。

## 通用分类器 0.2 接入

保留历史 `intent` 文件及规则快照。示例侧的 `core_rules()` 将其转成扁平规则，`PlanBClassifier` 使用核心的 `project()` 和 `subset()` 完成两阶段判据裁剪，并读取 `ranking` 和 `probabilities`。业务侧选择 K、补充兜底和映射一级分类。新版签名有变化，请使用新的输出和缓存目录。下文的历史评测、签名及报告对应原冻结版本。

## 最终交付与正式 test 成绩概览

- **最终冻结配置**：`config/rules.json`（v3 快照 `docs/rule_snapshots/rules-v3-65fed0e9.json`，SHA-256 `65fed0e9...`），两阶段 K=8（Stage 1 全 243 类 `definition` 粗筛 → Stage 2 短名单 + 兜底候选带完整 `definition/include/exclude/samples` full rules 精排），模型 `d3:4b`。
- **正式 test 成绩单（全量 1,961 条，`missing=0`、`complete=True`）**：二级 **Top-1 = 59.61%（1169/1961）**、**Top-5 = 90.52%**、**Top-10 = 92.25%**；`macro_category_accuracy = 61.97%`。对标 `engine-llm`（35B 生成式平铺，Top-1 **70.88%** / Top-5 **95.00%** / Top-10 **97.65%**）**未达持平**（Top-1 低 11.27pp）。
- **停止依据（有明确根因）**：首轮 test 未达标后，严格只在 train 上继续开展了第 2 轮冲刺（分组锦标赛精排、规则包 v5a、S2 字段裁剪、融合/门控/集成等约 30 个受控变体），均无稳定净提升。硬根因为：test 上 `d3:4b` 在候选池已含真值时的精排条件命中率仅 **64.6%**，低于 35B 模型全量平铺的无条件准确率 **70.88%**；同时服务端 64 KiB（65,536 B）请求字节上限使 `d3` 无法单次平铺全量判据。完整证明见下述调优报告。
- **主要交付文件**：
  - [设计文档 `docs/design.md`](docs/design.md)
  - [最终调优报告 `docs/final-tuning-report.md`](docs/final-tuning-report.md)（含全部 243 类 train 明细表、全部配对证据与根因证明）
  - [正式测试报告 `docs/test-report.md`](docs/test-report.md)（正文嵌入全部 243 个二级类别 Top-1/5/10 表、头部专区、≥90% 分档）与 [逐类 CSV `docs/test-per-category.csv`](docs/test-per-category.csv)（UTF-8 BOM，243 行）
  - [train 逐类 CSV `docs/train-per-category-v3-k8.csv`](docs/train-per-category-v3-k8.csv)（冻结 v3 K=8 在 1,168 条互斥 train 合并集上的全 243 类明细）

## 规则与配置怎么维护

- **`config/rules.json`** 是唯一运行时规则源，直接手写维护、运行时可改；**引擎运行时不读取、不转换 `spec.yaml`**（本包甚至没有 PyYAML 依赖）。
- `intent.instructions` + `intent.global_rules`：全局任务说明与 23 条全局规则。核心包会把 `global_rules` 渲染进字符串 `instructions`。
- `intent.options`：243 个二级分类选项。`id` 和 `name` 都是二级分类中文名；`definition`、`include`（数组）、`exclude`（数组）、`samples`（数组）为完整判据。`redirect_to_human` 不参与业务分类，不在选项里。
- `label_meta`：每个输出编码的本地属性（`level1` 一级归属、`type` 为 `specific` 或 `fallback`）。绝不发给模型；引擎用它把预测出的二级标签映射成一级标签，并自动识别兜底标签（当前为 `others`）。引擎启动时要求所有选项都在 `label_meta` 里提供非空字符串 `level1`。
- 修改 `rules.json` 后无需任何转换命令，下一次运行自动读取。运行目录会记录规则文件 SHA-256、完整规则签名和 Stage 1 规则签名。

### 为什么不把 243 个完整选项一次性发给本地 d3

模型本身上下文为 **256K tokens**（本地参数 `num_ctx=262144`，`/api/ps` 实测 `context_length=262144`），但 Ollama `v0.40.25` 服务端在 `/v1/systemone` 的 `SystemOneHandler` 中写死了两层字节限制：

- 整个 HTTP body 上限为 **32 MiB**（`http.MaxBytesReader`）；
- 去掉 `images` 后的 `text`+`schema` 紧凑 JSON UTF-8 字节数（Go `SetEscapeHTML(false)`）上限，对除 `kev`、`d1` 以外的 renderer（含本模型 **`d3`**）固定为 **64 KiB = 65,536 字节**（`kev`/`d1` 为 1 MiB）。超过时服务端在调度模型前毫秒级返回 HTTP 413 `{"error":"text and schema must not exceed 64 KiB"}`。

按服务端同款紧凑 JSON 口径实测（含全部 23 条带示例 `global_rules`）：

| Stage 1 选项字段（243 类） | 固定部分紧凑大小 | train 最大工单紧凑 `textSize` | 是否超 65,536 B |
| --- | ---: | ---: | --- |
| 仅 `definition` | 35,004 B | 39,517 B | 0 / 9153 |
| `definition + include` | 56,067 B | 60,599 B（客户端带空格 body 最大 61,095 B） | 0 / 9153 |
| `definition + exclude` | 约 80 KiB | 约 84 KiB | 全部超 |
| 完整四字段（含 samples） | 123,305 B | 127,818 B | 全部超 |

因此 `config/models.json` 为本地 provider 配置了 `"max_request_bytes": 60000`（客户端按带空格的 `json.dumps` 字节数预检）；`config/models-s1inc.json` 专为 `definition + include` 实验配置 `"max_request_bytes": 64500`（train 全部 9153 条均小于 64500，且离服务端 65,536 留有安全余量）。单独放一份配置文件是为了不改变 `models.json` 的 `model_settings`，从而不影响历史 run 目录 `--resume` 的 manifest 一致性校验。方案 B 只把“子集/紧凑投影”发给模型：

1. **Stage 1（全量粗筛）**：243 个选项的紧凑判据（默认只带 `definition`，可用 `--stage1-fields definition,include` 调整，但必须包含 `definition`），共享 `intent` 的全局规则。选出分数最高的 **K** 个二级编码。Ollama `d3` 对每个 question 独立编码成一个完整 prompt 打分，同一 question 内全部选项共享上下文并做一次 softmax 归一化。
2. **兜底候选**：默认把 `label_meta` 中 `"type": "fallback"` 的编码（`others`）追加到 Stage 2 候选末尾（若不在 Top-K 内）；可用 `--fallback-max-rank M` 改为“仅当兜底类在 Stage 1 排名 ≤ M 时才允许进入候选”。
3. **Stage 2（完整判据精排）**：针对 Stage 2 候选发送完整的 `definition/include/exclude/samples` 与全局规则，按 `stage2_scores` 概率降序给出结果。默认候选按 `rules.json` 声明顺序排列；传 `--stage2-preserve-order` 可改为按 Stage 1 分数降序排列。可用 `--stage2-instructions TEXT`（或 `@文件路径`）覆盖 Stage 2 的 `instructions`（`global_rules` 仍自动保留拼接）；`--stage2-fields definition,include,exclude` 可裁剪 Stage 2 判据字段（默认四件套全带）。这些 Stage 2 参数默认关闭，且仅在非默认时写入 `run.json` manifest，不影响旧断点续跑。
4. 最终结果由本地 `label_meta` 映射出 `choice_level1`。全程不使用 `label` 或 `metadata`（模型只收到格式化文本 `工单标题：...\n工单描述：...`）。

## 环境准备

需要 Python 3.11+、本机 Ollama 已启动并已拉取 `d3:4b`、已安装 [uv](https://docs.astral.sh/uv/)。在本目录执行：

```bash
cd sample/gdmcc-ticket-classification/engine-jev
uv sync
uv run engine-jev validate   # 纯离线校验规则与模型配置，不连模型
```

`pyproject.toml` 通过 `tool.uv.sources` 引用根包（`../../..`），核心包更新后无需重装（editable）。

## 数据集与调参纪律

- **默认评测集为 `test`**（`--split test`），也可显式指定 `--split train` 或 `--split val`。
- 当前调优约定：**规则和 K 值只用 `train` 的分数与错例来调整**；`test` 只在方案冻结后做正式验收。`val` 不强制使用，留作可选的独立复核。
- `--limit N --seed S` 从对应 split 随机抽取 N 条（排序保持原数据集顺序），便于快速迭代；完整验收不传 `--limit`。

## 标准调优工作流（在 train 上改规则、改 K）

### 1. 建 Stage 1 分数缓存（只对选定的 train 子集跑一次）

```bash
# 例如固定种子 42 抽 160 条 train，用于调参实验（目录名自己区分，已存在非空目录会拒绝覆盖）
uv run engine-jev stage1 \
  --split train --limit 160 --seed 42 \
  --output ../results/engine-jev/train-s1-seed42-n160 \
  --show-timings
```

- 中断了加 `--resume` 继续，只补未完成的样本。
- 缓存把每个样本**全部 243 个选项的概率**保存在本地，绝不包含在模型请求里的标签只用于离线核对召回率（`stage1.jsonl` 含 `expected_level2`，按业务数据管理，但**绝不写入模型 `state`**）。

### 2. 离线扫 K 的短名单召回率（零模型调用）

```bash
uv run engine-jev sweep-k ../results/engine-jev/train-s1-seed42-n160 \
  --ks 1,2,4,8,12,16,20,24,32,48,64
```

短名单召回率是第二阶段精排正确率的**理论上限**（候选里连真值都没有时精排不可能答对）。结合召回曲线和候选数开销挑几个候选 K（例如召回开始明显趋缓的位置附近）进入下一步。

### 3. 复用 Stage 1 缓存，只跑 Stage 2 比较不同 K

```bash
# 换 K 时无需重跑昂贵的 Stage 1；下面的 run 只会发 Stage 2 请求
uv run engine-jev run \
  --split train --limit 160 --seed 42 \
  --stage1-cache ../results/engine-jev/train-s1-seed42-n160 \
  --candidate-k 12 \
  --output ../results/engine-jev/train-k12-v1

uv run engine-jev run \
  --split train --limit 160 --seed 42 \
  --stage1-cache ../results/engine-jev/train-s1-seed42-n160 \
  --candidate-k 20 \
  --output ../results/engine-jev/train-k20-v1
```

缓存校验规则：

- **换 K、改 Stage 2 的 `include`/`exclude`/`samples`、改仅作用于 Stage 2 的选项字段**：`stage1_signature` 不变，缓存可直接复用，实现严格的同短名单对照。
- **改了 `intent.instructions`、`intent.global_rules` 或 Stage 1 用到的字段（如 `definition`）**：`stage1_signature` 变化，复用缓存会拒绝并报错，必须重新建缓存（或另建缓存目录）。

### 4. 看指标与错例，改 `config/rules.json`

`run` 完成后标准输出即汇总 JSON，并落盘 `summary.json`。**只评估二级分类（243 个标签），一级分类不参与准度评估**（不输出 `level1_accuracy` 或 `by_level1` 一级准确率）。关键指标：

- `top1` / `top5` / `top10`：最终二级预测在 **Stage 2 候选子集内**的 Top-1 / Top-5 / Top-10 命中率（基于 `stage2_scores` 排序）。`level2_accuracy` 保留为 `top1` 的数值别名，`--min-accuracy` 只看二级 `top1`。
- `candidate_pool_mean`：平均候选池大小（约为 K + 强制兜底数）。候选池小于 10 时，Stage 2 的 `top10` 受池子上限约束，解读时需结合该字段。
- `stage1_top1` / `stage1_top5` / `stage1_top10`：粗筛在**全 243 类**中的 Top-1 / Top-5 / Top-10 命中率（`stage1_top` 保存前 50 名分数，离线重算完整）。
- `per_category`：覆盖全部 243 个二级标签的对象，每项含 `support`（真值样本数）、`correct`/`top1_correct`（Top-1 判对数）、`predicted`/`predicted_top1`（被预测为该类的次数）、`accuracy`/`top1_accuracy`（`correct/support`），以及逐类 `top5_correct/top5_accuracy`、`top10_correct/top10_accuracy`（按 `stage2_scores` 前 5/10 名统计，除以 `support`；`support=0` 时比例均为 `null`）。完整 243 类列表写入新 run 的 `run.json`（`categories` 字段）；旧 run 用 `report` 重算时回退读取 `--rules`（默认 `config/rules.json`）。
- `categories_with_support`（`support > 0` 的二级类别数）与 `macro_category_accuracy`（仅对 `support > 0` 类别的 `accuracy` 求简单平均）。
- `stage1_k_recall`：Top-K 短名单召回率；`candidate_recall`：加上强制兜底后的候选覆盖率（精排 Top-1 上限）。
- `pairwise`：`both_correct`、`stage2_fixed`（粗筛错、精排改对）、`stage2_broke`（粗筛对、精排改错）、`both_wrong`。若精排 `broke` 很多，说明 Stage 2 在干扰原本判对的题。
- `fallbacks.others`：兜底类（属于二级标签切片指标）的召回率与精确率。
- `top_confusions`、`latency_ms`（Stage 1 / Stage 2 分别与合计均值、P50/P95/P99）。

离线看具体错例（回查本地数据集，只在终端输出）：

```bash
# 默认看最终判错的 20 条
uv run engine-jev errors ../results/engine-jev/train-k12-v1 --mode wrong --limit 20

# 重点看精排把粗筛答对改错的样本（对缩短 K 或收紧 exclude 很有参考价值）
uv run engine-jev errors ../results/engine-jev/train-k12-v1 --mode broke

# 看真值没进短名单的样本（说明 Stage 1 判据或定义要补）
uv run engine-jev errors ../results/engine-jev/train-k12-v1 --mode missed
```

其他模式：`fixed`（粗筛错、精排改对）。`--max-chars` 控制每条标题和描述打印的最大长度。

### 5. 规则定稿后跑正式 `test`（默认不使用缓存，完整两阶段）

```bash
uv run engine-jev run \
  --split test \
  --candidate-k <定稿K> \
  --output ../results/engine-jev/test-final-v1 \
  --min-accuracy 0.0
```

`test` 指标只用来报告最终效果；如果看了 `test` 结果又回头改规则，再跑出的 `test` 数字就不再是无偏验收指标了。

## 运行目录、断点与退出码

每个 `run` 目录包含：

- `run.json`：不可变运行指纹（规则文件哈希、完整规则签名、Stage 1 签名、模型连接与预检参数、K、Stage 1 字段、缓存路径、`split`、数据集文件 SHA-256、`limit`/`seed`、选中样本与标签指纹、兜底标签列表）。
- `predictions.jsonl`：每个成功样本一行，含 ID、预期一级/二级、预测一级/二级、粗筛首选、真值粗筛名次（未进 243 排名异常时为 `null`）、粗筛前 50 名分数、短名单、候选列表、精排完整候选分数和两阶段耗时。**不保存标题、正文或 metadata 原文。**
- `errors.jsonl`：失败的调用记录（错误消息与客户端计时），按本地业务数据管理。单条 `DecisionError`（如超时、非法分布、服务端 5xx）记录后继续；连续失败达到 `--max-consecutive-errors`（默认 20）会中止并保存已完成部分的 `summary.json`。
- `summary.json`：汇总快照（只评二级：`top1/top5/top10`、`stage1_top1/5/10`、`per_category`（全 243 类 `support/correct/predicted/accuracy`）、`macro_category_accuracy`、`categories_ge_90_top1`、`categories_ge_90_by_min_support`、`pairwise` 等，不含一级准确率）。中断后可离线重算：`uv run engine-jev report <run_dir>`。
- `per_category.csv`：`run` 与 `report` 自动写出，utf-8-sig（带 BOM，Excel 可直接打开），含全部 243 类的 `level2,support,correct,predicted,accuracy,top1_correct,top1_accuracy,top5_correct,top5_accuracy,top10_correct,top10_accuracy,predicted_top1`（`support=0` 时 accuracy 类字段为空）。
- `per_category.md`：同上自动写出，仅含 `support > 0` 类别的 Top-1/5/10 易读 Markdown 表格（按 `support` 降序）。

## 交付文档与正式报告索引

按最新目标，先用 `train` 完成方案调优与留出确认并冻结配置，再运行全量 `test`（1,961 条）产出对标 `engine-llm` 的正式验收成绩单（只评二级分类，含 Top-1/5/10 与全部 243 个二级类别逐类明细）：

- **[`docs/design.md`](docs/design.md)**：设计文档（架构、源码级 HTTP 413 / 64 KiB 约束、`d3` 打分机制、Stage 2 可选杠杆、缓存与指标口径）。
- **[`docs/final-tuning-report.md`](docs/final-tuning-report.md)**：最终调优文档（优化历程、配对证据、停止依据与瓶颈归因）。
- **[`docs/test-report.md`](docs/test-report.md)**：全量 test 正式验收报告（正文嵌入全部 243 行二级类别 Top-1/5/10 表、头部专区、≥90% 分档与混淆统计）。
- **[`docs/test-per-category.csv`](docs/test-per-category.csv)**：test 全 243 类逐类明细 CSV（UTF-8 BOM，Excel 可直接打开）。
- **[`docs/train-per-category-v3-k8.csv`](docs/train-per-category-v3-k8.csv)**：train 冻结合并集（1,168 条）全 243 类逐类明细 CSV（UTF-8 BOM）。

正式 test 报告与产物由 `scripts/run_test_eval.py` 生成（先建断点续跑的 test S1 缓存，再运行冻结 S2 配置并离线写出 `summary.json`、`per_category.csv`、报告 Markdown 与 CSV）。离线重算与验收（均纯 CPU、不调用模型）：

```bash
# 从已落盘 run 目录离线重算 summary.json、per_category.csv/.md，并可渲染正式报告与 CSV
uv run python scripts/build_official_report.py ../results/engine-jev/test-v3-k8-frozen \
  --out-md docs/test-report.md --csv-out docs/test-per-category.csv \
  --title "engine-jev 正式测试集验收报告（test，冻结 v3 K=8）" \
  --reference-summary ../results/engine-jev/engine-llm-test-reference.json

# 最终交付件一致性审计（14 项检查）
uv run python scripts/verify_final_deliverables.py
```

## 目录结构

```text
engine-jev/
├── README.md
├── pyproject.toml / uv.lock
├── config/
│   ├── models.json             # 本地 Ollama d3:4b 配置
│   └── rules.json              # 最终冻结规则（v3 K=8）
├── docs/
│   ├── design.md               # 设计文档
│   ├── final-tuning-report.md  # 最终调优报告（含全 243 类 train 表、配对结论与根因分析）
│   ├── train-per-category-v3-k8.csv  # 全 243 类逐类 train CSV
│   ├── test-report.md          # 正式测试报告（全量 test 1,961 条，内嵌全 243 类表）
│   ├── test-per-category.csv   # 全 243 类逐类测试 CSV
│   └── rule_snapshots/         # 各版本规则快照（单测与复现引用）
├── scripts/
│   ├── run_test_eval.py        # 正式 test 两阶段验收与报告生成
│   ├── build_official_report.py # 离线报告/CSV 重建
│   └── verify_final_deliverables.py # 交付件离线审计
├── src/engine_jev/             # 核心包源码
└── tests/                      # 离线单元测试（pytest）
```

调优过程分析、配对数据与根因结论均已汇总进 `docs/final-tuning-report.md`，不再保留中间实验目录与一次性脚本。最终原始结果保留在仓库相邻的 `results/engine-jev/`（`test-v3-k8-frozen/` 正式 test 批次、`frozen-v3-k8-train1168/` train 冻结合并批次及 `engine-llm-test-reference.json` 对标汇总；该目录含工单预测结果，请按原始工单权限管理）。

### 分层抽样指定样本 ID

`stage1` 与 `run` 支持 `--ids-file PATH`（纯文本每行一个 ID、含 `"id"` 字段的 JSONL，或 JSON 数组），用于在更大的 `train` 分层子集上做收敛复核；`--ids-file` 与 `--limit` 互斥，结果在 `run.json` 中记录 `ids_file` 与 `cases_fingerprint`。

行为约定：

- 不加 `--resume` 时拒绝写入非空输出目录，绝不覆盖历史实验。
- 加 `--resume` 时要求 `run.json` 与本次参数/指纹完全一致，逐行校验已有预测的 ID、预期标签、选项完整性，跳过已成功样本，只补未完成或失败的样本。
- 退出码：`0` 完成所有样本且达到 `--min-accuracy`；`1` 运行结束但有缺失样本或准确率未达目标；`2` 参数、配置、数据、缓存/断点不匹配或连续失败熔断等错误。

## 测试

```bash
uv run pytest -q
uv run ruff check src tests
```

测试全部使用合成规则和假响应/假预测器，不依赖模型服务。
