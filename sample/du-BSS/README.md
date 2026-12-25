# du-BSS 聊天意图分类示例

这是根目录通用语义分类模块（`src/semantic_classifier/`）的一个业务扩展示例：面向移动助手 Bolt（含 Red Bull 积分、套餐与增值业务）的意图分类，含安全护栏、拒答和语言/紧急优先分流。

本示例同时演示**调用方如何在自己的工程代码里扩展核心模块**，而不把对话业务逻辑塞进核心包：

1. **多轮上下文由上游拼接**：核心 `Classifier` 只接收一个完整字符串（`state = text`）。本示例约定把同一轮之前的历史用户消息与当前消息用换行 `\n` 拼成一个字符串（`scripts/dubss_classifier.py` 的 `format_input`），数据集 JSONL 中也只存拼接后的 `text`，不再带 `history` 字段。
2. **优先判断融合放在示例侧**：语言/紧急优先分流通过第二个问题（`config/priority.json`）与主问题在一次 System One 请求中一起提问，然后在示例代码里做软合并：`S(c) = P_priority(PASS) × M(c) + P_priority(c)`。通用模块只执行单次分类，融合公式由这个示例实现。

以下命令均在仓库根目录执行（先激活 `.venv` 并 `pip install -e .`）。启动本地 Ollama 并 `ollama pull d3:4b` 后可运行默认 provider。

## 目录结构

```text
sample/du-BSS/
├── README.md
├── config/
│   ├── rules.json          # 主规则，91 个编码各对应一个候选
│   └── priority.json       # 可选的优先规则，PASS / BOT_LANGUAGE / BOT_EMERGENCY
├── data/
│   ├── intents.csv         # 意图定义参考表（93 个编码，91 个参与业务/护栏分类）
│   ├── uat.xlsx            # 原始 UAT 工作簿（585 条有标签轮次）
│   ├── uat.jsonl           # 已把多轮上下文拼进 text 的数据集（585 条，可直接用于核心 evaluate）
│   └── checks.jsonl        # 72 条自构边界回归用例（上下文同样已拼入 text）
├── scripts/
│   ├── convert_uat.py      # 把中文 UAT Excel 转成 text 已拼接的 JSONL（需 openpyxl）
│   ├── dubss_classifier.py # 示例包装器：多轮拼接 + 单次请求双问题 + S(c) 概率合并
│   └── evaluate.py         # 用示例包装器批量评测 JSONL（支持 --no-priority 主问题对照）
├── tests/
│   └── test_smoke.py       # 离线冒烟测试（合并公式、拼接、配置校验）
├── reports/                # 历史全量评测报告（见文末口径说明）
└── results/                # 本地历史预测日志与耗时明细（不入 Git）
```

## 离线校验、核心 CLI 与示例包装器

只跑主问题（91 个编码，无优先合并）时，可以直接用核心 CLI：

```bash
semantic-classifier validate --rules sample/du-BSS/config/rules.json

semantic-classifier classify "How much mobile data is left?" \
  --rules sample/du-BSS/config/rules.json --top-k 3

# 多轮上下文由上游先拼好再传入
printf 'How much mobile data is left?\nAnd minutes?\nHow about SMS?\n' | \
  semantic-classifier classify --rules sample/du-BSS/config/rules.json --top-k 3
```

要带优先问题合并（完整 du-BSS 策略）或多轮 `history` 参数时，用本目录的 `scripts/dubss_classifier.py`：

```bash
# 合并策略下单次分类（一次 HTTP 请求同时问主问题和优先问题）
.venv/bin/python -c "
import sys; sys.path.insert(0, 'sample/du-BSS/scripts')
from dubss_classifier import DuBSSClassifier
print(DuBSSClassifier().classify('How about SMS?', history=['How much mobile data is left?', 'And minutes?'], top_k=3))
"

# 带优先合并的批量评测（--no-priority 可关闭优先问题，只用主问题）
.venv/bin/python sample/du-BSS/scripts/evaluate.py sample/du-BSS/data/checks.jsonl \
  --concurrency 4 --output results/du-bss-d3/checks-smoke.jsonl

# 离线冒烟测试（不调用模型，验证拼接、配置和合并公式）
.venv/bin/python -m pytest sample/du-BSS/tests -q
```

使用 TypeSafe 时在评测命令中加 `--provider typesafe`，或使用 `DuBSSClassifier(provider="typesafe")`（先 `export TYPESAFE_API_KEY=...`，文本与判据会发往外部服务）。

## 通用分类器 0.2 接入

主规则按 `intents.csv` 中绑定识别提示词的 91 个编码排序。原先重复出现的四个编码（`BOT_REFUSAL`、`BOT_EMERGENCY`、`BOT_LANGUAGE`、`SYS_CONFUSED`）按表中中文含义各保留一项，未把历史拆分项自动写成业务判据。

两种后端都能直接使用主规则。LLM 只提供排名，调用示例包装器时使用 `priority_rules=None` 或在评测脚本中传 `--no-priority`。启用优先融合时需要 System One，`PASS` 只允许出现在优先规则中，其余优先编码须属于主规则。

```bash
semantic-classifier classify "How much mobile data do I have left?" \
  --rules sample/du-BSS/config/rules.json --provider splash --top-k 3
```

## 数据集说明

- `data/uat.xlsx`：原项目 UAT 工作簿，已移除分类表未定义的 3 条活动退款样本。`单轮` 表 486 条，`多轮` 表 35 组会话中 99 条有标签输入，合计 585 条。另有 4 条无预期标签的多轮上下文输入，只拼入后续轮次的 `text` 而不单独计分。
- `data/uat.jsonl`：由 `convert_uat.py` 生成，每条含 `id`（S/M 加原工作表行号）、`text` 和 `expected`。单轮样本的 `text` 与原文一致；多轮样本的 `text` 为同一空行分隔会话块内之前的用户消息加当前消息按 `\n` 拼接的结果（共 66 条含换行）。
- `data/checks.jsonl`：根据分类规范编写的 72 条固定回归用例（其中 4 条原带上下文用例也已按同样的换行规则拼入 `text`）。预期标签未经独立人工复核。
- 两批数据在评测前固定。UAT 曾用于优化 d3 判据，不能替代独立标注的线上真实会话。

### 从 Excel 重新生成 JSONL

中文表头（`单轮`/`多轮`/`语料`/`预期意图`）的解析放在本目录脚本里，需要 `openpyxl`（例如 `uv run --no-project --with openpyxl ...`，若临时环境找不到核心包可加 `PYTHONPATH=src`）：

```bash
# 核对已提交的 uat.jsonl 是否与 uat.xlsx 一致（只读）
PYTHONPATH=src uv run --no-project --with 'openpyxl>=3.1,<4' \
  python sample/du-BSS/scripts/convert_uat.py --check

# 重新生成（默认拒绝覆盖；确认替换时加 --force）
PYTHONPATH=src uv run --no-project --with 'openpyxl>=3.1,<4' \
  python sample/du-BSS/scripts/convert_uat.py --force
```

转换时同一 `多轮` 会话块内排在当前行之前的用户消息（含无标签的上下文轮次）按顺序拼在当前轮前面，空行会重置上下文。

## 核心 `evaluate` 与耗时统计（主问题口径）

核心 `semantic-classifier evaluate` 只跑 `config/rules.json` 的主问题分布，不做优先合并，但可直接读取已拼接好 `text` 的两个数据集：

```bash
semantic-classifier evaluate sample/du-BSS/data/checks.jsonl \
  --rules sample/du-BSS/config/rules.json \
  --output results/du-bss-d3/checks-main-only.jsonl

semantic-classifier timings results/du-bss-d3/checks-main-only.jsonl \
  --csv results/du-bss-d3/checks-main-only-latency.csv
```

输出文件已存在时命令会拒绝覆盖；续跑中断任务时换用相同参数加 `--resume`。

## 历史实验结论与口径说明

同一份判据、样本下，历史全量评测结果为：

- **TypeSafe `jev-latest`**（实际响应 `jev-1.14.0`）：UAT Top-1 **94.70%**（554/585），平均单次往返 **490.5 ms**；72 条对照 **72/72**。
- **本地 Ollama `d3:4b`**：UAT Top-1 **90.94%**（532/585），平均单次往返 **1054.8 ms**；72 条对照 **71/72**。

> **口径说明**：以上数字来自早期核心包内置双问题合并与结构化多轮 `state`（`{"earlier_user_turns": [...], "classify_this_turn": ...}`）时的全量评测，详情见 `reports/` 下的历史报告。本次模块通用化重构后，多轮上下文改为由本示例按 `\n` 拼接成纯字符串，优先融合公式保持不变并移至 `scripts/dubss_classifier.py`。0.2 版同时改为每个编码一个候选，未重跑 585 条全量评测。历史成绩仅供旧版本参考。

通用模块接口与算法说明见根目录 [docs/api.md](../../docs/api.md) 和 [docs/design.md](../../docs/design.md)。
