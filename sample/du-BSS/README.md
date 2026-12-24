# du-BSS 聊天意图分类示例

这是根目录通用语义分类模块（`src/semantic_classifier/`）的一个完整业务示例：面向移动助手 Bolt（含 Red Bull 积分、套餐与增值业务）的单轮/多轮意图分类，以及安全护栏、拒答和语言/紧急优先分流。本目录自包含该示例的规则、数据、报告和本地预测日志；核心包本身不依赖这些文件。

以下命令均在仓库根目录执行。启动本地 Ollama 并 `ollama pull d3:4b` 后可运行默认 provider。

## 目录结构

```text
sample/du-BSS/
├── README.md
├── config/
│   └── rules.json          # 120 个主选项映射到 91 个输出编码 + 3 个优先选项
├── data/
│   ├── intents.csv         # 意图定义参考表（93 个编码，91 个参与业务/护栏分类）
│   ├── uat.xlsx            # 原始 UAT 工作簿（585 条有标签轮次）
│   ├── uat.jsonl           # 由脚本转换、可直接用于通用 evaluate 的数据集
│   └── checks.jsonl        # 72 条自构边界回归用例
├── scripts/
│   └── convert_uat.py      # 把中文 UAT Excel 转成通用 JSONL 格式
├── reports/
│   ├── d3-evaluation.md
│   ├── typesafe-evaluation.md
│   └── model-comparison.md
└── results/                # 本地历史预测日志与耗时明细（不入 Git）
```

## 离线校验与分类

```bash
semantic-classifier validate --rules sample/du-BSS/config/rules.json

semantic-classifier classify "How much mobile data is left?" \
  --rules sample/du-BSS/config/rules.json --top-k 3

semantic-classifier classify "How about SMS?" \
  --rules sample/du-BSS/config/rules.json \
  --history "How much mobile data is left?" \
  --history "And minutes?" --top-k 3

# 使用 TypeSafe Jev（先 export TYPESAFE_API_KEY=...，文本与判据会发往外部服务）
semantic-classifier classify "How much mobile data is left?" \
  --rules sample/du-BSS/config/rules.json --provider typesafe --top-k 3
```

## 数据集说明

- `data/uat.xlsx`：原项目 UAT 工作簿，已按确认移除分类表未定义的 3 条活动退款样本。`单轮` 表 486 条，`多轮` 表 35 组会话中 99 条有标签输入，合计 585 条。另有 4 条无预期标签的多轮上下文输入，只进入后续轮次的 `history` 而不单独计分。
- `data/uat.jsonl`：转换后的通用评测输入。每条含 `id`（S/M 加原工作表行号）、`text`、可选的 `history` 和 `expected`。
- `data/checks.jsonl`：Codex 根据分类规范编写的 72 条固定回归用例（C 开头 48 条检查相邻意图和上下文，T 开头 24 条检查语言及相近表达）。预期标签未经独立人工复核。
- 两批数据在评测前固定。UAT 曾用于优化 d3 判据，不能替代独立标注的线上真实会话。

### 从 Excel 重新生成 JSONL

通用核心包只读取 JSONL；中文表头（`单轮`/`多轮`/`语料`/`预期意图`）的解析放在本目录脚本里。需要 `openpyxl`（例如 `python -m pip install openpyxl`）：

```bash
# 核对已提交的 uat.jsonl 是否与 uat.xlsx 一致（只读）
python sample/du-BSS/scripts/convert_uat.py --check

# 重新生成（默认拒绝覆盖；确认替换时加 --force）
python sample/du-BSS/scripts/convert_uat.py --force
```

转换后的 `history` 只包含同一 `多轮` 会话块内排在当前行之前的用户消息，空行会重置上下文。脚本逻辑与原 Excel 读取器逐条核对一致。

## 批量评测与耗时统计

输出文件已存在时命令会拒绝覆盖。复跑自己的评测请换一个新输出路径；续跑中断任务时使用相同参数加 `--resume`。

```bash
# 本地 d3 评测 UAT 与回归集
semantic-classifier evaluate sample/du-BSS/data/uat.jsonl \
  --rules sample/du-BSS/config/rules.json \
  --output results/du-bss-d3/uat-predictions.jsonl --min-accuracy 0.90

semantic-classifier evaluate sample/du-BSS/data/checks.jsonl \
  --rules sample/du-BSS/config/rules.json \
  --output results/du-bss-d3/checks-predictions.jsonl --min-accuracy 0.90

# 离线查看耗时（不需要模型、密钥或原始输入）
semantic-classifier timings results/du-bss-d3/uat-predictions.jsonl \
  --csv results/du-bss-d3/uat-latency.csv
```

585 条 UAT 达到 90% 准确率至少需要答对 527 条。注意 `uat.jsonl` 与 `uat.xlsx` 文件字节不同，新生成日志的 `run_id` 与历史上按 `.xlsx` 直接评测得到的日志不同；同一份 `.xlsx` 产出的预测记录内容（ID、历史和标签）是一致的。历史归档位于本地 `results/d3/`、`results/typesafe/` 和 `results/comparison/`。

## 已有实验结论

同一份判据、样本与排序规则下：

- **TypeSafe `jev-latest`**（实际响应 `jev-1.14.0`）：UAT Top-1 **94.70%**（554/585），平均单次往返 **490.5 ms**；72 条对照 **72/72**。
- **本地 Ollama `d3:4b`**：UAT Top-1 **90.94%**（532/585），平均单次往返 **1054.8 ms**；72 条对照 **71/72**。

详见 [模型对比报告](reports/model-comparison.md)、[d3 独立报告](reports/d3-evaluation.md) 和 [TypeSafe 独立报告](reports/typesafe-evaluation.md)。通用模块接口与算法说明见根目录 [docs/api.md](../../docs/api.md) 和 [docs/design.md](../../docs/design.md)。
