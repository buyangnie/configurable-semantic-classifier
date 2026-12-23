# 评测指南

从仓库根目录运行命令。默认使用本地 Ollama。结果见 [d3 报告](reports/d3-evaluation.md)、[TypeSafe 报告](reports/typesafe-evaluation.md)和[模型对比](reports/model-comparison.md)。

## 输入数据

| 文件 | 来源与用途 |
| --- | --- |
| [intents.csv](../data/intents.csv) | 项目提供的意图定义表，列出 93 个编码。91 个用于语义分类，另两个为系统状态。运行时使用[分类规则](../configure/rules.json)。 |
| [uat.xlsx](../data/uat.xlsx) | 项目提供的 UAT 工作簿。已按确认移除分类表未定义的 3 条活动退款样本。486 条单轮和 35 组对话里的 99 条有标签输入合计 585 条。 |
| [checks.jsonl](../data/checks.jsonl) | Codex 根据分类规范编写的 72 条回归用例，含自行拟定的预期标签。C 开头的 48 条检查相邻意图和上下文，T 开头的 24 条检查语言及相近表达。 |

回归用例与样板集单独评分。两批自拟题在测试前固定，没有根据其结果调整判据。它们不能替代独立标注的线上样本。

## 运行评测

```bash
semantic-classifier evaluate data/checks.jsonl --output results/d3/checks-predictions.jsonl --min-accuracy 0.90
python -m pip install -e '.[xlsx]'
semantic-classifier evaluate data/uat.xlsx --output results/d3/uat-predictions.jsonl --min-accuracy 0.90
```

如需测试 TypeSafe，先按[模型配置说明](configuration.md#选择模型)设置密钥并确认数据可外发。以下命令会将文本、历史和判据发送至该服务，可能产生费用。

```bash
semantic-classifier evaluate data/uat.xlsx --provider typesafe --output results/typesafe/uat-predictions.jsonl --show-timings
semantic-classifier evaluate data/checks.jsonl --provider typesafe --output results/typesafe/checks-predictions.jsonl
```

每条有标签的输入计一次，首选编码与预期一致算 Top-1 命中。585 条中至少需要答对 527 条才能达到 90%。命令会在推理前检查预期编码是否在候选集中。

## 数据格式

每行 JSONL 是一个独立样本，`id`、`text`、`expected` 必填，`history` 可选。历史按时间顺序传入，支持纯用户消息或[带角色的消息](api.md#多轮分类)，每条样本选择一种格式。

```json
{"id":"example-1","text":"What about texts?","history":["How many minutes are left?"],"expected":"SI_00093"}
```

```json
{"id":"example-2","text":"And minutes?","history":[{"role":"user","content":"How much mobile data is left?"},{"role":"assistant","content":"Your data balance is 2 GB."}],"expected":"SI_00076"}
```

当前 Excel 样板只记录用户输入。已有评测报告的多轮指标只适用于用户历史模式。

| 工作表 | 输入格式 | 会话规则 |
| --- | --- | --- |
| 单轮 | A1 为“语料”，B1 为“预期意图” | 每行独立，标识为 S 加工作表行号 |
| 多轮 | 与单轮相同 | 空行分隔会话，标识为 M 加工作表行号 |

两张表至少提供一张。多轮中有文本但无预期标签的行保留为后续上下文，不进入评分。本机样板里有 4 条这样的输入。每一轮只使用它之前的用户输入，不会带入参考标签、未来轮次或其他会话的内容。

## 中断与结果检查

程序逐行写入 `id`、`expected`、`choice`、`model_call_ms`、完整的 `scores` 及 `run_id`。文件中不保存用户原文、历史或密钥，但仍包含业务标签和行号，应按业务数据管理。

默认拒绝覆盖文件。若连接中断，使用相同参数和 `--resume` 继续。续跑会检查模型名、端点、选项内容与顺序、编码映射、输入文件摘要以及已有结果行的顺序和分布。已有行损坏或文件不匹配时应保留原文件，另选输出路径重新运行。模型别名指向的底层权重若发生变化，签名无法自动识别，需另存结果。

```bash
semantic-classifier evaluate data/checks.jsonl \
  --output results/d3/checks-predictions.jsonl --min-accuracy 0.90 --resume
```

## 结果目录

`results/` 仅保存在本地。新克隆的仓库不含预测日志，首次运行时程序按 `--output` 自动建目录。

- `results/d3/` 与 `results/typesafe/` 使用相同命名。`uat-predictions.jsonl` 与 `checks-predictions.jsonl` 保留完整排名。`uat-latency.csv` 与 `checks-latency.csv` 记录逐次耗时。
- `results/comparison/` 中的 `uat-comparison.csv` 与 `checks-comparison.csv` 按输入编号配对，便于复查改判和耗时差异。
- 当前本地归档中各目录的 `summary.json` 为评测汇总快照。命令行只自动写入指定的文件，重新评测后需另行更新汇总和配对表。

## 模型调用耗时

`model_call_ms` 是客户端观测到的单次 HTTP 往返时间，保留三位小数。客户端在请求体编码后、调用 HTTP 发送方法前读取单调时钟，读完响应体立即停止计时。范围包括建连、传输、服务排队、可能的首次加载和推理。规则读取、请求组装、JSON 解码、概率排序和写文件不计入。这个数值无法单独反映 GPU 计算时间，也无法拆成每个 Choice 的推理时间。

### 在线查看

```bash
semantic-classifier evaluate data/checks.jsonl \
  --output results/d3/checks-predictions.jsonl --show-timings
```

每次新调用都会在标准错误流输出一条计时事件，例如 `{"id":"C01","ok":true,"model_call_ms":1035.241}`。Python 可用 `evaluate(..., on_call=callback)` 接收同样的字典。标准输出仍只包含批次汇总。连接超时、HTTP 错误、无效响应等失败也会报告耗时，并中止本次评测，失败行不会写入成功预测日志。续跑时将重新请求这一行。

`Classifier.classify()` 成功时读取 `Prediction.model_call_ms`，失败时可读取 `DecisionError.model_call_ms`。离线调用 `rank()` 或在发送前遇到缺少密钥等错误时，耗时为 `None`。

### 离线分析

```bash
semantic-classifier timings results/d3/checks-predictions.jsonl --csv results/d3/checks-latency.csv
```

该命令不需要原始语料、模型或密钥。省略 `--csv` 只打印汇总。CSV 按日志顺序列出样本编号和耗时，拒绝覆盖现有文件。遇到可能被表格软件识别为公式的编号会加单引号保护。

| 汇总字段 | 口径 |
| --- | --- |
| `count`、`missing` | 已计时和缺少计时的成功记录数 |
| `total_ms`、`mean_ms` | 已计时请求的耗时之和与算术平均值，批次加载和空闲时间不计入 |
| `p50_ms`、`p95_ms`、`p99_ms` | 从小到大排列，取第 ⌈样本数 × 分位比例⌉ 条，从 1 开始计数 |
| `min_ms`、`max_ms`、`slowest_id` | 最短耗时、最长耗时和最慢样本编号。并列时取先出现的编号 |

`evaluate` 的 `latency` 和 `timings` 使用相同口径。续跑汇总包含原文件中已记录的耗时，每条成功样本只算一次。实时事件只报告本次实际发起的调用。旧日志缺失的耗时在 CSV 中留空，不用 0 填充。如果所有记录都缺少耗时，各项时间指标返回 `null`。

比较模型性能时，建议记录模型是否已加载、硬件、并发量、服务位置和输入集。冷启动与已加载请求分开比较，能更好地解释首条长延迟。
