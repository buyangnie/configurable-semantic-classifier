# 评测指南

核心模块使用统一的 JSONL 评测格式。具体的业务数据集、Excel 转换脚本和历史报告由各自示例目录管理（例如 [`sample/du-BSS/`](../sample/du-BSS/README.md)）。

## 输入格式

每行是一个 UTF-8 JSON 对象。`id`、`text`、`expected` 必填且为非空字符串；`history` 可选，格式与 `Classifier.classify()` 一致（纯用户字符串数组，或带 `role` / `content` 的消息数组，不能混用）。

```json
{"id":"example-1","text":"What about texts?","history":["How many minutes are left?"],"expected":"B"}
{"id":"example-2","text":"And minutes?","history":[{"role":"user","content":"How much data is left?"},{"role":"assistant","content":"2 GB left."}],"expected":"A"}
```

`id` 在同一数据集中必须唯一，`expected` 必须存在于规则的输出编码集合中。两项检查都在发起任何模型请求之前完成。预期标签只用于本地评分，不会放进模型请求。

## 运行评测

```bash
semantic-classifier evaluate path/to/cases.jsonl \
  --rules path/to/rules.json \
  --output results/my-run/predictions.jsonl \
  --min-accuracy 0.90 --show-timings
```

每个样本发起一次请求，`choice` 等于 `expected` 记为 Top-1 命中，同时统计 `top3`。标准输出汇总包含 `total`、`correct`、`accuracy`、`top3` 和 `latency`；`--min-accuracy` 未达标时退出码为 1。进度写标准错误，不影响 JSON 标准输出。加 `--show-timings` 后，每次新请求向标准错误输出一条 JSON 计时事件（含失败尝试）。

## 输出、续跑与防覆盖

每行预测日志包含：

- `run_id`：分类器 `signature` 与输入文件 SHA-256 的组合摘要。
- `id`、`expected`、`choice`、`scores`（完整降序列表）和 `model_call_ms`。

日志不保存用户原文、历史或密钥，但包含业务标签和样本编号，仍应按业务数据管理。评测失败（超时、HTTP 错误、非法分布）会中止运行，失败行不写入日志。

- 默认以排他创建方式打开输出文件，拒绝覆盖已有文件。
- 中断后加 `--resume` 继续。续跑会核对每一已有行的 `run_id`、样本顺序、`expected`、标签完整性、分数降序与总和，并累计原日志的耗时。已有文件不完整或配置/数据已变化时会拒绝续跑，应另选输出路径重新运行。
- 如果模型服务端的别名指向了新权重，本地签名不会变化，跨版本对比应使用新的输出路径并记录实际模型标识。

## 离线耗时统计

`model_call_ms` 是从 HTTP 发送前到读完整个响应体的客户端往返毫秒数，包含建连、传输、排队与推理，不含请求编码、响应解析和分数排序。百分位采用最近秩（第 ⌈样本数 × 比例⌉ 条观测值）。

```bash
semantic-classifier timings results/my-run/predictions.jsonl \
  --csv results/my-run/latency.csv
```

`timings` 不需要规则文件、原始数据或模型服务，但要求日志非空且不混合不同 `run_id` 的记录。CSV 包含 `id` 与 `model_call_ms` 两列（旧日志缺失耗时则留空），拒绝覆盖已有文件，并会对公式形态的样本 ID 加单引号保护。Python 侧对应 `semantic_classifier.timing.CallTimings`。
