# 评测与续跑

## 准备数据

每行是一个 JSON 对象，`id`、`text`、`expected` 都是非空字符串。`id` 必须唯一，`expected` 必须是规则中的业务编码。评测在请求前检查整份数据。只把 `text` 发送给模型，上下文请提前拼入，单独的 `history` 字段会报错。

```jsonl
{"id":"case-1","text":"The bank declined my card.","expected":"PAYMENT_DECLINED"}
{"id":"case-2","text":"My account was debited but the credits are missing.","expected":"MISSING_CREDIT"}
```

没有标准答案时使用 [predict](api.md#批量预测)。

## 运行和比较

```bash
semantic-classifier evaluate cases.jsonl --rules config/rules.sample.json \
  --provider ollama --output results/decision.jsonl --show-timings
semantic-classifier evaluate cases.jsonl --rules config/rules.sample.json \
  --provider splash --output results/llm.jsonl --top-k 2 --min-accuracy 0.8
```

Python 入口是 `semantic_classifier.evaluation.evaluate(classifier, source, output, *, resume=False, top_ks=(), progress=None, on_call=None)`。两个路径参数为 `Path`。

- `total`、`correct`、`accuracy`、`top1`、`top3` 和 `latency` 默认返回。`accuracy` 等于 `top1`。用 `--top-k 5 --top-k 10` 或 `top_ks=(5, 10)` 追加统计，评测中的这个选项不截断日志。
- Top-K 按实际返回的排名前 K 项计算。LLM 少于 K 项时直接以现有候选计分。解读时对照 `rank_limit` 和实际长度，排名缺失的候选不会被补入。固定规则、数据和模型版本后再比较。
- `--show-timings` 将本次新发出的请求耗时事件写到标准错误，包含已发送但失败的请求。`--min-accuracy` 只检查 Top-1。

## 日志与恢复

默认排他创建文件，自动创建父目录。每条成功结果立即追加并刷新，包含 `run_id`、`id`、`expected` 和完整的 [Prediction 字段](api.md#prediction)。日志可能包含本地业务元数据，按业务数据管理。请求失败时停止，不写入失败行。

相同参数增加 `--resume` 可从已有成功记录之后继续，或对已完成的日志离线重算不同的 Top-K。每行都需要完整换行。程序核对样本顺序、编号、答案、签名、排名与模型类型。System One 要求全量合法概率，LLM 允许部分排名且要求概率为 `null`。格式不完整或签名不符时会拒绝追加。

`run_id` 绑定分类器签名和数据文件 SHA-256。模型别名背后的权重变更无法由本地签名探测。更换实际权重、切换后端或从 0.1 迁移时应使用新的日志路径。请勿让多个进程同时写同一文件。

## 离线耗时统计

```bash
semantic-classifier timings results/decision.jsonl --csv results/latency.csv
```

`model_call_ms` 从开始发送 HTTP 请求到读完响应为止，包含建连、传输、服务排队及推理，不含请求序列化和响应解析。统计使用最近秩百分位，缺失耗时单独统计。日志需要有唯一非空编号且不能混合多个运行。CSV 只写编号和耗时，拒绝覆盖已有文件。
