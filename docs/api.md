# Python SDK 与 CLI

## 分类入口

```python
from semantic_classifier import Classifier, DecisionError

classifier = Classifier("config/rules.sample.json", provider="ollama")
try:
    pred = classifier.classify("The payment failed.")
    print(pred.choice, pred.ranking)
    if pred.probabilities is not None:
        print(pred.probabilities[pred.choice])
    print(pred.to_dict(top_k=2))
except DecisionError as exc:
    print(str(exc), exc.model_call_ms)
```

`Classifier(rules, *, provider=None, models=None)` 在构造时加载并校验规则和选中的模型配置。两份配置都接受文件路径（`str` 或 `Path`）和内存 `Mapping`。规则必填。文件相对路径以进程工作目录为准。替换配置文件后请创建新实例。详见[配置说明](configuration.md)。

`classify(text)` 只接受一条非空字符串，原样发送，返回 `Prediction`。调用方负责将多轮或多个字段组织为一条字符串。实例可以并发复用，调用之间没有会话记忆。

`classify_dict(text, *, top_k=None)` 在请求前检查参数，返回可直接使用 `json.dumps` 的字典。它与 `classify(text).to_dict(top_k)` 的成功结果相同。

## Prediction

| 字段 | 约定 |
| --- | --- |
| `choice` | 首选业务编码，恒等于 `ranking[0]`。 |
| `ranking` | Python 中为非空元组，JSON 中为数组，编码全部合法且互不重复。 |
| `probabilities` | System One 返回只读的编码到概率映射，按概率降序，同分按配置顺序。LLM 返回 `None`，JSON 中为 `null`。 |
| `label_count` | **当前分类器的候选编码总数**，不受生成排名长度或输出截取影响。 |
| `model_call_ms` | HTTP 请求发送到读取完整响应的毫秒数。离线解析时为 `None`。 |
| `meta` | 当前首选的本地元数据副本。未配置时 Python 属性为 `None`，JSON 字典省略此键。 |

`top_k` 是可选正整数，仅截取输出。概率随排名同步截取，无需重新归一化。LLM 最多返回 `rank_limit` 个标签，可能少于上限。请求更长的输出时保留实际排名长度。两种后端均不会用额外标签补齐。

下例中两次分类都在三个候选之间选择，展示前两名。数值仅用于说明格式。

```json
{"choice":"A","ranking":["A","C"],"probabilities":{"A":0.7,"C":0.2},"label_count":3,"model_call_ms":18.5}
```

```json
{"choice":"C","ranking":["C","A"],"probabilities":null,"label_count":3,"model_call_ms":85.2}
```

## 派生分类器

```python
from semantic_classifier import Classifier

full = Classifier("config/rules.sample.json")
compact = full.project(fields=["definition"])
subset = full.subset(["MISSING_CREDIT", "PAYMENT_DECLINED"])
assert len(full.labels) == 3 and len(subset.labels) == 2
```

- `project(*, fields)` 保留指定判据字段，必须含 `definition`，可选 `include`、`exclude`、`samples`。编码、名称、全局规则和元数据保留。
- `subset(codes)` 按给定顺序选择至少两个互异的已声明编码，只保留对应的元数据。子集上的概率只描述该子集。
- 两种操作都返回新实例，复用已解析的模型配置，无文件或网络访问。业务工程负责决定何时以及如何组合它们。

## 离线检查与自定义传输

| 成员 | 作用 |
| --- | --- |
| `labels`、`label_meta` | 有序编码元组和本地元数据副本。 |
| `backend`、`rank_limit`、`settings` | 后端、当前最大排名长度、已解析的配置副本。 |
| `signature` | 请求模板、协议、服务地址、模型、输出映射及本地元数据的签名。 |
| `request(text)` | 独立的模型请求字典，可交给调用方的 HTTP 客户端。 |
| `rank(response)` | 从模型返回的完整响应字典解析 `Prediction`，无需联网。 |

`ValueError` 表示输入、参数或配置无效，`OSError` 表示文件操作异常。`DecisionError` 表示密钥缺失、报文超限、连接异常、HTTP 错误或无效模型输出。已发起请求时保留耗时，预检失败时耗时为 `None`。核心不自动重试、切换模型或分配兜底标签。

## 命令行

`semantic-classifier` 和 `python -m semantic_classifier` 等价。选项跟在子命令之后。除 `timings` 之外均需 `--rules FILE`，可选 `--provider NAME` 和 `--models FILE`。

| 子命令 | 调用方式 |
| --- | --- |
| `validate` | 离线验证规则与连接配置，输出模型、后端、候选数、排名上限和签名。 |
| `render` | 离线输出完整报文和 UTF-8 字节数，`--text` 默认值为 `sample input`。输出含输入原文与判据。 |
| `classify` | 位置参数、`--text`、`--stdin` 三选一，默认读取全部标准输入。可选 `--top-k K`。 |
| `predict` | 输入文件路径可省略，默认逐行读取标准输入。可选 `--concurrency N`、`--top-k K`、`--fail-fast`。 |
| `evaluate` | 位置参数为带答案的 JSONL，必填 `--output FILE`。可选 `--resume`、`--show-timings`、`--min-accuracy` 和可重复的 `--top-k K`。 |
| `timings` | 位置参数为预测日志，可选 `--csv FILE`。见[评测指南](evaluation-guide.md)。 |

### 批量预测

`predict` 跳过空行。去掉前导空白后以 `{` 开头的行按 JSON 对象解析，要求非空字符串 `text`，可选非空字符串 `id`，不接受 `history`。其他行按纯文本读取，保留行内空格。包含换行的输入请用 JSON 字符串转义。

```jsonl
{"id":"case-1","text":"My payment failed."}
{"id":"case-2","text":"Earlier message\nCurrent message"}
```

默认并发数为 4，同时最多保留两倍并发数的在途任务。逐条按输入顺序向标准输出写 JSONL 并刷新。成功行含 `id` 和预测字段，失败行含 `id` 和 `error`。无法取得编号时 `id` 为 `null`。默认单条错误继续处理，`--fail-fast` 切换为串行，遇错停止，后续行不发送。

Python 可使用 `semantic_classifier.predict.iter_predictions(classifier, lines, top_k=None, concurrency=4, fail_fast=False)`。调用方可传入实现 `classify_dict(text, *, top_k=None)` 的包装器。

退出码 0 表示成功，1 表示批次存在单条错误或评测未达到准确率门槛，2 表示参数、文件、配置、模型等致命错误或触发了 `--fail-fast`。进度和命令级错误写标准错误。
