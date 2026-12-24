# Python SDK 与 CLI 参考

[初始化](#初始化) · [单轮分类](#单轮分类) · [多轮分类](#多轮分类) · [返回值](#返回值) · [自定义模型客户端](#自定义模型客户端) · [异常处理](#异常处理) · [CLI](#cli) · [评测与计时](#评测与计时)

下文示例使用 `sample/du-BSS/config/rules.json` 作为外部规则文件；换成你自己的规则路径即可。

## 初始化

```python
from semantic_classifier import Classifier

classifier = Classifier("sample/du-BSS/config/rules.json")
```

`Classifier(rules, *, provider="ollama", models=None)` 在初始化时读取并校验配置，不调用模型。核心包不捆绑业务规则，`rules` 为必填参数。

| 参数 | 类型 | 默认值与用途 |
| --- | --- | --- |
| `rules` | `str`、`Path` 或 `Mapping` | 必填，分类规则 JSON 路径，或已加载的内存规则字典。 |
| `provider` | `str` | 默认 `ollama`，对应模型配置中的键。 |
| `models` | `str`、`Path` 或 `None` | 默认加载随包分发的通用连接配置 `config/models.json`（含 `ollama` 与 `typesafe`）。 |

```python
classifier = Classifier(
    "config/rules.sample.json",
    provider="ollama",
    models="config/models.json",
)
print(classifier.labels)  # 按配置顺序去重的输出编码元组
print(classifier.label_meta)  # 本地标签元数据深拷贝（未配置时为 {}），不会发给模型
print(classifier.signature)  # 服务地址、模型、问题、选项顺序、编码映射及 label_meta 的摘要
```

相对路径按进程工作目录解析。修改配置后需新建实例；内存字典方式传入规则时，修改字典后同样需新建实例。规则支持可选 `intent.global_rules`（结构化全局判据，编译进 `instructions`）和顶层可选 `label_meta`，详见[配置说明](configuration.md)。使用 TypeSafe 时，在调用前设置环境变量 `TYPESAFE_API_KEY`。远端模型会收到判据、当前文本和传入的历史（`label_meta` 除外）。

## 单轮分类

`classifier.classify(text, *, history=()) -> Prediction`

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| `text` | 是 | 本轮输入文本，必须是非空字符串。 |
| `history` | 否 | 之前的消息序列。省略或传空列表时按单轮处理。 |

```python
result = classifier.classify("How much mobile data is left?")
print(result.choice)
print(result.model_call_ms)
print(result.to_dict(top_k=3))
```

```bash
semantic-classifier classify "How much mobile data is left?" \
  --rules sample/du-BSS/config/rules.json --top-k 3
```

## 多轮分类

分类器不保存会话。每次显式传入同一会话的历史，按时间从早到晚排列，当前问题单独传给 `text`。历史支持两种格式，同一请求内不能混用。

### 仅包含用户消息的历史

Python 使用字符串列表。CLI 里每条历史消息使用一个 `--history`，可重复多次。

```python
history = ["How much mobile data is left?", "And minutes?"]
result = classifier.classify("How about SMS?", history=history)
```

```bash
semantic-classifier classify "How about SMS?" \
  --rules sample/du-BSS/config/rules.json \
  --history "How much mobile data is left?" \
  --history "And minutes?" \
  --top-k 3
```

### 包含助手回复的历史

每条消息只有 `role` 和 `content`。角色只接受 `user` 和 `assistant`，内容为非空字符串。CLI 用 `--history-json` 一次传入完整 JSON 数组，与 `--history` 互斥。

```python
from semantic_classifier import Message

messages: list[Message] = [
    {"role": "user", "content": "How much mobile data is left?"},
    {"role": "assistant", "content": "Your data balance is 2 GB."},
]
result = classifier.classify("And minutes?", history=messages)
```

## 返回值

CLI 输出与 `Prediction.to_dict()` 的结构一致：

```json
{
  "choice": "SI_00093",
  "model_call_ms": 1789.451,
  "scores": [
    {"id": "SI_00093", "score": 0.984455},
    {"id": "BOT_LANGUAGE", "score": 0.008257}
  ]
}
```

| Python 属性或方法 | 返回类型 | 含义 |
| --- | --- | --- |
| `result.choice` | `str` | 排名第一的意图编码。 |
| `result.scores` | `tuple[Score, ...]` | 全部候选，按分数降序排列。同分按主问题配置中的首次出现顺序。 |
| `item.id`、`item.score` | `str`、`float` | 单个候选的意图编码与合并分数。 |
| `result.model_call_ms` | `float` 或 `None` | 单次模型请求的客户端往返毫秒数。离线 `rank()` 时为 `None`。 |
| `result.to_dict(top_k=None)` | `dict` | 传正整数保留前 K 名，省略或超过总数时返回全部；截取后不重新归一化。 |

## 自定义模型客户端

`classifier.request(text, history=...)` 返回包含 `model`、`state` 和 `questions` 的请求字典，本身不发网络请求，也不会把本地输出编码放进提示词。把该字典发给你的 System One 兼容服务后，调用 `classifier.rank(response)` 解析响应并得到 `Prediction`。

`response["answers"]` 中的每个已配置问题都应包含 `type="choice"` 和 `probabilities`。概率字典的键必须与问题的选项名完全一致，每个值介于 0 和 1 之间，每题概率总和约为 1（容差 `1e-5`）。

## 异常处理

```python
from semantic_classifier import Classifier, DecisionError

try:
    result = classifier.classify("Can I see my remaining data?")
except DecisionError as exc:
    print(str(exc), exc.model_call_ms)
except (ValueError, OSError) as exc:
    print(str(exc))
```

| 异常 | 常见原因 |
| --- | --- |
| `ValueError` | 未传规则路径、输入为空、历史格式错误、配置无效、服务名未知或 `top_k` 不是正整数。 |
| `OSError` | 文件不存在、权限不足或输出文件已存在。 |
| `DecisionError` | 缺少密钥、超出 `max_request_bytes` 预检限制、请求超时、模型返回非 200 状态或返回的概率分布无效。 |

模型调用失败时，`exc.model_call_ms` 保留请求耗时；若请求尚未发出，则为 `None`。分类失败不会自动切换模型或提供商。

## CLI

`semantic-classifier` 与 `python -m semantic_classifier` 等价。选项跟在子命令之后：

| 命令 | 用法 |
| --- | --- |
| `validate` | `--rules FILE` 必填；离线检查配置，输出模型名、编码数、各问题选项数和签名。 |
| `render` | `--rules FILE` 必填，`--text TEXT` 可选（默认 `sample input`）；离线输出 `request`（完整编译请求）和 `request_bytes`（UTF-8 字节数）。 |
| `classify TEXT` | `--rules FILE` 必填；用 `--history TEXT` 或 `--history-json JSON` 传入历史，`--top-k K` 限制返回数量。 |
| `evaluate SOURCE` | `--rules FILE` 与 `--output FILE` 必填；评测 JSONL，支持 `--resume`、`--show-timings` 和 `--min-accuracy`。 |
| `timings LOG` | 离线汇总 JSONL 预测日志的耗时，用 `--csv FILE` 导出新明细文件。 |

`validate`、`render`、`classify` 和 `evaluate` 支持 `--models PATH` 和 `--provider NAME`。结果写到标准输出，进度和错误写到标准错误。退出码 0 表示成功，1 表示评测低于 `--min-accuracy`（或数据检查不一致），2 表示参数、文件、配置或模型调用错误。

## 评测与计时

```bash
semantic-classifier evaluate sample/du-BSS/data/checks.jsonl \
  --rules sample/du-BSS/config/rules.json \
  --output results/example/checks-predictions.jsonl --resume --show-timings
semantic-classifier timings results/example/checks-predictions.jsonl
```

Python 调用 `semantic_classifier.evaluation.evaluate(classifier, source, output, resume=False, progress=None, on_call=None)` 返回 `total`、`correct`、`accuracy`、`top3` 和 `latency`。完整输入格式和续跑规则见[评测指南](evaluation-guide.md)。
