# Python SDK 与 CLI 参考

[初始化](#初始化) · [单轮分类](#单轮分类) · [多轮分类](#多轮分类) · [返回值](#返回值) · [异常处理](#异常处理) · [CLI](#cli) · [评测与计时](#评测与计时)

## 初始化

按 [README](../README.md#安装) 安装后即可使用。以下示例默认从仓库根目录运行。

```python
from semantic_classifier import Classifier

classifier = Classifier()
```

`Classifier(rules=None, *, provider="ollama", models=None)` 读取并校验配置，初始化时不调用模型。

| 参数 | 类型 | 默认值与用途 |
| --- | --- | --- |
| `rules` | `str`、`Path` 或 `None` | 默认加载内置[分类规则](../configure/rules.json)。 |
| `provider` | `str` | 默认 `ollama`。使用 TypeSafe 时填 `typesafe`。 |
| `models` | `str`、`Path` 或 `None` | 默认加载内置[模型配置](../configure/models.json)。 |

```python
from semantic_classifier import Classifier

classifier = Classifier("configure/rules.json", provider="ollama", models="configure/models.json")
print(classifier.labels)  # 按配置顺序去重的输出编码元组
print(classifier.signature)  # 服务地址、模型名、问题、选项顺序和编码映射的摘要
```

相对路径按进程工作目录解析。修改配置后需新建实例。使用 TypeSafe 时，在调用前设置环境变量 `TYPESAFE_API_KEY`。远端模型会收到判据、当前文本和传入的历史。详见[模型配置](configuration.md#选择模型)。

## 单轮分类

`classifier.classify(text, *, history=()) -> Prediction`

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| `text` | 是 | 本轮用户消息，必须是非空字符串。 |
| `history` | 否 | 之前的消息序列。省略或传空列表时按单轮处理。 |

```python
from semantic_classifier import Classifier

result = Classifier().classify("How much mobile data is left?")
print(result.choice)
print(result.model_call_ms)
print(result.to_dict(top_k=3))
```

```bash
semantic-classifier classify "How much mobile data is left?" --top-k 3
```

## 多轮分类

分类器不保存会话。每次只传同一会话的历史，按时间从早到晚排列。当前问题单独传给 `text`。历史支持以下两种格式，同一请求内不能混用。

### 仅包含用户消息的历史

Python 使用字符串列表。CLI 里每条历史消息使用一个 `--history`，可重复多次。

```python
from semantic_classifier import Classifier

history = ["How much mobile data is left?", "And minutes?"]
result = Classifier().classify("How about SMS?", history=history)
print(result.to_dict(top_k=3))
```

```bash
semantic-classifier classify "How about SMS?" \
  --history "How much mobile data is left?" \
  --history "And minutes?" \
  --top-k 3
```

### 包含助手回复的历史

每条消息只有 `role` 和 `content`。角色只接受 `user` 和 `assistant`，内容为非空字符串。CLI 用 `--history-json` 一次传入完整 JSON 数组，与 `--history` 互斥。

```python
from semantic_classifier import Classifier, Message

messages: list[Message] = [
    {"role": "user", "content": "How much mobile data is left?"},
    {"role": "assistant", "content": "Your data balance is 2 GB."},
]
result = Classifier().classify("And minutes?", history=messages)
print(result.to_dict(top_k=3))
```

```bash
semantic-classifier classify "And minutes?" --top-k 3 \
  --history-json '[{"role":"user","content":"How much mobile data is left?"},{"role":"assistant","content":"Your data balance is 2 GB."}]'
```

## 返回值

CLI 输出与 `Prediction.to_dict()` 的结构一致。以下为短信余额示例的一次本地运行结果，分数保留六位小数。

```json
{
  "choice": "SI_00093",
  "model_call_ms": 1789.451,
  "scores": [
    {"id": "SI_00093", "score": 0.984455},
    {"id": "BOT_LANGUAGE", "score": 0.008257},
    {"id": "SI_00065", "score": 0.001350}
  ]
}
```

| Python 属性或方法 | 返回类型 | 含义 |
| --- | --- | --- |
| `result.choice` | `str` | 排名第一的意图编码。 |
| `result.scores` | `tuple[Score, ...]` | 全部候选，按分数降序排列。同分按主问题配置中的首次出现顺序。 |
| `item.id`、`item.score` | `str`、`float` | 单个候选的意图编码与合并分数。 |
| `result.model_call_ms` | `float` 或 `None` | 单次模型请求的客户端往返毫秒数。离线排序时为 `None`。 |
| `result.to_dict(top_k=None)` | `dict` | 传正整数保留前 K 名，省略或超过总数时返回全部。 |

Python 将 `top_k` 传给 `to_dict()`，也可以直接遍历 `result.scores[:3]`。完整分数之和约为 1，截取后不重新归一化。分数用于当前候选集内的排序，未经业务正确率校准。详见[分数合并](design.md#排序怎么算)。

### 自定义模型客户端

如需自行对接模型客户端，`classifier.request(text, history=...)` 返回包含 `model`、`state` 和 `questions` 的请求字典。`classifier.rank(response)` 用同一份规则解析模型返回的完整 System One 响应字典，返回 `Prediction`。这两个方法本身不发起网络请求。

`response["answers"]` 中的每个已配置问题都应包含 `type="choice"` 和 `probabilities`。概率字典的键必须与问题的选项名一致，每个值介于 0 和 1 之间，每题的概率总和约为 1。

## 异常处理

```python
from semantic_classifier import Classifier, DecisionError

try:
    result = Classifier().classify("Can I see my remaining data?")
    print(result.to_dict(top_k=3))
except DecisionError as exc:
    print(str(exc), exc.model_call_ms)
except (ValueError, OSError) as exc:
    print(str(exc))
```

| 异常 | 常见原因 |
| --- | --- |
| `ValueError` | 输入为空、历史格式错误、配置无效、服务名未知或 K 不是正整数。 |
| `OSError` | 文件不存在、权限不足或输出文件已存在。 |
| `DecisionError` | 缺少密钥、请求超时、模型调用失败或返回的概率分布无效。 |

模型调用失败时，`exc.model_call_ms` 保留请求耗时。若请求尚未发出，则为 `None`。分类失败不会自动切换提供商。

## CLI

`semantic-classifier` 与 `python -m semantic_classifier` 等价。选项跟在子命令之后，追加 `--help` 查看帮助。

| 命令 | 用法 |
| --- | --- |
| `validate` | 离线检查配置，输出模型名、编码数、各问题选项数和签名。 |
| `classify TEXT` | 用 `--history TEXT` 或 `--history-json JSON` 传入历史，`--top-k K` 限制返回数量。 |
| `evaluate SOURCE --output FILE` | 批量评测，支持 `--resume`、`--show-timings` 和 `--min-accuracy 0.90`。 |
| `timings LOG` | 离线汇总请求耗时，用 `--csv FILE` 导出逐条明细。 |

`validate`、`classify` 和 `evaluate` 支持 `--rules PATH`、`--models PATH`、`--provider NAME`。以下命令只校验配置，不发送语料。

```bash
semantic-classifier validate --rules configure/rules.json --models configure/models.json
semantic-classifier validate --provider typesafe
```

结果写到标准输出，进度和错误写到标准错误。退出码 0 表示成功，1 表示低于评测目标，2 表示参数、文件、配置或模型调用错误。

## 评测与计时

```bash
semantic-classifier evaluate data/checks.jsonl \
  --output results/d3/checks-predictions.jsonl --resume --show-timings
semantic-classifier timings results/d3/checks-predictions.jsonl
```

```python
from pathlib import Path
from semantic_classifier import Classifier
from semantic_classifier.evaluation import evaluate
from semantic_classifier.timing import CallTimings

output = Path("results/d3/checks-predictions.jsonl")
summary = evaluate(
    Classifier(),
    Path("data/checks.jsonl"),
    output,
    resume=True,
    on_call=print,
)
print(summary["accuracy"], summary["top3"])
print(CallTimings.from_log(output).summary())
```

`evaluate()` 返回 `total`、`correct`、`accuracy`、`top3` 和 `latency`。可选的 `progress(done, total)` 在每条成功写入后调用。`on_call(event)` 接收本次新请求的 `id`、`ok` 和 `model_call_ms`。计时对象可调用 `write_csv(path)` 导出新文件。详见[评测指南](evaluation-guide.md)。
