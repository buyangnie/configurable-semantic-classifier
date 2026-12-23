# 分类器 API 参考

[HTTP API](#http-api) · [初始化](#初始化) · [单轮分类](#单轮分类) · [多轮分类](#多轮分类) · [返回值](#返回值) · [异常处理](#异常处理) · [命令行](#命令行) · [评测与计时](#评测与计时)

## HTTP API

在仓库根目录安装可选依赖并启动服务。

```bash
python -m pip install -e '.[api]'
semantic-classifier serve --host 127.0.0.1 --port 8000
```

默认地址为 `http://127.0.0.1:8000`。服务没有内置入站鉴权，默认只监听本机。选择模型和规则时，在服务启动命令中指定 `--provider`、`--models`、`--rules`。客户端不传密钥或本地配置路径。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/v1/classify` | 分类并返回排序结果 |
| GET | [`/health`](http://127.0.0.1:8000/health) | 返回 `{"status":"ok"}`，仅检查服务进程，不调用模型 |
| GET | [`/docs`](http://127.0.0.1:8000/docs) | 交互式 API 文档和请求示例 |
| GET | [`/openapi.json`](http://127.0.0.1:8000/openapi.json) | OpenAPI 3.1 描述。仓库也提供[离线文件](openapi.json) |

### POST /v1/classify

请求和响应使用 `application/json`。一次请求返回一个分类结果，服务不记忆先前请求。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `text` | string | 是 | 本轮用户消息，不能只包含空白字符 |
| `history` | string 数组或消息对象数组 | 否 | 默认空数组。两种元素不能混用，按时间从早到晚排列 |
| `top_k` | integer 或 null | 否 | 正整数。省略或传 null 时返回完整排序 |

单轮请求

```bash
curl -sS http://127.0.0.1:8000/v1/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"How much mobile data is left?","top_k":3}'
```

包含用户和助手消息的多轮请求

```bash
curl -sS http://127.0.0.1:8000/v1/classify \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "And minutes?",
    "history": [
      {"role": "user", "content": "How much mobile data is left?"},
      {"role": "assistant", "content": "Your data balance is 2 GB."}
    ],
    "top_k": 3
  }'
```

多轮请求的 200 响应示例，分数保留六位小数。字段含义与 [Python 返回值](#返回值) 一致。

```json
{
  "choice": "SI_00076",
  "model_call_ms": 1060.167,
  "scores": [
    {"id": "SI_00076", "score": 0.938787},
    {"id": "BOT_LANGUAGE", "score": 0.012969},
    {"id": "SI_00093", "score": 0.010953}
  ]
}
```

`model_call_ms` 只计分类器访问决策模型的 HTTP 往返时间。调用方到分类服务的额外网络开销不包含在内。

### 错误响应

| HTTP 状态 | `error` | 含义 |
| --- | --- | --- |
| 422 | `invalid_request` | 缺失必填字段、包含额外字段、历史格式错误或 K 无效 |
| 502 | `model_error` | 模型连接失败、模型返回非 200 状态或响应格式不合法 |
| 503 | `provider_unavailable` | 服务端未配置有效的模型访问密钥，未发出模型请求 |
| 504 | `model_timeout` | 连接或读取模型响应超时 |

```json
{"error":"invalid_request","model_call_ms":null}
```

已发起模型请求时会保留失败耗时。错误响应不回显用户消息或上游服务的原始响应。

## 初始化

```python
from semantic_classifier import Classifier

classifier = Classifier()
```

`Classifier(rules=None, *, provider="ollama", models=None)` 读取并校验配置。初始化不连接模型服务。

| 参数 | 类型 | 默认值与用途 |
| --- | --- | --- |
| `rules` | `str` 或 `Path` | 不传时使用内置 [rules.json](../configure/rules.json)。可指定业务规则文件。 |
| `provider` | `str` | 默认 `ollama`，对应模型配置中的服务名称。 |
| `models` | `str` 或 `Path` | 不传时使用内置 [models.json](../configure/models.json)。 |

自定义配置示例从项目根目录运行。相对路径按进程工作目录解析。

```python
from semantic_classifier import Classifier

classifier = Classifier(
    "configure/rules.json",
    provider="ollama",
    models="configure/models.json",
)
print(classifier.labels)
print(classifier.signature)
```

- `labels` 返回按配置顺序去重的输出编码元组。
- `signature` 返回服务地址、模型名、选项顺序、判据和编码映射的摘要。修改配置后需新建实例。
- 使用 `provider="typesafe"` 时，在调用前设置环境变量 `TYPESAFE_API_KEY`。远端服务会收到当前问题、传入的历史和判据。详见[模型配置](configuration.md#选择模型)。

## 单轮分类

`classifier.classify(text, *, history=()) -> Prediction`

```python
from semantic_classifier import Classifier

result = Classifier().classify("How much mobile data is left?")
print(result.choice)
print(result.model_call_ms)
print(result.to_dict(top_k=3))
```

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| `text` | 是 | 当前用户消息，必须是非空字符串。 |
| `history` | 否 | 只传当前消息之前的历史，从早到晚排列。省略或传空列表时按单轮处理。 |

## 多轮分类

分类器不保存会话。每次请求由调用方传入同一会话的历史，当前问题始终放在 `text` 中。

### 仅包含用户消息的历史

```python
from semantic_classifier import Classifier

classifier = Classifier()
history = ["How much mobile data is left?", "And minutes?"]
result = classifier.classify("How about SMS?", history=history)
print(result.to_dict(top_k=3))
```

命令行中重复使用 `--history`，每个参数仅表示一条用户消息。不要将全部对话拼成一个字符串。

```bash
semantic-classifier classify "How about SMS?" \
  --history "How much mobile data is left?" \
  --history "And minutes?" \
  --top-k 3
```

### 包含助手回复的历史

每条消息只有 `role` 和 `content`。角色只接受 `user` 和 `assistant`，内容为非空字符串。一个数组内统一使用消息对象。不要将当前输入再加入历史。

```python
from semantic_classifier import Classifier, Message

messages: list[Message] = [
    {"role": "user", "content": "How much mobile data is left?"},
    {"role": "assistant", "content": "Your data balance is 2 GB."},
]
result = Classifier().classify("And minutes?", history=messages)
print(result.to_dict(top_k=3))
```

命令行用 `--history-json` 一次传入完整数组。它与 `--history` 互斥。

```bash
semantic-classifier classify "And minutes?" --top-k 3 \
  --history-json '[{"role":"user","content":"How much mobile data is left?"},{"role":"assistant","content":"Your data balance is 2 GB."}]'
```

## 返回值

`Prediction` 与 `Score` 都可从 `semantic_classifier` 导入。上面短信余额示例的一次本地运行结果如下，分数保留六位小数。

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
| `result.choice` | `str` | 最终排名第一的意图编码。 |
| `result.scores` | `tuple[Score, ...]` | 全部输出意图，分数降序。同分按主问题配置中的首次出现顺序。 |
| `item.id` | `str` | 单个候选的意图编码。 |
| `item.score` | `float` | 合并后的排序分数。同一请求中全部分数之和约为 1。 |
| `result.model_call_ms` | `float` 或 `None` | 一次模型 HTTP 请求的往返毫秒数。离线排序时为 `None`。 |
| `result.to_dict(top_k=None)` | `dict` | 可序列化的结果。传入正整数只输出前 K 个候选。 |

省略 K 时返回全部编码，超过编码总数时也返回全部。截取不会再次归一化，也不会减少发送给模型的候选数。Python 中 `top_k` 传给 `to_dict()`。如需直接遍历前 K 个 `Score`，使用 `result.scores[:3]`。

内置规则在一次模型调用里提交主问题和优先判断。多个选项可以映射到同一个意图，最终合并的是各选项的 `probabilities`。分数用于排序，未经业务正确率校准。详见[分数合并](design.md#排序怎么算)。

## 异常处理

| 异常 | 常见原因 |
| --- | --- |
| `ValueError` | 空文本、不合法的历史、无效配置、未知服务、非正的 K。 |
| `OSError` | 文件不存在、权限不足或输出文件已存在。 |
| `DecisionError` | 缺少密钥、连接超时、模型 HTTP 失败、响应格式或概率分布无效。 |

```python
from semantic_classifier import Classifier, DecisionError


def predict(text, history=()):
    try:
        classifier = Classifier()
        result = classifier.classify(text, history=history)
        return result.to_dict(top_k=3)
    except DecisionError as exc:
        return {"error": str(exc), "model_call_ms": exc.model_call_ms}
    except (ValueError, OSError) as exc:
        return {"error": str(exc)}


print(predict("How about SMS?", ["How much mobile data is left?", "And minutes?"]))
```

模型请求已发出时，失败耗时可从 `exc.model_call_ms` 读取。发送前失败时该值为 `None`。失败不会生成兜底意图或自动切换提供商。

## 自定义模型客户端

| 方法 | 行为 |
| --- | --- |
| `classifier.request(text, *, history=())` | 构造包含 `model`、`state`、`questions` 的字典，不发起网络请求。 |
| `classifier.rank(response)` | 解析已有的 System One 响应，返回 `Prediction`。需使用与生成请求时相同的规则。 |

如果已有模型客户端，将 `request()` 返回的字典作为 JSON 请求体发送至模型服务的 `POST /v1/systemone`，把解码后的完整响应交给 `rank()`。每个问题的 `type` 必须为 `choice`，`probabilities` 必须覆盖该问题的全部选项，数值位于 0 到 1 之间且总和约为 1。鉴权由调用方的客户端负责。

## 命令行

`semantic-classifier` 与 `python -m semantic_classifier` 等价。选项跟在子命令之后。

| 子命令 | 用法 |
| --- | --- |
| `validate` | 离线检查配置，输出模型名、编码数、各问题选项数和签名。 |
| `classify TEXT` | 单次分类，用重复的 `--history TEXT` 或一个 `--history-json JSON` 提供历史，用 `--top-k K` 指定返回数量。 |
| `serve` | 启动 HTTP 服务，可选 `--host` 和 `--port`。需要安装 `api` 扩展。 |
| `evaluate SOURCE --output FILE` | 批量评测，支持 `--resume`、`--show-timings` 和 `--min-accuracy 0.90`。 |
| `timings LOG` | 离线汇总成功请求耗时，可用 `--csv FILE` 导出明细。 |

`validate`、`classify`、`serve` 和 `evaluate` 支持 `--rules PATH`、`--models PATH`、`--provider NAME`。结果写到标准输出，进度和错误写到标准错误。退出码 0 表示成功，1 表示未达到评测目标，2 表示参数、文件、配置或模型服务错误。

## 评测与计时

从项目根目录执行。输出文件存在时使用 `resume=True` 继续同一批次，或为新任务指定新路径。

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

`evaluate()` 返回 `total`、`correct`、`accuracy`、`top3` 和 `latency`。可选的 `progress(done, total)` 在每条成功写入后调用。`on_call(event)` 接收本次新请求的编号、状态和耗时，事件字段为 `id`、`ok`、`model_call_ms`。离线计时对象可调用 `write_csv(path)` 导出新文件。完整数据格式、计时范围与续跑规则见[评测指南](evaluation-guide.md)。
