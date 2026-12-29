# 规则与模型配置

## 业务规则

一份规则描述一个分类任务。顶层必填 `instructions` 和 `options`，可选 `global_rules` 与 `label_meta`。以下示例允许“支付被拒”和“余额不足”共同说明同一个类别，两条判据只产生一个候选。

```json
{
  "instructions": "按用户描述的支付问题选择最符合的一类。",
  "global_rules": [
    {"id": "G1", "title": "判断依据", "text": "优先判断是否已扣款。"}
  ],
  "options": [
    {
      "id": "DECLINED",
      "name": "支付失败",
      "definition": "支付未能完成。",
      "include": ["银行拒绝支付", "因余额不足而失败"],
      "exclude": ["已扣款但未到账"],
      "samples": ["为什么卡被拒了？"]
    },
    {"id": "CREDIT", "name": "扣款未到账", "definition": "已扣款，购买的额度未到账。"},
    {"id": "OTHER", "name": "其他", "definition": "不符合上述情况。"}
  ],
  "label_meta": {"DECLINED": {"level1": "支付"}}
}
```

| 字段 | 约束 |
| --- | --- |
| `instructions` | 非空字符串，写业务任务及裁决原则。后端负责添加输出格式要求。 |
| `options` | 至少两个候选。System One 单次至多 255 个，LLM 的实际容量取决于服务。 |
| `id` | 必填，非空业务编码，整份规则内唯一。没有保留编码。 |
| `name` | 必填，模型看到的候选名称，非空且唯一。可与本项的 `id` 相同。 |
| `definition` | 必填，非空类别定义。 |
| `include`、`exclude`、`samples` | 可选的非空字符串数组，允许空数组。分别描述纳入、排除条件和示例。 |
| `global_rules` | 可选数组。每项必须含 `text`，可带唯一 `id`、`title` 和字符串数组 `examples`。按声明顺序追加到指令。 |
| `label_meta` | 可选对象，以已声明的业务编码为键，值为可 JSON 序列化的对象。可以只配置部分编码，只在本地使用。 |

未知字段、重复 JSON 键、重复名称或编码都会导致校验失败。文件采用 UTF-8，支持 BOM。模型看到的是名称和判据，核心不会额外发送编码映射、元数据或评测答案。写在名称、判据或输入中的信息会随请求发送。

## 模型连接

`models` 是以 provider 名称为键的 JSON 对象。名称由调用方指定，协议由配置决定。可参考[仓库配置](../config/models.json)。以下模型名为占位示例。

```json
{
  "decision": {
    "backend": "systemone",
    "base_url": "http://127.0.0.1:11434",
    "model": "d3:4b",
    "max_request_bytes": 60000
  },
  "chat": {
    "backend": "llm",
    "protocol": "openai",
    "base_url": "http://127.0.0.1:8000/v1",
    "model": "local-chat-model",
    "rank_limit": 10,
    "response_format": "label_enum",
    "temperature": 0,
    "max_tokens": 2048
  },
  "native": {
    "backend": "llm",
    "protocol": "ollama",
    "base_url": "http://127.0.0.1:11434",
    "model": "local-chat-model",
    "response_format": "json_object",
    "num_ctx": 8192
  }
}
```

- 连接配置依次取显式 `models`、环境变量 `SEMANTIC_CLASSIFIER_MODELS` 指向的文件、包内配置。provider 依次取显式名称、`SEMANTIC_CLASSIFIER_PROVIDER`、名为 `ollama` 的条目、唯一条目。仍无法确定时要求显式指定。
- 只校验选中的 provider。必填 `model`、`base_url`。`backend` 省略时兼容旧的 System One 连接。HTTP(S) 地址可带路径前缀，不得包含账号、密码、查询串或片段。
- `timeout` 为正数，默认 90 秒，作用于 HTTP 连接和读写。`max_request_bytes` 为正整数，限制完整 JSON 请求的 UTF-8 字节数。超限会在联网前失败。模型上下文长度另受服务约束。
- `api_key_env` 填写保存 Bearer token 的环境变量名。仅实际请求时读取密钥。远端使用密钥必须走 HTTPS。禁止把密钥直接写入规则或连接配置。临时配置可以保存在 `config/*.local.json`。

### LLM 专用字段

| 字段 | 含义 |
| --- | --- |
| `protocol` | 默认 `openai`，请求 `/v1/chat/completions`。`ollama` 请求 `/api/chat`。 |
| `rank_limit` | 正整数，默认 10。实际生成排名上限取该值与候选数的较小值。 |
| `require_full_ranking` | 布尔值，默认 `false`。设为 `true` 时，提示词和响应校验要求返回实际排名上限数量的互异候选。`label_enum` 同时向服务端发送等长和去重约束。 |
| `temperature` | 0 至 2，默认 0。 |
| `max_tokens` | 可选的正整数。Ollama 原生请求中映射为 `options.num_predict`。 |
| `response_format` | 可省略依靠提示词，也可用 `json_object` 或 `label_enum`。后者使用当前候选名称生成 JSON Schema。服务需要支持所选格式。 |
| `reasoning_effort` | OpenAI 兼容协议可选，透传非空字符串。 |
| `num_ctx`、`seed` | Ollama 原生协议可选，分别为正整数和整数。 |

## 从旧规则迁移

1. 将旧 `question` 或 `intent` 内的 `instructions`、`global_rules` 和 `options` 移到顶层。保留顶层的 `label_meta`。
2. 按业务分类表核对编码。若旧规则有同编码多选项，请依据业务规范整理同一个类别的判据。程序不会自动合并、拆分、创设类别。
3. 历史上下文拼接、多问题融合放到调用方。把旧的 `prediction.scores` 改为 `prediction.ranking` 与 `prediction.probabilities`。使用概率前检查其是否为 `None`。
4. 先离线运行 `validate` 和 `render`，然后使用新的评测输出路径。

广东移动的冻结规则已经一类一编码，可以在调用方做结构转换。以下示例在仓库根目录运行，使用根包的模型连接和通用 LLM 提示词，保留原实验文件。

```python
import json
from pathlib import Path
from semantic_classifier import Classifier

path = Path("sample/gdmcc-ticket-classification/engine-llm/config/rules.json")
old = json.loads(path.read_text(encoding="utf-8"))
rules = {**old["intent"], "label_meta": old["label_meta"]}
classifier = Classifier(rules, provider="splash")
print(len(classifier.labels))  # 243
```

切换 provider 无需改变业务编码。大规则可能超过某个服务的限制，可由业务代码调用 [project 和 subset](api.md#派生分类器) 选择判据字段和候选。
