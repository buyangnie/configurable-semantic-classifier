# 分类规则与模型配置

分类规则管业务语义，模型配置管连接参数。两份文件都使用 UTF-8 JSON。核心包不内置业务规则，调用方在构造 `Classifier` 时传入 `rules` 路径，或在 CLI 中传入 `--rules`。配置在构造实例时读取，修改后重新创建实例即可生效。

## 最小规则示例

下面这份示例同时保存在仓库的 [`config/rules.sample.json`](../config/rules.sample.json) 中，可直接运行和复制修改。

```json
{
  "intent": {
    "instructions": "Route the current support request. Prefer the most specific issue.",
    "options": [
      {
        "id": "PAYMENT_DECLINED",
        "name": "Payment declined",
        "definition": "The bank rejected a payment.",
        "include": ["A retry after a declined authorization."],
        "exclude": ["Money already debited."],
        "samples": ["The bank would not authorize my purchase."]
      },
      {
        "id": "MISSING_CREDIT",
        "name": "Paid but not credited",
        "definition": "The bank debited the account but the purchased credit never arrived."
      },
      {
        "id": "OTHER",
        "name": "Other request",
        "definition": "No payment problem matching the two cases above."
      }
    ]
  }
}
```

保存为本地文件后，在项目根目录离线验证并试用：

```bash
semantic-classifier validate --rules path/to/rules.json
semantic-classifier classify "The money left my account but I received nothing." \
  --rules path/to/rules.json
```

本地实验配置可以命名为 `config/*.local.json`（该模式已被 Git 忽略）。修改规则后可用 `semantic-classifier render --rules FILE` 离线查看编译后的完整请求 JSON 和 UTF-8 字节大小，无需连接模型。

## 字段与约束

顶层只允许 `intent`、可选的 `priority` 和可选的 `label_meta`。每个问题有 `instructions`、有序的 `options` 数组和可选的 `global_rules`：

- 每个问题支持 2 到 255 个选项。这只是配置校验范围，模型服务还可能有更低的选项数、请求体字节数或上下文长度上限（超限通常返回 HTTP 4xx），调用方需要据此精简单次发送的判据或候选子集。
- 主问题至少有两个不同的输出编码，且不能占用保留码 `PASS`。
- JSON 文件中不允许重复键，也不允许未列出的额外字段。

| 选项字段 | 必填 | 含义 |
| --- | --- | --- |
| `id` | 是 | 本地输出编码，模型不会看到。同一个编码可由多个语义选项共享。 |
| `name` | 是 | 模型看到的选项名，也是请求 `criteria` 里的键；在同一问题内必须唯一。 |
| `definition` | 是 | 该选项判断的核心语义。 |
| `include` | 否 | 字符串数组，补充应当包含的情形。 |
| `exclude` | 否 | 字符串数组，排除容易混淆的情形。 |
| `samples` | 否 | 字符串数组，提供少量独立构造的例句。 |

引擎按定义、包含、排除、示例的顺序拼接为一条选项描述，后三组分别加英文前缀 `Include `、`Exclude `、`E.g. `，片段之间以空格连接。可以把完整判据直接写进定义。

在同一个问题内，多个选项共用一个 `id` 可以把宽泛意图拆成多个具体语义分别比较，再合并分数。例如把“无权操作他人账号”和“要求跳过身份验证”都映射到同一个拒答编码。没有任何具体类别适用时，应在规则中明确提供兜底选项。选项数量、名称、描述、示例和排列顺序都会影响结果，调整边界后需要重新评测相邻类别。

## 可选的全局规则 `global_rules`

当一组通用裁决原则不适合写进单个选项、又不希望全部揉进一段 `instructions` 时，可以在问题对象里声明 `global_rules`（`intent` 和 `priority` 各自独立配置）：

```json
{
  "intent": {
    "instructions": "Select the single best secondary ticket category.",
    "global_rules": [
      {
        "id": "G01",
        "title": "分类依据",
        "text": "以工单描述里的事实和本次请求为主，标题只作补充。",
        "examples": ["标题与正文冲突时按正文事实归类。"]
      }
    ],
    "options": [ ... ]
  }
}
```

- `global_rules` 可选，缺省或空列表等价，不影响原有规则文件。
- 每条规则必填非空字符串 `text`；可选 `id`（同一问题内不重复的非空字符串）、`title`（非空字符串）和 `examples`（字符串数组）。
- 编译时按数组顺序把每条规则渲染为 `id title text`（缺省的可选字段跳过）后跟 `E.g. 示例`，各规则拼在基础 `instructions` 之后，以换行分隔。最终发送给模型的仍是普通的字符串 `instructions`，服务端无需支持新协议字段。`global_rules` 的内容和顺序变化会自动反映到 `Classifier.signature`。

## 可选的优先判断

在顶层增加 `priority`，结构与 `intent` 相同（同样支持可选 `global_rules`）。它必须包含保留编码 `PASS`，并至少包含一个已有的主问题编码；除 `PASS` 外的编码都必须是主问题已声明的输出编码。`PASS` 只用于优先判断，不会出现在最终排名中。合并公式见[设计方案](design.md)。

## 本地标签元数据 `label_meta`

`label_meta` 是一个以**主问题输出编码（`id`）**为键的 JSON 对象，值也是 JSON 对象（内容必须可 JSON 序列化且不含 NaN）。键必须是已声明的主问题输出编码，不能是未知编码或仅属于 `priority` 的编码。

```json
{
  "intent": { "instructions": "...", "options": [ ... ] },
  "label_meta": {
    "一证多名": {"level1": "实名与证件", "type": "specific"},
    "others": {"level1": "其他", "type": "fallback"}
  }
}
```

- 用于存放输出标签的层级归属、标签类型、展示信息等**本地属性**，适合多个选项共享一个输出编码（N:1）时避免元数据重复或冲突。
- 它**永远不会进入模型请求**（不出现在 `instructions` 或 `criteria` 中）。Python 调用方通过 `classifier.label_meta` 读取深拷贝副本，可自行决定如何映射或应用兜底策略（核心模块不解释具体键名）。
- 非空 `label_meta` 会计入 `signature`（键顺序不影响哈希），避免修改层级映射后误续跑旧评测；省略时与旧版签名规则完全一致。

## 在 Python 中传入内存规则与子集

除了 JSON 文件路径，`Classifier` 也接受已经读取的规则 `Mapping`（例如 `dict`），走完全相同的字段校验：

```python
rules = json.loads(Path("rules.json").read_text(encoding="utf-8"))
classifier = Classifier(rules)  # 与 Classifier("rules.json") 等价
```

调用方可以在内存中裁剪 `intent.options` 生成候选子集规则（比如多阶段分类的候选重排），直接构造临时 `Classifier` 并复用它的 `request()`、`classify()` 和 `rank()`。核心模块本身不规定多阶段流程或 Top-K 策略。注意子集规则仍需满足至少 2 个选项、至少 2 个不同输出编码等通用约束。

词语相近的场景应写出决定归类的差异，例如扣款是否已发生、隐私信息是用户主动提供还是要求系统读出、当前输入是否在修改上轮交易。避免依赖固定测试句或编号做匹配。若规则以英文编写，需要目标模型对英文判据与非英文输入有稳定判别能力；多语言边界建议同时用业务语言实测。

## 选择模型

`config/models.json` 保存通用服务连接配置，会随包安装，也可以通过 `--models` 或 `models=` 替换。`provider`（CLI 的 `--provider`）对应其中的键，默认 `ollama`。自定义本地模型配置可以另存为 `config/models.local.json` 并用 `--models` 指定。

| 字段 | 含义 |
| --- | --- |
| `base_url` | 服务根地址，可以带路径前缀。客户端追加 `/v1/systemone`。 |
| `model` | 模型名。跨模型实验建议使用明确的模型标识。 |
| `timeout` | 正数，HTTP 连接与读写超时秒数，默认 90。 |
| `api_key_env` | 可选，存放令牌的环境变量名。远端带密钥的连接必须使用 HTTPS（本机地址除外）。 |
| `max_request_bytes` | 可选，正整数。序列化后的 UTF-8 请求体字节数超过该值时，在发起 HTTP 连接前抛出 `DecisionError`（`model_call_ms` 为 `None`）。适合为已知有请求体大小上限的服务设置保护阈值。 |

未设置 `max_request_bytes` 时不在客户端预设大小上限；若服务端因报文过大返回 HTTP 413 等非 200 状态，错误信息会附带 `request_bytes` 便于定位。

不要把密钥写进配置文件。使用 TypeSafe 时，先设置环境变量 `TYPESAFE_API_KEY`，再运行：

```bash
semantic-classifier validate \
  --rules sample/du-BSS/config/rules.json --provider typesafe
semantic-classifier classify "How do I buy more data?" \
  --rules sample/du-BSS/config/rules.json --provider typesafe --top-k 3
```

第一条命令不连接服务。第二条会将当前输入和全部判据发往远端服务；如果传入历史，历史也会一并发送。调用远端服务前请确认业务文本允许外发。模型失败时不会自动切换到其他 provider。
