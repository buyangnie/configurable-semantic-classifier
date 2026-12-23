# 配置分类标准

[分类规则](../configure/rules.json) 管业务语义，[模型配置](../configure/models.json) 管连接参数。两份文件都使用 UTF-8 JSON。调用方可以只替换其中一份。配置在构造 `Classifier` 时读取，修改后重新创建实例即可。

## 从两个分类开始

把下面内容保存为 `configure/support.local.json`。该路径在 Git 忽略范围内。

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

在项目根目录验证并试用。

```bash
semantic-classifier validate --rules configure/support.local.json
semantic-classifier classify "The money left my account but I received nothing." \
  --rules configure/support.local.json
```

## 字段与约束

每个问题有一条 `instructions` 和有序的 `options` 数组。主问题 `intent` 必填。每个问题支持 2 到 255 个选项，具体服务可能有更低上限。主问题至少有两个不同的输出编码。

| 选项字段 | 必填 | 含义 |
| --- | --- | --- |
| `id` | 是 | 对外输出的稳定编码。同一个编码可由多个语义选项共享。 |
| `name` | 是 | 模型看到的选项名，在同一问题内唯一。 |
| `definition` | 是 | 该选项判断的核心语义。 |
| `include` | 否 | 字符串数组，补充应当包含的情形。 |
| `exclude` | 否 | 字符串数组，排除容易混淆的情形。 |
| `samples` | 否 | 字符串数组，提供少量独立构造的例句。 |

引擎按定义、包含、排除、示例的顺序拼接为一条选项描述。后三组的每个元素各自加英文前缀 `Include `、`Exclude `、`E.g. `，片段之间以空格连接。可以把完整判据直接写进定义。RC 场景采用英文判据。选项名、描述、示例和顺序都会影响结果。

在同一个问题内，多个选项共用一个 `id` 即可拆分宽泛类别。例如可以分别描述“无权操作他人账号”和“要求跳过身份验证”，让二者共享一个拒答编码。没有任何具体类别适用时，需要在规则中明确提供兜底选项。

## 可选的优先判断

在顶层增加 `priority`，结构与 `intent` 相同。它必须包含保留编码 `PASS`，并至少包含一个已有的主问题编码。`PASS` 只用于优先判断。RC 只对非英语限制和紧急求助单独判定，其余意图通过主问题分配。见[合并公式](design.md)。

词语相近的场景应写出决定归类的差异，例如扣款是否已发生、隐私信息是用户主动提供还是要求系统读出、当前输入是否在修改上轮交易。避免使用原始测试句、固定号码或订单编号做匹配条件。

## 选择模型

Python、CLI 和 HTTP 调用方式见 [API 参考](api.md)。启动 HTTP 服务时指定模型和规则，例如 `semantic-classifier serve --provider ollama --rules configure/rules.json`。更新文件后重启服务以加载新配置。

`--provider` 对应模型配置中的键。默认使用 `ollama`。每个服务配置含以下参数。

| 字段 | 含义 |
| --- | --- |
| `base_url` | 服务根地址，可以带路径前缀。客户端追加 `/v1/systemone`。 |
| `model` | 模型名。跨模型实验建议使用明确的模型标识。 |
| `timeout` | 正数，HTTP 连接与读写超时秒数，默认 90。 |
| `api_key_env` | 可选，存放令牌的环境变量名。远端带密钥的连接必须使用 HTTPS。 |

使用 TypeSafe 前，在运行环境中设置 `TYPESAFE_API_KEY`，并确认账号可用的模型名。内置配置使用 `jev-latest`。可按需另存 `configure/models.local.json`，使用 `--models` 指定。不要把密钥值写入配置文件。

```bash
semantic-classifier validate --provider typesafe
semantic-classifier classify "How do I buy more data?" --provider typesafe --top-k 3
```

第一条命令不连接服务。第二条会将本轮输入和全部判据发往 TypeSafe。如果还传入历史，历史也会随请求发送。默认服务仍为本地 Ollama。两种服务的实测差异见[模型对比](reports/model-comparison.md)。
