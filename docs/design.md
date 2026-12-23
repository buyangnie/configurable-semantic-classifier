# 语义分类方案

## 设计目标

调用方只负责提供文本和本会话历史，业务人员通过配置维护分类边界。分类器不执行业务操作，不从标注语料检索答案，也不使用关键词规则或生成式模型补判。

```mermaid
flowchart LR
    R[分类配置] --> Q[编译语义选项]
    T[当前输入和历史] --> M[System One 请求]
    Q --> M
    M --> A[主问题的选项概率]
    M --> B[可选的优先判断概率]
    A --> C[按输出编码汇总]
    B --> D[合并分数]
    C --> D
    D --> E[完整降序结果]
```

## 请求与历史消息

调用方可以使用 Python SDK、命令行或分类服务的 [`POST /v1/classify`](api.md#http-api)。三个入口共用 `Classifier`。分类器向决策模型的 `POST /v1/systemone` 发送 `model`、`state` 和 `questions`。

无历史时 `state` 是当前文本。历史只含用户消息时，使用以下结构。

```json
{
  "earlier_user_turns": ["I would like to send three Flares to a friend."],
  "classify_this_turn": "Can I change it to four?"
}
```

带角色的历史会保留用户与助手消息的顺序和内容。

```json
{
  "earlier_messages": [
    {"role": "user", "content": "How much mobile data is left?"},
    {"role": "assistant", "content": "Your data balance is 2 GB."}
  ],
  "classify_this_turn": "And minutes?"
}
```

两种历史格式均由调用方在每次分类时提供。服务端不保存会话。历史消息仅作为 `state` 中的数据传递，不能覆盖分类规则。

`intent` 和可选的 `priority` 都读取同一个状态。前者识别用户诉求，后者独立判断是否需要优先处理。两题之间不传递中间结果。对接已有客户端时，可自行发送 `request()` 返回的字典，再调用 `rank(response)` 得到相同结构的结果。

RC 场景允许多种语义对应一个意图。例如读取他人资料和要求跳过验证最终都归入 `BOT_REFUSAL`。分开描述这些语义，有助于模型在同一问题中比较违规要求与正常业务。语义选项数量会影响总分，增加选项后需要复验相邻类别。

## 排序怎么算

1. 主问题中所有输出编码相同的选项，其概率相加得到主分数 M(c)。
2. 若没有优先判断，直接使用 M(c)。否则对优先判断也按编码相加，得到 P(c)。保留码 `PASS` 表示采用主问题的判断。
3. 最终分数为 `S(c) = P(PASS) × M(c) + P(c)`。优先判断中未列出的编码，其 P(c) 为 0。
4. 从高到低排序。同分时，先出现在主问题配置中的编码排在前面。第一名为 `choice`。

例如主问题给购买 0.40，两种拒答理由各 0.30。优先判断给常规 0.50、紧急求助 0.40、语言限制 0.10。合并后的四个分数如下。

| 意图 | 主分数 | 优先判断直接分配 | 最终分数 |
| --- | ---: | ---: | ---: |
| 紧急求助 | 0 | 0.40 | 0.40 |
| 拒答 | 0.60 | 0 | 0.30 |
| 购买 | 0.40 | 0 | 0.20 |
| 语言限制 | 0 | 0.10 | 0.10 |

`PASS` 不出现在最终列表中。两题各自的概率总和为 1 时，最终分数总和也为 1。服务返回的单题 `confidence` 不作为类别分数。该公式是软合并，无法保证紧急意图在每条输入上必定胜出。

## 模块边界与失败行为

- [api.py](../src/semantic_classifier/api.py) 提供可选的 HTTP 接口、请求校验及 OpenAPI 描述。模型和规则由服务启动参数指定。
- [config.py](../src/semantic_classifier/config.py) 读取并校验 JSON，按配置顺序生成每个选项的文本和编码映射。
- [client.py](../src/semantic_classifier/client.py) 负责 HTTP、超时、鉴权及服务错误。不会发生失败后自动切换到外部模型的行为。
- [classifier.py](../src/semantic_classifier/classifier.py) 负责准备状态、检查概率分布和排序。缺少选项、额外选项、非法数值或明显不归一的分布会抛出 `DecisionError`。
- [evaluation.py](../src/semantic_classifier/evaluation.py) 读取数据集，检查标签，保存预测并评分。预期意图和样本行号不进入模型请求。

调用方应处理输入或配置的 `ValueError`、文件访问的 `OSError` 和模型服务的 `DecisionError`。调用失败不计作某个业务意图。
