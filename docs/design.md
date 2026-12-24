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

[Python SDK 和 CLI](api.md) 共用 `Classifier`。分类器向决策模型的 `POST /v1/systemone` 发送 `model`、`state` 和 `questions`。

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

分类器不保存会话。调用方在每次分类时选择一种历史格式，历史消息放入 `state`，分类判据放入 `questions`。问题中的可选 `global_rules` 在本地按序编译进该问题的 `instructions`，不改变 System One 报文结构。顶层可选 `label_meta`（按主问题输出编码存储的层级、类型等本地属性）只留在本地供调用方查询，从不写入 `state` 或 `questions`。

`intent` 和可选的 `priority` 都读取同一个状态。前者识别用户诉求，后者独立判断是否需要优先处理。两题之间不传递中间结果。对接已有客户端时，可自行发送 `request()` 返回的字典，再调用 `rank(response)` 得到相同结构的结果。

分类器允许多种语义对应一个意图编码。例如读取他人资料和要求跳过验证都可以归入同一个拒答编码。分开描述这些语义，有助于模型在同一问题中比较违规要求与正常业务。语义选项数量会影响总分，增加选项后需要复验相邻类别。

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

- [cli.py](../src/semantic_classifier/cli.py) 解析命令行参数并调用 SDK。
- [config.py](../src/semantic_classifier/config.py) 读取并校验 JSON 文件或内存映射，按配置顺序生成每个选项的文本、编码映射和全局规则指令，并校验本地 `label_meta`。
- [client.py](../src/semantic_classifier/client.py) 调用已配置的决策模型，处理鉴权、`max_request_bytes` 预检、超时和错误。请求失败时不会自动切换模型。
- [classifier.py](../src/semantic_classifier/classifier.py) 负责准备状态、检查概率分布和排序。缺少选项、额外选项、非法数值或明显不归一的分布会抛出 `DecisionError`。
- [evaluation.py](../src/semantic_classifier/evaluation.py) 读取数据集，检查标签，保存预测并评分。预期意图和样本行号不进入模型请求。

调用方应处理输入或配置的 `ValueError`、文件访问的 `OSError` 和模型服务的 `DecisionError`。调用失败不计作某个业务意图。
