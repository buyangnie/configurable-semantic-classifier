# 设计说明

同一份规则声明候选和判据。一个编码只产生一个候选，两种后端都从同一组业务编码中选择。输入是调用方准备好的字符串，输出为一个首选编码和有序候选。

```mermaid
flowchart LR
    A[规则] --> B[校验唯一编码和名称]
    B --> C[Classifier]
    M[模型连接配置] --> C
    T[输入字符串] --> C
    C --> S[System One]
    C --> L[LLM 排名]
    S --> P[Prediction]
    L --> P
    P --> D[SDK 与 CLI]
```

## 实现分工

- [rules.py](../src/semantic_classifier/rules.py) 读取有序候选，校验业务编码、名称、全局规则和本地元数据。只接受显式规则。
- [classifier.py](../src/semantic_classifier/classifier.py) 构造后端、处理单条分类、生成签名。候选子集和判据投影均不触发推理。
- [config.py](../src/semantic_classifier/config.py) 校验连接参数。[client.py](../src/semantic_classifier/client.py) 只向选定的服务发送一次 HTTP 请求，统一处理鉴权、字节限制、计时和失败。错误消息不包含响应正文。
- [prediction.py](../src/semantic_classifier/prediction.py) 约束结果，保证首选与排名一致。仅输出时截断，评测日志保留实际返回的全部排名。
- [predict.py](../src/semantic_classifier/predict.py) 支持开放输入流和按序并发预测。[evaluation.py](../src/semantic_classifier/evaluation.py) 处理带标注的评测和续跑。

## 两种模型的协议差异

[System One](../src/semantic_classifier/backends/systemone.py) 把候选名称和判据编译成 `criteria`。定义之后依次追加带 `Include`、`Exclude`、`E.g.` 的判据。请求发送至 `/v1/systemone`，`state` 等于输入原文。`questions.question` 仅是该协议中的字段，业务规则无需声明问题。

响应中的 `answers.question` 须为 `choice`，`probabilities` 的键必须恰好是所有候选名称。概率为 [0,1] 范围的数字，总和与 1 的绝对误差不超过 1e-5。模型返回顺序不影响同分时的规则顺序。分布针对本次候选集合，不能直接当作业务准确率或跨候选集比较的置信度。

[LLM](../src/semantic_classifier/backends/llm.py) 把任务、全局规则、判据及输出要求编入系统消息，用户消息只含原始输入。读取 OpenAI 兼容响应的 `choices[0].message.content` 或 Ollama 的 `message.content`，要求是只含 `labels` 数组的 JSON 对象。拒绝空排名、重复名称、未知名称、超限排名、截断响应及非 JSON 内容。按模型顺序映射业务编码，不解析推理过程，不补分数。

两者都在本地用首选编码查询 `label_meta`。业务工程自行拼接历史、筛选候选、合并多次判断或决定转人工。核心不预留特定编码，也不内置业务流程。
