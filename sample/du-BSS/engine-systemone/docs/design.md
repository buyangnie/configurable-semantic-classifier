# System One 分类与分流

d3 与 JEV 使用相同的问题、判据和概率合并方法。每条输入只向 `/v1/systemone` 发送 **一次 HTTP 请求**。三个问题共用同一份 `state`，最后的排名始终只有 **91 个分类编码**。

| 问题 | 选项与用途 |
|---|---|
| [question](../config/rules.json) | 91 个互不重复的意图，决定主排名 |
| [policy](../config/policy.json) | 在 `PASS` 和已有的 `BOT_REFUSAL` 之间判断，检查越权或违反服务范围的请求 |
| [priority](../config/priority.json) | 在 `PASS`、已有的 `BOT_LANGUAGE` 和 `BOT_EMERGENCY` 之间分流 |

`PASS` 只表示沿用下一层的分数，不参与最终分类。后两个问题独立计算，不向模型透露其他问题的预测结果或正确标签。不能由一次 HTTP 请求推断服务器内部只计算一次。

## 合并方法

以 M、A、P 分别表示主问题、授权判断和优先问题的概率。对主问题的每个编码 c，先合并授权判断，再合并语言与紧急判断。

```text
B(c) = A(PASS) × M(c) + A(c)
S(c) = P(PASS) × B(c) + P(c)
```

一个分流问题未覆盖的编码在该问题上取零。例如，授权问题只有 `BOT_REFUSAL` 获得直接加分。最后一层保留紧急情况和语言的优先权。两层都使用模型概率，未设置人为判分阈值。关闭某层等价于该层全部放行。

程序按 S(c) 降序排列，同分遵循规则文件顺序。在全部 91 类上完成合并后，才按调用方的 `top_k` 截取，截取后不重算概率。主问题原始排名保存在 `main_ranking`。模型只接收文本、候选名称和判据，由本地程序映射回分类编码。

## 版本与计时

历史对比见[回归分析](../../reports/systemone-history.md)。当前方案将授权检查与语言、紧急判断分开，避免它们在同一个选择题内争抢。如需复现 0.2 双问题基线，使用 `DuBSSClassifier(rules=BASELINE_RULES, policy_rules=None)`，两者均从 `dubss_systemone` 导入。将 `priority_rules` 和 `policy_rules` 都设成 `None` 则只保留主问题。

默认不自动重试。评测按服务端实际返回的模型名称和 token 用量记录。HTTP 失败时保留失败记录，不将异常映射成业务标签。
