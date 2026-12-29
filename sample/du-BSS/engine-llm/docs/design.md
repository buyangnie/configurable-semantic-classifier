# 一次生成式请求完成 91 类排序

## 输入与分类

1. [共用输入函数](../../dubss/__init__.py)按先后顺序连接用户消息，当前消息位于末行。传入离线数据集时直接读取 `text`。
2. [通用 LLM 后端](../../../../src/semantic_classifier/backends/llm.py)将任务说明、全局规则、91 个候选名称及判据编入系统消息。用户消息只有待分类文本，样本编号、预期标签、历史预测和本地编码均留在评测端。
3. [模型配置](../config/models.json)中，本地 Qwen4 通过 Splash 调用，远端 Qwen3.5-9B 和 Qwen3.6-27B 通过 OpenRouter 调用。正式评测均使用 `temperature=0`。Splash 的 Qwen4 和原版 OpenRouter 27B 使用 `low` 档及 `max_tokens=2048`。两个无推理配置在首轮和重试时均设置 `reasoning.effort=none` 和 `max_tokens=8192`。OpenRouter 启用 `provider.require_parameters=true`。JSON Schema 将名称限制在候选枚举中。
4. 程序只解析最终消息中的 `labels`，要求返回 1 到 10 个互异的合法名称，第一个为首选。用本地映射取回意图编码。模型可以少给备选，评测不会补候选或虚构概率。

## 判据版本

基线直接读取 [System One 0.2 主规则](../../engine-systemone/config/rules-v02-baseline.json)，对照修复前 d3 和 JEV 尚未合并优先判断的主问题。专用方案读取 [LLM 规则](../config/rules.json)。两者使用相同的模型、协议、输入、分类编码和顺序。

专用方案按当前用户的实际诉求判定。先检查真实紧急情况和需要保护的危机场景，再检查语言与凭据，最后区分越权请求和正常业务。对允许的操作，区分购买和咨询、发起和查询、一般权限和特殊承诺。前文用于补全省略的对象，不能赋予用户额外权限。紧急判断和语言处理都在同一次模型请求中完成。

两款无推理模型在[原判据](../config/rules.json)和[冻结的 D 版](../config/rules-direct.json)上分别测试。两个文件的 91 个编码和名称顺序一致。D 版更明确地区分末轮诉求和旧话题、实际凭证和标识符，以及新办业务和追踪进度。见[开发组选择和复核说明](../../reports/reasoning-and-rules.md)。

## 异常与计量

[引擎](../src/dubss_llm/classifier.py)复用通用包的 HTTP 传输和排名解析。请求失败、空响应、截断或无效排名默认再尝试一次。专用方案重试时保持用户输入不变，在[系统消息及输出约束](../src/dubss_llm/prompts.py)中限定仅返回一个首选，减少重复候选。基线保留最多 10 项的重试协议。可用 `max_retries=0` 关闭重试。

达到重试上限后抛出 `ClassificationFailure`。逐次调用记录含成败、HTTP 往返毫秒数、服务端实际返回的模型标识和 token 用量。评测汇总计入失败尝试。各服务计量方式不同，尤其要分开看每次请求与每条样本的用量。
