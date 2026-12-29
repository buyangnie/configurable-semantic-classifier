# du-BSS 生成式分类

[LLMClassifier](src/dubss_llm/classifier.py) 默认使用[本地 Splash 配置](config/models.json)，模型为 `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL`。一次请求涵盖 91 类，正常情况下一个用户轮次调用一次模型。

在仓库根目录使用已安装通用包的 Python 环境，可离线检查提示词。

```bash
PYTHONPATH=sample/du-BSS:sample/du-BSS/engine-llm/src .venv/bin/python - <<'PY'
from dubss_llm import LLMClassifier
engine = LLMClassifier()
request = engine.request("And SMS?", history=["How much data is left?"])
print(len(engine.labels), len(request["messages"][0]["content"]))
PY
```

调用 `engine.classify("And SMS?", history=["How much data is left?"], top_k=3)` 返回首选编码、候选排名、总往返耗时和逐次调用记录。概率为 `None`。在评测中，`qwen4-base` 使用与修复前 d3、JEV 相同的[原始主判据](../engine-systemone/config/rules-v02-baseline.json)，`qwen4` 使用[生成式专用判据](config/rules.json)。两者均只接受 91 个有效分类。

参见[提示词与输出约定](docs/design.md)、[开发记录](docs/development.md)及[统一评测入口](../README.md#统一评测与复算)。

## 使用 OpenRouter

[五模型对比](../reports/model-comparison.md) · [推理开关与选版](../reports/reasoning-and-rules.md)

| 完整模型标识 | LLMClassifier 的 provider | 推理 | 上限 | 原判据报告 | D 版报告 |
|---|---|---|---:|---|---|
| `qwen/qwen3.5-9b` | `openrouter-qwen35` | none | 8,192 | [qwen35](../reports/qwen35-evaluation.md) | [qwen35-tuned](../reports/qwen35-tuned-evaluation.md) |
| `qwen/qwen3.6-27b` | `openrouter-qwen36-none` | none | 8,192 | [qwen36-none](../reports/qwen36-none-evaluation.md) | [qwen36-tuned](../reports/qwen36-tuned-evaluation.md) |
| `qwen/qwen3.6-27b` | `openrouter` | low | 2,048 | [qwen36](../reports/qwen36-evaluation.md) | 未测 |

调用前设置环境变量 `OPENROUTER_API_KEY`，密钥不会进入提示词或预测记录。不要将密钥放进模型 JSON。请求通过 [OpenRouter Chat Completions](https://openrouter.ai/docs/quickstart) 发往外部推理服务。

```python
from dubss_llm import LLMClassifier, TUNED_RULES

provider = "openrouter-qwen35"  # 27B 无推理配置用 openrouter-qwen36-none
engine = LLMClassifier(provider=provider, rules=TUNED_RULES[provider])
result = engine.classify("How much mobile data do I have left?")
print(result["choice"], result["ranking"], result["calls"])
```

不传 `rules` 时读取[原判据](config/rules.json)。[D 版](config/rules-direct.json)沿用 91 个编码和模型候选名称，调整了末轮识别、权限和业务边界。每组都使用温度 0、相同的候选约束和重试策略。OpenRouter 要求路由到支持[结构化输出](https://openrouter.ai/docs/guides/features/structured-outputs)等所需参数的端点。

无推理配置在首轮和重试都发送 `reasoning.effort="none"`，按 [OpenRouter 的推理控制说明](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens)关闭推理。`max_tokens` 是生成上限。启用推理时，内部推理和可见答案可能共享输出预算。`reasoning.exclude=true` 只隐藏推理内容。

### 调用检查

- 若接口返回 401，请先检查密钥是否有效。
- 若接口提示 `Model blocked by guardrail`，在工作区检查[模型访问策略](https://openrouter.ai/docs/guides/features/guardrails)。可通过带鉴权的 `GET /api/v1/models/user` 核对该密钥可见的模型。
- 评测按实际返回的候选计算 Top-K，只有一项时不会补齐。每次尝试记录返回的模型和服务商。费用取自 [usage.cost](https://openrouter.ai/docs/cookbook/administration/usage-accounting)，仅累计带有用量记录的计分请求。
