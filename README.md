# Configurable Semantic Classifier

可配置的单标签语义分类器。输入一条完整字符串，返回首选业务编码、候选排名和可选的概率分布。一个业务编码只对应一个候选。多个判断条件写入同一候选的判据。

同一份规则可以切换两种分类方式。

| 后端 | 模型接口 | 返回结果 |
| --- | --- | --- |
| `systemone` | System One choice | 所有候选的降序排名及概率 |
| `llm` | OpenAI 兼容 Chat Completions 或 Ollama 原生 Chat | 模型给出的有序候选，`probabilities` 为 `null` |

Python 3.11+，运行时仅使用标准库。模型由调用方提供。核心不保存会话，业务工程负责拼接上下文、组合多次判断及处理分类结果。

## 安装和离线检查

在仓库根目录执行。以下步骤不需要启动模型。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
semantic-classifier validate --rules config/rules.sample.json
semantic-classifier render --rules config/rules.sample.json --provider splash --text 'Payment declined'
```

[规则模板](config/rules.sample.json) 是一个三分类支付示例。可以直接复制到自己的项目。wheel 包含[连接配置](config/models.json)，业务规则必须显式提供。

## Python 调用

```python
from semantic_classifier import Classifier

classifier = Classifier("config/rules.sample.json", provider="ollama")
result = classifier.classify("The payment was debited but I did not get my credits.")
print(result.choice, result.ranking, result.probabilities)
print(result.to_dict(top_k=2))
```

切换到 LLM 时只需换 provider。以下调用使用本机 Splash 提供的 OpenAI 兼容接口，模型名称和地址需要与实际服务一致。

```python
ranker = Classifier("config/rules.sample.json", provider="splash")
data = ranker.classify_dict("My card payment failed.", top_k=2)
print(data["choice"], data["ranking"])  # 排名中的每一项都是业务编码
assert data["probabilities"] is None
```

两个实例都能长期复用。可通过 `models="my-models.json"` 或内存字典配置其他模型。默认使用本机 Ollama 的 `d3:4b` 和 System One 接口。调用前须启动支持对应协议的模型服务。使用远端 provider 会发出输入原文和判据。

## 命令行

```bash
semantic-classifier classify "My card payment failed" --rules config/rules.sample.json --top-k 2
printf '%s\n' 'My credits are missing' '{"id":"p2","text":"I need help"}' | \
  semantic-classifier predict --rules config/rules.sample.json --provider splash --concurrency 2
semantic-classifier evaluate cases.jsonl --rules config/rules.sample.json \
  --output results/run.jsonl --top-k 5 --top-k 10
semantic-classifier timings results/run.jsonl
```

`predict` 按输入顺序逐行输出。`evaluate` 读取带 `id`、`text`、`expected` 的 JSONL，支持 `--resume`。用 `python -m semantic_classifier` 也可以调用这些子命令。

## 业务示例

- [du-BSS](sample/du-BSS/README.md) 按 91 个编码分类，每个编码对应一个候选。[System One](sample/du-BSS/engine-systemone/README.md) 支持 d3、JEV，[生成式 LLM](sample/du-BSS/engine-llm/README.md) 支持本地 Splash 的 Qwen4，以及远端 OpenRouter 的 Qwen3.5-9B 和 Qwen3.6-27B。两套引擎共享数据和评测口径。[在线体验 9B 和 27B 单轮分类](https://du-bss-playground.buyangnie.workers.dev/)，免登录查看 Top 5、分类判据和模型调用详情。
- [广东移动](sample/gdmcc-ticket-classification/engine-jev/README.md) 以 243 个二级编码演示粗筛和精排。其[独立 LLM 基线](sample/gdmcc-ticket-classification/engine-llm/README.md)保留历史提示词与评测。用通用模块读取该基线的规则见[迁移示例](docs/configuration.md#从旧规则迁移)。

## 迁移和测试

0.2 版本采用扁平规则和唯一编码，`question`、`intent` 包装层及同编码多选项需要迁移。旧日志保留供复核，新版使用新的输出路径。

```bash
uv sync --locked
uv run pytest -q
uv run ruff check src tests
```

[配置说明](docs/configuration.md) · [SDK 与 CLI](docs/api.md) · [设计说明](docs/design.md) · [评测与续跑](docs/evaluation-guide.md)
