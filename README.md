# Configurable Semantic Classifier

可配置的语义分类器。支持单轮和多轮输入，返回按分数降序排列的意图及模型调用耗时。

## 安装

需要 Python 3.11+。默认使用本地 Ollama，启动 Ollama 后在项目根目录执行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ollama pull d3:4b
semantic-classifier validate
```

## 命令行

```bash
semantic-classifier classify "How much mobile data is left?" --top-k 3

semantic-classifier classify "How about SMS?" \
  --history "How much mobile data is left?" \
  --history "And minutes?" \
  --top-k 3
```

当前问题单独传入。之前每条用户消息用一个 `--history`，按时间从早到晚排列。包含助手回复时用 [`--history-json`](docs/api.md#包含助手回复的历史)。

## Python

```python
from semantic_classifier import Classifier

classifier = Classifier()
result = classifier.classify(
    "How about SMS?",
    history=["How much mobile data is left?", "And minutes?"],
)
print(result.to_dict(top_k=3))
```

## HTTP 服务（可选）

```bash
python -m pip install -e '.[api]'
semantic-classifier serve
```

[交互式文档](http://127.0.0.1:8000/docs) · [OpenAPI](docs/openapi.json) · [请求示例](docs/api.md#http-api)

## 文档

[API 参考](docs/api.md) · [分类规则与模型配置](docs/configuration.md) · [设计方案](docs/design.md) · [评测指南](docs/evaluation-guide.md) · [模型对比](docs/reports/model-comparison.md)
