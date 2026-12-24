# Configurable Semantic Classifier

可配置的语义分类器模块。它把业务方维护的分类规则编译成 System One 选择题（`POST /v1/systemone` 的 `choice` 概率分布），一次请求返回按分数降序排列的意图编码及模型调用耗时。核心包只面向 System One 决策模型接口（不内置生成式 Chat Completions 后端），不绑定任何业务意图、标签数量或默认规则文件；业务规则与数据集放在各自的 `sample/` 目录中。

## 安装

需要 Python 3.11+。本地模型默认使用 Ollama：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
ollama pull d3:4b
```

## 配置目录与规则文件

仓库内配置目录统一命名为 `config/`：

- `config/models.json`：通用模型连接配置（默认 `ollama` 本地服务和 `typesafe` 远端服务），会随 wheel 安装。
- `config/rules.sample.json`：通用支付客服场景的规则模板，供上手试用和复制修改；**不会**作为包默认规则捆绑进 wheel。
- 业务示例各自在自己的 `config/` 下维护规则：
  - [`sample/du-BSS/`](sample/du-BSS/README.md)：移动助手多轮对话意图分类示例（`config/rules.json`），**直接复用核心包的 `Classifier`** 与 System One 接口，含数据、转换脚本和模型对比报告。
  - [`sample/gdmcc-ticket-classification/`](sample/gdmcc-ticket-classification/engine-llm/README.md)：广东移动工单分类实验。其中 **`engine-llm` 采用独立的生成式 LLM 实现**：直接通过 OpenAI 兼容的 `/chat/completions` 接口调用本机 Splash Qwen4-35B 并输出 JSON 排序标签，**不使用核心包的 `Classifier` 或 System One `choice` 接口**；它与核心包仅共享 `rules.json` 规则格式和评测口径，规则在该目录自己的 `config/rules.json` 中独立维护。上游业务规范快照位于 `taxonomy/spec.yaml`（预处理脚本 `pre-processing/` 同步生成）。

调用核心模块时必须显式传入规则（`rules` 参数或 CLI 的 `--rules`）。规则字段说明见[配置说明](docs/configuration.md)。

## CLI

以下命令都可以直接运行（`validate` 和 `render` 只离线处理配置，不连接模型）：

```bash
semantic-classifier validate --rules config/rules.sample.json

# 查看编译后实际发送的请求 JSON 及字节大小（含 global_rules 拼接结果）
semantic-classifier render --rules config/rules.sample.json --text "扣款后未到账"

# 本地 Ollama 分类（需先启动 Ollama）
semantic-classifier classify "The money left my account but I received nothing." \
  --rules config/rules.sample.json --top-k 3
```

多轮输入中，当前问题单独传入。每条之前的用户消息用一个 `--history`（按时间从早到晚），或者用 `--history-json` 传入带 `user` / `assistant` 角色的消息数组。完整参数见 [API 参考](docs/api.md)。

## Python SDK

```python
from semantic_classifier import Classifier

classifier = Classifier("config/rules.sample.json")
result = classifier.classify("The money left my account but I received nothing.")
print(result.to_dict(top_k=3))
```

## 测试

```bash
python -m pytest -q
```

## 文档

[API 参考](docs/api.md) · [分类规则与模型配置](docs/configuration.md) · [设计方案](docs/design.md) · [评测指南](docs/evaluation-guide.md)
