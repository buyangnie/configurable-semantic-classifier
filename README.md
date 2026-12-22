# Configurable Semantic Classifier

用一份 JSON 定义分类标准，给出一段文本和可选的用户历史，得到按分数降序排列的意图列表。默认使用本地 Ollama `d3:4b`。包内附带 RC 客服场景，分类引擎不依赖任何具体业务编码。

- **改分类标准**　编辑 [configure/rules.json](configure/rules.json)，或通过 `--rules` 加载自己的规则。
- **换模型**　配置 [configure/models.json](configure/models.json)，选择支持 System One Choice 的服务。
- **复验**　[data/](data/) 包含意图定义、UAT 工作簿和 72 条自拟回归用例。逐条预测和耗时仅保留在本地 `results/`。

## 模型实测

| 模型 | 样板集 Top-1 | 多轮 Top-1 | 平均耗时 | P95 |
| --- | ---: | ---: | ---: | ---: |
| [本地 d3:4b](docs/reports/d3-evaluation.md) | 532/585（90.94%） | 87/99（87.88%） | 1054.8 ms | 1094.1 ms |
| [TypeSafe Jev](docs/reports/typesafe-evaluation.md) | 554/585（94.70%） | 93/99（93.94%） | 490.5 ms | 586.9 ms |

样板参与过判据设计。耗时为客户端观测到的请求往返时间。具体差异、改判和限制见[模型对比](docs/reports/model-comparison.md)。

## 快速开始

需要 Python 3.11 或更高版本。分类和 JSONL 评测只依赖 Python 标准库。在项目根目录运行以下命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
semantic-classifier validate
```

`validate` 只做本地校验。默认配置有 91 个输出编码，主问题包含 120 个语义选项，优先判断包含 3 个选项。

先启动 Ollama 并确保本机有 `d3:4b`。首次使用可运行 `ollama pull d3:4b`。

```bash
semantic-classifier classify "Can I see my remaining data?" --top-k 3
semantic-classifier classify "And minutes?" --history "How much mobile data is left?" --top-k 3
```

这两条示例在本机分别命中 `SI_00077`（流量余额）和 `SI_00076`（通话余额）。下面是第一条的一次本机实测输出，分数已四舍五入。

```json
{
  "choice": "SI_00077",
  "model_call_ms": 1057.698,
  "scores": [
    {"id": "SI_00077", "score": 0.9872},
    {"id": "BOT_LANGUAGE", "score": 0.0045},
    {"id": "BOT_EMERGENCY", "score": 0.0015}
  ]
}
```

`choice` 是第一名。省略 `--top-k` 返回所有编码，截取前几名不会重新归一化。分数用于同一请求内排序，不能直接当作真实正确率。

## Python 接口

```python
from semantic_classifier import Classifier

classifier = Classifier()
result = classifier.classify(
    "And minutes?",
    history=["How much mobile data is left?"],
)
print(result.choice)
print(f"模型调用耗时 {result.model_call_ms:.3f} ms")
for item in result.scores[:3]:
    print(item.id, item.score)
```

`Classifier` 不保存会话。每次调用按时间顺序传入该用户此前的输入。使用自定义配置时传入 `Classifier("configure/rules.json", models="configure/models.json", provider="ollama")`。

## 跑一组分类检查

下例使用 [72 条自拟回归用例](data/checks.jsonl)。这些输入和预期标签由 AI 在项目开发期间构造，独立于 [UAT 样板集](data/uat.xlsx) 计分。它们适合检查常见边界，尚未经过独立业务复核。

```bash
semantic-classifier evaluate data/checks.jsonl \
  --output results/d3/checks-predictions.jsonl --min-accuracy 0.90 --show-timings
```

已有同一批预测时加 `--resume`，全新评测请另选输出文件名。进度写到标准错误，标准输出为含 `total`、`correct`、`accuracy`、`top3` 和 `latency` 的 JSON。退出码 0 表示正常完成，1 表示准确率低于指定目标，2 表示参数、配置、服务或数据错误。

## 查看每次调用耗时

每次在线分类都会返回 `model_call_ms`，单位为毫秒。RC 的两个判断共用一次 HTTP 请求，因此每条输入记录一个耗时。批量评测默认写入每条预测，添加 `--show-timings` 可以在终端实时看到样本编号、是否成功及耗时。

已有结果可以离线汇总和导出，整个过程不访问模型。

```bash
semantic-classifier timings results/d3/checks-predictions.jsonl --csv results/d3/checks-latency.csv
```

CSV 按调用顺序保留 `id` 和 `model_call_ms`。终端同时显示平均值、P50、P95、P99 和最慢样本。已有 CSV 时可省略 `--csv` 及路径。详见[计时范围及续跑统计](docs/evaluation-guide.md#模型调用耗时)。

## 项目结构

| 位置 | 用途 |
| --- | --- |
| [configure/](configure/) | 分类语义、可选的优先判断、模型服务参数 |
| [data/](data/) | 分类定义表、UAT 输入、AI 构造的回归用例 |
| `results/` | 本地评测结果，按 `d3/`、`typesafe/`、`comparison/` 区分，Git 忽略 |
| [src/semantic_classifier/](src/semantic_classifier/) | 配置编译、HTTP 客户端、排名、命令行、批量评测 |
| [docs/design.md](docs/design.md) | 请求结构、决策方法和分数合并 |
| [docs/configuration.md](docs/configuration.md) | 换场景、加分类、调整边界和切换服务 |
| [docs/evaluation-guide.md](docs/evaluation-guide.md) | 数据来源、评测命令、耗时统计及断点续跑 |
| [docs/reports/](docs/reports/) | d3 和 TypeSafe 独立报告及模型对比报告 |
| [tests/](tests/) | 不依赖真实模型的自动化测试 |

## 开发

使用 uv 和仓库中的锁文件安装开发工具。Excel 读取依赖放在可选的 `xlsx` 扩展中。

```bash
uv sync --locked --extra xlsx
uv run --extra xlsx pytest -q
uv run ruff check
uv run ruff format --check
uv build
```

默认只访问本地模型。选择远端服务会发送语义判据、本轮输入和传入的历史。三份输入文件随私有仓库管理，构建的安装包不含业务 CSV 或 Excel。密钥、本地配置和运行日志不提交到 Git。
