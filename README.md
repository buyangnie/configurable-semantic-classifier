# Configurable Semantic Classifier

用一份 JSON 定义分类标准，给出一段文本和可选的用户历史，得到按分数降序排列的意图列表。默认使用本地 Ollama `d3:4b`。包内附带 RC 客服场景，分类引擎不依赖任何具体业务编码。

- **改分类标准**　编辑 [configure/rc.json](configure/rc.json)，或通过 `--rules` 加载自己的规则。
- **换模型**　配置 [configure/models.json](configure/models.json)，选择支持 System One Choice 的服务。
- **复验**　[72 条自拟对照](examples/rc_checks.jsonl) 可直接运行。原始 UAT 和逐条实验日志保留在仓库之外。

使用本机 `d3:4b` 在 RC 样板集上测得 **532/585（90.94%）**。该样板参与了判据设计。多轮场景为 87/99（87.88%），尤其要关注修改数量这类省略表达。详见[评测说明](docs/evaluation.md)。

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

`Classifier` 不保存会话。每次调用按时间顺序传入该用户此前的输入。使用自定义配置时传入 `Classifier("configure/rc.json", models="configure/models.json", provider="ollama")`。

## 跑一组分类检查

```bash
semantic-classifier evaluate examples/rc_checks.jsonl \
  --output runs/checks.jsonl --min-accuracy 0.90 --show-timings
```

重启时加 `--resume`。进度写到标准错误，标准输出为含 `total`、`correct`、`accuracy`、`top3` 和 `latency` 的 JSON。退出码 0 表示正常完成，1 表示准确率低于指定目标，2 表示参数、配置、服务或数据错误。

## 查看每次调用耗时

每次在线分类都会返回 `model_call_ms`，单位为毫秒。RC 的两个判断共用一次 HTTP 请求，因此每条输入记录一个耗时。批量评测默认写入每条预测，添加 `--show-timings` 可以在终端实时看到样本编号、是否成功及耗时。

已有结果可以离线汇总和导出，整个过程不访问模型。

```bash
semantic-classifier timings runs/checks.jsonl --csv runs/checks-latency.csv
```

CSV 按调用顺序保留 `id` 和 `model_call_ms`。终端同时显示平均值、P50、P95、P99 和最慢样本。详见[计时范围及续跑统计](docs/evaluation.md#模型调用耗时)。

## 项目结构

| 位置 | 用途 |
| --- | --- |
| [configure/](configure/) | 分类语义、可选的优先判断、模型服务参数 |
| [src/semantic_classifier/](src/semantic_classifier/) | 配置编译、HTTP 客户端、排名、命令行、批量评测 |
| [docs/design.md](docs/design.md) | 请求结构、决策方法和分数合并 |
| [docs/configuration.md](docs/configuration.md) | 换场景、加分类、调整边界和切换服务 |
| [docs/evaluation.md](docs/evaluation.md) | 样板集结果、数据格式、复验与泛化限制 |
| [docs/typesafe-evaluation.md](docs/typesafe-evaluation.md) | TypeSafe Jev 与本地 d3 的配对准确率、错例和调用延迟 |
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

默认只访问本地模型。选择远端服务会向该服务发送语义判据、本轮输入和传入的历史。请单独管理密钥和数据权限，勿把本地配置或真实用户语料提交到 Git。
