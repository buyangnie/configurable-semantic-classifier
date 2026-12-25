# engine-llm：本地生成式大模型工单分类方案

基于本地 Splash 常驻大模型（Qwen4-35B-A3B）的 243 个二级工单分类方案与示例。本包是**独立的生成式 LLM 实现**：不依赖根包 `semantic_classifier`，也不调用根包的 System One `Classifier` / `/v1/systemone` `choice` 接口，而是直接通过 OpenAI 兼容的 `/chat/completions` 接口生成 JSON 排序标签。**它的定位是 GDMCC 场景的实现样例**：规则文件 `config/rules.json` 使用本方案自有的 `intent` + `label_meta` 格式（如要在通用分类器 0.2 中使用，参见[扁平规则迁移示例](../../../docs/configuration.md#从旧规则迁移)），评测只针对二级分类统计 Top-1 / Top-5 / Top-10，与根包接口和评测口径相互独立。

阅读导航：想在第三方业务系统里调用本分类器，请看 **[第三方工程接入（模块调用指南）](#第三方工程接入模块调用指南)**；想跑数据集实验与离线报告，请看 [离线实验与批量评测 CLI](#离线实验与批量评测-cli)。

## 文档

- [设计文档](docs/design.md)：架构、数据边界、Prompt 与输出契约、断点续跑与指标口径。
- [最终调优报告](docs/final-tuning-report.md)：唯一正式调优交付件，包含头部调优结果、优化历程与收敛停止依据、以及全部 243 个二级类别的 Top-1 / Top-5 / Top-10 表。
- [全 243 类逐类明细 CSV](docs/per_category-final.csv)：UTF-8 BOM 编码，可直接用 Excel 打开。
- [正式测试报告](docs/test-report.md)与[逐类测试明细 CSV](docs/test-per-category.csv)：全量 1,961 条 test 冻结验收结果（只评二级分类）。

## 运行环境与本地模型

- Python 3.11+，使用 [uv](https://docs.astral.sh/uv/) 管理环境（运行时零第三方依赖，HTTP 走标准库）。
- 本机已启动 Splash 应用并加载模型 `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL`（默认端点 `http://127.0.0.1:8000/v1`，无需 API Key，数据不出本机）。

初始化环境并做离线自检（不连接模型）：

```bash
cd sample/gdmcc-ticket-classification/engine-llm
uv sync
uv run engine-llm validate
uv run pytest -q
```

## 配置

- `config/rules.json`：最终冻结规则（243 个二级选项、23 条全局规则、`label_meta`）。运行时只读取该 JSON，不读取或转换 `taxonomy/spec.yaml`。
- `config/models.json`：唯一的模型配置文件，只包含本地 `splash` provider（`temperature=0`、`reasoning_effort="low"`、`max_tokens=2048`、`response_format="label_enum"`）。其中 `backend: "openai"` 仅指通信报文采用 OpenAI 兼容格式，实际请求发往本机 `127.0.0.1:8000`。

## 第三方工程接入（模块调用指南）

这一节面向**想把分类器接进自己业务系统的第三方开发者**。本包代码是 GDMCC 场景的完整实现样例，不需要为了接入而修改 `engine_llm` 源码；**封装属于调用方自己的上层工程**——下面给出的封装类写在第三方项目里，负责配置路径、输入校验、异常边界和返回 JSON 格式。

按业务匹配度分两种情况：

- **也是中国移动工单二级分类**：可以直接复用本目录冻结的 `config/rules.json`、`config/models.json` 和下面的调用方式。
- **其他分类业务**：不建议硬套这 243 个标签，而是参考本样例的结构（自己的规则 JSON、自己的 prompt 与输出契约）组织你的实现；需要通用分类模块时，可用根包 `semantic_classifier` 的 System One 或 LLM 后端。

### 1. 运行前提与正式精度参数

- **模型服务**：默认要求本机已启动 Splash 应用并加载模型 `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL`（监听 `http://127.0.0.1:8000/v1`，无需 API Key）。若 Splash 未启动，调用会在 HTTP 连接阶段失败。数据只发往该本机端点，不出本机。
- **更换端点**：如需指向其他 OpenAI 兼容服务，修改你自己的 `models.json` 中的 `base_url`、`model`；鉴权通过 `api_key_env` 指定环境变量名（不要在配置里写明文密钥）。
- **复现正式验收效果的参数**：正式 test 报告（Top-1 70.88%）对应的参数组合为 `mode="full"`、`max_retries=1`，模型侧 `temperature=0`、`reasoning_effort="low"`、`max_tokens=2048`、`response_format="label_enum"`。改动这些参数会改变 prompt 或输出行为，结果不再对应正式测试指标。

### 2. 引入包与配置路径（重要）

- Python **导入名是 `engine_llm`**（发行包名是 `gdmcc-engine-llm`）。第三方工程可用 editable 方式安装后引用：

  ```bash
  # 在第三方工程的虚拟环境中执行
  python -m pip install -e path/to/sample/gdmcc-ticket-classification/engine-llm
  ```

- **必须显式指定规则与模型配置文件路径**：wheel 只打包 Python 代码，**不包含 `config/rules.json` 和 `config/models.json`**；包代码内部按源码仓库层级推算的默认路径，在 wheel 安装到其他工程后并不存在。
- 建议第三方把要用的 `rules.json` 和 `models.json` 复制/纳管到自己工程的配置目录下，初始化时传入明确的路径。

### 3. 调用方封装示例（放在第三方自己工程里）

以下代码完整可复制（例如保存为第三方工程中的 `ticket_classifier.py`）。本仓库的单元测试会从本 README 中**原样抽取这段代码**对本地模拟 HTTP 服务执行，保证示例可直接运行。

```python
from engine_llm.classifier import LLMClassifier
from engine_llm.client import ChatClient
from engine_llm.config import load_json, provider_settings
from engine_llm.dataset import TicketCase
from engine_llm.errors import ModelError, SampleFailureError
from engine_llm.rules import load_rules


class TicketClassifier:
    """第三方工程内的薄封装：初始化一次、长驻复用，可多线程并发调用。"""

    def __init__(self, rules_path: str, models_path: str, provider: str = "splash"):
        self.rules = load_rules(rules_path)
        settings = provider_settings(load_json(models_path), provider)
        client = ChatClient(settings, provider=provider, labels=self.rules.labels)
        self._engine = LLMClassifier(
            self.rules, client, mode="full", max_retries=1
        )

    def classify_ticket(
        self, ticket_id: str, title: str, description: str
    ) -> dict:
        if not isinstance(ticket_id, str) or not ticket_id.strip():
            raise ValueError("ticket_id must be a nonempty string")
        if not isinstance(title, str) or not isinstance(description, str):
            raise ValueError("title and description must be strings")
        if not (title.strip() or description.strip()):
            raise ValueError("title and description cannot both be empty")

        # level1/level2 是离线数据集结构字段：纯推理只读 title/description，标签绝不进模型请求。
        case = TicketCase(
            id=ticket_id, title=title, description=description, level1="", level2=""
        )
        result = self._engine.predict(case)
        return {
            "choice": result.choice_level2,
            "level1": result.choice_level1,
            "candidates": list(result.ranked_labels),
            "model_call_ms": result.model_call_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "attempts": result.attempts,
        }


def classify_or_raise(
    clf: TicketClassifier, ticket_id: str, title: str, description: str
) -> dict:
    try:
        return clf.classify_ticket(ticket_id, title, description)
    except SampleFailureError as exc:
        # 内部 max_retries 重试已全部失败；exc.attempts / exc.model_call_ms 可用于监控告警。
        # 不要把失败静默当作某类业务标签，交由业务方决定重试或人工处理。
        raise RuntimeError(f"工单分类失败（{exc.attempts} 次尝试）") from exc
    except ModelError as exc:
        raise RuntimeError("工单分类模型服务异常") from exc
```

在第三方业务代码中使用（同一个 `clf` 实例应全局复用，不要每张工单都新建一次）：

```python
import json

clf = TicketClassifier(
    rules_path="/path/to/your/project/config/rules.json",
    models_path="/path/to/your/project/config/models.json",
)
data = classify_or_raise(
    clf,
    ticket_id="T20261225001",
    title="流量包办理后未生效",
    description="用户昨天办理了 10GB 流量包，手机重启后仍显示无法使用流量。",
)
print(json.dumps(data, ensure_ascii=False))
```

### 4. 返回字段与输入边界

模型实际收到的用户消息固定拼成 `工单标题：{title}\n工单描述：{description}`（只拼这两段，不传 `ticket_id`、不传任何标签或 metadata）。`predict` 内部**不会**拦截标题和描述同时为空白的情况，所以上面的封装在入口处先做校验。

| 返回键 | 类型 | 含义 |
| --- | --- | --- |
| `choice` | `str` | Top-1 **二级分类中文标签名**（例如 `"流量包未生效"`），来自 243 个候选之一，**不是数字编码**。 |
| `level1` | `str` | 该二级标签对应的一级分类中文名（取自规则的 `level_map`），仅作展示或业务参考；**一级分类不参与准度评估**。 |
| `candidates` | `list[str]` | 模型输出的有序候选二级标签列表（1～10 个中文标签名，按可能性从高到低，`candidates[0] == choice`）。**这是相对排序，没有校准概率分数**：不要把名次换算成 `0.9 / 0.8` 之类的假分数传给下游；下游可按“首选”或“是否进入 Top-K”使用。 |
| `model_call_ms` | `float` | 本次分类所有尝试累计的模型 HTTP 往返毫秒数。 |
| `prompt_tokens` / `completion_tokens` | `int` 或 `None` | 各次尝试累计的 token 用量（端点返回 usage 时有值）。 |
| `attempts` | `int` | 尝试次数；`1` 表示一次成功，`> 1` 表示发生了格式解析或请求重试。 |

如果第三方想传入自己工程里的工单对象而不是 `TicketCase`：运行时 `predict` 只读取 `id`、`title`、`description` 三个属性，但方法类型标注写的是 `TicketCase`，所以上面的示例直接使用 `TicketCase` 并将标签字段留空，兼容类型检查且语义明确。

### 5. 异常分层与线上失败处理纪律

`LLMClassifier.predict` 内部已经按 `max_retries` 对 `ModelError`（含请求失败 `ModelError` 和输出解析失败 `OutputParseError`）做了自动重试，因此正常调用链路需要处理的异常是：

| 异常 | 何时抛出 | 关键信息 |
| --- | --- | --- |
| `SampleFailureError` | 所有尝试（首次 + `max_retries` 次重试）全部失败。**注意它直接继承 `RuntimeError`，不是 `ModelError` 的子类**，只 catch `ModelError` 会漏掉它。 | `exc.attempts`、`exc.attempt_ms`（每次耗时）、`exc.model_call_ms`、`exc.attempt_details`（每次失败的错误摘要） |
| `ModelError` | 未经过 `predict` 重试包装的底层调用错误，或作为兜底捕获 | `exc.model_call_ms`、`exc.prompt_tokens` |
| `ValueError` | 规则文件、`models.json` 配置不合法或 provider 名错误（通常在 `__init__` 阶段），或入口参数校验不通过 | 错误描述字符串 |

> **线上兜底纪律**：离线批量评测脚本（`engine_llm/runner.py`）遇到失败样本会单独写入 `errors.jsonl`（`ok: false`），并在汇总指标中计为 `missing`（不伪造预测结果，也另给全量分母口径折算）。线上第三方接入同样应显式处理失败：**不要把接口异常静默映射成 `"others"` 或 `"redirect_to_human"`**。`others` 本身是一个有真实业务含义的兜底标签（把大量故障流量倒进 `others` 会污染线上统计和业务分发），而 `redirect_to_human` 是保留分流码、不在模型候选内。失败应按调用方业务规范走重试队列、告警或人工处理。

### 6. 并发与性能参考

`TicketClassifier`（底层 `LLMClassifier` + `ChatClient`）初始化后 system prompt 只读，HTTP 每次新建连接、不共享 socket，因此可以在第三方工程中用标准库线程池并发调用同一个实例：

```python
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(lambda item: clf.classify_ticket(*item), tickets))
```

性能预期（来自正式 test 1,961 条实测）：在 `--concurrency 4` 下，单次 `model_call_ms` 均值约 **6.33 s**、P50 约 **4.66 s**（含并发排队影响，非纯串行基准）。本机 35B 模型单条推理较重，线上接入时请按业务时延要求控制并发，不要盲目开高线程数。

## 离线实验与批量评测 CLI

下面的命令用于**离线数据集实验、断点续跑和报告统计**（围绕 `--split` 数据集和 `--output` 运行目录），不是面向单条线上工单的接口。单条工单接入请使用上一节的模块调用方式。

所有命令默认只传工单标题和描述给模型，不传标签或 metadata。

### 离线预览（不发模型请求）

```bash
# 打印 train 样本实际拼出的 system/user prompt 统计，也可去掉 --summary-only 看全文
uv run engine-llm preview --split train --mode full --limit 2 --summary-only
```

### 批量运行与断点续跑

`--output` 指定一个新的运行目录（默认拒绝覆盖非空目录）。建议调优使用 `--split train`，`test` 仅在正式批准后的验收阶段使用。

```bash
# 在 train 上串行跑 100 条抽样（默认 --mode full、--provider splash、--models config/models.json）
caffeinate -dims uv run engine-llm run \
  --split train --limit 100 --seed 42 \
  --mode full --max-retries 1 --concurrency 1 \
  --output ../results/engine-llm/my-train-run

# 中断后断点续跑（严格校验 run.json 指纹，只补未成功样本）
caffeinate -dims uv run engine-llm run \
  --split train --limit 100 --seed 42 \
  --mode full --max-retries 1 --concurrency 1 \
  --output ../results/engine-llm/my-train-run --resume
```

也可使用 `--ids-file FILE` 指定精确样本 ID 列表（每行一个 ID 或含 `id` 的 JSONL；与 `--limit` 互斥），用于在不同规则或参数版本之间做同 ID 严格配对对比。比较不同配置的准确率时应使用完全相同的 ID 集合，且只在共同成功样本或完整成功批次上比较。

### 离线汇总与报告复算

```bash
# 从某个批次目录离线重算 summary.json 与逐类 CSV（不调用模型）
uv run engine-llm report <run_dir>

# 离线重建交付件 docs/final-tuning-report.md 与 docs/per_category-final.csv
# （只读取本地已落盘的最终合并预测与基线清单）
uv run python scripts/finalize_head_report.py
```

## 指标说明（仅二级分类）

- 模型返回按可能性从高到低排列的有序候选列表 `ranked_labels`；首选 `choice` 为 `ranked_labels[0]`。
- `top1`、`top5`、`top10`：首选命中与前 5 / 前 10 候选命中率；`per_category` 与 `per_category-final.csv` 给出每个二级类别的 Top-1 / Top-5 / Top-10 准度及样本量 `support`。
- 报告始终同时列出 `total`、`expected_total` 和 `missing`：模型请求或解析失败不会被当作正确，也不会静默剔除后虚报全量准确率。一级分类不参与准度评估。

## 目录结构

```text
engine-llm/
├── README.md
├── pyproject.toml / uv.lock
├── config/
│   ├── models.json             # 本地 Splash 模型配置
│   └── rules.json              # 最终冻结规则
├── docs/
│   ├── design.md               # 设计文档
│   ├── final-tuning-report.md  # 最终调优报告（含全 243 类表）
│   ├── per_category-final.csv  # 全 243 类逐类 CSV（train）
│   ├── test-report.md          # 正式测试报告（全量 test 1,961 条）
│   └── test-per-category.csv   # 全 243 类逐类测试 CSV
├── scripts/
│   └── finalize_head_report.py # 离线报告重建脚本
├── src/engine_llm/             # 核心包源码
└── tests/                      # 离线单元测试（pytest）
```

本地实验运行日志位于仓库相邻的 `results/engine-llm/` 目录（已被 Git 忽略），其中保留了最终合并预测和关键对比实验的原始记录，便于离线复核报告中的数字。工单原文可能含客户信息，本地结果目录请按原始工单权限管理。
