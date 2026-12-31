# du-BSS 聊天意图分类

Bolt 是面向阿联酋移动用户的服务助手。这个示例在同一套 **91 类**意图上比较五种模型。决策模型使用 [System One](engine-systemone/README.md)，生成式模型使用 [LLM](engine-llm/README.md)。两套引擎都复用仓库的 `semantic_classifier`。

[五模型对比](reports/model-comparison.md) · [Qwen3.5-9B（none）](reports/qwen35-evaluation.md) · [Qwen3.6-27B（none）](reports/qwen36-none-evaluation.md) · [Qwen3.6-27B（low）](reports/qwen36-evaluation.md) · [全部配置统计](reports/metrics.md)

## 纯代码分类实验

[engine-hl](engine-hl/README.md) 另行比较规则检索、语义组合、统计投影、共享排序和事件作用域。在线不调用模型。它使用相同的 91 个业务编码和已有计分函数，另以冻结后分三轮编写的 1,002 条新题检查泛化。详见 [同题对比与局限](engine-hl/reports/generalization.md) 和 [逐例复核页](engine-hl/reports/review.html)。本页历史五模型报告的计分分母保持不变。

## 单轮分类 Playground

[打开在线 Playground](https://du-bss-playground.buyangnie.workers.dev/)。公开版由 Cloudflare Workers 托管，访客无需登录即可输入单条消息或选择 24 条示例进行分类。模型调用使用站点所有者的 OpenRouter 额度，请勿提交真实客户资料。

如需全部 554 条单轮用例，在仓库根目录运行 `python3 sample/du-BSS/playground --ask-key`，然后打开[本地 Playground](http://127.0.0.1:8765)。本地版和公开版都可在右上角选择 Qwen3.6-27B（默认）或 Qwen3.5-9B，通过 OpenRouter 远端调用，均关闭推理并使用[演示判据](engine-llm/config/rules-direct.json)。每次成功分类返回 5 个不同候选，点击即可查看对应规则、定位完整提示词，并核对输入输出 token 数及实际请求与响应。详见[启动和使用说明](playground/README.md)。

## 分类口径

**当前实现中，一个有效业务编码对应一个分类、一个主候选。** [意图表](data/intents.csv) 中有 93 行编码，其中 91 行的“绑定识别提示词”为“是”。`SYS_MULTI_INTENT`、`SYS_ERROR` 不参与模型分类。两套引擎按意图表的顺序使用相同的 91 个编码。修改分类范围前需要先核对业务定义。模型提示词可各自优化。

- System One 的主问题包含 91 个候选。同一次请求包含两项辅助判断。授权判断只在 `PASS` 和已有的 `BOT_REFUSAL` 之间选择。优先问题在 `PASS`、`BOT_LANGUAGE`、`BOT_EMERGENCY` 中分流。语言和紧急也已是主分类，`PASS` 是内部信号。最终仍然只在 91 类中选择。
- LLM 的一次请求包含全部 91 类及其判据。语言和紧急事件的处理写入提示词。模型返回候选名称，程序映射回编码。输出几个候选不会改变分类总数。

### 历史评测怎样解读

**历史与当前的分类数都是 91。** 2026-12-22 的旧实现允许多个模型选项对应同一个业务编码。`BOT_REFUSAL` 使用了 27 个选项，`BOT_EMERGENCY`、`BOT_LANGUAGE`、`SYS_CONFUSED` 各使用了 2 个，剩余 87 个编码各用 1 个。因此旧主问题有 120 个选项，合并后仍按 91 个编码评分。可以用 `git show 5762a6d:configure/rc.json` 查看旧规则。

从通用模块 0.2 开始，每个编码都只有一个候选，多轮输入也从结构化对象改为按换行拼接的字符串。原始工作簿和预期意图沿用原数据，模型收到的请求发生了变化。

| 历史实验 | UAT Top-1 | Checks Top-1 |
|---|---:|---:|
| [d3:4b](reports/historical/d3-evaluation.md) | 532/585（90.94%） | 71/72 |
| [JEV 1.14.0](reports/historical/typesafe-evaluation.md) | 554/585（94.70%） | 72/72 |

[历史对比报告](reports/historical/model-comparison.md)保留当时的指标和分析。[离线复算](reports/historical-replay.md)核对了旧版每条预测。新版 System One 的首选准确率仍低于历史，不能视为与旧版等效。判据改动对结果的影响见[历史回归分析](reports/systemone-history.md)。

## 运行入口

下面的命令从仓库根目录执行，要求 Python 3.11+。先执行 `uv sync --locked`，或在已激活的环境中执行 `python -m pip install -e .`。模型服务需要单独启动。

| 参数 | 实际模型与服务 | 判据 | 处理方式 |
|---|---|---|---|
| `d3` | Ollama 本机 `d3:4b` | [主分类](engine-systemone/config/rules.json)、[授权](engine-systemone/config/policy.json)和[优先判断](engine-systemone/config/priority.json) | 一次请求，三个问题，合并概率 |
| `jev` | TypeSafe 远端 `jev-latest` | 与 d3 相同 | 记录服务实际返回的版本 |
| `qwen4-base` | Splash 本机 Qwen4-35B-A3B | [修复前的 0.2 主判据](engine-systemone/config/rules-v02-baseline.json) | 生成式基线 |
| `qwen4` | 同一台 Splash 和同一模型 | [LLM 专用判据](engine-llm/config/rules.json) | 生成式方案 |
| `qwen36` | OpenRouter 远端 `qwen/qwen3.6-27b` | [LLM 判据](engine-llm/config/rules.json) | low，上限 2,048 tokens |
| `qwen35` | OpenRouter 远端 `qwen/qwen3.5-9b` | 同上 | none，上限 8,192 tokens |
| `qwen36-none` | OpenRouter 远端 `qwen/qwen3.6-27b` | 同上 | none，上限 8,192 tokens |

`qwen4-base` 与 `qwen4` 是同一个模型的两组配置。最初的对照实验让三种模型共用 0.2 主判据。正式对比采用各自冻结的方案。d3 和 JEV 同时提交授权和优先判断，日志另存融合前的主问题排名。

### 单次分类

```bash
export PYTHONPATH="sample/du-BSS:sample/du-BSS/engine-systemone/src:sample/du-BSS/engine-llm/src"
.venv/bin/python - <<'PY'
from dubss_systemone import DuBSSClassifier
from dubss_llm import LLMClassifier

for engine in (DuBSSClassifier(), LLMClassifier()):
    result = engine.classify("And SMS?", history=["How much data do I have left?"], top_k=3)
    print(result["choice"], result["ranking"], result["model_call_ms"])
PY
```

`history` 只传当前会话中更早的用户消息。两套引擎使用[同一个输入函数](dubss/__init__.py)，将历史与当前消息用换行拼成一个字符串。已拼接的 `text` 直接传入，不重复提供历史。用 `engine.request(...)` 可离线预览实际请求。

### 统一评测与复算

在同一台 Mac 上切换本地模型，先看[内存释放和计时说明](evaluation/README.md)。

```bash
DU=sample/du-BSS
RUN="$DU/results/my-run"
.venv/bin/python "$DU/evaluation/evaluate.py" --run-dir "$RUN" --model qwen4 --warmup
# 统一内存较小时，确认 Splash 空闲并释放权重，再运行 d3。
.venv/bin/python "$DU/evaluation/evaluate.py" --run-dir "$RUN" --model d3 --warmup
# 需在环境中设置 TYPESAFE_API_KEY。此命令会将输入和判据发给 TypeSafe。
.venv/bin/python "$DU/evaluation/evaluate.py" --run-dir "$RUN" --model jev --warmup
.venv/bin/python "$DU/evaluation/compare.py" --run-dir "$RUN"
```

- 每个模型默认串行，依次评测 UAT 和 Checks。`--warmup` 会在每个有待处理样本的数据集前额外发送一条不计分的请求。请顺序执行各个模型，避免 d3 与 Qwen4 争用设备。可通过 `--split uat`、`--split checks`、`--limit 5`、`--concurrency 1` 指定范围。冒烟测试请使用单独的运行目录。
- `--models` 可以指定其他服务配置。密钥只通过环境变量传入。System One 用 `--no-policy` 关闭授权判断，或用 `--no-priority` 只请求主问题。请把不同配置放在不同运行目录。
- 每个数据集在 `results/<run>/<model>/<split>/` 中记录 `run.json` 和 `predictions.jsonl`。加 `--resume` 会复核数据、分类编码、模型配置和实际请求签名，只补未成功的样本。首次运行拒绝覆盖。旧版日志保留在原目录。
- 比较命令离线读取日志，不调用模型。仅比较本地模型可加 `--models d3 qwen4`。如需额外的 0.2 判据对照，先以同等预热设置运行 `--model qwen4-base`，再比较 `--models d3 jev qwen4-base qwen4`。详见[评测说明](evaluation/README.md)。
- 若只想用核心 CLI 跑主问题，可执行 `semantic-classifier classify "How much data is left?" --rules sample/du-BSS/engine-systemone/config/rules.json --top-k 3`。该命令不做优先合并。

### 增加 OpenRouter 对照

先在进程环境中设置 `OPENROUTER_API_KEY`。每条 `evaluate.py` 命令会向 OpenRouter 及其路由的推理服务发送冻结判据和拼好的用户输入，按服务实际用量计费。已完成的模型可跳过。原文以外的样本编号、预期编码及其他模型的结果只留在评测端。

```bash
DU=sample/du-BSS
RUN="$DU/results/my-run"
# 逐个运行尚未完成的 OpenRouter 配置。
for model in qwen36 qwen36-none qwen35; do
    .venv/bin/python "$DU/evaluation/evaluate.py" --run-dir "$RUN" --model "$model" --warmup || break
done
.venv/bin/python "$DU/evaluation/compare.py" --run-dir "$RUN" --models qwen36 qwen36-none qwen35
```

使用同一个运行目录即可复用已完成的日志。比较命令只读取日志。包含 Qwen4、JEV 和 d3 的六组配置复算命令见[五模型对比](reports/model-comparison.md)。

评测首轮允许 1 到 10 个互异候选，重试仅请求首选。公开 Playground 固定返回 5 项。单次分类示例和鉴权排查见[生成式引擎说明](engine-llm/README.md#使用-openrouter)。

## 数据与检查

| 文件 | 用途 |
|---|---|
| [uat.xlsx](data/uat.xlsx) | 原始工作簿，已排除 3 条分类表未定义的活动退款样本 |
| [uat.jsonl](data/uat.jsonl) | 单轮 486 条，多轮 35 组中的 99 个标注轮次，共 585 条；另有 4 个无标签轮次仅进入后续上下文 |
| [checks.jsonl](data/checks.jsonl) | 72 条固定边界回归用例，AI 拟定，未经独立业务验收 |

UAT 曾用于历史判据设计，适合复验场景行为。不能据此估计线上真实流量准确率。原文、标注和各模型的预测结果相互隔离，只有拼接后的消息和分类判据进入模型请求。

```bash
.venv/bin/python -m pytest sample/du-BSS -q
uv run --no-project --with 'openpyxl>=3.1,<4' python sample/du-BSS/pre-processing/convert_uat.py --check
```

预处理脚本只在明确传入 `--force` 时替换已有输出。多轮以工作簿空行重置上下文。评测前应核对 JSONL 与工作簿一致。

## 从旧目录迁移

| 旧入口 | 当前入口 |
|---|---|
| `config/rules.json`、`config/priority.json` | [原始主判据](engine-systemone/config/rules-v02-baseline.json)和[原优先规则](engine-systemone/config/priority.json)保留。正式配置另用修复后的 `rules.json` 和 `policy.json` |
| `scripts/convert_uat.py` | [pre-processing/convert_uat.py](pre-processing/convert_uat.py) |
| `scripts/dubss_classifier.py` | 保留为 0.2 兼容入口，沿用原来的双问题逻辑。新接入请直接使用上面的两个引擎 |
| `scripts/evaluate.py` | 仍可评测自定义 JSONL。统一复测与断点续跑请用 [evaluation/evaluate.py](evaluation/evaluate.py) |
| 历史模型报告 | [reports/historical/](reports/historical/) |

旧脚本使用原有 provider 名称 `ollama`、`typesafe`、`splash`。在旧脚本中用 `--provider splash --no-priority` 时，默认采用原始主判据。新版 `--model qwen4` 入口才默认加载专用判据。
