# engine-llm 设计文档

## 1. 定位与职责边界

`engine-llm` 是广东移动工单分类项目（`sample/gdmcc-ticket-classification/`）下的**生成式大模型分类方案**，与基于 System One 两阶段决策模型的 `engine-jev` 平行，使用同一套业务规则和同一批工单数据集，但模型接口与调用机制完全独立。

- **默认模型**：本机 Splash 应用常驻的 `Qwen4-35B-A3B`（模型 ID `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL`），通过 Splash 的 OpenAI 兼容 HTTP 接口 `POST http://127.0.0.1:8000/v1/chat/completions` 调用，无需 API Key，工单数据不出本机。
- **规则源**：只读本目录 `config/rules.json`（自包含 JSON，243 个二级选项、23 条 `global_rules`、`label_meta` 本地标签元数据）。运行时不读取、不转换 `taxonomy/spec.yaml`，也不依赖 `engine-jev` 的文件。
- **分类目标**：在 243 个二级分类中做单标签首选分类；一级分类（`label_meta.level1`）只做本地元数据记录，**不参与任何准确度评估**。`redirect_label`（`redirect_to_human`）是人工转交保留码，不进入分类候选。

## 2. 数据输入与防泄漏契约

输入数据集位于 `../data/dataset/{train,val,test}.jsonl`，每行结构为 `id`、`input: {title, description}`、`label: {level1, level2}` 与 `metadata`。

1. 发给模型的文本**只由 `input.title` 和 `input.description` 组成**，绝不拼接 `label` 或 `metadata`（派单类别、渠道等字段会干扰判断）。
2. `label` 仅在本地用于预期标签核对与指标计算。引擎在推理前校验数据集中二级标签属于规则 243 个选项、且 `level1` 与规则归属一致。
3. `test` 数据集只用于经明确批准后的正式验收；日常规则/prompt 调优仅在 `train` 上进行。

## 3. 系统架构与调用流程

```text
config/rules.json + 数据集 JSONL
        │
        ▼
rules.py / dataset.py     校验规则与标签映射；构造 TicketCase（仅携带标题、描述与本地标签）
        │
        ▼
prompts.py                build_system_prompt(mode) + build_user_prompt(case)
        │                 只将判据和全局规则发给模型；预期标签不进 prompt
        ▼
client.py (ChatClient)    标准库 http.client 发起 POST，无第三方运行时依赖
        │                 鉴权（仅 api_key_env 存在时读环境变量）、超时、非 200 与往返耗时
        ▼
解析与校验 (prompts.py)   只读 message.content，提取 JSON 对象 -> labels 数组 -> 白名单校验
        │                 按序去重、截取最多前 10 个 ranked_labels
        ▼
classifier.py             choice = ranked_labels[0]；失败则追加反馈重试（上限 max_retries）
        │
        ▼
runner.py / metrics.py    受控并发、逐行落盘与续跑校验；计算二级 Top-1/5/10 与逐类指标
```

### 3.1 Prompt 与规则编译

- `rules.json` 中每个选项的 `definition` 及 `include`/`exclude`/`samples` 数组拼入对应分类的完整判据；`intent.global_rules` 按声明顺序渲染进全局规则段落。
- 正式调优采用 `full` 模式（完整全局规则 + 243 类完整判据，`PROMPT_VERSION = "3"`）。`compact` 模式仅作判据裁剪对照（去掉详细 `include/exclude/samples`，实测首选 Top-1 显著更低）。
- `prompts.py` 对 `{version, mode, system, user_template, retry_feedback}` 计算规范 SHA-256（`prompt_sha256`），写入 `run.json` 以保证实验可追溯。

### 3.2 输出契约与 `label_enum` 约束

- 模型输出 JSON 对象 `{"labels": ["首选标签", "次候选标签", ...]}`，按可能性从高到低排列，最多 10 个不同合法二级标签；第一个元素作为首选 `choice`（Top-1）。
- `models.json` 中 `"response_format": "label_enum"` 由 `config.py` 在运行时展开为标准 JSON Schema：`properties.labels.items.enum` 为当前规则全部 243 个二级标签，`minItems: 1`、`maxItems: 10`。展开后的完整对象既放进请求体，也写入 `run.json` 的 `model_settings`。
- `parse_ranked_labels` 做防御性解析：提取首个 JSON 对象，校验 `labels` 为非空字符串数组、每个元素都在 243 个合法标签内（白名单外即判失败），再按出现顺序去重并截取前 10 个。解析失败或空正文时追加 `RETRY_FEEDBACK` 重试。

### 3.3 思考内容与 token 统计

- 思考型模型可能在响应中带 `reasoning_content`（或思考过程消耗大量 token）。客户端**只读取 `message.content` 作为答案来源**，绝不从思考内容里提取 JSON。
- 若思考把 `max_tokens` 全部耗尽导致 `content` 为空，本次尝试判失败并计入重试；重试耗尽后样本记入 `errors.jsonl` 并继续后续样本。
- token 用量以服务端 `usage.prompt_tokens` / `completion_tokens` 为准（Splash 的 `completion_tokens` 包含思考 token），累计所有实际尝试。

## 4. 客户端与模型配置

`config/models.json` 只包含本地 `splash` 一个 provider：

| 参数 | 当前默认值 | 说明 |
| --- | --- | --- |
| `backend` | `"openai"` | **协议格式名**（OpenAI Chat Completions 报文格式），连接地址由 `base_url` 决定，并非访问 OpenAI 云端 |
| `base_url` | `http://127.0.0.1:8000/v1` | 本机 Splash 服务地址 |
| `model` | `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL` | Splash 精确模型 ID |
| `temperature` | `0` | 降低生成随机性 |
| `reasoning_effort` | `"low"` | 思考强度设为低（高档思考实测易产生超长思考与空正文截断） |
| `max_tokens` | `2048` | 单次最大输出 token 上限 |
| `timeout` | `300` | HTTP 超时秒数 |
| `response_format` | `"label_enum"` | 动态展开为 243 标签枚举 JSON Schema |

客户端密钥规则：仅当配置了 `api_key_env` 时，才从环境变量读取令牌并发送 `Authorization: Bearer` 头；配置非本机远端带密钥端点时强制 HTTPS。配置文件中禁止直接写明文密钥。

## 5. 批量运行、断点续跑与产物保护

`runner.py` 负责批量执行：

- **防覆盖与原子性**：非 `--resume` 模式拒绝写入非空输出目录。先写不可变清单 `run.json`，随后逐条追加 `predictions.jsonl` 和 `errors.jsonl` 并立即 flush。
- **续跑一致性（`--resume`）**：要求 `run.json` 与本次配置/指纹完全一致，逐行校验已有记录的换行完整性、ID 不重复、`expected` 与本地数据集一致、`choice_level2` 合法、`ranked_labels` 为 1～10 个合法标签且首项等于 `choice_level2`。仅请求尚未成功的样本，已成功样本零重复调用。
- **样本选择**：支持 `--ids-file`（纯文本 ID 列表或含 `id` 字段的 JSONL，按数据集原顺序选样）或 `--limit N --seed S` 随机抽样（二者互斥）。
- **并发与延迟口径**：`--concurrency` 默认 1（串行，延迟口径干净）。非 1 时通过 `ThreadPoolExecutor` 受控并发，按选中顺序写盘，并在 `run.json` 和 `summary.json` 中记录 `concurrency` 及非基准延迟提示。
- **错误隔离与熔断**：单样本重试耗尽记入 `errors.jsonl` 继续；连续失败达到 `--max-consecutive-errors`（默认 20）时中止并写出带 `aborted: true` 的部分 `summary.json`。CLI 只要有缺失样本即返回退出码 1，不以剔除失败难题的方式虚报完整批次成功率。
- **离线重算**：`report <run_dir>` 用同一套校验函数离线重算 `summary.json` 和逐类 CSV；对缺少 `ranked_labels` 的历史旧格式记录拒绝混入重算。

## 6. 指标口径（仅二级分类）

- 排序来源：有序列表 `ranked_labels`；`choice` / Top-1 为 `ranked_labels[0]`，Top-5 / Top-10 分别为真值是否进入前 5 / 前 10 项。
- 总体指标：`top1`、`top5`、`top10`（在成功预测样本 `total` 上计算），同时报告 `expected_total`、`missing`、`failed`、`unattempted`、`complete`。
- 逐类指标 `per_category`：固定包含全部 243 个二级标签，每项给出 `support`、`correct` / 命中数、`predicted` 和 `accuracy`（无评估样本的类为 `null`）。报告导出的完整 CSV 覆盖全部 243 类 Top-1/5/10。
- 类均指标 `macro_category_accuracy` 仅对 `support > 0` 类别取算术平均；同时给出 `categories_ge_90_top1` 与五档最低样本量门槛（`1/3/5/10/20`）下的 ≥90% 类别统计（使用 `0.9 - 1e-12` 浮点容差）。
- 头部指标定义（基于全量 train 类别样本数 `full_train_support`）：`head50` 为 `full_train_support >= 50` 的 63 个类，`head30` 为 `>= 30` 的 108 个类；`strong_head` 为基线中 `head50` 内 `eval_support >= 5` 且 Top-1 ≥ 75% 的优势头部子集。

## 7. 模块与脚本清单

- `src/engine_llm/`：`cli.py`（命令行入口 `validate` / `preview` / `run` / `report`）、`rules.py`、`dataset.py`、`prompts.py`、`config.py`、`client.py`、`classifier.py`、`runner.py`、`metrics.py`、`reporting.py`、`merge.py`、`head_report.py`。
- `scripts/finalize_head_report.py`：纯离线重建最终调优报告 `docs/final-tuning-report.md` 与全 243 类 `docs/per_category-final.csv`（只读取已落盘的最终合并预测和基线清单，不发模型请求）。

接口与命令示例见 [README](../README.md)；最终指标与调优结论见 [最终调优报告](final-tuning-report.md)。
