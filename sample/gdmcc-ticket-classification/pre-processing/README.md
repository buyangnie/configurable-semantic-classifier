# 工单前处理

先按杜明的 ticket-route 业务对象规则筛选，再对已复核的原始批次应用补充排除清单。两步均只排除集团/政企、家庭宽带/固网、缴费/账务/发票三类工单，保留其余工单的原始字段和行序。

模块在本地运行，无需模型、API Key、旧版分类表或原 Skill 压缩包。清洗只删除命中上述业务对象的整行。保留重复记录和未明确业务的记录，不改写标题和描述，不添加分类、摘要、标记列或统计页。

## 本次处理结果

2026-12-24 使用 `solution-1224/data/ticket-data-raw.xls` 复跑。以下数量均不含表头。

原始工单 29,524 条。首轮保留 16,355 条，按标题和描述复核后最终保留 **13,075 条**。

| 排除业务 | 杜明规则 | 专项复核补删 | 合计 |
| --- | ---: | ---: | ---: |
| 集团/政企 | 6,210 | 1,351 | 7,561 |
| 家庭宽带/固网 | 5,361 | 429 | 5,790 |
| 缴费/账务/发票 | 1,598 | 1,500 | 3,098 |
| **排除合计** | **13,169** | **3,280** | **16,449** |

逐单对照杜明原脚本，29,524 条业务对象判定全部一致。复跑输出和已有清洗文件均通过逐格核验。原表 12 列全部保留，含 B 列“标题”和 K 列“工单描述”。本批次保留行的这两列均无空值。比较时将 Windows 换行 CRLF 与 LF 视为等价，保留换行位置及其余空白。

专项清单只适用于 SHA-256 完全一致的原始文件。新批次执行杜明规则，需要另行复核。分类标注另行完成，已有标注表可以通过下方的独立命令划分数据集。

## 快速开始

需要 Python 3.10 或更高版本和 [uv](https://docs.astral.sh/uv/)。从仓库根目录进入模块。

```bash
cd sample/gdmcc-ticket-classification/pre-processing
uv sync --locked
```

已有清洗文件时，先只读核验。

```bash
uv run --locked ticket-clean --check
```

新批次首次生成时，把原始导出放在 `../data/ticket-data-raw.xls`，然后运行以下命令。

```bash
uv run --locked ticket-clean
```

若要复跑并保留已有结果，另指定输出文件。

```bash
uv run --locked ticket-clean --output ../data/ticket-data-replay.xlsx
```

## 输入与输出

| 参数 | 用途 |
| --- | --- |
| `--input` | 原始单工作表 `.xls`，默认读取模块相邻的 `../data/ticket-data-raw.xls` |
| `--output` | 输出 `.xlsx`，默认在输入文件所在目录生成 `ticket-data-clean.xlsx` |
| `--check` | 重新判定原表，只读核对已有文件的表名、表头、行序、列数和每个值 |
| `--force` | 允许用已通过核验的新结果替换既有输出。与 `--check` 互斥 |

显式传入的相对路径按执行命令时的工作目录解析。默认路径面向源码目录运行，单独安装 wheel 后请用 `--input` 指定原始文件。

首行必须包含各出现一次的“工单号”“标题”“工单描述”。按表头取值，列顺序可以不同。本批次的工作表是“单位内的工单列表”。请使用 `data/` 里的原始导出，避免把 solution-1224 目录下的四列历史分类表当成输入。

模块面向工单明细导出，按单元格值写入，不迁移宏、公式、合并、批注或原工作簿样式。工单文本按文本写入。默认拒绝覆盖已有文件，失败时返回非零退出码。核验差异报告行列位置，不打印工单正文。

## 筛选口径

首轮依据杜明 `ticket-route` 的最终业务对象决定保留或排除。工单号前缀优先，正文按原规则顺序首条命中，未命中时由标题中的业务名称兜底。两个指定场景可覆盖普通判定，不能覆盖工单号前缀。

专项复核按实际处理事项判断。例如，补开流量包发票属于发票业务，要求查明发票中一笔不明手机扣费属于个人移动资费争议。集团短号、企业视频彩铃和家宽设备回收属于范围外事项。仅在转单模板中出现集团名称或宽带字段时不据此删除。完整顺序和清单格式见[判定逻辑与版本](docs/architecture.md)。

## 划分训练集、验证集和测试集

在本模块目录执行。已有数据集时使用只读核验，命令会重新计算并逐文件核对 SHA-256。

```bash
uv run --locked ticket-split --check
```

首次划分运行 `uv run --locked ticket-split`。默认读取 `../data/ticket-data-clean-labeled.xlsx`，在相邻的 `dataset/` 目录生成三个 UTF-8 JSONL 文件和 `manifest.json`。参数 `--input`、`--output` 和 `--seed` 可分别指定标注表、输出目录和随机种子。生成命令拒绝覆盖非空目录。

| 文件 | 工单数 | 二级分类数 | 用途 |
| --- | ---: | ---: | --- |
| train.jsonl | 9,153 | 243 | 编写分类规范、选示例 |
| val.jsonl | 1,961 | 238 | 调优和分析错例 |
| test.jsonl | 1,961 | 241 | 冻结，留作定版验收 |

每行一个对象。`id` 为原工单号，`input.title` 和 `input.description` 为标题和工单描述，`label.level1` 和 `label.level2` 为参考标签。其余九列按原中文列名保存在 `metadata`，空单元格写为空字符串。模型只接收 `input`。原文及元数据可能含个人信息，按原始工单的权限管理。

本批按二级分类分层，目标比例 70% / 15% / 15%，随机种子为 42。清单保存输入与输出指纹、各集数量和分组统计。具体分组方法和长尾策略见[判定逻辑与版本](docs/architecture.md)。

## Python 调用

```python
from preprocessing import clean_file, resolve_domain

domain = resolve_domain("EVENT_DICT001", "样例标题", "申请调整套餐")
assert domain == "集团/政企"

result = clean_file(
    "../data/ticket-data-raw.xls",
    "../data/ticket-data-clean.xlsx",
    check=True,
)
print(result.total, result.removed, result.kept, result.excluded)
```

## 测试与复核

```bash
# 合成数据测试，无需真实工单
uv run --locked pytest -q

# 仅对本次原始批次，比对杜明原脚本的业务对象序列
uv run --locked python scripts/verify_baseline.py

# 对任意同格式批次检查实际导出
uv run --locked ticket-clean --input ../data/ticket-data-raw.xls \
  --output ../data/ticket-data-clean.xlsx --check
```

前两种校验分别检查代码行为和已知批次的规则一致性。最后一种校验覆盖导出内容。更新规则时请先阅读[回归验证说明](docs/verification.md)。

## 目录结构

```text
pre-processing/
├── README.md
├── docs/
│   ├── architecture.md         判定次序、边界与数据流
│   └── verification.md         基准批次、复核方法与变更记录
├── src/preprocessing/
│   ├── __init__.py             Python 公共接口
│   ├── cli.py                  ticket-clean 命令
│   ├── domain.py               杜明业务对象判定
│   ├── grouping.py             关联工单及近重复识别
│   ├── dataset.py              分层划分、导出与复算
│   ├── taxonomy.json           随包分发的原始规则快照
│   ├── reviewed_exclusions.json  原始文件指纹与首轮保留序号
│   └── clean.py                原表读取、整行筛选、写出和核验
├── scripts/verify_baseline.py  原版业务对象序列复核
├── tests/                      合成工单与 Excel 回归测试
├── pyproject.toml              包配置与命令入口
└── uv.lock                     锁定依赖版本
```

工单可能含有个人信息。原始表和清洗结果均在模块外的本地数据目录，模块不上传数据，也不把工单内容打包。
