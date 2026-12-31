# engine-hl

du-BSS 的本地启发式分类实验。在线输入为一条用户消息或用换行分隔的历史和当前消息，输出为同一份业务清单中的首选编码和候选排名。五条路线在线只用 Python 标准库及仓库代码，复用仓库的规则读取、输入拼接和结果结构，不需要模型端点或密钥。

[验收报告](reports/generalization.md) · [逐例复核](reports/review.html) · [失败机制](reports/findings.md)

[研究纲领](research/GOAL.md) · [开发记录](research/README.md) · [泛化评测约定](research/experiments/semantic/GENERALIZATION.md) · [测试 A](research/audit/cases.json) · [测试 B](research/audit_b/locked-cases.json) · [测试 C](research/audit_c/identity.json)

三套新题的主候选依次为第二、四、五版。末轮第五版 Top-1 为 81.99%，Macro-F1 为 76.33%，平均 3.484 毫秒。现阶段适合研究候选生成，不建议替换 engine-llm。使用 Python 3.11+ 标准库即可从仓库根目录核对新题报告。

~~~sh
python3 -I -S -B sample/du-BSS/engine-hl/research/verify_results.py --portable
~~~

## 本地运行

从仓库根目录执行，使用已安装本仓库的 Python 3.11+ 环境。以下命令使用项目已有的虚拟环境。

~~~sh
HL=sample/du-BSS/engine-hl
PY=.venv/bin/python
V2="$HL/research/experiments/semantic"

# 第一版直接读取配置
"$PY" "$HL" --history 'How many minutes are left?' --top-k 3 --explain 'And SMS?'

# 第二版离线拟合一次，后续分类只需要代码、配置和生成的系数
"$PY" "$V2" --build
"$PY" "$V2" --top-k 3 --explain 'I need proof of payment'
printf 'Show my minutes\nSame for internet please\n' | "$PY" "$V2"
~~~

第一版的打分来自规则、词语匹配和文档检索。第二版复用第一版，增加可组合的语义条件、指代补全和一个二元拒答判别器。后者对 208 条开发样本的稀疏特征直接求解带正则项的线性方程。没有反向传播、预训练向量或 LLM 教师。

`--build` 生成 `results/semantic-weights.json`。系数表包含配置签名、样本数及特征键与权重。重新配置后重建。即使没有完整原句也应将拟合产物当作业务数据管理，默认留在本地。HL 的 `probabilities`、`model_call_ms` 都为 `null`。启发式得分不表示实测概率。用外部计时器测量包含整个分类调用的时延。

### 五条路线共用的入口

| 参数 | 推理机制 | 本地运行所需文件 |
|---|---|---|
| `primary` | 词面、关系、规则和对话转移 | 源码与配置 |
| `semantic` | 加入语义组合、指代补全和二元岭回归 | 上面的 `--build` 产物 |
| `projection` | 多类闭式投影，所有编码直接评分 | 完整重建 |
| `ordering` | 候选之间的共享证据排序，包含稳定性探测 | 完整重建 |
| `scope` | 在第四版上检查事件极性与请求顺序 | 完整重建 |

默认使用第二版，适合快速查看纯代码效果。第四版和第五版是更慢的研究候选，并未达到正式准确率门槛。这里的“复用”是算法接受替换后的业务配置。当前积累的具体词义和权重仍属于 du-BSS。

~~~sh
# 仅在没有系数文件或要验证复现时需要本段。
# 本机已有 NumPy 1.26.4、SciPy 1.13.1 的解释器为 /usr/bin/python3。
"$PY" "$HL/research/rebuild.py" --math-python /usr/bin/python3
# 只校验，不安装任何文件时，在上一个命令后加 --verify-only。

"$PY" "$HL/predict.py" --method semantic --top-k 3 --explain 'How many GB are left?'
"$PY" "$HL/predict.py" --method ordering --top-k 3 'I want a new phone number'
"$PY" "$HL/predict.py" --method scope --top-k 3 'My payment failed and I was not charged'
~~~

完整重建在隔离的临时目录中进行，只读取 du-BSS 开发数据、配置和内部审计数据的去重及校验信息。它不需要 LLM 日志。主解释器要求 3.11+ 并已安装本仓库。离线的大矩阵求解另用已安装 NumPy 和 SciPy 的解释器，若更换环境请修改路径。脚本对拟合文件作严格指纹检查，底层数学库、浮点运算顺序及 Python 版本差异可能使外部机器无法逐字节复现。若本地结果不同会停止，不会覆写原件。

### Python

~~~sh
export PYTHONPATH="sample/du-BSS:$HL/src:$V2"
"$PY" - <<'PY'
from pathlib import Path
from classifier import Classifier
from compiled import load

base = Classifier()
model = load(Path("sample/du-BSS/engine-hl/results/semantic-weights.json"))
for engine in (base, model):
    print(engine.classify("And SMS?", history=["Check my remaining GB"], top_k=3, explain=True))
PY
~~~

`history` 按时间从早到晚传此前的用户消息。若已经将各轮用换行拼好，直接传入即可。引擎实例不保留会话。每次最多展示 10 个候选是各次正式计分的约定，未命中的选项不会伪造概率。

## 配置与程序边界

| 文件 | 作用 |
|---|---|
| [rules.json](config/rules.json) | 业务编码、名称、自然语言说明。名称、正向说明和例子参与检索，文字不会被自动翻译成任意程序。 |
| [lexicon.toml](config/lexicon.toml) | 共享词义、归一化和每类短语。拼写词典从当前配置生成。 |
| [guards.toml](config/guards.toml) | 整轮优先级与逐个诉求的高优先级条件。 |
| [roles.toml](config/roles.toml) | 动作和对象的方向、所属关系、否定及其作用范围。 |
| [routing.toml](config/routing.toml) | 明确动作、产品主题、未识别输入和候选阈值。 |
| [dialogue.toml](config/dialogue.toml) | 分句、上下文转移、可继承的历史属性和来源编码组。 |
| [第二版配置](research/experiments/semantic/config.toml) | 判别器特征与特定意图之间允许的细化关系。 |
| [业务组合](research/experiments/semantic/semantics.toml)、[限制条件](research/experiments/semantic/controls.toml)、[指代](research/experiments/semantic/focus.toml) | 把词语识别成属性，再按逻辑条件组合。指代补全前检查动作与上一对象是否兼容。 |

第一版接受 `--config DIR`。若只传单一规则 JSON 文件，则仅运行词和字符片段检索。第二版接受 `--base DIR --config EXPERIMENT_DIR --coefficients FILE`。修改配置时请使用独立目录和不同的系数路径，保留已发布版本供复算。换业务需定义新领域的词义、约束、例外及训练标签。引擎不会依据一段说明自动获得整个新领域的知识。

在 TOML 的路由表中，每行的第一项为目标编码，后续各条件满足一项即可。条件若为列表，须全部满足。表达式默认以完整词匹配，`!` 表示否定，`~` 允许在词内识别，`{name}` 引用词条。第二版的组合条件中，空格连接必要属性，`|` 表示可替代的属性，`!` 排除冲突属性。新增、删除或修改意图时同步修改引用它的条件和上下文组。所有业务标识在加载时校验。

## 测试与复算

~~~sh
"$PY" -B -m pytest -q "$HL/tests" -p no:cacheprovider
"$PY" "$HL/research/evaluate.py" --transform
"$PY" "$HL/research/evaluate.py" --spelling
"$PY" "$HL/research/evaluate.py" --combine
"$PY" "$HL/research/ablate.py"
"$PY" "$V2/policy_study.py"
"$PY" "$V2/study.py" --all
"$PY" "$HL/research/benchmark.py" --verify
"$PY" "$V2/seal.py"
"$PY" "$HL/research/audit/cases.py"
~~~

所有研究对照均在本地运行。正式计分与新题对照见 [审计步骤](research/audit/README.md)。只有单独的对照脚本会联系本机已启动的 Qwen 服务。禁止拿其输出训练、调参或修补冻结程序。另见 [B 组复算](research/audit_b/README.md)、[重建与审计](research/REPRODUCE.md) 和 [续研交接](research/HANDOFF.md)。
