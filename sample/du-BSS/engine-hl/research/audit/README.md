# 独立配对评测

[第一版冻结记录](../freeze.json) → [第二版研究约定](../experiments/semantic/GENERALIZATION.md) → [第二版冻结记录](../experiments/semantic/release.json) → [新题与答案冻结记录](cases.json)。四个环节按此顺序完成。旧 377 条验证组和 Checks 已有前次结果，仅作复测。首轮实验中有用的试题会进入后续开发材料，不能再算独立测试。

## 样本与证据边界

四组共 432 条、182 个表达族。由同一位编程助手在冻结两版引擎后，根据 du-BSS 业务定义编写。题目没有进入两版的规则、配置、拟合或方案选择。题目没有经过独立标注者复核，措辞与标签仍可能受到作者判断影响。也没有真实线上流量的频次权重，不能将结果视为生产准确率保证。

| 表格 | 条数 | 判定内容 |
|---|---:|---|
| [新改述](expression.tsv) | 224 | 同一业务定义的不同问法和非业务意图。 |
| [多条件组合](composition.tsv) | 64 | 首个诉求、授权范围、多语言、风险覆盖、交易结果。 |
| [多轮](dialogue.tsv) | 64 | 省略、指代、追问、修改数量和跨话题恢复。 |
| [反事实](counterfactual.tsv) | 80 | 40 对，只改变决定意图的事实，除每条准确率外也看整对是否都对。 |

每行依次是表达族、预期业务编码、输入。多轮以空格包围的两个竖线拆分，送入引擎前改为换行，仅最后一轮给分。组别、预期答案和样本编号不进分类请求。唯一未作为用户意图出现的编码是机器触发的 SYS_SENSITIVE_ALERT。对比时仍使用同一套 91 类清单。

用 NFKC、大小写折叠、规整数字和标点的整段文本去重。比对范围包括 UAT、Checks、开发构造题、扰动样本和首轮已曝光的合成测试。字符三元组新颖度以最后一轮为准，取全部开发材料中的最大 Jaccard 相似度。末轮完全一样但上文不同的样本仍留在完整集合，另在新措辞分组中排除。条件组合的新颖度由 [对象与限定词表](association.toml) 独立测量，每一侧在原始开发组至少出现两次，组合从未共现。这个代理只能判断词面共现，词义和逻辑关系由组合题、反事实对和多轮组进一步检验。

## 复算

从仓库根目录执行。默认位置写入引擎内部被忽略的结果目录。每次用一个新的名字。复跑会验证已冻结内容，不会修改冻结清单或重选候选。

~~~sh
HL=sample/du-BSS/engine-hl
PY=.venv/bin/python
AUDIT="$HL/research/audit"
RUN=replay-a

"$PY" "$HL/research/experiments/semantic" --build
"$PY" "$AUDIT/cases.py"
"$PY" "$AUDIT/local.py" primary --out "$RUN"
"$PY" "$AUDIT/local.py" semantic --out "$RUN"
~~~

两次本地运行分开启动。每个数据集在 Top-10 和仅 Top-1 两个模式下各预热一次，每个模式串行执行九次。首轮的每条耗时从调用入口开始，到返回字典为止。另报九次批次均值的中位数。每次校验同一输入的排名，核对 Top-1 与 Top-10 首位一致。进程峰值内存包括解释器、配置、评测器与日志，不等于纯引擎常驻内存。

### 仅本地 LLM 对照

只有这一步需要运行同款本机 Qwen4。手动启动 Splash 并选择已安装的 SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL。脚本拒绝其他地址和模型，使用 du-BSS 原有的 engine-llm 以及与历史一致的请求签名。只接受 127.0.0.1 上的 8000 端口，关闭代理。先跑同一个不计分的预热样本，再串行测 432 条，rank_limit 为 10。保留原引擎默认最多一次重试。失败不删样本，计入错误和请求耗时。

~~~sh
"$PY" "$AUDIT/qwen.py" --out "$RUN"
# 若中断，在同一台机器恢复服务后执行下面一行。只补未完成项。
"$PY" "$AUDIT/qwen.py" --out "$RUN" --resume
~~~

汇总脚本使用本机既有的四组归档预测和新测 Qwen 日志。归档原始预测在同级 results/20261229-no-reasoning 内，默认不提交。没有归档数据时仍可用前述 local.py 复核 HL 结果，不能重建原始 Qwen 逐例比较。

~~~sh
"$PY" - "$AUDIT" "$RUN" <<'PY'
import sys
sys.path.insert(0,sys.argv[1])
import comparison
comparison.main(comparison.cases.ROOT / "results" / sys.argv[2])
PY
~~~

置信区间为按表达族或开场整组有放回抽样 5,000 次的百分位区间，同一抽样内保持两套系统逐条配对。每次按抽到的有参考类别重新计算 Macro-F1。小组和低频标签的区间可能很宽。重采样不消除生成偏差、同一作者偏差或标注问题。零假设未被拒绝也不能证明等效。
