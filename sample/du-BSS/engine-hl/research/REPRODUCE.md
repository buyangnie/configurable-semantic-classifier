# 重建与审计

从仓库根目录运行。若只想核对三批新题，使用 Python 3.11+ 标准库即可。

~~~sh
python3 -I -S -B sample/du-BSS/engine-hl/research/verify_results.py --portable
~~~

该命令读取各轮冻结清单、题库、逐例 CSV、报告 JSON 和离线页面中的排名，独立重算四档 Top-K、Macro-F1、配对胜负、分组数、时延和跨轮合并表。页面中的毫秒数经过舍入，按保留位数校验。它不读取原始 UAT、拟合产物或原始 Qwen 日志，不验证模型实际上收到了什么请求，也不重估置信区间。完整复核需要下面的本地文件。

## 重建五版引擎

需要主项目的 Python 3.11+ 环境。验证机器使用 Python 3.12.10，涉及大矩阵的离线步骤使用本机已有的 Python 3.9.6、NumPy 1.26.4 和 SciPy 1.13.1。推理不依赖 NumPy 或 SciPy。以下过程不会启动 LLM。

~~~sh
PY=.venv/bin/python
HL=sample/du-BSS/engine-hl
R="$HL/research"
E="$R/experiments"

"$PY" "$R/rebuild.py" --math-python /usr/bin/python3
"$PY" "$R/benchmark.py" --verify
"$PY" "$E/semantic/seal.py"
"$PY" "$E/ordering/lock.py"
"$PY" "$E/scope/qualify.py"
"$PY" "$R/audit_c/third.py"
"$PY" -B -m pytest sample/du-BSS -q -p no:cacheprovider
~~~

`rebuild.py` 从独立临时工作区读取同一份 du-BSS 数据，先重建语义系数，再重放第三版的整来源留出和第四版的分组校准，核对冻结指纹。已有文件与重建结果不一致时停止，未生成过的本地文件在核对通过后才复制。只核验请加 `--verify-only`。版本和 BLAS 库差异会影响浮点摘要。请不要修改冻结记录掩盖差异。模型输出文件在 `engine-hl/results`，保持本地。

## 第三、四版的实验选择

- [多类投影](experiments/projection/PROTOCOL.md) 的训练数据为原开发组和两个来源的构造题。候选还比较是否加入 468 条关系样本。最终选择特征标签、正则项 1、类别频次指数 0.25、不加额外关系样本。先前设计特征时已有这些语料的开发反馈，整来源留出只验证拟合过程的迁移。
- [共享排序](experiments/ordering/DESIGN.md) 用另写的 300 条校准题，按类别与语体分别六折。比较触发稳定性测试、保留原判、正则项及切换分值四个维度。高优先级永远保留。候选得分来自统一的特征差权重，没有按标签 ID 设置学习参数。
- 96 个组合中有 4 个合格。最终参数为保留强判定、使用稳定性测试、正则项 30、首选替换差值 0.20。开发组和关系用例分别为 208/208 与 461/468。最终的 92 个候选特征权重以 [排序锁定记录](experiments/ordering/sealed.json) 为准。
- [作用域](experiments/scope/PROTOCOL.md) 独立于排序器，在候选上检查肯定、否定、意向和动作顺序。第五版的 100 个探针只用于判断是否继续完整审计，不能当作泛化的主结果。

## 测试流程

[A 组](audit/README.md) 与 [B 组](audit_b/README.md) 各有独立运行说明。若要复算 C，在本地选择一个没用过的目录名。每次只运行一个版本，进程退出后再开下一个。

~~~sh
C="$R/audit_c"
RUN=replay-c
for engine in primary semantic projection ordering scope; do
  "$PY" "$C/score_c.py" "$engine" --out "$RUN"
done
~~~

在前两轮重测目录分别为 `replay-a`、`replay-b` 时，按下例调用。只重测 C 且已有本机原 B 记录时，将最后的 `replay-b` 改成 `audit-b`。只有下面的 Qwen4 对照需要模型。用同一版本、同一量化的本地 Splash 服务，保持 URL 为 http://127.0.0.1:8000/v1。对照脚本禁止其他模型配置或其他地址，预热后串行测量，原始输入和预期标签不会写入模型预测日志。

~~~sh
"$PY" "$C/score_c.py" qwen4 --out "$RUN"
# 若服务中断，恢复后使用上一命令加 --resume。
"$PY" - "$C" "$RUN" replay-b <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import report
report.main(report.RUN.parent / sys.argv[2], report.RUN.parent / sys.argv[3])
PY
~~~

Qwen 调用仅作为外部于 HL 的评估指标，不进入任何引擎模块。报告中的历史 UAT 与 Checks 还依赖 `sample/du-BSS/results/20261229-no-reasoning` 下原有四组日志。这些原始日志不随代码发布。

## 本机复核

本次保留的运行目录为 `results/locked-20261230`、`results/comparison-2`、`results/audit-b` 和 `results/audit-c`。三套新题的逐条配对明细已放入 `reports`。若只看结论，可离线打开 [逐例复核页](../reports/review.html)。以下脚本按本次目录名读取原始结果。

~~~sh
"$PY" "$R/audit/comparison.py"
"$PY" "$R/audit_b/paired.py"
"$PY" "$R/audit_c/report.py"
"$PY" "$R/review.py"
"$PY" "$R/pooled.py"
"$PY" "$R/sensitivity.py"
"$PY" "$R/make_report.py"
"$PY" "$R/verify_results.py"
~~~

`make_report.py` 只消费已复制到 reports 目录的归档 JSON，不会把一次临时复测替换成历史结果。不带 `--portable` 时还要逐项校验实际运行记录、请求次数、模型标识、时间顺序、排名及程序冻结关系。UI 自测可选用 Python Playwright，在隔离环境用本机缓存的 headless Chromium 打开静态 HTML。它不访问网站。

~~~sh
# 仅在本机已缓存相应浏览器和依赖时执行。
uv run --offline --no-project --isolated --with 'playwright==1.58.0' --python "$PY" python "$R/check_review.py" --screenshots
~~~
