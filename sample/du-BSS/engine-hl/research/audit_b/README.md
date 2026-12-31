# 共享排序的独立测试 B

[第四版学习协议](../experiments/ordering/DESIGN.md) · [第四版程序指纹](../experiments/ordering/sealed.json) · [B 数据指纹](locked-cases.json)

第二版与第四版都在 B 上按固定程序计分。此时 A 已产生汇总成绩，所以后来开发的多类投影与共享排序在 A 上的结果只能作为复测。B 含 298 条、101 个表达族、90 个用户意图。复核对象覆盖 [改述](expression.tsv)、[多条件](composition.tsv)、[多轮](dialogue.tsv)、[反事实](counterfactual.tsv)。其中反事实含 36 对。分组和不确定性沿用 [测试 A](../audit/README.md)。词面新颖度的比较对象另加入 A 和 300 条排序校准题。

B 和 A 都由同一名编程助手在冻结相应候选后写题。去重包括历史数据、开发题、已测新题和新增校准题。两次锁定后没有根据测试表现删题、改标签或选择新的阈值。独立表示与相应程序的调参过程隔离，并不保证出题者视角或规范解释没有偏差。

## 复算

先按 [总入口](../../README.md) 重建本地系数。四个程序应分开运行。默认结果目录是 engine-hl/results/audit-b，已存在的输出不会覆盖。请替换为新的复算名。

~~~sh
HL=sample/du-BSS/engine-hl
PY=.venv/bin/python
B="$HL/research/audit_b"
RUN=replay-b
"$PY" "$B/suite.py"
for version in primary semantic projection ordering; do
  "$PY" "$B/run.py" "$version" --out "$RUN"
done
~~~

如需本机重测 Qwen4，在已安装同一权重的环境运行 Splash，串行预热和请求签名与 A 相同。运行完本机对照再做统计。复现旧 UAT 对照需要本机留存的四组归档结果。

~~~sh
"$PY" "$B/run.py" qwen4 --out "$RUN"
# 如中断，原命令加 --resume 继续。
"$PY" - "$B" "$RUN" replay-a <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import paired
paired.main(paired.RUN.parent / sys.argv[2], paired.RUN.parent / sys.argv[3])
PY
~~~

结果目录的 result.json 包含分组 Top-K、Macro-F1、成对差值与时间。new-paired.csv 逐条列出首选与判断路径。对 4 套程序首选取并集的命中数，以及候选前三名的并集命中数，是事后可达性统计。实际运行时没有参考标签可供挑选正确候选。
