# 2026-12-31 阶段冻结与交接

研究已暂停。第一至五版保留三轮对照结果，第六版冻结到专项测试计分前。恢复时先查阅[研究目标](GOAL.md)和[实验约定](experiments/binding/PROTOCOL.md)。

## 已有证据

- 前五版共完成 A、B、C 三轮，覆盖 1,002 条不同的新题。各版可用的测试轮次不同，详见[同题比较](../reports/generalization.md)和[局限](../reports/findings.md)。C 组第五版答对 223/272，平均 3.484 毫秒。准确率及泛化均未达到验收目标。
- 第六版在第四版基础上增加参与者与事件绑定。[开发校准](experiments/binding/qualification.json)命中 287/300，不能据此推断独立泛化水平。[代码及配置](experiments/binding/frozen.json)和[专项题](experiments/binding/contrasts.json)均已锁定。32 个情境共 64 对、128 条，尚未计分。
- 冻结时 du-BSS 共 158 项测试通过。原始预测和本机拟合产物留在本地。新环境按[重建与审计](REPRODUCE.md)准备第四版依赖。

## 核对快照

从仓库根目录运行以下命令，无需启动模型。

~~~sh
R=sample/du-BSS/engine-hl/research
python3 -I -S -B "$R/verify_results.py" --portable
.venv/bin/python -B "$R/experiments/binding/seal_binding.py" check
~~~

恢复研究后，下一步是用已锁定的版本和题目执行 `seal_binding.py measure`。按约定比较第四版、去位置对照和第六版的成对正确数、漏拒、误拒及分组置信区间。通过专项门槛后再安排新的广覆盖对照。保留本次冻结记录，避免将已测输入重复计为新题。
