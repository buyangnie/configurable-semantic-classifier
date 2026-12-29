# du-BSS 决策模型

[主规则](config/rules.json)按[业务表](../data/intents.csv)的 91 个有效编码排序。两种服务复用同一个 [DuBSSClassifier](src/dubss_systemone/classifier.py)，默认 `ollama` 使用本机 d3，`typesafe` 使用远端 JEV。配置见 [models.json](config/models.json)。

在仓库根目录使用已安装通用包的 Python 环境。以下例子只构造请求，不发给模型。

```bash
PYTHONPATH=sample/du-BSS:sample/du-BSS/engine-systemone/src .venv/bin/python - <<'PY'
from dubss_systemone import DuBSSClassifier
engine = DuBSSClassifier(provider="ollama")
request = engine.request("And minutes?", history=["My data balance?"])
print(request["state"], list(request["questions"]), len(engine.labels))
PY
```

改用 `engine.classify(..., top_k=3)` 发起推理。使用 JEV 时将 provider 设为 `typesafe` 并在环境中设置 `TYPESAFE_API_KEY`。用户输入和判据会发送到 TypeSafe。默认请求包含主问题、[授权检查](config/policy.json)和[语言及紧急分流](config/priority.json)。传 `policy_rules=None` 可关闭授权检查，同时传 `priority_rules=None` 则只保留主问题。

参见[概率合并方法](docs/design.md)、[分类口径和历史结果](../README.md#分类口径)及[评测入口](../README.md#统一评测与复算)。
