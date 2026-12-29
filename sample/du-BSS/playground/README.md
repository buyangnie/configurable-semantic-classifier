# du-BSS 分类 Playground

在右上角选择 Qwen3.6-27B（默认，`qwen/qwen3.6-27b`）或 Qwen3.5-9B（`qwen/qwen3.5-9b`）。本地版和公开版都通过 OpenRouter 远端调用，关闭推理，输出上限为 8,192 tokens。切换模型会保留输入、清除上次结果，不自动调用。同一页展示 5 个有序候选、选中候选的原始判据、模型调用的提示词和返回内容。支持直接输入或选择示例。

## 在线使用

[打开 Cloudflare 公开演示](https://du-bss-playground.buyangnie.workers.dev/)。输入一条消息或选择 24 条示例之一，点“运行分类”或按回车即可。访客无需登录，也无需提供 API 密钥。页面打开时展示示例标注的预期规则和请求预览。只有提交后才会显示模型排名和实际 token 数。

公开演示的网页与分类接口由同一个 Cloudflare Worker 提供。浏览器只向本站的 `POST /api/classify` 发送单条消息和选中的模型，例如 `{"text":"What's my balance?","model":"qwen/qwen3.5-9b"}`。省略 `model` 时使用 27B。Worker 只接受上面两个型号，使用固定判据向 OpenRouter 请求分类，调用消耗站点所有者的 OpenRouter 额度。额度由所有者在 OpenRouter 的密钥设置中管理，应用没有另外设置每日或每个 IP 的调用限额。

- 请勿输入真实客户资料、访问密钥或其他敏感信息。提交的文本和判据会发往 OpenRouter 及其模型服务商。
- 使用 Cloudflare 的 [Worker Secret](https://developers.cloudflare.com/workers/configuration/secrets/) 保存 `OPENROUTER_API_KEY`。密钥不会写入构建产物或返回浏览器。Worker 不保存输入或输出，响应设置为 `no-store`。模型服务报错时只展示简短提示和状态信息。
- 91 类判据、请求模板和 24 条精选示例均公开可读。服务端独立构造请求，拒绝名单外的模型、自定义提示词、其他字段和跨站浏览器请求。演示接口向公众开放，来源检查无法阻止脚本提交分类请求。

## 本地启动

本地版提供全部 486 条单轮 UAT 和 68 条单轮 Checks。

从仓库根目录执行，使用 Python 3.11+，运行时仅依赖标准库和仓库源码。

```bash
python3 sample/du-BSS/playground --ask-key
```

在终端按提示输入 OpenRouter API Key，输入不会回显。已有 `OPENROUTER_API_KEY` 环境变量时可省略 `--ask-key`。浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)，按 Ctrl+C 停止服务。可用 `--port` 指定其他端口。

默认启动、刷新和加载用例不发起模型请求。加 `--demo` 可在启动时对内置的余额查询 S46 做一次真实分类，所有新页面初始显示该次结果，服务退出后丢弃。启动示例和手动提交都按 OpenRouter 实际用量计费。

## 操作

1. 输入一条消息，或点“加载用例”按编号、原文、意图名称或编码搜索。选取样本只会填入输入框。编辑后自动清除旧的预测和预期标签。
2. 点“运行分类”或按回车提交。使用测试用例时，页面标明首选是否命中或预期标签所在名次。输入仅作为一条用户消息发送，不拼接历史。预期标签和用例编号均不发送。
3. 点击任意候选，查看中文含义、分类编码、模型使用的名称、定义及已配置的纳入、排除、示例。点“JSON”查看实际规则对象。点“定位提示词”跳转到系统消息内相应的候选。查看与切换规则不会再次调用模型。
4. “提示词”和“模型输出”可分别切换为完整请求 JSON、完整响应 JSON。展开后支持搜索和复制。提示词 token 数取自选中那次响应的 `usage.prompt_tokens`，包含整条请求的消息开销。输出 token 数含服务商计入的推理用量。未计量时显示“用量未返回”。
5. 若发生重试，可切换调用记录，检查各次原文、错误、HTTP 状态、耗时和用量。“详情”同时显示多次尝试的累计消耗。

## 固定 Top 5

[Playground 服务](backend/service.py) 复用 [LLMClassifier](../engine-llm/src/dubss_llm/classifier.py) 和[D 版的 91 个业务判据](../engine-llm/config/rules-direct.json)。仅在内存中将排序指令 G7 改为先选首选、再补四个不同备选，使用 `rank_limit=5` 和 `require_full_ranking=true`。JSON Schema 限制名称枚举、数组长度及唯一性。在线版由 Worker 校验，本地版由 Python 服务校验。显示的是模型实际给出的五项，未生成概率。

首轮输出格式不合格时最多重试一次，重试仍要求五项，可能产生第二次调用费用。在线版遇到模型服务鉴权、额度、限流或网络错误会直接提示。两次都失败时展示错误及调用记录，不补造候选。[五模型评测](../reports/model-comparison.md)的首轮允许 1 到 10 个候选，成绩不能当作固定五项的验证结果。

## 本地服务的数据边界

服务仅绑定 IPv4 回环地址。访问密钥由 Python 服务读取，不传给网页，不在请求详情中返回鉴权头。只有手动提交或显式启用的演示会将单条输入和分类判据发送至 OpenRouter。普通评测仍不采集请求或响应正文。页面会展示本次模型调用的原文，复制或分享前请检查敏感信息。不要将本地端口公开转发。

## Cloudflare 构建和部署

[构建器](cloudflare/build.py)从本地引擎生成请求和重试模板，按编号筛选示例。它将网页资源放入 `public/`，把[分类接口](cloudflare/worker.mjs)和 [Wrangler 配置](cloudflare/wrangler.toml)放在公开目录之外。更新前请检查示例原文和规则是否适合公开。仅构建和测试无需 OpenRouter 密钥。

在仓库根目录使用 Python 3.11+ 和 Node.js 24 执行以下命令。

```bash
output=$(mktemp -d)
python3 sample/du-BSS/playground/cloudflare/build.py "$output"
node sample/du-BSS/playground/tests/worker_check.mjs "$output"
(cd "$output" && npx --yes wrangler@4.177.0 deploy --dry-run)
```

部署到自己的 Cloudflare 账户前先登录 Wrangler，并确认目标 Worker 名称。以下命令同时发布网页和接口。

```bash
(cd "$output" && npx --yes wrangler@4.177.0 deploy)
```

首次部署或轮换密钥时，在终端交互输入密钥。常规更新会沿用已有 Secret。未配置密钥时网页仍可预览，分类接口返回 HTTP 503。

```bash
(cd "$output" && npx --yes wrangler@4.177.0 secret put OPENROUTER_API_KEY)
```

## 发布与回退

本次由单模型 Qwen3.6-27B（原判据、low、2,048 tokens）迁移至双模型（D 版、none、8,192 tokens）。下拉框只切换模型，不切换规则。公网验收使用同一余额查询，确认两款模型都返回 5 个不同候选、首选正确，并能逐项查看判据和实际调用。9B 用了 2 次请求，27B 用了 1 次。本次只核对交互和该条首选，未独立标注第 2 至 5 名，不能由此估计固定五项的准确率。

需要回退时，在 Cloudflare 的 `du-bss-playground` 部署历史中确认目标版本。原单模型源码为 `f87a242`，可从该提交独立构建并重新部署，保留服务端 Secret。回退后应重新检查模型、请求模板与公开访问。

## 离线检查

```bash
.venv/bin/python -m pytest sample/du-BSS/playground/tests -q

# 可选浏览器验收，使用本地模拟响应，无需真实密钥
uv run --no-project --with playwright python -m playwright install chromium
PYTHONPATH=src uv run --no-project --with playwright --with pytest python -m pytest \
  sample/du-BSS/playground/tests/{browser_check,cloudflare_browser_check}.py -q
```
