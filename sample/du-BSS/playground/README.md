# du-BSS 分类 Playground

单轮测试一个意图，固定通过 OpenRouter 远端调用 Qwen3.6-27B（`qwen/qwen3.6-27b`）。同一页展示 5 个有序候选、选中候选的原始判据、模型调用的提示词和返回内容。支持直接输入或选择示例。

## 在线使用

[打开 GitHub Pages 演示](https://buyangnie.github.io/configurable-semantic-classifier/)。无需登录就能查看 24 条精选单轮用例、预期分类规则和完整请求。预期分类来自样本标注。运行后才显示模型实际返回的排名和 token 数。

1. 点“连接 OpenRouter”，在 [OpenRouter 官方授权页](https://openrouter.ai/docs/guides/overview/auth/oauth)使用自己的账户授权。页面建议将额度限制为 1 美元、有效期设为 1 小时，访客可以调整。
2. 返回后检查输入，点“运行分类”或按回车。浏览器会将这一条消息和判据直接发给 OpenRouter，模型费用从访客的账户扣除。授权本身不会触发分类。请勿输入真实客户资料、访问密钥或其他敏感信息。
3. 点“断开”或刷新页面会清除页面内存中的密钥。要提前撤销已签发的密钥，请到 [OpenRouter 密钥管理](https://openrouter.ai/settings/keys) 操作。

授权跳转期间，当前标签页的 `sessionStorage` 临时保存校验参数以及用例编号或输入草稿，回到页面后清除。访客密钥仅在页面内存中使用。站点没有接收访客请求的应用服务器。浏览器直接与 OpenRouter 通信，完整的 91 类判据、请求模板和这 24 条示例公开可读。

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

[Playground 服务](backend/service.py) 复用 [LLMClassifier](../engine-llm/src/dubss_llm/classifier.py) 和全部 [91 个业务判据](../engine-llm/config/rules.json)。仅在内存中将排序指令 G7 改为先选首选、再补四个不同备选，使用 `rank_limit=5` 和 `require_full_ranking=true`。JSON Schema 限制名称枚举、数组长度及唯一性，客户端再按同一要求验证。显示的是模型实际给出的五项，未生成概率。

首轮输出格式不合格时最多重试一次，重试仍要求五项，可能产生第二次调用费用。在线版遇到授权、余额、限流或网络错误会直接提示。两次都失败时展示错误及调用记录，不补造候选。原[四模型评测](../reports/model-comparison.md)沿用当时的可变长度规则，其成绩不能当作固定五项的验证结果。

## 本地服务的数据边界

服务仅绑定 IPv4 回环地址。访问密钥由 Python 服务读取，不传给网页，不在请求详情中返回鉴权头。只有手动提交或显式启用的演示会将单条输入和分类判据发送至 OpenRouter。普通评测仍不采集请求或响应正文。页面会展示本次模型调用的原文，复制或分享前请检查敏感信息。不要将本地端口公开转发。

## 静态站点构建

在仓库根目录执行以下命令，无需任何 API 密钥。构建器只向空目录写入文件。

```bash
output=$(mktemp -d)
python3 sample/du-BSS/playground/pages/build.py "$output"
python3 -m http.server 8796 --bind 127.0.0.1 --directory "$output"
```

打开 [本机静态预览](http://127.0.0.1:8796/)。[构建器](pages/build.py)从本地引擎生成请求与重试模板，按编号筛选公开示例。[浏览器端适配](pages/pages.js)负责授权、调用与校验。更新前检查示例原文、判据和请求模板是否适合公开。GitHub Pages 的发布源为独立的 `gh-pages` 分支根目录，仅发布构建生成的 `.nojekyll`、`index.html`、`mark.svg`、`style.css`、`app.js`、`pages.js` 和 `catalog.json`。修改本地源码后需重新构建并更新发布分支。

## 离线检查

```bash
.venv/bin/python -m pytest sample/du-BSS/playground/tests -q

# 可选浏览器验收，使用本地模拟模型，无需真实密钥
uv run --no-project --with playwright python -m playwright install chromium
PYTHONPATH=src uv run --no-project --with playwright --with pytest python -m pytest \
  sample/du-BSS/playground/tests/{browser_check,pages_browser_check}.py -q
```
