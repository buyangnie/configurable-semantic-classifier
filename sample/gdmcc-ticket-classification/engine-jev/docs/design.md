# engine-jev 设计方案

## 目标与边界

`engine-jev` 验证通用分类模块（`semantic_classifier`）在多类别中文工单分类上的表现：243 个二级分类平铺竞争，一级分类由二级映射带出。模型固定走本地 Ollama `d3:4b` 的 `POST /v1/systemone`，不训练权重，不调用外部服务。

核心包只负责：规则校验、`global_rules` 编译进 `instructions`、选项判据编译、本地输出编码映射、概率分布校验、分数排序和 `request`/`rank`/`Classifier(Mapping)`。候选粗筛、子集裁剪、强制兜底候选、缓存、断点续跑和两阶段流程编排全部放在本包内，核心包不需要理解 pipeline 概念。

## 与通用模块接口的对应

- `config/rules.json` 直接采用核心规则 schema（含本模块扩展的 `intent.global_rules` 与顶层 `label_meta`）。运行时通过 `semantic_classifier.config.load_rules(path)` 读入 dict；之后所有 Stage 1 / Stage 2 规则视图都是该 dict 在内存中的投影，不落地生成中间规则文件，也不读 YAML。
- Stage 1 规则：`intent.options` 每项保留 `id`、`name`、`definition`（以及 `stage1_fields` 显式指定的可选字段），`instructions` 与 `global_rules` 与完整规则一致。构建一次 `Classifier` 实例复用于全部样本。
- Stage 2 规则：对当次候选编码集合从原 `options` 筛选完整选项对象（深拷贝；默认按 `rules.json` 声明相对顺序排列，传 `--stage2-preserve-order` 时按候选传入顺序排列；判据字段默认完整四件套，可由 `stage2_fields` 裁剪），生成内存 dict 传给新的 `Classifier`。候选编码全部来自 `intent` 输出码，满足核心校验。
- 不配置 `priority` 问题（工单没有 du-BSS 的语言/紧急并行优先分流需求），最终分数即主问题各编码概率 `M(c)`。

## 本地请求体约束（源码级核实，Ollama v0.40.25）

- **上下文与请求字节上限是两回事**：模型参数 `num_ctx=262144`（256K tokens，`/api/ps` 返回 `context_length=262144`）。限制单次平铺的是服务端 HTTP 层字节检查。
- `server/routes.go` 的 `SystemOneHandler` 在加载/调度模型前执行两道检查：
  1. `http.MaxBytesReader` 限制整个 HTTP body 不超过 `32<<20`（32 MiB）；
  2. 将去掉 `images` 的请求用 `SetEscapeHTML(false)` 紧凑序列化后计算 `textSize`，除 `kev`、`d1` renderer（上限 `1<<20`）外，`textSize` 不得超过 **`64<<10` = 65,536 B（64 KiB）**。`d3` renderer 属于后者。超限返回 HTTP 413 `text and schema must not exceed 64 KiB`，1～15 ms 内完成（不进入模型推理）。源码注释标明这是尚未改为按 token 上限检查前的临时字节限制。
- 按 Go 紧凑 JSON 口径实测（含 23 条带示例 `global_rules`）：
  - Stage 1 `definition`：固定 35,004 B，train 最大工单 39,517 B；
  - Stage 1 `definition + include`：固定 56,067 B，train 最大工单 `textSize` 60,599 B（客户端 Python 默认带空格 `len(body)` 最大 61,095 B，train 9153 条 0 超 64 KiB）；
  - 243 类完整四件套：固定 123,305 B，最大工单 127,818 B，单次平铺必触发 413，只能分片发多个 HTTP 请求（同一请求里放多个 question 仍按整个请求的 `textSize` 计总量，不能绕过）。
- `d3` 打分机制（`decision/d3.go` `encodeD3` / `encodeIndependentQwen`）：`questions` 里每个 question 独立作为一个完整 prompt 行送入骨干打分；同一 question 内所有选项共享上下文并做一次 softmax。因此分片成多个 HTTP 请求后，各片概率是片内归一化分布，跨片不宜直接比较概率绝对值（宜用片内 Top-M 名次并集）。
- 客户端配置：`config/models.json` 保持 `max_request_bytes: 60000`（保证历史 run 的 `--resume` manifest 不变）；`config/models-s1inc.json` 为 `64500`（供 `definition,include` 粗筛使用）。`max_request_bytes` 不进入 `stage1_signature`。

## 两阶段误差传递与缓存复用

粗筛短名单召回是精排正确率的上界，但强制把 fallback（`others`）加入候选也引入了额外混淆源。因此同时统计：

- `stage1_k_recall`：不含强制兜底的纯 Top-K 召回；
- `candidate_recall`：Stage 2 实际看到的候选集对真值的覆盖率（精排理论上限）；
- `pairwise.stage2_fixed` 与 `stage2_broke`：Stage 2 相对 Stage 1 的净改动方向。

Stage 1 结果以完整 243 类概率落盘缓存，缓存元数据绑定 `stage1_signature` 与数据集文件 SHA-256。`run --stage1-cache` 复用缓存时只调用 `rerank`，用于在不同 K 值、Stage 2 判据或 Stage 2 杠杆间做严格配对实验。`run.json` 中的 `stage1_cache` 字段记录是否复用了缓存；复用时日志里的 `stage1_ms` 是缓存建立时的实测耗时，不是本次调用耗时。

Stage 2 有三个可选杠杆（不改变 `stage1_signature`，可直接复用同一 S1 缓存配对验证）：

- `--fallback-max-rank M`：仅当兜底类 S1 名次 ≤ M 时才追加兜底候选（M=K 时等价于候选池严格等于 Top-K，不再强塞池外 `others`）。
- `--stage2-preserve-order`：按 S1 概率降序呈现 Stage 2 候选，替代默认按 `rules.json` 声明顺序排列。
- `--stage2-instructions TEXT|@FILE`：覆盖 Stage 2 的 `intent.instructions`（`global_rules` 仍由核心包拼接保留），用于试验聚焦精排裁决纪律的指令。
- `--stage2-fields LIST`：限定 Stage 2 选项带哪些判据字段（逗号分隔，必须含 `definition`；默认四件套全带）。例如 `definition,include,exclude` 去掉 `samples` 例句。

四者默认全部关闭，仅在非默认时写入 `run.json` manifest，保证旧目录 `--resume` 指纹兼容（均有 `tests/test_cli_metrics.py` 单测覆盖）。

此外提供可选的**分组锦标赛精排（Bracket Rerank）**：`--bracket-groups G --bracket-advance A`。启用时 `candidate_k` 表示宽短名单长度 K_broad，Stage 1 先取 Top-K_broad 短名单，按 S1 分数顺序均匀切成 G 个连续小组（每组 ≥2 个候选），分别调用一次 `Classifier`（完整判据或 `stage2_fields` 指定字段），每组按分数取前 A 名进入决赛；决赛候选按原 S1 名次排序去重并按兜底规则补充后，再调用一次 `Classifier` 得出最终结果。`PlanBResult.shortlist` 记录宽短名单（`stage1_k_recall` 对应宽短名单查全率），`candidates` 与 `stage2_scores` 对应最终决赛池（`candidate_recall` 对应决赛池覆盖率），`stage2_ms` 为所有组内与决赛调用耗时之和。锦标赛模式要求每次打分池较小而宽短名单召回更高；默认 `bracket_groups=None` 时行为与标准 Plan B 完全一致。

## 调优实证结论（为什么最终冻结 K=8 + 默认 full rules）

在 160 自然随机调参集的同 ID 严格配对中，候选池扩大时虽然短名单查全率上升，但精排**条件命中率**（真值在候选池内时选对的比例）随池子变大显著衰减：平均池 5.9→条件命中 73.2%；池 8.9（K=8）→71.0%；池 16.8（K=16）→67.8%；池 32.6（K=32）→63.3%。召回率与条件命中率的乘积（最终 Top-1）峰值位于 K=6～8 区间，同时 Top-5/Top-10 随池缩小而损失，故最终冻结 K=8。S1/S2 分数后处理融合、高置信门控在 1008 大样本上亦均无正净收益（详见 `docs/final-tuning-report.md`）。

## 正式报告产物

- 每个 run 目录经 `report` 或 `run` 结束自动生成 `summary.json`、`per_category.csv`（UTF-8 BOM，全 243 行）与 `per_category.md`（support>0 行）。
- `src/engine_jev/report_doc.py` + `scripts/build_official_report.py` 离线重算并生成正式验收 Markdown 报告：正文嵌入头部专区、`categories_ge_90_by_min_support` 五档统计、`others` 切片、Top 混淆以及**全部 243 行**逐类 Top-1/5/10 表，只评二级分类。

## 隐私与可复现

- 模型请求文本只含 `工单标题` 与 `工单描述`；`label`、`metadata` 不进入请求。
- 预测日志不存工单原文；`errors.jsonl` 只存错误描述，但服务端错误消息已在核心 `client.py` 做了去正文处理。
- 日志和缓存默认写到仓库根 `.gitignore` 忽略的 `results/` 目录下（本样例中的 `sample/gdmcc-ticket-classification/results/`）。
