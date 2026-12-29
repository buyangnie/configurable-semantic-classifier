"""Render paired scores and operational measurements, omitting all input text."""

import csv

from .metrics import KS, overlapping_runs
from .records import OPENROUTER_PROFILES, dataset, labels

NAMES = {
    "d3": "d3",
    "jev": "JEV",
    "qwen4-base": "Qwen4 基线",
    "qwen4": "Qwen4 专用判据",
    "qwen36": "Qwen3.6-27B（OpenRouter）",
    "qwen35": "Qwen3.5-9B（无推理）",
    "qwen36-none": "Qwen3.6-27B（无推理）",
    "qwen35-tuned": "Qwen3.5-9B（无推理 · 新判据）",
    "qwen36-tuned": "Qwen3.6-27B（无推理 · 新判据）",
}
DEFAULT_INTERFACES = {
    "d3": ("本地", "Ollama · System One"),
    "jev": ("远端", "TypeSafe · System One"),
    "qwen4": ("本地", "Splash · Chat Completions"),
    **{m: ("远端", "OpenRouter · Chat Completions") for m in OPENROUTER_PROFILES},
}
SLICES = {
    "single": "单轮",
    "multi": "多轮",
    "development": "本轮开发组",
    "reserved": "本轮验证组",
    "business": "业务（SI 编码）",
    "BOT_REFUSAL": "拒答",
    "BOT_EMERGENCY": "紧急求助与危机",
    "BOT_LANGUAGE": "语言拦截",
    "BOT_SENSITIVE": "敏感凭据",
    "BOT_ANTIPHISHING": "诈骗咨询",
}


def fmt(value, digits=1):
    return "—" if value is None else f"{value:,.{digits}f}"


def hit(n, total):
    return f"{n}/{total}（{n / total:.2%}）"


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v).replace("|", "\\|") for v in values) + " |"

    return "\n".join(
        [
            line(headers),
            line(["---", *(["---:"] * (len(headers) - 1))]),
            *[line(row) for row in rows],
        ]
    )


def metrics_table(scores):
    return table(
        ["配置", *(f"Top-{k}" for k in KS), "Macro-F1", "未成功"],
        [
            [
                NAMES[m],
                *(hit(s["hits"][k], s["total"]) for k in KS),
                f"{s['macro_f1']:.2%}",
                s["missing"],
            ]
            for m, s in scores.items()
        ],
    )


def model_details(report, selected):
    rows = []
    remote = False
    quantized = False
    for model in selected:
        requested = report["uat"]["runs"][model]["requested"]
        returned = sorted(
            {
                name
                for split in report.values()
                for name in split["models"][model]["resources"]["models"]
            }
        )
        identifier = "、".join(f"`{name}`" for name in returned) or "未返回"
        if returned != [requested]:
            identifier += f"（请求 `{requested}`）"
        profile = "qwen4" if model == "qwen4-base" else model
        location, interface = DEFAULT_INTERFACES[profile]
        rows.append([NAMES[model], identifier, location, interface])
        remote |= location == "远端"
        quantized |= any(name.endswith("-GGUF:UD-Q4_K_XL") for name in returned)
    yield "## 模型与调用接口"
    yield table(["配置", "完整模型标识（实测返回）", "部署方式", "调用接口"], rows)
    yield (
        "模型标识来自 UAT 和 Checks 的响应。部署方式和接口按项目预设列出，"
        "使用 `--models` 指定其他服务时以评测时的连接配置为准。"
    )
    if any(m in OPENROUTER_PROFILES and m != "qwen36" for m in selected):
        yield (
            "无推理配置向 OpenRouter 发送 `reasoning.effort=none`，输出上限为 8,192 tokens。"
            "首轮允许返回 1 至 10 个候选，重试时只请求首选。"
        )
    if "qwen36" in selected and any(m in selected for m in ("qwen36-none", "qwen36-tuned")):
        yield "Qwen3.6-27B（OpenRouter）为原始对照，推理档位为 `low`，输出上限为 2,048 tokens。"
    if quantized:
        yield "本地 Qwen4 使用 GGUF 量化版本 `UD-Q4_K_XL`。"
    if remote:
        yield "远端接口的 HTTP 往返耗时包含网络传输和服务端排队时间，无法单独衡量模型推理速度。"


def sections(scores):
    first = next(iter(scores.values()))
    yield metrics_table(scores)
    yield f"本批参考标签覆盖 91 个编码中的 {first['classes']} 个。Macro-F1 只对这些有样本的编码等权平均。"
    if any(s["missing"] for s in scores.values()):
        yield "### 有效返回与首选错误"
        yield table(
            [
                "配置",
                "首次即有效",
                "后续转有效",
                "最终无有效结果",
                "有效但首选错误",
                "仅有效结果的 Top-1",
            ],
            [
                [
                    NAMES[m],
                    initial,
                    valid - initial,
                    s["missing"],
                    valid - s["hits"][1],
                    hit(s["hits"][1], valid) if valid else "—",
                ]
                for m, s in scores.items()
                for valid in [s["total"] - s["missing"]]
                for initial in [s["resources"]["first_call_successes"]]
            ],
        )
        yield (
            "首选错误只统计已返回有效候选的输入。最后一列排除了无有效结果的输入，"
            "只用于区分返回失败和选错意图。横向比较使用全量 Top-1。"
        )
    yield "### 分组 Top-1"
    yield table(
        ["分组", *[NAMES[m] for m in scores]],
        [
            [name, *[hit(s["slices"][k]["hits"][1], s["slices"][k]["n"]) for s in scores.values()]]
            for k, name in SLICES.items()
            if k in first["slices"]
        ],
    )
    if "BOT_REFUSAL" in first["slices"]:
        yield "### 拒答边界"
        for m, s in scores.items():
            missing = s["slices"]["BOT_REFUSAL"]["missing"]
            if missing:
                yield f"{NAMES[m]} 的漏拒答中有 {missing} 条未返回有效分类，其余才是被分到其他意图的样本。"
        yield table(
            ["配置", "漏拒答", "其他意图被拒答", "拒答精确率", "拒答召回率"],
            [
                [
                    NAMES[m],
                    guard["missed"],
                    guard["false_positives"],
                    f"{guard['precision']:.2%}" if guard["precision"] is not None else "—",
                    f"{guard['recall']:.2%}",
                ]
                for m, s in scores.items()
                for guard in [s["per_label"]["BOT_REFUSAL"]]
            ],
        )
    main = [
        [NAMES[m], *(hit(s["main_only"][k], s["total"]) for k in KS)]
        for m, s in scores.items()
        if "main_only" in s
    ]
    if main:
        yield "### System One 主问题单独计分"
        yield "同一响应合并分流概率前的主问题排名。"
        yield table(["配置", *(f"Top-{k}" for k in KS)], main)
    yield "### 调用与耗时"
    usage = {m: s["resources"] for m, s in scores.items()}
    yield table(
        ["配置", "请求数", "失败请求", "重试样本", "均值 ms", "P50", "P95", "P99", "条/秒"],
        [
            [
                NAMES[m],
                r["requests"],
                r["failed_calls"],
                r["retried_cases"],
                *(fmt(r["latency"][p + "_ms"]) for p in ("mean", "p50", "p95", "p99")),
                fmt(r["throughput"], 2),
            ]
            for m, r in usage.items()
        ],
    )
    yield table(
        ["配置", "批次墙钟秒", "HTTP 累计秒", "成功请求均值 ms", "串行 HTTP 条/秒"],
        [
            [
                NAMES[m],
                fmt(r["wall_s"]),
                fmt(r["latency"]["total_ms"] / 1000),
                fmt(r["success_latency"]["mean_ms"]),
                fmt(r["serial_http_rate"], 2),
            ]
            for m, r in usage.items()
        ],
    )
    yield (
        "上表成功请求均值仅计最终有效的请求。串行 HTTP 速率为成功样本数除以所有尝试的 HTTP 累计秒数，"
        "不含请求外的停顿。前表条/秒按墙钟计算，包含运行期间的系统暂停。"
    )
    yield table(
        ["配置", "输入/次", "输出/次", "输入/条", "输出/条", "平均候选数¹", "给满 10 项"],
        [
            [
                NAMES[m],
                *(
                    fmt(r[key][unit])
                    for unit in ("per_call", "per_case")
                    for key in ("input_tokens", "output_tokens")
                ),
                fmt(r["mean_rank_length"], 2),
                r["ten_candidates"],
            ]
            for m, r in usage.items()
        ],
    )
    yield (
        "¹ 评测最多保留 10 个候选。LLM 返回不足 10 个时按实际列表计分。"
        "每次用量仅对有计量的请求求平均。各服务 token 计数方式不同，存在缺测时不估算整条用量，记作 —。"
    )

    routers = [m for m in usage if m in OPENROUTER_PROFILES]
    if routers:
        yield "### 实际候选覆盖率"
        yield "按全体样本数计算，表示最终返回的候选数量。命中率仍按真实意图是否进入对应排名计算。"
        yield table(
            ["配置", "只有 1 个", "至少 3 个", "至少 5 个", "给满 10 个"],
            [
                [
                    NAMES[m],
                    hit(r["single_candidate"], scores[m]["total"]),
                    *(hit(r["candidate_coverage"][k], scores[m]["total"]) for k in (3, 5, 10)),
                ]
                for m, r in usage.items()
            ],
        )
        yield "### OpenRouter 路由和计费"
        yield "以下按单次请求和实际服务商统计，包含重试。各家处理的样本不同，仅用于说明路由构成。"
    for model in routers:
        router = usage[model]
        if len(routers) > 1:
            yield f"#### {NAMES[model]}"
        yield table(
            ["服务商", "请求数", "失败请求", "P50 ms", "P95 ms", "已记录费用（credits）"],
            [
                [
                    name,
                    v["count"],
                    v["failed_calls"],
                    fmt(v["p50_ms"]),
                    fmt(v["p95_ms"]),
                    fmt(v["recorded_cost"], 6),
                ]
                for name, v in sorted(
                    router["provider_stats"].items(), key=lambda item: -item[1]["count"]
                )
            ],
        )
        unknown = router["requests"] - sum(router["providers"].values())
        if unknown:
            yield f"另有 {unknown} 次请求未返回服务商名称。"
        cost = fmt(router["recorded_cost"], 6)
        samples = router["cost_samples"]
        yield (
            f"共 {router['requests']} 次评测请求，其中 {samples} 次返回费用。"
            f"已报告的费用合计 {cost} credits，未计入预热或未返回用量的请求。"
            + reasoning_note(router)
        )
        if router["finish_reasons"]:
            counts = "、".join(
                f"`{reason}` {n} 次" for reason, n in sorted(router["finish_reasons"].items())
            )
            yield f"接口回传的结束原因包括 {counts}。正常结束的响应仍须通过候选名称和去重校验。"


def reasoning_note(router):
    data = router["reasoning_tokens"]
    if not data["measured"]:
        return "接口未返回推理 token 数。"
    if data["max"] == 0:
        return f"其中 {data['measured']}/{router['requests']} 次请求回传了推理 token 数，均为 0。"
    inconsistent = router["inconsistent_reasoning_counts"]
    note = f"有计量的请求平均使用 {fmt(data['per_call'])} 个推理 tokens，"
    if inconsistent:
        return (
            note + f"其中有 {inconsistent} 次请求报告的推理 token 数超过输出总数。"
            "两项均保留接口原值，不相加，也不据此推算费用。"
        )
    return note + "已包含在输出用量中。"


def examples_csv(dest, split, data):
    cases = dataset(split, next(iter(data["runs"].values()))["limit"])
    scores, choices = data["models"], data["choices"]
    with (dest / f"{split}-paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "expected", *scores, "correct_configurations"])
        for c in cases:
            writer.writerow(
                [
                    c.id,
                    c.expected,
                    *(v[c.id] for v in choices.values()),
                    sum(v[c.id] == c.expected for v in choices.values()),
                ]
            )
    with (dest / f"{split}-per-label.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        fields = [
            "support",
            "correct",
            "predicted",
            "missed",
            "false_positives",
            "precision",
            "recall",
            "f1",
        ]
        writer.writerow(["code", "model", *fields])
        for code in labels():
            for name, s in scores.items():
                entry = s["per_label"].get(
                    code,
                    {"support": 0, "correct": 0, "predicted": 0, "missed": 0, "false_positives": 0},
                )
                writer.writerow([code, name, *(entry.get(key) for key in fields)])


def write_reports(dest, report):
    models = report["uat"]["models"]
    windows = {
        f"{m}/{split}": stats["resources"]["windows_ns"]
        for split, group in report.items()
        for m, stats in group["models"].items()
    }
    parallel = overlapping_runs(windows)
    for split, data in report.items():
        examples_csv(dest, split, data)
    for model in [None, *models]:
        title = NAMES[model] + " 评测" if model else "模型对比"
        body = [f"# du-BSS 91 类意图分类 · {title}"]
        selected = [model] if model else list(models)
        body.extend(model_details(report, selected))
        if not model:
            if parallel:
                pairs = "、".join(f"{a} 与 {b}" for a, b in parallel)
                body.append(f"计时区间重叠的批次包括 {pairs}。比较延迟时需考虑并发影响。")
            else:
                body.append("按请求时间戳复核，所列各批次的计时区间均无重叠。")
        if all(run.get("warmup") for run in report["uat"]["runs"].values()):
            body.append("每个数据集在首个待处理样本前独立预热。预热不计入命中率、请求数或时延。")
        for split, data in report.items():
            body.append("## " + ("UAT" if split == "uat" else "Checks"))
            scores = {m: data["models"][m] for m in selected}
            runs = data["runs"]
            body.append(
                f"并发数为 {runs[selected[0]]['concurrency']}。所有 Top-K 以本批完整样本数为分母，失败计为未命中。"
            )
            body.extend(sections(scores))
            if not model and data["overlap"]:
                common = data["overlap"]
                count = {3: "三", 4: "四", 5: "五"}[len(common["only_correct"])]
                body.append(f"### {count}模型错例分布")
                middle = "".join(
                    f"恰有{n}种模型命中 {common[k]} 条。"
                    for k, n in (("two_correct", "两"), ("three_correct", "三"))
                    if k in common
                )
                note = "Qwen4 只统计专用判据配置。" if "qwen4" in models else ""
                if any(m.endswith("-tuned") for m in models):
                    note += "同一型号优先计入无推理的新判据配置，其他配置保留在逐对比较中。"
                elif "qwen36-none" in models and "qwen36" in models:
                    note += "本节 Qwen3.6-27B 只计无推理配置。原配置仍列入逐对比较。"
                body.append(
                    f"{count}者均正确 {common['all_correct']} 条，均未命中 {common['all_wrong']} 条。"
                    f"{middle}{note}"
                )
                body.append(
                    table(
                        ["模型", "仅该模型正确", "仅该模型未命中"],
                        [
                            [NAMES[m], n, common["only_wrong"][m]]
                            for m, n in common["only_correct"].items()
                        ],
                    )
                )
            if not model and data["pairs"]:
                body.append("### 同一输入的首选变化")
                body.append(
                    table(
                        ["前者 → 后者", "均正确", "改对", "改错", "均未命中", "净增"],
                        [
                            [
                                f"{NAMES[a]} → {NAMES[b]}",
                                v["both"],
                                v["gained"],
                                v["lost"],
                                v["neither"],
                                v["gained"] - v["lost"],
                            ]
                            for pair, v in data["pairs"].items()
                            for a, b in [pair.split("/")]
                        ],
                    )
                )
            body.append(
                table(
                    ["配置", "响应模型", "请求签名前 12 位"],
                    [
                        [
                            NAMES[m],
                            ", ".join(scores[m]["resources"]["models"]) or "未返回",
                            runs[m]["request"][:12],
                        ]
                        for m in selected
                    ],
                )
            )
        body.append("## 复核说明")
        body.append(
            "UAT 曾用于历史规则设计。本轮按首条输入分组，开发组用于分析，验证组留作复核。Checks 单独计分。"
            "每条耗时为所有尝试的 HTTP 往返总和，吞吐按实际批次墙钟计算。"
        )
        filename = f"{model}-evaluation.md" if model else "model-comparison.md"
        (dest / filename).write_text("\n\n".join(body) + "\n", encoding="utf-8")
