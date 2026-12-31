"""Regenerate a readable report from the three independent paired runs."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"


def read(name):
    return json.loads((OUT / name).read_text())


def interval(lo_hi):
    if not lo_hi:
        return "未估"
    return " 至 ".join(f"{x:+.2f}" for x in lo_hi)


def metrics(row):
    h = row["hits"]
    n = row["total"]
    return f"{h['1']}/{n}（{h['1'] / n:.2%}） | {row['macro_f1']:.2%} | {h['3'] / n:.2%} | {h['5'] / n:.2%} | {h['10'] / n:.2%}"


def generate():
    a, b, c = [read("audit-" + k + ".json") for k in "abc"]
    p = read("projection.json")
    report = []
    push = report.append
    title = {
        "primary": "① 规则与检索",
        "semantic": "② 语义组合",
        "projection": "③ 多类投影",
        "ordering": "④ 共享排序",
        "scope": "⑤ 作用域",
        "qwen4": "本机 Qwen4",
    }
    series = [
        ("A", a["fresh"], "semantic", a["fresh"]["subsets"]["all"]["paired"]["qwen4"]),
        ("B", b["new"], "ordering", b["new"]["subsets"]["all"]["paired"]["ordering-qwen4"]),
        ("C", c["new"], "scope", c["new"]["subsets"]["all"]["paired"]["qwen4"]),
    ]
    latest = series[-1][1]["subsets"]["all"]
    me = latest["metrics"]["scope"]
    them = latest["metrics"]["qwen4"]
    t = latest["time"]["scope"]
    tq = latest["time"]["qwen4"]
    push("# du-BSS 启发式学习实验结果\n")
    push(
        f"**速度达到最低目标，Top-1、Macro-F1 和泛化未达标。** 末轮独立测试 C 上，第五版答对 {me['hits']['1']}/{me['total']}，Top-1 为 {me['top1']:.2%}，Macro-F1 为 {me['macro_f1']:.2%}。同机 Qwen4 答对 {them['hits']['1']}/{them['total']}，两项分别为 {them['top1']:.2%} 和 {them['macro_f1']:.2%}。HL 平均 {t['mean_ms']:.3f} 毫秒，约为本机 Qwen4 的 1/{tq['mean_ms'] / t['mean_ms']:.0f}。HL 在线调用模型 0 次。\n"
    )
    push(
        "当前更适合用作候选生成和可审计的局部判断。若产品要求直接自动决定全部 91 类，不建议替换现有 LLM。特别是越权请求存在漏拒，安全类不能以整套平均分代替验收。\n"
    )
    push(
        "[逐例交互复核](review.html) · [研究纲领](../research/GOAL.md) · [预先登记的口径](../research/experiments/semantic/GENERALIZATION.md) · [开发记录](../research/README.md)\n"
    )
    push("## 三次新题验收\n")
    push(
        "每次先锁定算法、配置及拟合系数，再编写本轮新题、去重、固定标签和数据指纹，最后运行双方。三套覆盖 1,002 条，分开计分。作者是同一个编程助手，题目没有业务专家独立复核，分布不代表生产流量。这里的独立性仅指未用于被测版本的开发与选版。\n"
    )
    push("| 套题 | 方案 | Top-1 | Macro-F1 | Top-3 | Top-5 | Top-10 | 平均毫秒 |")
    push("|---|---|---:|---:|---:|---:|---:|---:|")
    for k, r, _, _ in series:
        row = r["subsets"]["all"]
        for model in title:
            if model not in row["metrics"]:
                continue
            push(
                f"| {k} | {title[model]} | {metrics(row['metrics'][model])} | {row['time'][model]['mean_ms']:,.3f} |"
            )
    push(
        "\n粗略看全量 UAT 容易高估能力。第二、四、五版在 208 条开发样本上都达到 100%，在对应独立题上的 Top-1 落到约八成。三次比较中原始输入、历史轮次和参考答案均配对，没有向对照引擎发送标签或 HL 结果。不同轮次难度不一，只对同一套题、同一指标作比较。\n"
    )
    push("### 同一冻结程序跨套汇总\n")
    push(
        "只纳入各版冻结之后编写的套题。第三、四版不纳入 A，第五版不纳入 A、B。Macro-F1 在合并后的逐例预测上重新计算，不能对各轮 F1 取算术平均。[合并依据](pooled.json)\n"
    )
    push("| 方案 | 纳入套题 | HL 首选 | HL Macro-F1 | 对照首选 | 对照 Macro-F1 | HL 均值 ms |")
    push("|---|---|---:|---:|---:|---:|---:|")
    for row in read("pooled.json"):
        s = row["scores"]
        ref = row["reference"]
        n = s["total"]
        push(
            f"| {title[row['engine']]} | {row['prospective']} | {s['hits']['1']}/{n}（{s['hits']['1'] / n:.2%}） | {s['macro_f1']:.2%} | {ref['hits']['1']}/{n}（{ref['hits']['1'] / n:.2%}） | {ref['macro_f1']:.2%} | {row['ms']:.3f} |"
        )
    push("\n各方案的独立题数量不同。比较版本差异时以上一表同一套题中的逐例比较为准。")
    push("\n## 泛化判断\n")
    push(
        "每轮候选依次为语义组合、共享排序、作用域判断。下表差值按 HL 减去 Qwen4 计算，单位为百分点。95% 区间用同一表达族、会话或反事实对整体重采样 5,000 次。两项差值区间的下界都至少为 −3，且 Top-1 从开发集到新题的降幅不比 LLM 多 3 个百分点以上，才算有证据支持接近。3 个百分点是本轮预先采用的参考容差。即使用更宽松的 5 个百分点，整体结论也不变。\n"
    )
    push(
        "| 套题 | 族数 | Top-1 差 [95% 区间] | Macro-F1 差 [95% 区间] | HL 降幅 | Qwen4 降幅 | 仅 HL 对 | 仅 Qwen 对 | 都错 |"
    )
    push("|---|---:|---|---|---:|---:|---:|---:|---:|")
    for k, r, selected, delta in series:
        row = r["subsets"]["all"]["metrics"]
        push(
            f"| {k} | {delta['groups']} | {delta['top1_pp']:+.2f} [{interval(delta['top1_ci95'])}] | {delta['macro_f1_pp']:+.2f} [{interval(delta['macro_f1_ci95'])}] | {row[selected]['drop_top1_pp']:.2f} | {row['qwen4']['drop_top1_pp']:.2f} | {delta['only_hl']} | {delta['only_other']} | {delta['neither']} |"
        )
    push("\n### 在哪些变化下失效\n")
    push(
        "单元格为 HL 命中数 / Qwen4 命中数 / 样本数。各行可能重叠，不能相加。多轮组为专门编写的对话，全部多轮另含反事实中的追问。新组合为分别出现过、但未在原开发组共同出现的对象与限定条件。远改述以最新一轮最大字符三元组 Jaccard 小于 0.25 定义，属于词面代理。\n"
    )
    push("| 条件 | A · 第二版 | B · 第四版 | C · 第五版 |")
    push("|---|---:|---:|---:|")
    for tag, meaning in [
        ("expression", "未见改述"),
        ("composition", "多条件组合"),
        ("dialogue", "多轮组"),
        ("counterfactual", "反事实逐题"),
        ("multi", "全部多轮"),
        ("distant", "远改述"),
        ("new_pair", "新组合"),
        ("labels_absent_in_dev", "原开发组没有样本的类别"),
        ("service", "普通业务"),
        ("BOT_REFUSAL", "应当拒答"),
        ("BOT_EMERGENCY", "紧急求助"),
        ("BOT_SENSITIVE", "提供凭证"),
        ("BOT_LANGUAGE", "语言拦截"),
        ("BOT_ANTIPHISHING", "防诈骗咨询"),
    ]:
        vals = []
        for _, r, selected, _ in series:
            subset = r["subsets"][tag]
            m = subset["metrics"]
            vals.append(f"{m[selected]['hits']['1']} / {m['qwen4']['hits']['1']} / {subset['n']}")
        push("| " + meaning + " | " + " | ".join(vals) + " |")
    push(
        "\n**辅助分组存在歧义。** 原组合筛选把英语助动词 can 也当作饮料罐。表内保留原始口径。[只让复数 cans 触发该词条的复算](pair-sensitivity.json)得到 A 组 43 / 50 / 52、B 组 15 / 19 / 19、C 组 23 / 26 / 27。分组结果不参与分类或选版。判断组合能力时优先看手写多条件题和反事实对。"
    )
    details = []
    for k, r, selected, _ in series:
        group = r["subsets"]["counterfactual"]
        pairs = group.get("pairs", group.get("pair_accuracy"))
        details.append(
            f"{k} 中 {pairs[selected]['both_correct']}/{pairs[selected]['pairs']} 对，Qwen4 为 {pairs['qwen4']['both_correct']}/{pairs[selected]['pairs']} 对"
        )
    push(
        "\n反事实要求同一对中的两题同时正确。"
        + "。".join(details)
        + "。少量罕见类别即使命中率相同，也不足以宣称对未见输入等效。\n"
    )
    push("### 原始 du-BSS 数据复测\n")
    push(
        "UAT 开场分为 208 条开发和 377 条验证。开发区直接参与设计或拟合。UAT 也曾用于旧业务规则设计。377 条与 72 条 Checks 在首版后已有分数，不能重复用作完全未知盲测。Qwen4 在历史全量 UAT 上最高，Qwen3.6-27B low 在 377 条上最高。新题只在本机运行 Qwen4，没有向其他服务发送新题。\n"
    )
    push("| 数据 | 方案 | Top-1 | Macro-F1 | Top-3 | Top-5 | Top-10 |")
    push("|---|---|---:|---:|---:|---:|---:|")
    for split, group, tag, label in [
        ("uat", "all", "uat", "UAT"),
        ("uat", "reserved", "reserved", "验证组"),
        ("checks", "all", "checks", "Checks"),
    ]:
        records = a[split]["subsets"][group]["metrics"]
        all_rows = {
            **records,
            "projection": p[tag]["score"],
            "ordering": b["replay"][tag]["metrics"]["ordering"],
            "scope": c["replay"][tag]["metrics"]["scope"],
        }
        for model, pretty in [
            *title.items(),
            ("qwen36", "Qwen3.6-27B low"),
            ("qwen36-none", "Qwen3.6-27B none"),
            ("qwen35", "Qwen3.5-9B none"),
        ]:
            push(f"| {label} | {pretty} | {metrics(all_rows[model])} |")
    push("\n## 速度和资源\n")
    push(
        "每次测试在一台 Mac 上分开进行。并发 1，先预热一条不计分的固定请求，然后逐条计时。主口径为返回最多十项的整个分类调用，包括字符串处理、排序和返回字典。LLM 包含本机 HTTP 往返及重试。对照模型固定为本机 Splash 的 SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL，low，temperature 0，最大 2,048 tokens，使用同一请求签名。A、B 用桌面服务，C 直接启动同一应用自带的本地服务。三套各自对跑。所有 HL 计时均在启动本机对照之前完成。\n"
    )
    push("| 套题 | 方案 | 均值 ms | P50 | P95 | P99 | 调用串行条/秒 |")
    push("|---|---|---:|---:|---:|---:|---:|")
    for k, r, selected, _ in series:
        row = r["subsets"]["all"]
        for name in (selected, "qwen4"):
            z = row["time"][name]
            push(
                f"| {k} | {title[name]} | {z['mean_ms']:,.3f} | {z['p50_ms']:,.3f} | {z['p95_ms']:,.3f} | {z['p99_ms']:,.3f} | {z['serial_per_s']:,.2f} |"
            )
    push(
        "\nHL 逐轮核对预测，重复 9 次，表格采用预热后第一轮。串行速率用 1,000 除以单条平均毫秒数，不能外推为并发吞吐上限。以下按相同口径给出单轮和多轮平均耗时，单位为毫秒。\n"
    )
    push(
        "| 套题 | HL 单轮 / 多轮 | Qwen4 单轮 / 多轮 | HL 九轮均值的中位数 | HL 初始化 | 评测进程峰值 MiB | Qwen4 请求 / 重试 |"
    )
    push("|---|---:|---:|---:|---:|---:|---:|")
    for (k, r, selected, _), raw in zip(series, (a, b, c), strict=True):
        detail = r.get("details", r.get("runs"))
        speed = r["subsets"]

        def latency(model, subsets=speed):
            return " / ".join(
                f"{subsets[g]['time'][model]['mean_ms']:,.3f}" for g in ("single", "multi")
            )

        calls = detail["qwen4"]["calls"]
        perf = raw["timing"][selected]
        median = statistics.median(detail[selected]["10"]["nine_means_ms"])
        push(
            f"| {k} | {latency(selected)} | {latency('qwen4')} | {median:.3f} | {perf['startup_ms']:.2f} | {perf['peak_process_mib']:.2f} | {calls} / {calls - speed['all']['n']} |"
        )
    push(
        "\nHL 端没有在线服务、计费 API 或推理 token。Qwen4 是单独的本地对照，3 次新题对照均未调用付费服务。CPU、内存和电能依然有成本。内存统计包含解释器、校验和评测数据，没有测量等口径的 Qwen4 峰值，不能用模型文件大小代替实际内存占用。\n"
    )
    push(
        "**计时复核。** C 第五版九轮中一轮均值升至 7.01 毫秒，整组墙钟记录还有额外间隔。表内仍使用预定的预热后首轮，没有删除慢批。之后的[独立重复测量](timing-confirmation.json)在 8.60 秒完成 2,448 次调用，九轮均值的中位数为 3.506 毫秒，所有排名与已发布结果一致。\n"
    )
    push("## 能力边界与复现\n")
    push(
        "详见[失败机制与路线取舍](findings.md)和[复现入口](../README.md)。所有数据只在 du-BSS 目录下使用。原始预测和机器相关的本机拟合产物放在被 Git 忽略的 results 目录。以下逐例对照只包含自写新题的编号、标签和匹配结果。\n"
    )
    push("| 套题 | 数据和校验 | 汇总 | 配对明细 |")
    push("|---|---|---|---|")
    for k, path in [
        ("a", "audit/cases.json"),
        ("b", "audit_b/locked-cases.json"),
        ("c", "audit_c/identity.json"),
    ]:
        push(
            f"| {k.upper()} | [指纹](../research/{path}) | [JSON](audit-{k}.json) | [CSV](audit-{k}-pairs.csv) |"
        )
    (OUT / "generalization.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate()
