"""Pairwise audit C. The scope pass is the preregistered candidate here."""

import csv

import third  # isort: split

import suite
from benchmark import archive, stats
from comparison import (
    Novelty,
    changes,
    cohorts,
    get_hl,
    get_qwen,
    load_hl,
    structured,
    summarize,
    uncertainty,
)
from evaluation.metrics import development
from evaluation.records import dataset, write_json
from score_c import RUN

HL = ("primary", "semantic", "projection", "ordering", "scope")


def summary(rows, ranks, clusters, dev, *, detailed=False, contrast=False):
    measured = {key: summarize(rows, pred) for key, pred in ranks.items()}
    for key, m in measured.items():
        m["top1"] = m["hits"][1] / m["total"]
        if key in dev:
            m["drop_top1_pp"] = 100 * (dev[key]["top1"] - m["top1"])
            m["drop_macro_f1_pp"] = 100 * (dev[key]["macro_f1"] - m["macro_f1"])
    pairs = {}
    for b in ("ordering", "semantic", "qwen4", "qwen36"):
        if b not in ranks:
            continue
        a = "scope"
        result = changes(rows, ranks[a], ranks[b])
        result.update(uncertainty(rows, ranks[a], ranks[b], clusters, 5000 if detailed else 0))
        if a in dev and b in dev:
            result["extra_drop_top1_pp"] = measured[a]["drop_top1_pp"] - measured[b]["drop_top1_pp"]
            result["extra_drop_macro_f1_pp"] = (
                measured[a]["drop_macro_f1_pp"] - measured[b]["drop_macro_f1_pp"]
            )
            if "top1_ci95" in result:
                result["meets_proximity"] = (
                    min(result["top1_ci95"][0], result["macro_f1_ci95"][0]) >= -3
                    and result["extra_drop_top1_pp"] <= 3
                )
        pairs[b] = result
    output = {"n": len(rows), "metrics": measured, "paired": pairs}
    if all(k in ranks for k in HL):
        for k in (1, 3, 5):
            output[f"oracle_top{k}"] = sum(
                any(c.expected in ranks[method][c.id][:k] for method in HL) for c in rows
            )
    if contrast:
        output["pairs"] = {model: structured(rows, p, clusters) for model, p in ranks.items()}
    return output


def main(folder=RUN, prior_folder=suite.ROOT / "results/audit-b"):
    identity = third.verify()
    programs = {k: load_hl(folder, k, identity) for k in HL}
    test, cluster, section = third.read()
    ref = load_hl(prior_folder, "ordering", suite.verify())
    raw_time = {
        key: {k: v for k, v in data.items() if k not in ("identity", "splits")}
        for key, data in programs.items()
    }
    report = {"identity": identity, "timing": raw_time, "replay": {}}
    for name in ("uat", "checks"):
        rows = dataset(name)
        current, latency, details = get_hl(programs["scope"], name, rows)
        rankings = {"scope": current, "ordering": get_hl(ref, name, rows)[0]}
        for llm in ("qwen4", "qwen36", "qwen36-none", "qwen35"):
            rankings[llm] = archive(llm, name, rows)[0]
        ids = {c.id: c.text.split("\n", 1)[0].strip().casefold() for c in rows}
        subsets = {name: rows}
        if name == "uat":
            subsets["reserved"] = [c for c in rows if not development(c)]
            dev = summary([c for c in rows if development(c)], rankings, ids, {})["metrics"]
            report["development"] = dev
        for tag, items in subsets.items():
            z = summary(items, rankings, ids, dev, detailed=True)
            z["time"] = stats([latency[c.id] for c in items])
            report["replay"][tag] = z
    ranks = {}
    times = {}
    timing = {}
    for key, blob in programs.items():
        ranks[key], times[key], timing[key] = get_hl(blob, "fresh", test)
    ranks["qwen4"], times["qwen4"], timing["qwen4"] = get_qwen(folder, test, identity)
    extra = (
        [r for _, r in suite.calibration.rows()]
        + suite.cases.read()[0]
        + suite.read()[0]
        + third.qualify.contrast()[0]
    )
    novelty = Novelty(extra)
    features = {c.id: novelty.measure(c) for c in test}
    output = {"runs": timing, "subsets": {}}
    for key, rows in cohorts("fresh", test, features, section).items():
        z = summary(
            rows, ranks, cluster, dev, detailed=len(rows) >= 30, contrast=key == "counterfactual"
        )
        z["time"] = {name: stats([group[x.id] for x in rows]) for name, group in times.items()}
        output["subsets"][key] = z
    report["new"] = output
    records = []
    for row in test:
        choices = {k: (pred[row.id] or [""])[0] for k, pred in ranks.items()}
        records.append(
            {
                "id": row.id,
                "section": section[row.id],
                "family": cluster[row.id],
                "expected": row.expected,
                **choices,
                "correct_scope": choices["scope"] == row.expected,
                "correct_qwen4": choices["qwen4"] == row.expected,
                "reason": programs["scope"]["splits"]["fresh"]["predictions"][row.id]["source"],
                "max_jaccard": round(features[row.id]["max_jaccard"], 5),
                "new_pairs": " ".join(k + "+" + v for k, v in features[row.id]["new_pairs"]),
            }
        )
    with (folder / "paired.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    third.verify()
    write_json(folder / "report.json", report)
    for group, table in output["subsets"].items():
        print(group, table["n"], {k: v["hits"][1] for k, v in table["metrics"].items()})
    print("vs Qwen4", output["subsets"]["all"]["paired"]["qwen4"])
    print("vs ordering", output["subsets"]["all"]["paired"]["ordering"])


if __name__ == "__main__":
    main()
