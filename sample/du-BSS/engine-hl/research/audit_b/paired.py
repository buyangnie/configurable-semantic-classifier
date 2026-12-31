"""Independent B and labelled-as-replay A/UAT/Checks comparisons."""

import csv

import suite  # isort: split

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

RUN = suite.ROOT / "results/audit-b"
PREVIOUS = suite.ROOT / "results/comparison-2"


def evaluate(rows, ranks, cluster, dev, *, interval, tag):
    result = {"n": len(rows), "metrics": {}, "paired": {}}
    metrics = result["metrics"]
    for name, pred in ranks.items():
        m = metrics[name] = summarize(rows, pred)
        m["top1"] = m["hits"][1] / len(rows)
        if name in dev:
            m["drop_top1_pp"] = 100 * (dev[name]["top1"] - m["top1"])
            m["drop_macro_f1_pp"] = 100 * (dev[name]["macro_f1"] - m["macro_f1"])
    for a, b in (
        ("ordering", "qwen4"),
        ("semantic", "qwen4"),
        ("ordering", "semantic"),
        ("ordering", "qwen36"),
    ):
        if a not in ranks or b not in ranks:
            continue
        delta = changes(rows, ranks[a], ranks[b])
        trials = 5000 if interval else 0
        delta.update(uncertainty(rows, ranks[a], ranks[b], cluster, trials))
        if a in dev and b in dev:
            delta["extra_drop_top1_pp"] = metrics[a]["drop_top1_pp"] - metrics[b]["drop_top1_pp"]
            delta["extra_drop_macro_f1_pp"] = (
                metrics[a]["drop_macro_f1_pp"] - metrics[b]["drop_macro_f1_pp"]
            )
            if "top1_ci95" in delta:
                delta["meets_proximity"] = (
                    min(delta["top1_ci95"][0], delta["macro_f1_ci95"][0]) >= -3
                    and delta["extra_drop_top1_pp"] <= 3
                )
        result["paired"][a + "-" + b] = delta
    if tag == "counterfactual":
        result["pairs"] = {m: structured(rows, y, cluster) for m, y in ranks.items()}
    if "projection" in ranks:
        hl = ("primary", "semantic", "projection", "ordering")
        result["best_possible_top1"] = sum(
            any(r.expected in ranks[m][r.id][:1] for m in hl) for r in rows
        )
        result["best_possible_top3"] = sum(
            any(r.expected in ranks[m][r.id][:3] for m in hl) for r in rows
        )
    return result


def paired_csv(path, rows, ranks, sections, families, info, decision):
    items = []
    for r in rows:
        choices = {n: (y[r.id] or [""])[0] for n, y in ranks.items()}
        items.append(
            {
                "id": r.id,
                "section": sections[r.id],
                "family": families[r.id],
                "expected": r.expected,
                **choices,
                "method": decision[r.id]["source"],
                "same_as_semantic": choices["semantic"] == choices["ordering"],
                "correct_ordering": choices["ordering"] == r.expected,
                "correct_qwen4": choices["qwen4"] == r.expected,
                "max_jaccard": round(info[r.id]["max_jaccard"], 5),
                "new_pairs": " ".join(x + "+" + y for x, y in info[r.id]["new_pairs"]),
            }
        )
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def main(folder=RUN, previous=PREVIOUS):
    snapshot = suite.verify()
    rows, families, section = suite.read()
    programs = {
        name: load_hl(folder, name, snapshot)
        for name in ("primary", "semantic", "projection", "ordering")
    }
    report = {
        "identity": snapshot,
        "timing": {
            key: {k: v for k, v in blob.items() if k not in ("identity", "splits")}
            for key, blob in programs.items()
        },
    }
    old = suite.cases.verify()
    prior = load_hl(previous, "semantic", old)
    groups = {}
    for name, inputs in (
        ("uat", dataset("uat")),
        ("checks", dataset("checks")),
        ("previous", suite.cases.read()[0]),
    ):
        ranks = {
            "ordering": get_hl(programs["ordering"], name, inputs)[0],
            "semantic": get_hl(prior, "fresh" if name == "previous" else name, inputs)[0],
        }
        if name == "previous":
            ranks["qwen4"] = get_qwen(previous, inputs, old)[0]
        else:
            for model in ("qwen4", "qwen36", "qwen36-none", "qwen35"):
                ranks[model] = archive(model, name, inputs)[0]
        groups[name] = (inputs, ranks)
    uat, uranks = groups["uat"]
    devset = [r for r in uat if development(r)]
    dev = {k: summarize(devset, y) for k, y in uranks.items()}
    for m in dev.values():
        m["top1"] = m["hits"][1] / m["total"]
    report["development"] = dev
    times = {}
    ranks = {}
    details = {}
    for k, blob in programs.items():
        ranks[k], times[k], details[k] = get_hl(blob, "fresh", rows)
    ranks["qwen4"], times["qwen4"], details["qwen4"] = get_qwen(folder, rows, snapshot)
    extra = [r for _, r in suite.calibration.rows()] + suite.cases.read()[0]
    nov = Novelty(extra)
    info = {r.id: nov.measure(r) for r in rows}
    output = {"runs": details, "subsets": {}}
    for name, g in cohorts("fresh", rows, info, section).items():
        table = evaluate(g, ranks, families, dev, interval=len(g) >= 30, tag=name)
        table["time"] = {model: stats([v[r.id] for r in g]) for model, v in times.items()}
        output["subsets"][name] = table
    report["new"] = output
    paired_csv(
        folder / "new-paired.csv",
        rows,
        ranks,
        section,
        families,
        info,
        programs["ordering"]["splits"]["fresh"]["predictions"],
    )
    print(
        "New:",
        {k: v["hits"][1] for k, v in output["subsets"]["all"]["metrics"].items()},
        flush=True,
    )
    report["replay"] = {}
    for name, (rows, ranks) in groups.items():
        cluster = (
            suite.cases.read()[1]
            if name == "previous"
            else {r.id: r.text.split("\n", 1)[0].strip().casefold() for r in rows}
        )
        slices = {"all": rows}
        if name == "uat":
            slices["reserved"] = [r for r in rows if not development(r)]
        for tag, group in slices.items():
            t = evaluate(group, ranks, cluster, dev, interval=True, tag=tag)
            t["time"] = stats(
                [programs["ordering"]["splits"][name]["predictions"][r.id]["ms"] for r in group]
            )
            report["replay"][name if tag == "all" else tag] = t
    write_json(folder / "result.json", report)
    print("Ordering vs local Qwen", output["subsets"]["all"]["paired"]["ordering-qwen4"])


if __name__ == "__main__":
    main()
