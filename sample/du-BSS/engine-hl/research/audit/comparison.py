"""Paired evaluation of immutable model predictions. No fitting, calls or selection."""

import csv
import json
import math
import random
import re
import tomllib
from collections import Counter, defaultdict
from itertools import product

import cases  # isort: split

from benchmark import LLMS, archive, stats
from evaluation.metrics import development, score
from evaluation.records import data_id, dataset, labels, write_json
from qwen import MODEL, REQUEST

TRIALS = 5000
SEED = 20261230
RUN = cases.ROOT / "results/comparison-2"


def clean(text):
    return cases.normalized(text.split("\n")[-1])


def grams(text):
    padded = " " + text + " "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


class Novelty:
    """Nearest observed phrasing and novel (object, condition) co-occurrence."""

    def __init__(self, extra=()):
        self.observed = {clean(c.text) for c in cases.observations()}
        self.observed.update(clean(c.text) for c in extra)
        self.lengths = []
        self.index = defaultdict(list)
        for i, text in enumerate(sorted(self.observed)):
            features = grams(text)
            self.lengths.append(len(features))
            for token in features:
                self.index[token].append(i)
        spec = tomllib.loads((cases.HERE / "association.toml").read_text())
        self.patterns = {
            k: {tag: re.compile(r"(?<!\w)(?:" + v + r")(?!\w)") for tag, v in terms.items()}
            for k, terms in spec.items()
        }
        self.object_counts = Counter()
        self.qualifier_counts = Counter()
        self.known = set()
        for row in dataset("dev"):
            objs, quals = self.signals(clean(row.text))
            self.object_counts.update(objs)
            self.qualifier_counts.update(quals)
            self.known.update(product(objs, quals))

    def signals(self, text):
        return [
            {tag for tag, expr in self.patterns[k].items() if expr.search(text)}
            for k in ("object", "qualifier")
        ]

    def measure(self, row):
        text = clean(row.text)
        novel = text not in self.observed
        if novel:
            tokens = grams(text)
            counts = Counter()
            for token in tokens:
                counts.update(self.index.get(token, ()))
            sim = max(
                (v / (len(tokens) + self.lengths[i] - v) for i, v in counts.items()), default=0
            )
        else:
            sim = 1.0
        objs, quals = self.signals(text)
        new = sorted(
            (a, b)
            for a, b in product(objs, quals)
            if self.object_counts[a] >= 2
            and self.qualifier_counts[b] >= 2
            and (a, b) not in self.known
        )
        return {"unseen": novel, "max_jaccard": sim, "new_pairs": new}


def summarize(rows, ranks):
    report = score(rows, ranks)
    return {key: report[key] for key in ("total", "classes", "missing", "hits", "macro_f1")}


def _point(data, nlabels):
    nt = [0] * nlabels
    a = [0] * nlabels
    b = [0] * nlabels
    xa = [0] * nlabels
    xb = [0] * nlabels
    total = 0
    for group in data:
        for t, i, j in group:
            total += 1
            nt[t] += 1
            a[i] += 1
            b[j] += 1
            if t == i:
                xa[t] += 1
            if t == j:
                xb[t] += 1
    gap = 0.0
    support = 0
    for k, n in enumerate(nt):
        if n:
            support += 1
            gap += 2 * xa[k] / (n + a[k]) - 2 * xb[k] / (n + b[k])
    return (sum(xa) - sum(xb)) * 100 / total, 100 * gap / support


def uncertainty(rows, ours, theirs, cluster, trials=TRIALS):
    """Resample complete families, keeping both predictions and all turns together."""
    groups = defaultdict(list)
    table = {}
    for c in rows:
        triple = (c.expected, *[r[c.id][0] if r[c.id] else None for r in (ours, theirs)])
        groups[cluster[c.id]].append(tuple(table.setdefault(v, len(table)) for v in triple))
    blocks = list(groups.values())
    top, macro = _point(blocks, len(table))
    result = {"groups": len(blocks), "top1_pp": top, "macro_f1_pp": macro}
    if len(blocks) < 2 or not trials:
        return result
    rng = random.Random(SEED)
    accuracy = []
    f1 = []
    for _ in range(trials):
        x, y = _point(rng.choices(blocks, k=len(blocks)), len(table))
        accuracy.append(x)
        f1.append(y)

    def interval(values):
        values.sort()
        return [values[math.ceil(trials * p) - 1] for p in (0.025, 0.975)]

    result.update(top1_ci95=interval(accuracy), macro_f1_ci95=interval(f1))
    return result


def changes(rows, ours, theirs):
    result = Counter()
    for r in rows:
        a = r.expected in ours[r.id][:1]
        b = r.expected in theirs[r.id][:1]
        result[
            "both_correct" if a and b else "only_hl" if a else "only_other" if b else "neither"
        ] += 1
    return {k: result[k] for k in ("both_correct", "only_hl", "only_other", "neither")}


def structured(rows, rank, cluster):
    groups = defaultdict(list)
    for c in rows:
        groups[cluster[c.id]].append((rank[c.id][:1], c.expected))
    if not all(len(pair) == 2 for pair in groups.values()):
        raise ValueError("Expected pairs")
    both = sum(all(gold in pred for pred, gold in pair) for pair in groups.values())
    same = sum(pair[0][0] == pair[1][0] for pair in groups.values())
    return {"pairs": len(groups), "both_correct": both, "same_answer": same}


def validate(rows, pred):
    if set(pred) != {c.id for c in rows}:
        raise ValueError("Input coverage differs")
    allowed = set(labels())
    for ranking in pred.values():
        if len(set(ranking)) != len(ranking) or len(ranking) > 10 or set(ranking) - allowed:
            raise ValueError("Invalid predicted label set")


def load_hl(dest, model, identity):
    blob = json.loads((dest / (model + ".json")).read_text())
    if blob["identity"] != identity or blob["engine"] != model:
        raise ValueError("Model/data mismatch")
    return blob


def get_hl(blob, split, rows):
    rec = blob["splits"][split]
    if rec["fingerprint"] != data_id(rows):
        raise ValueError("Data fingerprint mismatch")
    ranks = {i: x["ranking"] for i, x in rec["predictions"].items()}
    timings = {i: x["ms"] for i, x in rec["predictions"].items()}
    validate(rows, ranks)
    return ranks, timings, rec["timing"]


def get_qwen(dest, rows, identity):
    meta = json.loads((dest / "qwen4-run.json").read_text())
    if (
        meta["identity"] != identity
        or meta["model"] != MODEL
        or meta["request"] != REQUEST
        or meta["concurrency"] != 1
        or not meta["warmup"]
    ):
        raise ValueError("Wrong local baseline")
    log = [json.loads(s) for s in (dest / "qwen4.jsonl").read_text().splitlines()]
    if [v["id"] for v in log] != [r.id for r in rows]:
        raise ValueError("Incomplete or unordered baseline")
    ranks = {x["id"]: x["ranking"] for x in log}
    validate(rows, ranks)
    times = {x["id"]: x["ms"] for x in log}
    calls = [call for x in log for call in x["calls"]]
    if any(call["model"] not in (None, MODEL) for call in calls):
        raise ValueError("Local endpoint returned a different model")
    info = {
        "calls": len(calls),
        "first": log[0]["start"],
        "last": log[-1]["start"],
        "returned_models": dict(Counter(str(c["model"]) for c in calls)),
        "http": stats([sum(r["ms"] for r in item["calls"]) for item in log]),
        "input_tokens": sum(c["input_tokens"] for c in calls if c.get("input_tokens") is not None),
        "output_tokens": sum(
            c["output_tokens"] for c in calls if c.get("output_tokens") is not None
        ),
    }
    return ranks, times, info


def cohorts(name, rows, info, section):
    parts = {"all": rows}
    relevant = rows
    if name == "uat":
        parts["development"] = [r for r in rows if development(r)]
        relevant = parts["reserved"] = [r for r in rows if not development(r)]
    if name == "fresh":
        parts.update({key: [c for c in rows if section[c.id] == key] for key in cases.PARTS})
    if name in ("fresh", "uat"):
        known = {r.expected for r in dataset("dev")}
        parts.update(
            {
                "new_wording": [c for c in relevant if info[c.id]["unseen"]],
                "distant": [c for c in relevant if info[c.id]["max_jaccard"] < 0.25],
                "new_pair": [c for c in relevant if info[c.id]["new_pairs"]],
                "labels_absent_in_dev": [c for c in relevant if c.expected not in known],
                "single": [
                    c
                    for c in relevant
                    if (c.id.startswith("S") if name == "uat" else "\n" not in c.text)
                ],
                "multi": [
                    c
                    for c in relevant
                    if (c.id.startswith("M") if name == "uat" else "\n" in c.text)
                ],
                "followup": [c for c in relevant if "\n" in c.text],
            }
        )
    parts["service"] = [r for r in relevant if r.expected.startswith("SI_")]
    for code in (
        "BOT_EMERGENCY",
        "BOT_LANGUAGE",
        "BOT_SENSITIVE",
        "BOT_REFUSAL",
        "BOT_ANTIPHISHING",
    ):
        parts[code] = [r for r in relevant if r.expected == code]
    return {k: g for k, g in parts.items() if g}


def report_table(model_results, rows, clusters, interval, dev=None):
    metrics = {model: summarize(rows, ranks) for model, ranks in model_results.items()}
    for model, summary in metrics.items():
        summary["top1"] = summary["hits"][1] / len(rows)
        if dev and model in dev:
            summary["drop_top1_pp"] = 100 * (dev[model]["top1"] - summary["top1"])
            summary["drop_macro_f1_pp"] = 100 * (dev[model]["macro_f1"] - summary["macro_f1"])
    comparisons = {}
    for peer, pred in model_results.items():
        if peer == "semantic":
            continue
        own = model_results["semantic"]
        trials = TRIALS if interval and peer in {"qwen4", "qwen36", "primary"} else 0
        delta = uncertainty(rows, own, pred, clusters, trials)
        delta.update(changes(rows, own, pred))
        a, b = metrics["semantic"], metrics[peer]
        if "drop_top1_pp" in a and "drop_top1_pp" in b:
            delta["extra_drop_top1_pp"] = a["drop_top1_pp"] - b["drop_top1_pp"]
            delta["extra_drop_macro_f1_pp"] = a["drop_macro_f1_pp"] - b["drop_macro_f1_pp"]
            if "top1_ci95" in delta:
                delta["meets_proximity"] = (
                    min(delta["top1_ci95"][0], delta["macro_f1_ci95"][0]) >= -3
                    and delta["extra_drop_top1_pp"] <= 3
                )
        comparisons[peer] = delta
    return {"n": len(rows), "metrics": metrics, "paired": comparisons}


def report_split(split, rows, hl, archive_models, info, families, sections, dev, out):
    relevant = cohorts(split, rows, info, sections)
    groups = (
        families
        if split == "fresh"
        else {c.id: c.text.split("\n", 1)[0].strip().casefold() for c in rows}
    )
    ranks = {}
    latency = {}
    meta = {}
    for name, blob in hl.items():
        ranks[name], latency[name], meta[name] = get_hl(blob, split, rows)
    for tag, (p, t, details) in archive_models.items():
        ranks[tag] = p
        if t:
            latency[tag] = t
        meta[tag] = details
    compare = {}
    for key, g in relevant.items():
        intervals = key in {
            "all",
            "reserved",
            "expression",
            "composition",
            "dialogue",
            "counterfactual",
            "new_wording",
            "distant",
            "new_pair",
            "multi",
            "followup",
            "single",
            "labels_absent_in_dev",
        }
        table = report_table(ranks, g, groups, intervals, dev)
        table["time"] = {name: stats([v[c.id] for c in g]) for name, v in latency.items()}
        if key == "counterfactual":
            table["pair_accuracy"] = {m: structured(g, pred, groups) for m, pred in ranks.items()}
        compare[key] = table
    detail_rows = []
    for c in rows:

        def decision(m, c=c):
            return (ranks[m][c.id] or [""])[0]

        def comparison(m, c=c, decision=decision):
            a, b = decision("semantic") == c.expected, decision(m) == c.expected
            return "both" if a and b else "only_hl" if a else "only_other" if b else "neither"

        detail_rows.append(
            {
                "id": c.id,
                "group": sections[c.id]
                if split == "fresh"
                else (
                    "development"
                    if split == "uat" and development(c)
                    else "reserved"
                    if split == "uat"
                    else "checks"
                ),
                "family": families[c.id] if split == "fresh" else "",
                "expected": c.expected,
                **{f"{n}_top1": decision(n) for n in ranks},
                **{f"vs_{n}": comparison(n) for n in ranks if n != "semantic"},
                "semantic_true_rank": (
                    ranks["semantic"][c.id].index(c.expected) + 1
                    if c.expected in ranks["semantic"][c.id]
                    else None
                ),
                "semantic_route": hl["semantic"]["splits"][split]["predictions"][c.id]["source"],
                "jaccard": round(info[c.id]["max_jaccard"], 5) if c.id in info else None,
                "new_pairs": " ".join(a + "+" + b for a, b in info[c.id]["new_pairs"])
                if c.id in info
                else "",
            }
        )
    with (out / f"{split}-paired.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0]))
        writer.writeheader()
        writer.writerows(detail_rows)
    return {"fingerprint": data_id(rows), "details": meta, "subsets": compare}


def main(dest=RUN):
    identity = cases.verify()
    hl = {name: load_hl(dest, name, identity) for name in ("primary", "semantic")}
    fresh, families, sections = cases.read()
    fresh_qwen = get_qwen(dest, fresh, identity)
    report = {
        "audit": identity,
        "bootstrap_seed": SEED,
        "bootstrap_trials": TRIALS,
        "timing": {
            name: {k: v for k, v in blob.items() if k not in {"splits", "identity"}}
            for name, blob in hl.items()
        },
    }
    uat = dataset("uat")
    devrows = [c for c in uat if development(c)]
    ranks = {name: get_hl(blob, "uat", uat)[0] for name, blob in hl.items()}
    old = {}
    for split, sample in (("uat", uat), ("checks", dataset("checks"))):
        old[split] = {}
        for model in LLMS:
            pred, details = archive(model, split, sample)
            if split == "uat":
                ranks[model] = pred
            old[split][model] = (pred, None, details)
    dev = report_table(ranks, devrows, {c.id: c.id for c in devrows}, False)["metrics"]
    novelty = Novelty()
    for name, rows, peers in [
        ("fresh", fresh, {"qwen4": fresh_qwen}),
        ("uat", uat, old["uat"]),
        ("checks", dataset("checks"), old["checks"]),
    ]:
        info = {
            r.id: novelty.measure(r)
            for r in rows
            if name == "fresh" or name == "uat" and not development(r)
        }
        report[name] = report_split(name, rows, hl, peers, info, families, sections, dev, dest)
        all_rows = report[name]["subsets"]["all"]
        print(
            name,
            all_rows["n"],
            {k: (v["hits"][1], round(v["macro_f1"], 4)) for k, v in all_rows["metrics"].items()},
            flush=True,
        )
        print("vs Qwen4", all_rows["paired"]["qwen4"], flush=True)
        write_json(dest / "audit.json", report)
    cases.verify()
    return report


if __name__ == "__main__":
    main()
