"""Recount the offline release. By default, also cross-check the original local runs."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "reports"
PARTS = ("expression", "composition", "dialogue", "counterfactual")
PROGRAMS = {"primary": "abc", "semantic": "abc", "projection": "bc", "ordering": "bc", "scope": "c"}


class Audit(NamedTuple):
    name: str
    directory: str
    lock: str
    candidate: str
    release: str
    folder: str
    result: str


AUDITS = [
    Audit("a", "audit", "cases.json", "semantic", "release.json", "comparison-2", "audit.json"),
    Audit("b", "audit_b", "locked-cases.json", "ordering", "sealed.json", "audit-b", "result.json"),
    Audit("c", "audit_c", "identity.json", "scope", "scope-freeze.json", "audit-c", "report.json"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fail_unless(condition, context):
    if not condition:
        raise ValueError(f"Verification failed: {context}")


def recount(rows, model, summary):
    ref = Counter()
    pred = Counter()
    correct = Counter()
    hits = {k: 0 for k in ("1", "3", "5", "10")}
    for _, _, _, _, gold, outputs in rows:
        labels = outputs[model][0]
        ref[gold] += 1
        pred[labels[0]] += 1
        if labels[0] == gold:
            correct[gold] += 1
        for k in hits:
            hits[k] += gold in labels[: int(k)]
    f1 = math.fsum(2 * correct[k] / (n + pred[k]) for k, n in ref.items()) / len(ref)
    fail_unless(hits == summary["hits"] and summary["total"] == len(rows), "hits or denominator")
    fail_unless(summary["classes"] == len(ref) and summary["missing"] == 0, "coverage")
    fail_unless(abs(f1 - summary["macro_f1"]) < 1e-12, "macro F1")
    if "top1" in summary:
        fail_unless(math.isclose(summary["top1"], hits["1"] / len(rows)), "top1")


def paired(rows, model, delta):
    counts = Counter((p[model][0][0] == gold, p["qwen4"][0][0] == gold) for *_, gold, p in rows)
    for index, status in [
        ("both_correct", (True, True)),
        ("only_hl", (True, False)),
        ("only_other", (False, True)),
        ("neither", (False, False)),
    ]:
        fail_unless(delta[index] == counts[status], "paired counts")


def check_inputs(audit, rows, record, seen):
    base = HERE / audit.directory
    lock = read(base / audit.lock)
    fail_unless(lock == record.get("audit", record.get("identity")), "suite identity")
    sealed = datetime.fromisoformat(lock["frozen_utc"])
    release = read(HERE / "experiments" / audit.candidate / audit.release)
    when = next(release[k] for k in ("sealed_utc", "frozen_utc", "at") if k in release)
    fail_unless(datetime.fromisoformat(when) < sealed, "program frozen before data")
    info = lock["identity"]
    files = info.get("files", info.get("fingerprints"))
    expected = []
    for section in PARTS:
        path = base / f"{section}.tsv"
        fail_unless(hashlib.sha256(path.read_bytes()).hexdigest() == files[path.name], path.name)
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line and not line.startswith("#"):
                group, label, text = line.split("\t")
                prefix = "" if audit.name == "a" else audit.name + "-"
                cid = f"{prefix}{section}-{i:03}"
                expected.append(
                    [cid, section, section + "/" + group, text.replace(" || ", "\n"), label]
                )
    fail_unless([r[:5] for r in rows] == expected, "html input order, group, text or label")
    triples = [(r[0], r[3], r[4]) for r in rows]
    digest = hashlib.sha256(json.dumps(triples, sort_keys=True).encode()).hexdigest()
    fail_unless(len(rows) == info["size"] and digest == info["cases"], "data fingerprint")
    for _, text, _ in triples:
        clean = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
        key = re.sub(r"[\W_]+", " ", re.sub(r"\d+", "#", clean)).strip()
        fail_unless(key and key not in seen, "suite duplication")
        seen.add(key)
    return lock


def check_release(audit, rows, codes, record):
    tag = audit.name
    subsets = record["fresh" if tag == "a" else "new"]["subsets"]
    master = subsets["all"]
    methods = [m for m in PROGRAMS if tag in PROGRAMS[m]] + ["qwen4"]
    fail_unless(set(master["metrics"]) == set(methods), "methods in report")
    with (OUT / f"audit-{tag}-pairs.csv").open(encoding="utf-8") as fp:
        for r, entry in zip(rows, csv.DictReader(fp), strict=True):
            cid, section, group, _, gold, outputs = r
            fail_unless(
                [
                    entry["id"],
                    entry.get("section", entry.get("group")),
                    entry["family"],
                    entry["expected"],
                ]
                == [cid, section, group, gold],
                "CSV input order or label",
            )
            fail_unless(set(outputs) == set(methods) and gold in codes, "per-case coverage")
            for model, (rank, ms, _) in outputs.items():
                fail_unless(
                    0 < len(rank) <= 10 and len(set(rank)) == len(rank) and set(rank) <= codes,
                    "label inventory",
                )
                fail_unless(ms >= 0 and math.isfinite(ms), "invalid time")
                fail_unless(
                    entry[model + "_top1" if tag == "a" else model] == rank[0], "CSV choice"
                )
    for model, summary in master["metrics"].items():
        recount(rows, model, summary)
        for part in PARTS:
            recount([r for r in rows if r[1] == part], model, subsets[part]["metrics"][model])
        times = sorted(r[5][model][1] for r in rows)
        ms = master["time"][model]
        tolerance = 0.000501 if model == "qwen4" else 0.000051
        fail_unless(abs(math.fsum(times) / len(rows) - ms["mean_ms"]) <= tolerance, "mean latency")
        for q in (50, 95, 99):
            value = times[math.ceil(q * len(rows) / 100) - 1]
            fail_unless(abs(value - ms[f"p{q}_ms"]) <= tolerance, f"P{q}")
    delta = master["paired"]["ordering-qwen4" if tag == "b" else "qwen4"]
    paired(rows, audit.candidate, delta)
    fail_unless(delta["groups"] == len({r[2] for r in rows}), "bootstrap units")
    return master


def check_local(audit, source, rows, record, lock, master):
    work = ROOT / "results" / audit.folder
    fail_unless(record == read(work / audit.result), "reported JSON differs from run")
    fail_unless(lock == source.verify(), "frozen program dependencies")
    latest = datetime.fromisoformat(lock["frozen_utc"])
    ids = [r[0] for r in rows]
    calls = []
    for model in master["metrics"]:
        if model == "qwen4":
            manifest = read(work / "qwen4-run.json")
            log = [json.loads(x) for x in (work / "qwen4.jsonl").read_text().splitlines()]
            fail_unless(manifest["identity"] == lock, "pair manifest")
            fail_unless([x["id"] for x in log] == ids, "missing or repeated predictions")
            fail_unless(
                datetime.fromisoformat(log[0]["start"]) > latest, "overlapping measurements"
            )
            calls = [v for r in log for v in r["calls"]]
            fail_unless(all(c["model"] == manifest["model"] for c in calls), "model switch")
            values = {r["id"]: r for r in log}
        else:
            meta = read(work / (model + ".json"))
            fail_unless(datetime.fromisoformat(meta["start"]) >= latest, "HL timing order")
            latest = datetime.fromisoformat(meta["end"])
            fail_unless(meta["identity"] == lock, "candidate identity")
            values = meta["splits"]["fresh"]["predictions"]
        fail_unless(set(values) == set(ids), "local run coverage")
        for cid, *_, outputs in rows:
            item = values[cid]
            fail_unless(item["ranking"] == outputs[model][0], "raw ranking")
            fail_unless(
                round(item["ms"], 3 if model == "qwen4" else 4) == outputs[model][1], "raw timing"
            )
        ordered = sorted(v["ms"] for v in values.values())
        ms = master["time"][model]
        fail_unless(math.isclose(sum(ordered) / len(rows), ms["mean_ms"]), "local mean latency")
        fail_unless(ordered[math.ceil(0.95 * len(rows)) - 1] == ms["p95_ms"], "local P95")
    return len(calls)


def verify(portable):
    modules = {}
    if not portable:
        sys.path.insert(0, str(HERE / "audit_c"))
        import third

        modules = {"a": third.suite.cases, "b": third.suite, "c": third}
    seen = set()
    baseline_calls = 0
    html = (OUT / "review.html").read_text(encoding="utf-8")
    embedded = json.JSONDecoder().raw_decode(html.split("const bundle=", 1)[1])[0]
    codes = set(embedded["codes"])
    fail_unless(len(codes) == 91, "inventory size")
    for audit in AUDITS:
        tag = audit.name
        rows = embedded[tag.upper()]
        record = read(OUT / f"audit-{tag}.json")
        lock = check_inputs(audit, rows, record, seen)
        master = check_release(audit, rows, codes, record)
        if not portable:
            baseline_calls += check_local(audit, modules[tag], rows, record, lock, master)
        print(tag.upper(), len(rows), len({r[2] for r in rows}), audit.candidate, "verified")
    pooled = read(OUT / "pooled.json")
    fail_unless([p["engine"] for p in pooled] == list(PROGRAMS), "pooled program list")
    for p in pooled:
        model = p["engine"]
        fail_unless(p["prospective"] == PROGRAMS[model].upper(), "post-freeze rounds")
        rows = [r for tag in p["prospective"] for r in embedded[tag]]
        for name, field, ms in [(model, "scores", "ms"), ("qwen4", "reference", "qwen_ms")]:
            recount(rows, name, p[field])
            mean = math.fsum(r[5][name][1] for r in rows) / len(rows)
            fail_unless(
                abs(mean - p[ms]) <= (0.000501 if name == "qwen4" else 0.000051), "pooled time"
            )
        paired(rows, model, p["paired"])
    print(len(seen), "unique cases; TSV/JSON/CSV/HTML and pooled results consistent")
    if not portable:
        print(baseline_calls, "scored Qwen attempts verified in local logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--portable",
        action="store_true",
        help="Use only released files and Python's standard library",
    )
    verify(parser.parse_args().portable)
