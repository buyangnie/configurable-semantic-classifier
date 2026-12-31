"""Freeze first, then benchmark locally and optionally compare verified archived predictions."""

import argparse
import hashlib
import json
import math
import platform
import random
import resource
import statistics
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from time import perf_counter_ns, process_time_ns

from paths import ROOT, SAMPLE  # isort: split

from ablate import ablations, similarity
from classifier import Classifier
from combinations import combinations
from evaluation.metrics import KS, development, score, slices
from evaluation.records import data_id, dataset, labels, load_records, write_json

LOCK = ROOT / "research/freeze.json"
ARCHIVE = SAMPLE / "results/20261229-no-reasoning"
LLMS = ("qwen4", "qwen36", "qwen36-none", "qwen35")
WARMUP = "Could you check my remaining mobile data allowance?"


def fingerprint():
    """Covers executable source, configuration, the synthetic generator and shared scorers."""
    paths = [
        ROOT / "__main__.py",
        *sorted((ROOT / "src").rglob("*.py")),
        *sorted((ROOT / "config").glob("*.json")),
        *sorted((ROOT / "config").glob("*.toml")),
        ROOT / "research/combinations.py",
        ROOT / "research/ablate.py",
        ROOT / "research/statistical.py",
        ROOT / "research/benchmark.py",
        SAMPLE / "dubss/__init__.py",
        SAMPLE / "evaluation/records.py",
        SAMPLE / "evaluation/metrics.py",
        SAMPLE / "data/intents.csv",
    ]
    return {str(p.relative_to(SAMPLE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def freeze():
    if LOCK.exists():
        raise FileExistsError("A frozen program already exists")
    classifier = Classifier()
    if classifier.labels != labels():
        raise ValueError("Business inventory changed")
    dev = dataset("dev")
    if len(dev) != 208:
        raise ValueError("Development split changed")
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "selection": "du-BSS development and development probes only",
        "development": data_id(dev),
        "primary": "top1 on reserved UAT, group by the normalized opening",
        "secondary": [
            "UAT",
            "Checks",
            "synthetic reserved families",
            "Top-K",
            "macro-F1",
            "latency",
        ],
        "baselines": LLMS,
        "diagnostics": "Ablations and retrieval controls are for attribution only. No reselection.",
        "files": fingerprint(),
    }
    write_json(LOCK, manifest)


def check_lock():
    frozen = json.loads(LOCK.read_text(encoding="utf-8"))
    if frozen["files"] != fingerprint() or frozen["development"] != data_id(dataset("dev")):
        raise ValueError("Frozen program, input or scoring contract changed")
    return frozen


def stats(values):
    ordered = sorted(values)
    return {
        "mean_ms": statistics.fmean(ordered),
        **{f"p{q}_ms": ordered[math.ceil(len(ordered) * q / 100) - 1] for q in (50, 95, 99)},
        "max_ms": ordered[-1],
        "serial_per_s": 1000 / statistics.fmean(ordered),
    }


def accuracy(cases, ranks):
    metrics = score(cases, ranks)
    return {k: metrics[k] for k in ("total", "missing", "hits", "macro_f1", "classes")}


def paired(cases, hl, baseline, *, interval=False):
    groups = defaultdict(list)
    changes = Counter()
    for c in cases:
        ours = hl[c.id][0] == c.expected
        theirs = baseline[c.id][0] == c.expected
        groups[c.text.split("\n", 1)[0].strip().casefold()].append(int(ours) - int(theirs))
        changes[
            "both_correct"
            if ours and theirs
            else "fixed"
            if ours
            else "broke"
            if theirs
            else "both_wrong"
        ] += 1
    result = {k: changes[k] for k in ("both_correct", "fixed", "broke", "both_wrong")}
    result["net"] = result["fixed"] - result["broke"]
    if interval:
        rng = random.Random(20261230)
        units = [(sum(d), len(d)) for d in groups.values()]
        samples = []
        for _ in range(5000):
            chosen = rng.choices(units, k=len(units))
            samples.append(100 * sum(x[0] for x in chosen) / sum(x[1] for x in chosen))
        samples.sort()
        result["groups"] = len(units)
        result["cluster_ci95_pp"] = [samples[124], samples[4874]]
    return result


def archive(model, split, cases):
    directory = ARCHIVE / model / split
    manifest = json.loads((directory / "run.json").read_text())
    expected = {
        "model": model,
        "split": split,
        "limit": None,
        "count": len(cases),
        "concurrency": 1,
        "warmup": True,
        "priority": False,
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{model}: baseline conditions differ")
    # Also validates dataset fingerprints, taxonomy order, every reference and request identity.
    rows = load_records(directory, manifest, cases)
    predictions = {r["id"]: r["ranking"] for r in rows if r["ok"]}
    if set(predictions) != {c.id for c in cases}:
        raise ValueError(f"Incomplete {model} baseline")
    elapsed = Counter()
    http = Counter()
    for row in rows:
        elapsed[row["id"]] += (row["end_ns"] - row["start_ns"]) / 1e6
        http[row["id"]] += row["model_call_ms"]
    calls = [call for row in rows for call in row["calls"]]

    def field(name):
        values = [c.get(name) for c in calls]
        return sum(values) if all(v is not None for v in values) else None

    details = {
        "identifier": manifest["requested"],
        "request_digest": manifest["request"],
        "call_time": stats(elapsed.values()),
        "http_time": stats(http.values()),
        "calls": len(calls),
        "retries": len(calls) - len(cases),
        "input_tokens": field("input_tokens"),
        "output_tokens": field("output_tokens"),
        "recorded_credits": field("cost"),
    }
    return predictions, details


def measure(engine, cases, repeats, k):
    engine.classify(WARMUP, top_k=k)
    ranks = {}
    per_run = []
    for iteration in range(repeats):
        elapsed = []
        cpu_start = process_time_ns()
        start = perf_counter_ns()
        for case in cases:
            before = perf_counter_ns()
            response = engine.classify(case.text, top_k=k)
            elapsed.append((perf_counter_ns() - before) / 1e6)
            ranked = response["ranking"]
            if iteration and ranks[case.id] != ranked:
                raise ValueError("Nondeterministic prediction")
            ranks[case.id] = ranked
        wall = (perf_counter_ns() - start) / 1e9
        cpu = (process_time_ns() - cpu_start) / 1e9
        per_run.append({**stats(elapsed), "wall_per_s": len(cases) / wall, "cpu_s": cpu})
    first = per_run[0]
    first["repeat_mean_ms"] = [r["mean_ms"] for r in per_run]
    first["median_run_ms"] = statistics.median(first["repeat_mean_ms"])
    return ranks, first


def partitions(split, cases):
    result = slices(cases, split)
    if split == "uat":
        dev = result["development"]
        valid = result["reserved"]
        known = {r.expected for r in dev}
        for key, subset in slices(valid, "uat").items():
            if key not in ("all", "development", "reserved") and subset:
                result["reserved_" + key] = subset
        result["reserved_novel_labels"] = [c for c in valid if c.expected not in known]
        result["reserved_known_labels"] = [c for c in valid if c.expected in known]
    return {name: group for name, group in result.items() if group}


def compare(split, cases, ranks, timing, first, include_archives):
    groups = partitions(split, cases)
    scores = {key: accuracy(g, ranks) for key, g in groups.items()}
    report = {
        "cases": data_id(cases),
        "actual_k": dict(Counter(len(row) for row in ranks.values())),
        "scores": scores,
        "call_time": timing,
        "top1_only": first,
        "archive": {},
    }
    other = {}
    for model in LLMS if include_archives else ():
        baseline, details = archive(model, split, cases)
        other[model] = baseline
        details["scores"] = {key: accuracy(g, baseline) for key, g in groups.items()}
        details["paired"] = {
            key: paired(g, ranks, baseline, interval=key == "reserved") for key, g in groups.items()
        }
        report["archive"][model] = details
    return report, other


def benchmark(output, repeats, include_archives):
    frozen = check_lock()
    output.mkdir(parents=True, exist_ok=False)
    t0 = perf_counter_ns()
    engine = Classifier()
    startup_ms = (perf_counter_ns() - t0) / 1e6
    if engine.labels != labels():
        raise ValueError("Unexpected taxonomy")
    result = {
        "engine": "engine-hl",
        "frozen_utc": frozen["created_utc"],
        "started_utc": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "startup_ms": startup_ms,
        "repeats": repeats,
        "concurrency": 1,
        "archive_folder": str(ARCHIVE.relative_to(SAMPLE)) if include_archives else None,
        "splits": {},
    }
    runs = {}
    for name, count in [("uat", 585), ("checks", 72)]:
        cases = dataset(name)
        if len(cases) != count:
            raise ValueError(f"Unexpected {name} size")
        rankings, latency = measure(engine, cases, repeats, 10)
        only, first = measure(engine, cases, repeats, 1)
        if any(only[i] != rr[:1] for i, rr in rankings.items()):
            raise ValueError("Top-1 differs from the full ranking")
        runs[name] = (cases, rankings, latency, first)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_process_mib"] = rss / (1024**2 if sys.platform == "darwin" else 1024)
    for name, (cases, ranks, timing, first) in runs.items():
        report, others = compare(name, cases, ranks, timing, first, include_archives)
        result["splits"][name] = report
        write_json(output / f"{name}-labels.json", score(cases, ranks)["per_label"])
        with (output / f"{name}-predictions.jsonl").open("x", encoding="utf-8") as f:
            for c in cases:
                row = {
                    "id": c.id,
                    "development": name == "uat" and development(c),
                    "expected": c.expected,
                    "ranking": ranks[c.id],
                    "other_choices": {k: v[c.id][0] for k, v in others.items()},
                }
                f.write(json.dumps(row) + "\n")
    result["reserved_synthetic"] = {}
    for key, group in combinations(reserved=True).items():
        ranks = {r.id: engine.classify(r.text)["ranking"] for r in group}
        result["reserved_synthetic"][key] = accuracy(group, ranks)
    # Predeclared diagnostics. No scores below feed back into the deployed classifier.
    cases, hl, _, _ = runs["uat"]
    validation = [c for c in cases if not development(c)]
    controls = similarity(engine, validation)
    for channel, model in ablations():
        controls["without_" + channel] = {
            case.id: model.classify(case.text, top_k=10)["ranking"] for case in validation
        }
    result["reserved_controls"] = {
        name: {"score": accuracy(validation, values), "paired": paired(validation, hl, values)}
        for name, values in controls.items()
    }
    check_lock()
    result["finished_utc"] = datetime.now(UTC).isoformat()
    write_json(output / "summary.json", result)
    for split, report in result["splits"].items():
        for group in ("all", "reserved"):
            if group in report["scores"]:
                g = report["scores"][group]
                print(
                    split,
                    group,
                    g["total"],
                    [g["hits"][k] for k in KS],
                    f"Macro-F1 {g['macro_f1']:.4f}",
                )
    print(output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--run", metavar="NAME")
    parser.add_argument(
        "--archive", action="store_true", help="Compare all four saved Qwen runs offline"
    )
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.verify:
        print("Frozen", check_lock()["created_utc"])
    else:
        if not args.run or args.run in {".", ".."} or "/" in args.run or args.repeats < 1:
            parser.error("Choose a new run name and a positive repeat count")
        benchmark(ROOT / "results" / args.run, args.repeats, args.archive)


if __name__ == "__main__":
    main()
