"""Isolated serial timing and scoring of the two frozen local programs."""

import argparse
import platform
import resource
import statistics
import sys
from datetime import UTC, datetime
from time import perf_counter_ns, process_time_ns

import cases  # isort: split

from benchmark import WARMUP, stats
from classifier import Classifier
from compiled import load
from evaluation.metrics import development, score
from evaluation.records import data_id, dataset, labels, write_json
from seal import WEIGHTS


def run(engine, rows):
    results = {}
    entry = {}
    for k in (10, 1):
        engine.classify(WARMUP, top_k=k)
        means = []
        for trial in range(9):
            costs = []
            cpu0 = process_time_ns()
            t0 = perf_counter_ns()
            for r in rows:
                start = perf_counter_ns()
                p = engine.classify(r.text, top_k=k)
                ns = perf_counter_ns() - start
                costs.append(ns / 1e6)
                if p["choice"] != p["ranking"][0] or p["model_call_ms"] is not None:
                    raise ValueError("Invalid ranking or model execution")
                if not trial and k == 10:
                    results[r.id] = {"ranking": p["ranking"], "ms": ns / 1e6}
                elif p["ranking"] != results[r.id]["ranking"][:k]:
                    raise ValueError(f"Non-reproducible ranking {r.id}")
            elapsed = (perf_counter_ns() - t0) / 1e9
            cpu = (process_time_ns() - cpu0) / 1e9
            means.append(statistics.fmean(costs))
            if trial == 0:
                entry[str(k)] = {**stats(costs), "wall_per_s": len(rows) / elapsed, "cpu_s": cpu}
        entry[str(k)]["nine_means_ms"] = means
    for r in rows:
        results[r.id]["source"] = engine.classify(r.text, explain=True)["reason"]
    return {"fingerprint": data_id(rows), "timing": entry, "predictions": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["primary", "semantic"])
    parser.add_argument("--out", default="comparison-2")
    args = parser.parse_args()
    identity = cases.verify()
    out = cases.ROOT / "results" / args.out
    if not args.out or not out.resolve().is_relative_to((cases.ROOT / "results").resolve()):
        raise ValueError("Use an unused local result name")
    out.mkdir(parents=True, exist_ok=True)
    dest = out / (args.engine + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    t0 = perf_counter_ns()
    engine = Classifier() if args.engine == "primary" else load(WEIGHTS)
    startup = (perf_counter_ns() - t0) / 1e6
    if engine.labels != labels():
        raise ValueError("Unexpected label order")
    result = {
        "engine": args.engine,
        "identity": identity,
        "startup_ms": startup,
        "start": datetime.now(UTC).isoformat(),
        "machine": platform.platform(),
        "python": platform.python_version(),
        "splits": {},
    }
    for name, rows in [
        ("fresh", cases.read()[0]),
        ("uat", dataset("uat")),
        ("checks", dataset("checks")),
    ]:
        measured = run(engine, rows)
        result["splits"][name] = measured
        preds = {k: v["ranking"] for k, v in measured["predictions"].items()}
        for tag, subset in [
            (name, rows),
            ("reserved", [r for r in rows if name == "uat" and not development(r)]),
        ]:
            if not subset:
                continue
            report = score(subset, preds)
            print(tag, report["total"], report["hits"], round(report["macro_f1"], 5))
        print("timing", measured["timing"]["10"]["mean_ms"], measured["timing"]["10"]["p95_ms"])
    result["end"] = datetime.now(UTC).isoformat()
    result["peak_process_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )
    cases.verify()
    write_json(dest, result)
    print(dest)


if __name__ == "__main__":
    main()
