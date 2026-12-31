"""Run one isolated measurement against sealed audit C, no searching or selection."""

import argparse
import platform
import resource
import sys
from datetime import UTC, datetime
from time import perf_counter_ns

import third  # isort: split

from benchmark import accuracy
from classifier import Classifier
from compiled import load
from evaluation.records import dataset, write_json
from local import run
from ranker import Ranker
from run import WEIGHTS, Projection
from scope import Interpreter

RUN = third.ROOT / "results/audit-c"


def main():
    engines = {
        "primary": Classifier,
        "semantic": lambda: load(WEIGHTS),
        "projection": Projection,
        "ordering": Ranker,
        "scope": lambda: Interpreter(Ranker()),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(*engines, "qwen4"))
    parser.add_argument("--out", default=RUN.name)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = RUN.parent / args.out
    if not out.resolve().is_relative_to(RUN.parent.resolve()):
        parser.error("Choose a local output name")
    out.mkdir(parents=True, exist_ok=True)
    identity = third.verify()
    dest = out / f"{args.method}.json"
    if dest.exists():
        raise FileExistsError(dest)
    if args.method == "qwen4":
        import qwen

        qwen.run(out, resume=args.resume, suite=third)
        return
    t = perf_counter_ns()
    engine = engines[args.method]()
    report = {
        "engine": args.method,
        "identity": identity,
        "startup_ms": (perf_counter_ns() - t) / 1e6,
        "python": platform.python_version(),
        "machine": platform.platform(),
        "start": datetime.now(UTC).isoformat(),
        "splits": {},
    }
    groups = {"fresh": third.read()[0]}
    if args.method == "scope":
        groups.update(uat=dataset("uat"), checks=dataset("checks"))
    for name, rows in groups.items():
        measured = run(engine, rows)
        report["splits"][name] = measured
        print(
            name,
            args.method,
            accuracy(rows, {k: p["ranking"] for k, p in measured["predictions"].items()}),
            measured["timing"]["10"]["mean_ms"],
            flush=True,
        )
    report["end"] = datetime.now(UTC).isoformat()
    report["peak_process_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )
    third.verify()
    write_json(dest, report)


if __name__ == "__main__":
    main()
