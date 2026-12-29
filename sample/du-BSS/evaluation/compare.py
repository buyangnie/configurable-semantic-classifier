"""Rebuild comparable metrics from finished logs without calling a model."""

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import overlap, summary  # noqa: E402
from evaluation.records import MODELS, SPLITS, dataset, load_records, write_json  # noqa: E402
from evaluation.reporting import write_reports  # noqa: E402

DEFAULT_COMPARISON = ("d3", "jev", "qwen4")


def paired_counts(cases, choices):
    counts = {}
    for a, b in combinations(choices, 2):
        pair = Counter()
        for case in cases:
            left = choices[a][case.id] == case.expected
            right = choices[b][case.id] == case.expected
            pair[("both" if right else "lost") if left else ("gained" if right else "neither")] += 1
        counts[f"{a}/{b}"] = {key: pair[key] for key in ("both", "lost", "gained", "neither")}
    return counts


def compare(root, models):
    if len(set(models)) != len(models):
        raise ValueError("Choose distinct model configurations")
    result = {}
    requests = {}
    for split in SPLITS:
        scores, choices, manifests = {}, {}, {}
        for model in models:
            folder = root / model / split
            cfg = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            if cfg["version"] != 1 or cfg["model"] != model or cfg["split"] != split:
                raise ValueError(f"{folder}: wrong run format, model or split")
            if requests.setdefault(model, cfg["request"]) != cfg["request"]:
                raise ValueError(f"{model}: request changed between datasets")
            if manifests:
                first = next(iter(manifests.values()))
                if any(
                    cfg.get(k) != first.get(k)
                    for k in ("dataset", "concurrency", "labels", "warmup")
                ):
                    raise ValueError(f"{folder}: different cases, concurrency or labels")
            manifests[model] = cfg
            cases = dataset(split, cfg["limit"])
            rows = load_records(folder, cfg, cases)
            if len({r["id"] for r in rows}) != len(cases) or cfg["count"] != len(cases):
                raise ValueError(f"{folder}: incomplete run, use --resume")
            scores[model] = summary(cases, split, rows)
            choices[model] = {r["id"]: r.get("choice") if r["ok"] else None for r in rows}
        result[split] = {
            "runs": manifests,
            "models": scores,
            "choices": choices,
            "pairs": paired_counts(cases, choices),
            "overlap": overlap(cases, choices),
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=DEFAULT_COMPARISON)
    args = parser.parse_args(argv)
    try:
        report = compare(args.run_dir, args.models)
        dest = args.run_dir / "comparison"
        dest.mkdir(parents=True, exist_ok=True)
        write_reports(dest, report)
        write_json(dest / "summary.json", report)
        print(dest / "model-comparison.md")
        return int(any(s["missing"] for d in report.values() for s in d["models"].values()))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
