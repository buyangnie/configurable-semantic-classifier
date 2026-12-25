"""CLI for validating rules, running Plan B, caching Stage 1 and offline analysis."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from semantic_classifier import DecisionError

from .cache import load_stage1_cache, run_stage1_cache, sweep_shortlist_recall
from .classifier import PlanBClassifier
from .dataset import load_cases, read_ids_file, select_cases, select_cases_by_ids
from .metrics import summarize
from .reporting import write_category_tables
from .rules import core_rules
from .runner import run_evaluation

ENGINE_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_ROOT = ENGINE_ROOT.parent


def _positive(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _fraction(value: str) -> float:
    threshold = float(value)
    if not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("expected a fraction between 0 and 1")
    return threshold


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _common_data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--rules", type=Path, default=ENGINE_ROOT / "config" / "rules.json")
    parser.add_argument("--models", type=Path, default=ENGINE_ROOT / "config" / "models.json")
    parser.add_argument("--provider", default="ollama")
    parser.add_argument("--dataset", type=Path, default=SAMPLE_ROOT / "data" / "dataset")
    parser.add_argument("--limit", type=_positive, help="randomly sample N cases with --seed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ids-file", type=Path, help="select specific case IDs (plain lines or JSONL with id)"
    )
    parser.add_argument("--stage1-fields", default="definition")
    parser.add_argument("--max-consecutive-errors", type=_positive, default=20)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="engine-jev", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    val = sub.add_parser("validate", help="validate rules offline without calling the model")
    val.add_argument("--rules", type=Path, default=ENGINE_ROOT / "config" / "rules.json")
    val.add_argument("--models", type=Path, default=ENGINE_ROOT / "config" / "models.json")
    val.add_argument("--provider", default="ollama")
    val.add_argument("--stage1-fields", default="definition")

    s1 = sub.add_parser("stage1", help="build a resumable Stage 1 score cache for train tuning")
    _common_data_args(s1)
    s1.add_argument("--split", default="train", choices=["train", "val", "test"])
    s1.add_argument("--output", type=Path, required=True, help="new cache directory")
    s1.add_argument("--resume", action="store_true")
    s1.add_argument("--show-timings", action="store_true")

    run = sub.add_parser("run", help="run two-stage classification on a dataset split")
    _common_data_args(run)
    run.add_argument("--split", default="test", choices=["train", "val", "test"])
    run.add_argument("--candidate-k", type=_positive, default=16)
    run.add_argument("--stage1-cache", type=Path, help="reuse an existing Stage 1 score cache")
    run.add_argument("--output", type=Path, required=True, help="new run directory")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--show-timings", action="store_true")
    run.add_argument("--min-accuracy", type=_fraction, default=0.0)
    run.add_argument(
        "--stage2-instructions",
        help="override Stage 2 intent instructions (literal text or @path to a UTF-8 file)",
    )
    run.add_argument(
        "--stage2-preserve-order",
        action="store_true",
        help="present Stage 2 options in shortlist (S1 score) order instead of rules order",
    )
    run.add_argument(
        "--fallback-max-rank",
        type=_positive,
        help="only force a fallback into Stage 2 candidates when its S1 rank is at most this value",
    )
    run.add_argument(
        "--stage2-fields",
        help="comma-separated Stage 2 option fields (must include definition; default: all four fields)",
    )
    run.add_argument(
        "--bracket-groups",
        type=_positive,
        help="tournament rerank: partition Top-K shortlist into this many groups and rerank each group separately",
    )
    run.add_argument(
        "--bracket-advance",
        type=_positive,
        default=2,
        help="number of candidates advancing from each bracket group to the final rerank (default 2)",
    )

    sw = sub.add_parser("sweep-k", help="compute Stage 1 Top-K recall offline from a cache")
    sw.add_argument("cache_dir", type=Path)
    sw.add_argument("--ks", default="1,2,4,8,12,16,20,24,32,48,64")

    rep = sub.add_parser("report", help="recompute summary from an existing run directory offline")
    rep.add_argument("run_dir", type=Path)
    rep.add_argument("--rules", type=Path, default=ENGINE_ROOT / "config" / "rules.json")

    err = sub.add_parser("errors", help="inspect mismatches against local dataset offline")
    err.add_argument("run_dir", type=Path)
    err.add_argument("--dataset", type=Path, default=SAMPLE_ROOT / "data" / "dataset")
    err.add_argument("--mode", default="wrong", choices=["wrong", "broke", "fixed", "missed"])
    err.add_argument("--limit", type=_positive, default=20)
    err.add_argument("--max-chars", type=_positive, default=300)
    return parser


def _progress(done: int, total: int) -> None:
    if done == total or done % 25 == 0:
        print(f"Completed {done}/{total}", file=sys.stderr, flush=True)


def _run_progress(done: int, total: int, _record: dict) -> None:
    _progress(done, total)


def _show_event(event: dict) -> None:
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), file=sys.stderr, flush=True)


def _parse_fields(value: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in value.split(",") if s.strip())


def _resolve_text_option(value: str | None) -> str | None:
    if value is None:
        return None
    if value.startswith("@"):
        return Path(value[1:]).read_text(encoding="utf-8").strip()
    return value


def _case_fingerprint(cases) -> str:
    payload = json.dumps(
        [[c.id, c.level1, c.level2] for c in cases], ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.action == "errors":
            manifest = json.loads(
                (args.run_dir / "run.json").read_text(encoding="utf-8")
            )
            dataset_map = {
                c.id: c for c in load_cases(args.dataset, manifest["split"])
            }
            selected = []
            with (args.run_dir / "predictions.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    s1_ok = row["stage1_choice"] == row["expected_level2"]
                    s2_ok = row["choice_level2"] == row["expected_level2"]
                    in_short = row["expected_level2"] in row["shortlist"]
                    keep = (
                        (args.mode == "wrong" and not s2_ok)
                        or (args.mode == "broke" and s1_ok and not s2_ok)
                        or (args.mode == "fixed" and not s1_ok and s2_ok)
                        or (args.mode == "missed" and not in_short)
                    )
                    if keep and len(selected) < args.limit:
                        case = dataset_map[row["id"]]
                        selected.append(
                            {
                                "id": row["id"],
                                "expected": f"{row['expected_level1']}/{row['expected_level2']}",
                                "stage1_choice": row["stage1_choice"],
                                "choice": f"{row['choice_level1']}/{row['choice_level2']}",
                                "expected_stage1_rank": row["stage1_expected_rank"],
                                "title": case.title[: args.max_chars],
                                "description": case.description[: args.max_chars],
                            }
                        )
            print(json.dumps(selected, ensure_ascii=False, indent=2))
            return 0

        if args.action == "sweep-k":
            ks = [int(part.strip()) for part in args.ks.split(",") if part.strip()]
            if not ks or any(k < 1 for k in ks):
                raise ValueError("--ks must be a comma-separated list of positive integers")
            result = sweep_shortlist_recall(args.cache_dir, ks)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
            return 0

        if args.action == "report":
            records = []
            pred_file = args.run_dir / "predictions.jsonl"
            with pred_file.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        records.append(json.loads(line))
            fallback_labels = ()
            categories = None
            run_file = args.run_dir / "run.json"
            if run_file.is_file():
                manifest = json.loads(run_file.read_text(encoding="utf-8"))
                fallback_labels = tuple(manifest.get("fallback_labels", ()))
                categories = manifest.get("categories")
            if categories is None:
                raw_rules = json.loads(args.rules.read_text(encoding="utf-8"))
                categories = [o["id"] for o in core_rules(raw_rules)["options"]]
            summary = summarize(
                records, fallback_labels=fallback_labels, categories=categories
            )
            expected_total = summary["total"]
            if run_file.is_file():
                expected_total = manifest.get("case_count", expected_total)
            summary["expected_total"] = expected_total
            summary["missing"] = max(0, expected_total - len(records))
            summary["complete"] = summary["missing"] == 0
            (args.run_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            write_category_tables(args.run_dir, summary["per_category"])
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
            return 0

        fields = _parse_fields(args.stage1_fields)
        k_value = args.candidate_k if args.action == "run" else 16
        planner = PlanBClassifier(
            args.rules,
            models_path=args.models,
            provider=args.provider,
            candidate_k=k_value,
            stage1_fields=fields,
            stage2_instructions=(
                _resolve_text_option(args.stage2_instructions)
                if args.action == "run"
                else None
            ),
            stage2_preserve_order=(
                args.stage2_preserve_order if args.action == "run" else False
            ),
            fallback_max_rank=(
                args.fallback_max_rank if args.action == "run" else None
            ),
            stage2_fields=(
                _parse_fields(args.stage2_fields)
                if args.action == "run" and args.stage2_fields
                else None
            ),
            bracket_groups=(
                args.bracket_groups if args.action == "run" else None
            ),
            bracket_advance=(
                args.bracket_advance if args.action == "run" else 2
            ),
        )
        if args.action == "validate":
            print(
                json.dumps(
                    {
                        "labels": len(planner.labels),
                        "level1_labels": len(set(planner.level_map.values())),
                        "fallback_labels": list(planner.fallbacks),
                        "model": planner.settings["model"],
                        "max_request_bytes": planner.settings.get("max_request_bytes"),
                        "stage1_signature": planner.stage1_signature,
                        "full_rules_signature": planner.full_signature,
                    },
                    ensure_ascii=False,
                )
            )
            return 0

        dataset_sha = _sha256(args.dataset / f"{args.split}.jsonl")
        all_cases = load_cases(args.dataset, args.split, label_levels=planner.level_map)
        if args.ids_file is not None:
            if args.limit is not None:
                raise ValueError("--ids-file cannot be combined with --limit")
            cases = select_cases_by_ids(all_cases, read_ids_file(args.ids_file))
        else:
            cases = select_cases(all_cases, args.limit, args.seed)
        if args.action == "stage1":
            manifest = {
                "format_version": 1,
                "rules_sha256": _sha256(args.rules),
                "stage1_signature": planner.stage1_signature,
                "provider": planner.provider,
                "model_settings": planner.settings,
                "stage1_fields": list(planner.stage1_fields),
                "labels": list(planner.labels),
                "split": args.split,
                "dataset_sha256": dataset_sha,
                "limit": args.limit,
                "seed": args.seed if args.limit is not None else None,
                "ids_file": str(args.ids_file.resolve()) if args.ids_file is not None else None,
                "case_count": len(cases),
                "cases_fingerprint": _case_fingerprint(cases),
            }
            summary = run_stage1_cache(
                planner.shortlist,
                cases,
                args.output,
                manifest,
                resume=args.resume,
                on_call=_show_event if args.show_timings else None,
                progress=None if args.show_timings else _progress,
                max_consecutive_errors=args.max_consecutive_errors,
            )
            print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
            return 0 if summary["complete"] else 1

        if planner.candidate_k < 2:
            raise ValueError("candidate-k must be at least 2")

        predict = planner.predict
        cache_path = None
        if args.stage1_cache is not None:
            cached = load_stage1_cache(
                args.stage1_cache,
                expected_stage1_signature=planner.stage1_signature,
                expected_dataset_sha256=dataset_sha,
            )
            missing_ids = [c.id for c in cases if c.id not in cached]
            if missing_ids:
                raise ValueError(
                    f"Stage1 cache is missing {len(missing_ids)} selected cases "
                    f"(first: {missing_ids[0]}); build the cache for this selection first"
                )

            def predict(case):
                return planner.rerank(case, cached[case.id])

            cache_path = str(args.stage1_cache.resolve())

        manifest = {
            "format_version": 1,
            "rules_sha256": _sha256(args.rules),
            "full_rules_signature": planner.full_signature,
            "stage1_signature": planner.stage1_signature,
            "provider": planner.provider,
            "model_settings": planner.settings,
            "candidate_k": planner.candidate_k,
            "stage1_fields": list(planner.stage1_fields),
            "stage1_cache": cache_path,
            "split": args.split,
            "dataset_sha256": dataset_sha,
            "limit": args.limit,
            "seed": args.seed if args.limit is not None else None,
            "ids_file": str(args.ids_file.resolve()) if args.ids_file is not None else None,
            "case_count": len(cases),
            "cases_fingerprint": _case_fingerprint(cases),
            "categories": list(planner.labels),
            "fallback_labels": list(planner.fallbacks),
        }
        if planner.stage2_instructions is not None:
            manifest["stage2_instructions"] = planner.stage2_instructions
        if planner.stage2_preserve_order:
            manifest["stage2_preserve_order"] = True
        if planner.fallback_max_rank is not None:
            manifest["fallback_max_rank"] = planner.fallback_max_rank
        if planner.stage2_fields is not None:
            manifest["stage2_fields"] = list(planner.stage2_fields)
        if planner.bracket_groups is not None:
            manifest["bracket_groups"] = planner.bracket_groups
            manifest["bracket_advance"] = planner.bracket_advance
        summary = run_evaluation(
            predict,
            cases,
            args.output,
            manifest,
            resume=args.resume,
            progress=None if args.show_timings else _run_progress,
            on_call=_show_event if args.show_timings else None,
            max_consecutive_errors=args.max_consecutive_errors,
            require_shortlist_subset=(planner.bracket_groups is None),
        )
    except (ValueError, OSError, DecisionError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    if args.action == "run" and (
        not summary["complete"] or summary["top1"] < args.min_accuracy
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
