"""CLI: validate, preview, run and report for the generative LLM baseline."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from .classifier import LLMClassifier
from .client import ChatClient
from .config import endpoint_path, load_json, provider_settings
from .dataset import (
    cases_fingerprint,
    load_cases,
    load_id_list,
    select_by_ids,
    select_cases,
)
from .errors import ModelError
from .prompts import MODES, build_system_prompt, build_user_prompt, prompt_fingerprint
from .rules import load_rules
from .runner import run_evaluation, summarize_run_dir

ENGINE_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_ROOT = ENGINE_ROOT.parent
DEFAULT_RULES = ENGINE_ROOT / "config" / "rules.json"
DEFAULT_MODELS = ENGINE_ROOT / "config" / "models.json"
DEFAULT_DATASET = SAMPLE_ROOT / "data" / "dataset"


def _positive(value: str) -> int:
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _nonnegative(value: str) -> int:
    try:
        n = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a non-negative integer") from exc
    if n < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return n


def _fraction(value: str) -> float:
    try:
        threshold = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a fraction between 0 and 1") from exc
    if not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("expected a fraction between 0 and 1")
    return threshold


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError as exc:
        raise ValueError(f"Cannot read file {path}: {exc}") from exc


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="engine-llm", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    val = sub.add_parser("validate", help="validate rules, prompt presets and model configs offline")
    val.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    val.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    val.add_argument("--provider", help="require this provider key to exist (all entries are checked)")
    val.add_argument("--mode", choices=MODES, help="only render this prompt mode (default: both)")

    pre = sub.add_parser("preview", help="print exact system/user messages offline, never calling HTTP")
    pre.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    pre.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    pre.add_argument("--split", default="test", choices=["train", "val", "test"])
    pre.add_argument("--mode", default="full", choices=MODES)
    pre.add_argument("--limit", type=_positive, help="first N cases in dataset order (default: 1)")
    pre.add_argument("--id", dest="ids", action="append", help="specific ticket id (repeatable)")
    pre.add_argument(
        "--summary-only",
        action="store_true",
        help="print character/byte statistics without dumping full prompt text",
    )

    run = sub.add_parser("run", help="run LLM classification on a dataset split")
    run.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    run.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    run.add_argument("--provider", default="splash")
    run.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    run.add_argument("--split", default="test", choices=["train", "val", "test"])
    run.add_argument("--limit", type=_positive, help="randomly sample N cases with --seed")
    run.add_argument(
        "--ids-file",
        type=Path,
        help="select exact IDs from a text file (one ID per line) or JSONL with an id field",
    )
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--mode", default="full", choices=MODES)
    run.add_argument("--max-retries", type=_nonnegative, default=1, help="retries after first attempt")
    run.add_argument("--output", type=Path, required=True, help="run output directory")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--min-accuracy", type=_fraction, default=0.0)
    run.add_argument(
        "--show-timings",
        action="store_true",
        help="write one JSON event per model request to stderr",
    )
    run.add_argument("--max-consecutive-errors", type=_positive, default=20)
    run.add_argument("--concurrency", type=_positive, default=1)

    rep = sub.add_parser("report", help="recompute summary.json from an existing run directory offline")
    rep.add_argument("run_dir", type=Path)
    rep.add_argument("--min-accuracy", type=_fraction, default=0.0)
    return parser


def _validate_command(args) -> int:
    rules = load_rules(args.rules)
    models_doc = load_json(args.models)
    if args.provider is not None and args.provider not in models_doc:
        raise ValueError(f"Unknown provider {args.provider!r} in {args.models}")

    modes = [args.mode] if args.mode else list(MODES)
    dummy = SimpleNamespace(title="示例标题", description="示例工单描述")
    prompt_summaries = []
    for mode in modes:
        info = prompt_fingerprint(rules, mode)
        user = build_user_prompt(dummy)
        prompt_summaries.append(
            {
                **info,
                "example_user_chars": len(user),
                "label_count_in_prompt": len(rules.labels),
            }
        )

    providers_summary = {}
    for name in models_doc:
        settings = provider_settings(models_doc, name)
        env_name = settings.get("api_key_env")
        providers_summary[name] = {
            "backend": settings["backend"],
            "base_url": settings["base_url"],
            "endpoint_path": endpoint_path(settings),
            "model": settings["model"],
            "api_key_env": env_name,
            "api_key_env_set": bool(os.environ.get(env_name, "").strip()) if env_name else None,
            "temperature": settings["temperature"],
        }

    _print_json(
        {
            "ok": True,
            "rules_sha256": _sha256_file(args.rules),
            "label_count": len(rules.labels),
            "level1_count": len(set(rules.level_map.values())),
            "global_rules_count": len(rules.global_rules),
            "fallback_labels": list(rules.fallbacks),
            "redirect_label": rules.redirect_label,
            "prompts": prompt_summaries,
            "providers": providers_summary,
        }
    )
    return 0


def _preview_command(args) -> int:
    rules = load_rules(args.rules)
    cases = load_cases(args.dataset, args.split, label_levels=rules.level_map)
    if args.ids:
        by_id = {c.id: c for c in cases}
        missing = [case_id for case_id in args.ids if case_id not in by_id]
        if missing:
            raise ValueError(f"Ticket id(s) not found in {args.split}: {missing[:5]}")
        selected = [by_id[case_id] for case_id in args.ids]
        if args.limit is not None:
            selected = selected[: args.limit]
    else:
        selected = cases[: (args.limit or 1)]

    system = build_system_prompt(rules, args.mode)
    for case in selected:
        user = build_user_prompt(case)
        pair_sha = _sha256_bytes(f"{system}\n\x00{user}".encode())
        print(
            f"=== id={case.id} mode={args.mode} system_chars={len(system)} "
            f"user_chars={len(user)} total_chars={len(system) + len(user)} "
            f"system_utf8_bytes={len(system.encode('utf-8'))} "
            f"user_utf8_bytes={len(user.encode('utf-8'))} request_prompt_sha256={pair_sha} ==="
        )
        if not args.summary_only:
            print("--- SYSTEM ---")
            print(system)
            print("--- USER ---")
            print(user)
            print()
    return 0


def _run_command(args) -> int:
    rules = load_rules(args.rules)
    models_doc = load_json(args.models)
    settings = provider_settings(models_doc, args.provider)
    client = ChatClient(settings, provider=args.provider, labels=rules.labels)

    dataset_file = args.dataset / f"{args.split}.jsonl"
    dataset_sha = _sha256_file(dataset_file)
    all_cases = load_cases(args.dataset, args.split, label_levels=rules.level_map)
    if args.ids_file is not None and args.limit is not None:
        raise ValueError("--ids-file and --limit cannot be used together")
    if args.ids_file is not None:
        cases = select_by_ids(all_cases, load_id_list(args.ids_file))
        ids_file_sha = _sha256_file(args.ids_file)
    else:
        cases = select_cases(all_cases, args.limit, args.seed)
        ids_file_sha = None
    prompt_info = prompt_fingerprint(rules, args.mode)

    on_call = None
    if args.show_timings:
        def on_call(event: dict) -> None:
            print(json.dumps(event, ensure_ascii=False, allow_nan=False), file=sys.stderr, flush=True)
    classifier = LLMClassifier(
        rules,
        client,
        mode=args.mode,
        max_retries=args.max_retries,
        on_call=on_call,
    )

    manifest = {
        "format_version": 1,
        "engine": "engine-llm",
        "rules_sha256": _sha256_file(args.rules),
        **prompt_info,
        "provider": args.provider,
        "backend": client.settings["backend"],
        "model_settings": client.settings,
        "max_retries": args.max_retries,
        "concurrency": args.concurrency,
        "split": args.split,
        "dataset_sha256": dataset_sha,
        "limit": args.limit,
        "seed": args.seed if args.limit is not None else None,
        "ids_file_sha256": ids_file_sha,
        "case_count": len(cases),
        "cases_fingerprint": cases_fingerprint(cases),
        "case_ids": [c.id for c in cases],
        "labels_sha256": _sha256_bytes(
            json.dumps(list(rules.labels), ensure_ascii=False).encode("utf-8")
        ),
        "label_map": rules.level_map,
        "fallback_labels": list(rules.fallbacks),
    }

    def progress(done: int, total: int, _row: dict) -> None:
        if done == total or done % 25 == 0:
            print(f"Completed {done}/{total}", file=sys.stderr, flush=True)

    summary = run_evaluation(
        classifier.predict,
        cases,
        args.output,
        manifest,
        level_map=rules.level_map,
        resume=args.resume,
        progress=None if args.show_timings else progress,
        max_consecutive_errors=args.max_consecutive_errors,
        concurrency=args.concurrency,
    )
    _print_json(summary)
    if not summary["complete"] or summary["top1"] < args.min_accuracy:
        return 1
    return 0


def _report_command(args) -> int:
    summary = summarize_run_dir(args.run_dir)
    _print_json(summary)
    if not summary["complete"] or summary["top1"] < args.min_accuracy:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.action == "validate":
            return _validate_command(args)
        if args.action == "preview":
            return _preview_command(args)
        if args.action == "run":
            return _run_command(args)
        if args.action == "report":
            return _report_command(args)
        raise ValueError(f"Unsupported action: {args.action}")
    except (ValueError, OSError, ModelError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
