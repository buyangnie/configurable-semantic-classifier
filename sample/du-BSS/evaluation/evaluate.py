"""Evaluate one du-BSS model, writing append-only logs for offline comparison."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import time_ns
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "engine-systemone/src", ROOT / "engine-llm/src"):
    sys.path.insert(0, str(path))

from dubss.engine import ClassificationFailure  # noqa: E402
from dubss_llm import TUNED_RULES, LLMClassifier  # noqa: E402
from dubss_systemone import BASELINE_RULES, DEFAULT_POLICY, DEFAULT_PRIORITY, DuBSSClassifier  # noqa: E402

from evaluation.metrics import summary  # noqa: E402
from evaluation.records import (  # noqa: E402
    MODELS,
    OPENROUTER_PROFILES,
    SPLITS,
    data_id,
    dataset,
    digest,
    labels,
    load_records,
    write_json,
)
from semantic_classifier import DecisionError  # noqa: E402


def make_engine(args):
    options = {}
    if args.models:
        options["models"] = args.models
    if args.rules:
        options["rules"] = args.rules
    if args.model in ("d3", "jev"):
        provider = "ollama" if args.model == "d3" else "typesafe"
        engine = DuBSSClassifier(
            provider=provider,
            policy_rules=None
            if args.no_priority or args.no_policy
            else (args.policy_rules or DEFAULT_POLICY),
            priority_rules=None if args.no_priority else (args.priority_rules or DEFAULT_PRIORITY),
            **options,
        )
    else:
        if args.no_priority or args.priority_rules or args.policy_rules or args.no_policy:
            raise ValueError("Priority rules only apply to System One")
        if args.model in OPENROUTER_PROFILES:
            provider = OPENROUTER_PROFILES[args.model]
            options["provider"] = provider
            if args.model.endswith("-tuned"):
                options.setdefault("rules", TUNED_RULES[provider])
        if args.model == "qwen4-base":
            if args.rules:
                raise ValueError("Baseline uses the unchanged System One main rules")
            options["rules"] = BASELINE_RULES
            options["retry_top1"] = False
        engine = LLMClassifier(**options)
    if engine.labels != labels():
        raise ValueError("Active intent codes or order differ from data/intents.csv")
    return engine


def evaluate(engine, args, split: str) -> bool:
    cases = dataset(split, args.limit)
    settings = engine.main.settings
    manifest = {
        "version": 1,
        "model": args.model,
        "requested": settings["model"],
        "split": split,
        "limit": args.limit,
        "count": len(cases),
        "dataset": data_id(cases),
        "labels": digest(engine.labels),
        "concurrency": args.concurrency,
        "priority": bool(getattr(engine, "routes", {})),
        "max_retries": engine.max_retries,
        "request": digest(
            [
                engine.main.signature,
                engine.request("signature"),
                engine.retry_request(engine.request("signature")),
            ]
        ),
    }
    if args.warmup:
        manifest["warmup"] = True
    directory = args.run_dir / args.model / split
    config = directory / "run.json"
    if args.resume and config.is_file():
        if json.loads(config.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"{config}: settings, rules or data changed")
    else:
        if directory.is_dir() and any(directory.iterdir()):
            raise ValueError(f"{directory}: use --resume or choose a new run directory")
        directory.mkdir(parents=True, exist_ok=True)
        write_json(config, manifest)
    rows = load_records(directory, manifest, cases)
    done = {r["id"] for r in rows if r["ok"]}
    pending = [c for c in cases if c.id not in done]
    if pending and args.warmup:
        engine.classify("Could you check my remaining mobile data allowance?")
        print(f"{args.model}/{split} warm-up complete (excluded from results)", flush=True)
    session = uuid4().hex
    run_id = digest(manifest)

    def predict(case):
        start = time_ns()
        try:
            prediction = engine.classify(case.text, top_k=10)
            record = {"ok": True, **prediction}
        except ClassificationFailure as exc:
            record = {"ok": False, "calls": exc.calls, "model_call_ms": exc.model_call_ms}
        return {
            "run_id": run_id,
            "session": session,
            "start_ns": start,
            "end_ns": time_ns(),
            "id": case.id,
            "expected": case.expected,
            **record,
        }

    name = f"{args.model}/{split}"
    print(f"{name} starting {len(pending)} pending, {len(done)} done", flush=True)
    consecutive = 0
    with (
        (directory / "predictions.jsonl").open("a", encoding="utf-8") as stream,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        for start in range(0, len(pending), args.concurrency * 4):
            batch = pending[start : start + args.concurrency * 4]
            for row in pool.map(predict, batch):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                if row["ok"]:
                    done.add(row["id"])
                    consecutive = 0
                else:
                    consecutive += 1
                    print(name, row["id"], row["calls"][-1]["error"], flush=True)
                if len(done) % 50 == 0:
                    print(f"{name} {len(done)}/{len(cases)}", flush=True)
            if consecutive >= 4:
                raise ValueError("Repeated failures. Check the endpoint, then use --resume")
    stats = summary(cases, split, load_records(directory, manifest, cases))
    write_json(directory / "summary.json", stats)
    print(
        f"{name} complete {len(done)}/{len(cases)}, top1 {stats['hits'][1]}/{len(cases)}",
        flush=True,
    )
    return len(done) == len(cases)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--split", choices=(*SPLITS, "dev"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--rules", type=Path)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--policy-rules", type=Path)
    policy.add_argument(
        "--no-policy",
        action="store_true",
        help="Disable the authorization question",
    )
    priority = parser.add_mutually_exclusive_group()
    priority.add_argument("--no-priority", action="store_true")
    priority.add_argument("--priority-rules", type=Path)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Send one unscored request before each pending dataset",
    )
    args = parser.parse_args(argv)
    try:
        if args.no_priority and args.policy_rules:
            raise ValueError("--no-priority disables both routing questions")
        if args.concurrency <= 0:
            raise ValueError("Concurrency must be positive")
        engine = make_engine(args)
        results = [
            evaluate(engine, args, split) for split in ([args.split] if args.split else SPLITS)
        ]
        return 0 if all(results) else 1
    except (ValueError, OSError, DecisionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
