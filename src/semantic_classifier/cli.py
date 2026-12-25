"""Command-line interface for single and streaming batch text classification."""

import argparse
import json
import sys
from pathlib import Path

from .classifier import Classifier
from .client import DecisionError
from .evaluation import evaluate
from .predict import iter_predictions
from .timing import CallTimings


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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semantic-classifier", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--rules", type=Path, required=True, help="classification rules JSON")
    common.add_argument(
        "--models",
        type=Path,
        help="provider JSON (default: SEMANTIC_CLASSIFIER_MODELS or bundled models.json)",
    )
    common.add_argument(
        "--provider",
        help="provider name (default: SEMANTIC_CLASSIFIER_PROVIDER, ollama, or sole entry)",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("validate", parents=[common], help="validate configuration offline")
    render = sub.add_parser("render", parents=[common], help="render request JSON offline")
    render.add_argument(
        "--text", default="sample input", help="sample input text for request state"
    )
    one = sub.add_parser("classify", parents=[common], help="classify one input string")
    one.add_argument("text", nargs="?", help="input text (default: read stdin)")
    one.add_argument("--text", dest="text_opt", help="input text (alternative to positional)")
    one.add_argument("--stdin", action="store_true", help="read input text from stdin")
    one.add_argument("--top-k", type=_positive, help="return only the highest K labels")
    batch = sub.add_parser("predict", parents=[common], help="stream batch predictions as JSONL")
    batch.add_argument(
        "source", nargs="?", type=Path, help="JSONL or plain-text file (default: stdin)"
    )
    batch.add_argument("--top-k", type=_positive, help="return only the highest K labels")
    batch.add_argument("--concurrency", type=_positive, default=4, help="parallel requests")
    batch.add_argument(
        "--fail-fast", action="store_true", help="stop at the first failed item (exit 2)"
    )
    evaluate_parser = sub.add_parser("evaluate", parents=[common], help="evaluate JSONL data")
    evaluate_parser.add_argument("source", type=Path)
    evaluate_parser.add_argument(
        "--top-k",
        type=_positive,
        action="append",
        default=[],
        help="additional Top-K metric (repeatable)",
    )
    evaluate_parser.add_argument(
        "--output", type=Path, required=True, help="new JSONL prediction log"
    )
    evaluate_parser.add_argument(
        "--resume", action="store_true", help="continue from a matching log"
    )
    evaluate_parser.add_argument(
        "--show-timings", action="store_true", help="stream each new request's timing to stderr"
    )
    evaluate_parser.add_argument(
        "--min-accuracy", type=_fraction, default=0, help="fail below this fraction"
    )
    timings = sub.add_parser("timings", help="summarize request latency from a JSONL log offline")
    timings.add_argument("log", type=Path, help="prediction log from evaluate")
    timings.add_argument("--csv", type=Path, help="new CSV for per-case model call times")
    return parser


def _classify_text(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    sources = sum((args.text is not None, args.text_opt is not None, args.stdin))
    if sources > 1:
        parser.error("pass text only once (positional, --text or --stdin)")
    if args.stdin or (args.text is None and args.text_opt is None):
        return sys.stdin.read()
    return args.text_opt if args.text_opt is not None else args.text


def _run_predict(args: argparse.Namespace, classifier: Classifier) -> int:
    source = args.source
    stream = sys.stdin if source is None else source.open(encoding="utf-8-sig")
    had_error = False
    try:
        results = iter_predictions(
            classifier,
            stream,
            top_k=args.top_k,
            concurrency=args.concurrency,
            fail_fast=args.fail_fast,
        )
        for item in results:
            print(json.dumps(item, ensure_ascii=False, allow_nan=False), flush=True)
            if "error" in item:
                had_error = True
                if args.fail_fast:
                    return 2
    finally:
        if stream is not sys.stdin:
            stream.close()
    return 1 if had_error else 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.action == "timings":
            timings = CallTimings.from_log(args.log)
            if args.csv:
                timings.write_csv(args.csv)
            print(json.dumps(timings.summary(), ensure_ascii=False, allow_nan=False))
            return 0
        classifier = Classifier(args.rules, models=args.models, provider=args.provider)
        if args.action == "validate":
            data = {
                "model": classifier.settings["model"],
                "backend": classifier.backend,
                "rank_limit": classifier.rank_limit,
                "labels": len(classifier.labels),
                "options": len(classifier.labels),
                "signature": classifier.signature,
            }
        elif args.action == "render":
            payload = classifier.request(args.text)
            data = {
                "request_bytes": len(json.dumps(payload, ensure_ascii=False).encode()),
                "request": payload,
            }
        elif args.action == "classify":
            data = classifier.classify_dict(_classify_text(parser, args), top_k=args.top_k)
        elif args.action == "predict":
            return _run_predict(args, classifier)
        else:
            data = evaluate(
                classifier,
                args.source,
                args.output,
                resume=args.resume,
                top_ks=tuple(args.top_k),
                progress=None if args.show_timings else _progress,
                on_call=_show_timing if args.show_timings else None,
            )
    except (ValueError, OSError, DecisionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(data, ensure_ascii=False, allow_nan=False))
    if args.action == "evaluate" and data["accuracy"] < args.min_accuracy:
        return 1
    return 0


def _progress(done: int, total: int) -> None:
    if done == total or done % 25 == 0:
        print(f"Evaluated {done}/{total}", file=sys.stderr)


def _show_timing(event: dict) -> None:
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), file=sys.stderr, flush=True)
