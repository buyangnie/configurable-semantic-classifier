"""Command-line interface for interactive and batch use."""

import argparse
import json
import sys
from pathlib import Path

from .classifier import Classifier
from .client import DecisionError
from .evaluation import evaluate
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


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("expected a port between 1 and 65535")
    return port


def _history(value: str) -> list:
    try:
        messages = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError("invalid JSON history") from exc
    if not isinstance(messages, list):
        raise argparse.ArgumentTypeError("expected a JSON array")
    return messages


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="semantic-classifier", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--rules", type=Path, help="classification JSON (default: bundled RC)")
    common.add_argument("--models", type=Path, help="provider JSON (default: bundled providers)")
    common.add_argument("--provider", default="ollama", help="provider name (default: ollama)")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("validate", parents=[common], help="validate configuration offline")
    serve = sub.add_parser("serve", parents=[common], help="start the optional HTTP API")
    serve.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    serve.add_argument("--port", default=8000, type=_port, help="listen port (default: 8000)")
    one = sub.add_parser("classify", parents=[common], help="rank intents for a single turn")
    one.add_argument("text", help="current user message")
    history = one.add_mutually_exclusive_group()
    history.add_argument("--history", action="append", help="previous user turn, repeat in order")
    history.add_argument(
        "--history-json", type=_history, help="JSON array of role/content messages"
    )
    one.add_argument("--top-k", type=_positive, help="return only the highest K scores")
    batch = sub.add_parser("evaluate", parents=[common], help="evaluate JSONL or RC Excel data")
    batch.add_argument("source", type=Path)
    batch.add_argument("--output", type=Path, required=True, help="new JSONL prediction log")
    batch.add_argument("--resume", action="store_true", help="continue from a matching log")
    batch.add_argument(
        "--show-timings", action="store_true", help="stream each new request's timing to stderr"
    )
    batch.add_argument("--min-accuracy", type=_fraction, default=0, help="fail below this fraction")
    timings = sub.add_parser("timings", help="summarize request latency from a JSONL log offline")
    timings.add_argument("log", type=Path, help="prediction log from evaluate")
    timings.add_argument("--csv", type=Path, help="new CSV for per-case model call times")
    return parser


def _progress(done: int, total: int) -> None:
    if done == total or done % 25 == 0:
        print(f"Evaluated {done}/{total}", file=sys.stderr)


def _show_timing(event: dict) -> None:
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.action == "timings":
            timings = CallTimings.from_log(args.log)
            if args.csv:
                timings.write_csv(args.csv)
            print(json.dumps(timings.summary(), ensure_ascii=False, allow_nan=False))
            return 0
        classifier = Classifier(args.rules, models=args.models, provider=args.provider)
        if args.action == "serve":
            try:
                import uvicorn

                from .api import create_app
            except ImportError as exc:
                raise ValueError(
                    "Install the API extra with python -m pip install '.[api]'"
                ) from exc
            uvicorn.run(create_app(classifier), host=args.host, port=args.port)
            return 0
        if args.action == "validate":
            request = classifier.request("validation")
            data = {
                "model": request["model"],
                "labels": len(classifier.labels),
                "questions": {name: len(q["criteria"]) for name, q in request["questions"].items()},
                "signature": classifier.signature,
            }
        elif args.action == "classify":
            history = args.history_json if args.history_json is not None else args.history or []
            data = classifier.classify(args.text, history=history).to_dict(args.top_k)
        else:
            data = evaluate(
                classifier,
                args.source,
                args.output,
                resume=args.resume,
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
