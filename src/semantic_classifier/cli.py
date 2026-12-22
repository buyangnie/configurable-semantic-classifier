"""Command-line interface for interactive and batch use."""

import argparse
import json
import sys
from pathlib import Path

from .classifier import Classifier
from .client import DecisionError
from .evaluation import evaluate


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
    common.add_argument("--rules", type=Path, help="classification JSON (default: bundled RC)")
    common.add_argument("--models", type=Path, help="provider JSON (default: bundled providers)")
    common.add_argument("--provider", default="ollama", help="provider name (default: ollama)")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("validate", parents=[common], help="validate configuration offline")
    one = sub.add_parser("classify", parents=[common], help="rank intents for a single turn")
    one.add_argument("text", help="current user message")
    one.add_argument(
        "--history", action="append", default=[], help="previous user turn, repeat in order"
    )
    one.add_argument("--top-k", type=_positive, help="return only the highest K scores")
    batch = sub.add_parser("evaluate", parents=[common], help="evaluate JSONL or RC Excel data")
    batch.add_argument("source", type=Path)
    batch.add_argument("--output", type=Path, required=True, help="new JSONL prediction log")
    batch.add_argument("--resume", action="store_true", help="continue from a matching log")
    batch.add_argument("--min-accuracy", type=_fraction, default=0, help="fail below this fraction")
    return parser


def _progress(done: int, total: int) -> None:
    if done == total or done % 25 == 0:
        print(f"Evaluated {done}/{total}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        classifier = Classifier(args.rules, models=args.models, provider=args.provider)
        if args.action == "validate":
            request = classifier.request("validation")
            data = {
                "model": request["model"],
                "labels": len(classifier.labels),
                "questions": {name: len(q["criteria"]) for name, q in request["questions"].items()},
                "signature": classifier.signature,
            }
        elif args.action == "classify":
            data = classifier.classify(args.text, history=args.history).to_dict(args.top_k)
        else:
            data = evaluate(
                classifier, args.source, args.output, resume=args.resume, progress=_progress
            )
    except (ValueError, OSError, DecisionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(data, ensure_ascii=False, allow_nan=False))
    if args.action == "evaluate" and data["accuracy"] < args.min_accuracy:
        return 1
    return 0
