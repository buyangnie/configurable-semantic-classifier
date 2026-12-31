"""Run one local classification from a checkout of this sample."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent)]


def main():
    from classifier import Classifier
    from configuration import CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "text", nargs="?", help="Current user turn, or read the complete input from stdin"
    )
    parser.add_argument(
        "--history", action="append", default=[], help="An earlier turn, oldest first"
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--config", type=Path, default=CONFIG, help="Configuration directory")
    parser.add_argument(
        "--explain", action="store_true", help="Include evidence types, never the input"
    )
    args = parser.parse_args()
    text = sys.stdin.read() if args.text is None else args.text
    try:
        result = Classifier(args.config).classify(
            text, history=args.history, top_k=args.top_k, explain=args.explain
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
