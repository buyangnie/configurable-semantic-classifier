"""Build the challenger, or classify one input offline."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT.parent)]


def main():
    from compiled import load, save

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Use only the fixed development group")
    parser.add_argument("--coefficients", type=Path, default=ROOT / "results/semantic-weights.json")
    parser.add_argument("--config", type=Path, default=HERE)
    parser.add_argument("--base", type=Path, default=ROOT / "config")
    parser.add_argument("--history", action="append", default=[])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("text", nargs="?")
    args = parser.parse_args()
    try:
        if args.build:
            from evaluation.records import dataset

            save(args.coefficients, dataset("dev"), base=args.base, config=args.config)
            print(args.coefficients, file=sys.stderr)
            if args.text is None:
                return
        c = load(args.coefficients, base=args.base, config=args.config)
        result = c.classify(
            args.text if args.text is not None else sys.stdin.read(),
            history=args.history,
            top_k=args.top_k,
            explain=args.explain,
        )
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
