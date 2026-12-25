"""Evaluate du-BSS JSONL cases with the sample's priority fusion wrapper."""

import argparse
import json
import sys
from pathlib import Path

from semantic_classifier.evaluation import read_cases
from semantic_classifier.predict import iter_predictions

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dubss_classifier import DEFAULT_PRIORITY, DEFAULT_RULES, DuBSSClassifier  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSONL with id, text and expected")
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    parser.add_argument("--priority-rules", type=Path, default=DEFAULT_PRIORITY)
    parser.add_argument("--no-priority", action="store_true", help="score the main question only")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--provider")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output", type=Path, help="new JSONL prediction log (no overwrite)")
    args = parser.parse_args(argv)

    try:
        cases = list(read_cases(args.source))
        if not cases:
            raise ValueError("empty dataset")
        expected_by_id = {case.id: case.expected for case in cases}
        classifier = DuBSSClassifier(
            args.rules,
            None if args.no_priority else args.priority_rules,
            provider=args.provider,
            models=args.models,
        )
        if len(expected_by_id) != len(cases) or set(expected_by_id.values()) - set(
            classifier.labels
        ):
            raise ValueError("Expected unique ids and known expected labels")
        lines = (json.dumps({"id": c.id, "text": c.text}, ensure_ascii=False) for c in cases)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        top1 = top3 = 0
        failed = []
        dest = args.output.open("x", encoding="utf-8") if args.output else None
        try:
            for row in iter_predictions(classifier, lines, concurrency=args.concurrency):
                if dest:
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    dest.flush()
                if "error" in row:
                    failed.append(row)
                    continue
                expected = expected_by_id[row["id"]]
                top1 += row["choice"] == expected
                top3 += expected in row["ranking"][:3]
        finally:
            if dest:
                dest.close()
        summary = {
            "total": len(cases),
            "succeeded": len(cases) - len(failed),
            "failed": len(failed),
            "top1_accuracy": round(top1 / len(cases), 6),
            "top3_accuracy": round(top3 / len(cases), 6),
            "errors": failed[:5],
        }
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())
