"""Convert the du-BSS UAT workbook into plain-text JSONL with context inlined."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import BadZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dubss_classifier import format_input  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def build_cases(source: Path) -> list[dict]:
    from openpyxl import load_workbook

    try:
        book = load_workbook(source, read_only=True, data_only=True)
    except BadZipFile as exc:
        raise ValueError("Expected a readable XLSX file") from exc
    cases = []
    try:
        for title, prefix in (("单轮", "S"), ("多轮", "M")):
            if title not in book.sheetnames:
                continue
            rows = book[title].iter_rows(max_col=2, values_only=True)
            if next(rows, None) != ("语料", "预期意图"):
                raise ValueError(f"{title}: expected headers 语料 and 预期意图")
            previous: list[str] = []
            for number, (text, expected) in enumerate(rows, 2):
                key = f"{prefix}{number}"
                if text is None or not str(text).strip():
                    if expected is not None:
                        raise ValueError(f"{key}: missing input text")
                    previous.clear()
                    continue
                text = str(text)
                if expected is not None and str(expected).strip():
                    cases.append(
                        {
                            "id": key,
                            "text": format_input(text, previous),
                            "expected": str(expected).strip(),
                        }
                    )
                if prefix == "M":
                    previous.append(text)
    finally:
        book.close()
    return cases


def render_jsonl(cases: list[dict]) -> str:
    return "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "uat.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "uat.jsonl")
    parser.add_argument("--check", action="store_true", help="verify the output without writing")
    parser.add_argument("--force", action="store_true", help="replace an existing output file")
    args = parser.parse_args()
    try:
        content = render_jsonl(build_cases(args.input))
        if args.check:
            if not args.output.is_file() or args.output.read_text(encoding="utf-8") != content:
                print(f"error: {args.output} does not match {args.input}", file=sys.stderr)
                return 1
        else:
            mode = "w" if args.force else "x"
            with args.output.open(mode, encoding="utf-8") as dest:
                dest.write(content)
    except (ImportError, ValueError, OSError, BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
