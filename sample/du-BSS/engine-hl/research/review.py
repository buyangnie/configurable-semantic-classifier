"""Build an offline view of synthetic benchmark inputs. No real user messages or credentials."""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "audit_c"))

import third  # noqa: E402
from comparison import get_hl, get_qwen, load_hl  # noqa: E402

suite = third.suite


def read_run(folder, source, names):
    identity = source.verify()
    rows, families, parts = source.read()
    data = {}
    for name in names:
        blob = load_hl(folder, name, identity)
        pred, ms, _ = get_hl(blob, "fresh", rows)
        sources = blob["splits"]["fresh"]["predictions"]
        data[name] = {i: [p, round(ms[i], 4), sources[i]["source"]] for i, p in pred.items()}
    pred, ms, _ = get_qwen(folder, rows, identity)
    data["qwen4"] = {i: [p, round(ms[i], 3), "Splash"] for i, p in pred.items()}
    return [
        [
            r.id,
            parts[r.id],
            families[r.id],
            r.text,
            r.expected,
            {k: items[r.id] for k, items in data.items()},
        ]
        for r in rows
    ]


def main():
    with (ROOT.parent / "data/intents.csv").open(encoding="utf-8-sig") as f:
        codes = {
            r["意图编码"]: r["中文含义"] for r in csv.DictReader(f) if r["绑定识别提示词"] == "是"
        }
    a = read_run(ROOT / "results/comparison-2", suite.cases, ["primary", "semantic"])
    b = read_run(ROOT / "results/audit-b", suite, ["primary", "semantic", "projection", "ordering"])
    c = read_run(
        ROOT / "results/audit-c", third, ["primary", "semantic", "projection", "ordering", "scope"]
    )
    bundle = (
        json.dumps(dict(codes=codes, A=a, B=b, C=c), ensure_ascii=False, separators=(",", ":"))
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
    )
    template = (HERE / "review.template.html").read_text(encoding="utf-8")
    output = ROOT / "reports/review.html"
    output.write_text(template.replace("/*DATA*/", bundle), encoding="utf-8")
    print(output, output.stat().st_size)


if __name__ == "__main__":
    main()
