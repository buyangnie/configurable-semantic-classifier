"""Combine only prospective results of the exact same frozen implementation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "audit_c"))

import third  # noqa: E402
from comparison import changes, get_hl, get_qwen, load_hl, summarize  # noqa: E402
from evaluation.records import write_json  # noqa: E402


def main():
    runs = {"A": "comparison-2", "B": "audit-b", "C": "audit-c"}
    tables = []
    for name, rounds in [
        ("primary", "ABC"),
        ("semantic", "ABC"),
        ("projection", "BC"),
        ("ordering", "BC"),
        ("scope", "C"),
    ]:
        cases = []
        ours = {}
        other = {}
        times = []
        qwen = []
        for tag, module in zip("ABC", (third.suite.cases, third.suite, third), strict=True):
            if tag not in rounds:
                continue
            manifest = module.verify()
            rows = module.read()[0]
            folder = ROOT / "results" / runs[tag]
            mine, lat, _ = get_hl(load_hl(folder, name, manifest), "fresh", rows)
            peer, ref, _ = get_qwen(folder, rows, manifest)
            cases.extend(rows)
            ours.update(mine)
            other.update(peer)
            times.extend(lat.values())
            qwen.extend(ref.values())
        if len(cases) != len(ours) or set(ours) != set(other):
            raise ValueError("Case overlap")
        entry = {
            "engine": name,
            "prospective": rounds,
            "scores": summarize(cases, ours),
            "reference": summarize(cases, other),
            "paired": changes(cases, ours, other),
            "ms": sum(times) / len(times),
            "qwen_ms": sum(qwen) / len(qwen),
        }
        tables.append(entry)
        print(name, rounds, entry["scores"], entry["reference"]["macro_f1"], entry["paired"])
    write_json(ROOT / "reports/pooled.json", tables)


if __name__ == "__main__":
    main()
