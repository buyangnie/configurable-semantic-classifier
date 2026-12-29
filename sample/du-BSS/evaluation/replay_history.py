"""Compare the recorded 2026-12-22 System One rankings with a completed du-BSS run offline."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.compare import DEFAULT_COMPARISON, compare, paired_counts  # noqa: E402
from evaluation.metrics import KS, score  # noqa: E402
from evaluation.records import DATA, ROOT, SPLITS, data_id, dataset, labels  # noqa: E402
from evaluation.reporting import hit, table  # noqa: E402
from semantic_classifier import Prediction  # noqa: E402

# The original UAT input was a workbook. Checks was a structured-history JSONL.
# Pin the historical sources and the normalized 0.2 cases for this particular replay.
SOURCES = {
    "uat": "0d2bf8c969c4bbb7748aac024e739e6d959bbf8ffc471b32f78f1b03879f8f5b",
    "checks": "69d255373b0c019dc386d4dcbf447381c9c9130108d0d4aa1e42c4531683d5e9",
}
NORMALIZED = {
    "uat": "a08880e825f6730a865ab4a51f6b6e3d1ae6179c7b253e371986361b6575ce06",
    "checks": "833d69814cf95ba2eb22e23b8c9c14b3b226b7bcb486b19d73e8678f23a29eca",
}


def read_rankings(path, cases, codes, source_hash):
    rankings = {}
    expected = {c.id: c.expected for c in cases}
    run_ids = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            run_ids.add(row["run_id"])
            if len(run_ids) != 1 or not row["run_id"].endswith(":" + source_hash):
                raise ValueError(f"{path}: historical run mismatch")
            ranking = [s["id"] for s in row["scores"]]
            probs = {s["id"]: s["score"] for s in row["scores"]}
            prediction = Prediction(ranking, probs, label_count=len(codes))
            key = row["id"]
            if (
                set(ranking) != set(codes)
                or key in rankings
                or key not in expected
                or row["expected"] != expected[key]
                or row["choice"] != prediction.choice
            ):
                raise ValueError(f"{path}: invalid historical prediction")
            rankings[key] = ranking
    if set(rankings) != set(expected):
        raise ValueError(f"{path}: incomplete historical run")
    return rankings


def replay(run_dir):
    if hashlib.sha256((DATA / "uat.xlsx").read_bytes()).hexdigest() != SOURCES["uat"]:
        raise ValueError("UAT workbook changed")
    current = compare(run_dir, DEFAULT_COMPARISON)
    lines = [
        "# 91 类历史基准复算",
        "历史两行使用 2026-12-22 的原始预测，后三行使用本轮串行复测的预测。"
        "同一批 ID、预期标签及评分函数，服务端请求结构和判据版本不同。此表用于核对业务效果，不能据此分离模型本身的能力差异。",
    ]
    for split in SPLITS:
        cases = dataset(split)
        group = current[split]
        if data_id(cases) != NORMALIZED[split] or any(
            run["dataset"] != NORMALIZED[split] for run in group["runs"].values()
        ):
            raise ValueError(f"Expected complete fixed {split} dataset")
        scores, choices = {}, {}
        for model, folder in (("d3 历史", "d3"), ("JEV 历史", "typesafe")):
            path = ROOT / "results" / folder / f"{split}-predictions.jsonl"
            ranks = read_rankings(path, cases, labels(), SOURCES[split])
            scores[model] = score(cases, ranks)
            choices[model] = {k: v[0] for k, v in ranks.items()}
        for model, name in (("d3", "d3 本轮"), ("jev", "JEV 本轮"), ("qwen4", "Qwen4 本轮")):
            scores[name] = group["models"][model]
            choices[name] = group["choices"][model]
        lines.append("## " + ("UAT" if split == "uat" else "Checks"))
        lines.append(
            table(
                ["方案", *(f"Top-{k}" for k in KS), "Macro-F1", "拒答漏判", "误拒答"],
                [
                    [
                        m,
                        *(hit(s["hits"][k], s["total"]) for k in KS),
                        f"{s['macro_f1']:.2%}",
                        s["per_label"]["BOT_REFUSAL"]["missed"],
                        s["per_label"]["BOT_REFUSAL"]["false_positives"],
                    ]
                    for m, s in scores.items()
                ],
            )
        )
        pairs = paired_counts(cases, choices)
        lines.append(
            table(
                ["前者 → 后者", "均正确", "改对", "改错", "均未命中", "净增"],
                [
                    [
                        f"{a} → {b}",
                        v["both"],
                        v["gained"],
                        v["lost"],
                        v["neither"],
                        v["gained"] - v["lost"],
                    ]
                    for key, v in pairs.items()
                    for a, b in [key.split("/")]
                    if a.endswith("历史")
                    and b.endswith("本轮")
                    and (a.split()[0] == b.split()[0] or b.startswith("Qwen4"))
                ],
            )
        )
    lines.append(
        "历史日志逐条校验运行标识、数据指纹、ID、预期编码、全部 91 个编码的排序、概率及首选。"
        "旧日志与本轮逐条记录仅保留在本地，本表不重新发送任何模型请求。"
    )
    return "\n\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(replay(args.run_dir), end="")
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
