"""Pure-CPU merging and head-category aggregation for compatible train runs."""

import csv
import io
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

from .metrics import build_summary, write_per_category_files

THRESHOLD_90 = 0.9 - 1e-12
FULL_TABLE_COLUMNS = [
    "level2",
    "full_train_support",
    "eval_support",
    "top1_correct",
    "top1_accuracy",
    "top5_correct",
    "top5_accuracy",
    "top10_correct",
    "top10_accuracy",
]


def load_predictions(run_dir: Path) -> dict[str, dict]:
    path = Path(run_dir) / "predictions.jsonl"
    out: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get("id"), str) or not row.get("choice_level2"):
            raise ValueError(f"Invalid prediction record in {path}: missing id/choice_level2")
        out[row["id"]] = row
    return out


def check_compatible(manifests: Sequence[dict]) -> None:
    if not manifests:
        raise ValueError("No manifests to compare")
    keys = ("model_settings", "prompt_sha256", "prompt_version", "mode", "rules_sha256", "split")
    base = manifests[0]
    for other in manifests[1:]:
        for key in keys:
            if base.get(key) != other.get(key):
                raise ValueError(f"Incompatible run manifests on {key}")


def merge_runs(
    run_dirs: Sequence[Path],
    *,
    labels: Sequence[str],
    fallback_labels: Sequence[str] = ("others",),
    concurrency: int = 4,
) -> tuple[list[dict], dict, dict]:
    if not run_dirs:
        raise ValueError("run_dirs must be non-empty")
    manifests = [json.loads((Path(d) / "run.json").read_text(encoding="utf-8")) for d in run_dirs]
    check_compatible(manifests)

    merged: dict[str, dict] = {}
    source_counts: dict[str, int] = {}
    overlap_ids: set[str] = set()
    overlap_choice_diffs = 0
    for run_dir in run_dirs:
        preds = load_predictions(run_dir)
        source_counts[Path(run_dir).name] = len(preds)
        for sample_id, row in preds.items():
            if sample_id in merged:
                overlap_ids.add(sample_id)
                if merged[sample_id]["choice_level2"] != row["choice_level2"]:
                    overlap_choice_diffs += 1
            merged[sample_id] = row

    records = list(merged.values())
    ids = [r["id"] for r in records]
    summary = build_summary(
        records,
        expected_total=len(ids),
        failed_ids=[],
        expected_ids=ids,
        labels=list(labels),
        fallback_labels=tuple(fallback_labels),
        concurrency=concurrency,
    )
    info = {
        "note": "Offline merge by id of compatible frozen-config runs (not a single run/resume target).",
        "sources": source_counts,
        "overlap_ids": len(overlap_ids),
        "overlap_choice_differences": overlap_choice_diffs,
        "dedupe_rule": "later directory in run_dirs wins on duplicate id",
        "merged_unique_ids": len(records),
    }
    return records, summary, info


def write_merged_dir(out_dir: Path, records: Sequence[dict], summary: dict, info: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_per_category_files(out_dir, summary)
    (out_dir / "merge-info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def micro_metrics(records: Iterable[dict]) -> dict:
    rows = list(records)
    n = len(rows)
    top1 = sum(r["choice_level2"] == r["expected_level2"] for r in rows)
    top5 = sum(r["expected_level2"] in r.get("ranked_labels", [])[:5] for r in rows)
    top10 = sum(r["expected_level2"] in r.get("ranked_labels", [])[:10] for r in rows)
    return {
        "n": n,
        "top1_correct": top1,
        "top5_correct": top5,
        "top10_correct": top10,
        "top1": (top1 / n) if n else None,
        "top5": (top5 / n) if n else None,
        "top10": (top10 / n) if n else None,
    }


def select_head_labels(full_train_counts: dict[str, int], min_full_support: int) -> list[str]:
    return sorted(k for k, v in full_train_counts.items() if v >= min_full_support)


def select_strong_head(
    per_category: dict[str, dict],
    head_labels: Iterable[str],
    *,
    min_eval_support: int = 5,
    min_top1: float = 0.75,
) -> list[str]:
    chosen = [
        label
        for label in head_labels
        if per_category[label]["support"] >= min_eval_support
        and per_category[label]["top1_accuracy"] is not None
        and per_category[label]["top1_accuracy"] >= min_top1 - 1e-12
    ]
    return sorted(
        chosen,
        key=lambda label: (-per_category[label]["top1_accuracy"], -per_category[label]["support"], label),
    )


def count_ge_90(per_category: dict[str, dict], labels: Iterable[str]) -> int:
    return sum(
        1
        for label in labels
        if per_category[label]["top1_accuracy"] is not None
        and per_category[label]["top1_accuracy"] >= THRESHOLD_90
    )


def full_support_table(
    per_category: dict[str, dict],
    full_train_counts: dict[str, int],
    labels: Sequence[str],
) -> list[dict]:
    rows = []
    for label in labels:
        stat = per_category[label]
        rows.append(
            {
                "level2": label,
                "full_train_support": int(full_train_counts.get(label, 0)),
                "eval_support": stat["support"],
                "top1_correct": stat["top1_correct"],
                "top1_accuracy": stat["top1_accuracy"],
                "top5_correct": stat["top5_correct"],
                "top5_accuracy": stat["top5_accuracy"],
                "top10_correct": stat["top10_correct"],
                "top10_accuracy": stat["top10_accuracy"],
            }
        )
    rows.sort(key=lambda r: (-r["full_train_support"], -r["eval_support"], r["level2"]))
    return rows


def write_full_support_csv(path: Path, rows: Sequence[dict]) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(FULL_TABLE_COLUMNS)
    for r in rows:
        writer.writerow(["" if r[k] is None else r[k] for k in FULL_TABLE_COLUMNS])
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    tmp.write_bytes(buf.getvalue().encode("utf-8-sig"))
    tmp.replace(path)


def format_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def format_full_support_markdown(rows: Sequence[dict]) -> str:
    lines = [
        "| level2 | full_train_support | eval_support | top1_correct | top1_accuracy | top5_accuracy | top10_accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['level2']} | {r['full_train_support']} | {r['eval_support']} | "
            f"{r['top1_correct']} | {format_pct(r['top1_accuracy'])} | "
            f"{format_pct(r['top5_accuracy'])} | {format_pct(r['top10_accuracy'])} |"
        )
    return "\n".join(lines)


def select_variant_eval_ids(
    records: Sequence[dict],
    head_labels: Iterable[str],
    *,
    n_target: int = 200,
    seed: int = 42,
) -> list[str]:
    import random
    from collections import Counter, defaultdict

    head_set = set(head_labels)
    pool = [r for r in records if r["expected_level2"] in head_set]
    by_label: dict[str, list[str]] = defaultdict(list)
    for r in pool:
        by_label[r["expected_level2"]].append(r["id"])
    counts = Counter({k: len(v) for k, v in by_label.items()})
    total = sum(counts.values())
    if total == 0:
        return []

    quotas: dict[str, int] = {}
    for label in sorted(counts):
        quotas[label] = max(2, round(n_target * counts[label] / total))
        quotas[label] = min(quotas[label], counts[label])

    while sum(quotas.values()) > n_target:
        adjustable = [k for k in sorted(quotas) if quotas[k] > 2]
        if not adjustable:
            break
        victim = max(adjustable, key=lambda k: (quotas[k] - round(n_target * counts[k] / total), k))
        quotas[victim] -= 1
    while sum(quotas.values()) < n_target:
        adjustable = [k for k in sorted(counts) if quotas[k] < counts[k]]
        if not adjustable:
            break
        needy = min(adjustable, key=lambda k: (quotas[k] / counts[k], k))
        quotas[needy] += 1

    chosen: set[str] = set()
    for label in sorted(by_label):
        ids = list(by_label[label])
        random.Random(f"{seed}:{label}").shuffle(ids)
        chosen.update(ids[: quotas[label]])
    return [r["id"] for r in pool if r["id"] in chosen]
