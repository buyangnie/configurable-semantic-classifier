"""Audit an already selected independent multiclass scoring rule, including its oracle ceiling."""

import hashlib
import json
import sys
from datetime import UTC, datetime
from time import perf_counter_ns

import prepare  # isort: split

from linear import LinearScores
from selection import select

ROOT = prepare.ROOT
WORK = prepare.WORK
sys.path.insert(0, str(ROOT / "research/audit"))

import cases  # noqa: E402
from benchmark import accuracy, stats  # noqa: E402
from evaluation.metrics import development  # noqa: E402
from evaluation.records import data_id, dataset, write_json  # noqa: E402

LOCK = prepare.HERE / "locked.json"


def identity():
    best = select()[0]
    trained = json.loads((WORK / "projection.json").read_text())
    for key in ("recipe", "penalty", "class_power", "include_pairs"):
        if trained[key] != best["power" if key == "class_power" else key]:
            raise ValueError(f"Expected the selected representation: {key}")
    if trained["labels"] != list(prepare.CODES):
        raise ValueError("Unknown code inventory")
    return {
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(prepare.HERE.glob("*.py"))
        },
        "second": hashlib.sha256(
            (prepare.HERE.parent / "semantic/release.json").read_bytes()
        ).hexdigest(),
        "study": hashlib.sha256((WORK / "study.json").read_bytes()).hexdigest(),
        "features": hashlib.sha256((WORK / "design.jsonl").read_bytes()).hexdigest(),
        "weights": hashlib.sha256((WORK / "projection.f32").read_bytes()).hexdigest(),
        "vocabulary": hashlib.sha256((WORK / "projection.json").read_bytes()).hexdigest(),
        "best": best,
        "max_primal_error": trained["max_error"],
        "fit_n": trained["fit_n"],
    }


def score_group(rows, own, peer_predictions):
    solo = accuracy(rows, own)
    top1 = {"projection": own, **peer_predictions}
    ceilings = {}
    for chosen in (
        ("primary", "semantic"),
        ("semantic", "projection"),
        ("primary", "semantic", "projection"),
    ):
        ceilings["+".join(chosen)] = sum(
            any(c.expected in top1[n][c.id][:1] for n in chosen) for c in rows
        )
    correct_only = sum(
        c.expected in own[c.id][:1]
        and all(c.expected not in peer_predictions[n][c.id][:1] for n in peer_predictions)
        for c in rows
    )
    return {"score": solo, "oracle_hits": ceilings, "unique_hits": correct_only}


def audit():
    sealed = json.loads(LOCK.read_text())
    if sealed["identity"] != identity():
        raise ValueError("Projection differs from its lock")
    run = ROOT / "results/comparison-2"
    verified = cases.verify()
    peers = {k: json.loads((run / f"{k}.json").read_text()) for k in ("primary", "semantic")}
    if any(blob["identity"] != verified for blob in peers.values()):
        raise ValueError("Unrecognized earlier predictions")
    model = LinearScores(WORK)
    enc = prepare.Encoder(prepare.Challenger())

    def classify(text):
        scores = model.score(enc.encode(text))
        return sorted(scores, key=scores.get, reverse=True)[:10]

    report = {}
    for name, rows in [
        ("fresh", cases.read()[0]),
        ("uat", dataset("uat")),
        ("checks", dataset("checks")),
    ]:
        rank = {}
        elapsed = []
        classify("Could you check my remaining mobile data allowance?")
        for c in rows:
            start = perf_counter_ns()
            rank[c.id] = classify(c.text)
            elapsed.append((perf_counter_ns() - start) / 1e6)
        if any(blob["splits"][name]["fingerprint"] != data_id(rows) for blob in peers.values()):
            raise ValueError("Unpaired inputs")
        references = {
            tag: {k: v["ranking"] for k, v in d["splits"][name]["predictions"].items()}
            for tag, d in peers.items()
        }
        report[name] = {**score_group(rows, rank, references), "time": stats(elapsed)}
        if name == "uat":
            report["reserved"] = score_group(
                [r for r in rows if not development(r)], rank, references
            )
    write_json(WORK / "comparison.json", report)
    for key, val in report.items():
        print(key, val["score"], val["oracle_hits"], val["unique_hits"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--lock"] and not LOCK.exists():
        write_json(LOCK, {"timestamp": datetime.now(UTC).isoformat(), "identity": identity()})
    else:
        audit()
