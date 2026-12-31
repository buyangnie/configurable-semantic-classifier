"""Score the four locked programs and the local comparison on a separate audit B."""

import argparse
import platform
import resource
import sys
from datetime import UTC, datetime
from time import perf_counter_ns

import suite  # isort: split

from benchmark import accuracy
from classifier import Classifier
from compiled import load
from design import Encoder
from evaluation.records import dataset, write_json
from linear import LinearScores
from local import run
from ranker import Ranker

from semantic_classifier.prediction import Prediction

OUTPUT = suite.ROOT / "results/audit-b"
WEIGHTS = suite.ROOT / "results/semantic-weights.json"


class Projection:
    def __init__(self):
        self.head = LinearScores(suite.ROOT / "results/projection")
        self.encoder = Encoder(load(WEIGHTS))

    def classify(self, text, top_k=10, explain=False):
        scores = self.head.score(self.encoder.encode(text))
        ranked = sorted(scores, key=scores.get, reverse=True)[:10]
        reply = Prediction(tuple(ranked), label_count=len(scores)).to_dict(top_k)
        if explain:
            reply["reason"] = "projection"
        return reply


def execute(name, out):
    snapshot = suite.verify()
    out.mkdir(exist_ok=True, parents=True)
    file = out / f"{name}.json"
    if file.exists():
        raise FileExistsError("Choose another output folder")
    start = perf_counter_ns()
    engine = {
        "primary": Classifier,
        "semantic": lambda: load(WEIGHTS),
        "projection": Projection,
        "ordering": Ranker,
    }[name]()
    result = {
        "identity": snapshot,
        "engine": name,
        "startup_ms": (perf_counter_ns() - start) / 1e6,
        "python": platform.python_version(),
        "machine": platform.platform(),
        "start": datetime.now(UTC).isoformat(),
        "splits": {},
    }
    for tag, rows in [
        ("fresh", suite.read()[0]),
        ("previous", suite.cases.read()[0]),
        ("uat", dataset("uat")),
        ("checks", dataset("checks")),
    ]:
        if tag != "fresh" and name != "ordering":
            continue
        item = run(engine, rows)
        result["splits"][tag] = item
        scores = accuracy(rows, {k: v["ranking"] for k, v in item["predictions"].items()})
        print(
            tag,
            name,
            scores["total"],
            scores["hits"],
            round(scores["macro_f1"], 4),
            round(item["timing"]["10"]["mean_ms"], 5),
            flush=True,
        )
    result["end"] = datetime.now(UTC).isoformat()
    result["peak_process_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )
    suite.verify()
    write_json(file, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method", choices=("primary", "semantic", "projection", "ordering", "qwen4")
    )
    parser.add_argument("--out", default=OUTPUT.name)
    parser.add_argument("--resume", action="store_true")
    opt = parser.parse_args()
    folder = OUTPUT.parent / opt.out
    if not folder.resolve().is_relative_to(OUTPUT.parent.resolve()):
        parser.error("Use a local folder")
    if opt.method == "qwen4":
        import qwen

        qwen.run(folder, resume=opt.resume, suite=suite)
    else:
        execute(opt.method, folder)
