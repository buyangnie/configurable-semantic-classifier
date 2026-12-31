"""Run only the local, already-installed du-BSS Splash Qwen4 comparison engine."""

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import cases  # isort: split

from benchmark import WARMUP
from evaluation.records import digest, labels, write_json

sys.path.insert(0, str(cases.ROOT.parent / "engine-llm/src"))
from dubss.engine import ClassificationFailure  # noqa: E402
from dubss_llm import LLMClassifier  # noqa: E402

ENDPOINT = "http://127.0.0.1:8000/v1"
MODEL = "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF:UD-Q4_K_XL"
REQUEST = "5b3339e32940999326f2c489dae1c8c3285007da6ffffd52f73284076a2c4343"


def local_engine():
    # Use the local engine exactly as recorded by the du-BSS evaluation harness.
    model = LLMClassifier()
    config = model.main.settings
    signature = digest(
        [
            model.main.signature,
            model.request("signature"),
            model.retry_request(model.request("signature")),
        ]
    )
    if (
        config["base_url"] != ENDPOINT
        or config["model"] != MODEL
        or signature != REQUEST
        or config.get("api_key_env")
        or model.labels != labels()
    ):
        raise ValueError("Expected the frozen local Qwen4 configuration and request signature")
    return model


def run(folder, resume=False, *, suite=cases):
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    identity = suite.verify()
    rows, _, _ = suite.read()
    engine = local_engine()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "qwen4.jsonl"
    meta = folder / "qwen4-run.json"
    manifest = {
        "identity": identity,
        "model": MODEL,
        "request": REQUEST,
        "concurrency": 1,
        "warmup": True,
    }
    done = set()
    if path.exists() or meta.exists():
        if not resume or json.loads(meta.read_text()) != manifest:
            raise ValueError("Use --resume with an identical manifest, or choose a new folder")
        if path.exists():
            for i, line in enumerate(path.read_text().splitlines()):
                record = json.loads(line)
                if record["id"] != rows[i].id or record["id"] in done:
                    raise ValueError("Unexpected prediction")
                done.add(record["id"])
    else:
        write_json(meta, manifest)
    if len(done) == len(rows):
        print("All predictions present", len(rows))
        return
    print("Warming up the local server", flush=True)
    engine.classify(WARMUP, top_k=10)
    t0 = time.perf_counter()
    n = 0
    consecutive = 0
    with path.open("a", encoding="utf-8") as log:
        for i, row in enumerate(rows, 1):
            if row.id in done:
                continue
            wall = datetime.now(UTC).isoformat()
            start = time.perf_counter_ns()
            try:
                result = engine.classify(row.text, top_k=10)
                rank = result["ranking"]
                calls = result["calls"]
            except ClassificationFailure as error:
                rank = []
                calls = error.calls
            elapsed = (time.perf_counter_ns() - start) / 1e6
            safe = [
                {
                    k: v
                    for k, v in item.items()
                    if k in ("ok", "ms", "model", "input_tokens", "output_tokens")
                }
                for item in calls
            ]
            log.write(
                json.dumps(
                    {"id": row.id, "start": wall, "ms": elapsed, "ranking": rank, "calls": safe}
                )
                + "\n"
            )
            log.flush()
            consecutive = 0 if rank else consecutive + 1
            n += 1
            if i == 1 or i % 25 == 0 or i == len(rows) or not rank:
                print(
                    i,
                    "/",
                    len(rows),
                    "elapsed",
                    round(time.perf_counter() - t0, 1),
                    "s",
                    "remaining",
                    round((time.perf_counter() - t0) / n * (len(rows) - i)),
                    "s",
                    flush=True,
                )
            if consecutive >= 3:
                raise RuntimeError("Three consecutive empty results, inspect the local endpoint")
    suite.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="comparison-2")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    dest = cases.ROOT / "results" / args.out
    if not dest.resolve().is_relative_to((cases.ROOT / "results").resolve()):
        parser.error("Invalid output directory")
    run(dest, args.resume)
