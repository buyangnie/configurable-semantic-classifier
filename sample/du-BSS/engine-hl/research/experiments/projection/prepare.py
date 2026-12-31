"""Emit a local numeric sparse design, with no messages or previous model answers."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE.parent / "semantic"),
    str(HERE.parents[1]),
    str(HERE.parents[2] / "src"),
    str(HERE.parents[3]),
]

from algorithms.retrieval import normalize  # noqa: E402
from challenger import Challenger  # noqa: E402
from data import ROOT, inputs  # noqa: E402
from design import Encoder  # noqa: E402
from evaluation.records import labels  # noqa: E402

CODES = labels()

WORK = ROOT / "results/projection"


def key(s):
    return hashlib.blake2s(s.encode(), digest_size=10).hexdigest()


def encode_row(enc, r, part):
    attrs = enc.encode(r.text)
    return {
        "part": part,
        "opening": key(normalize(r.text.split("\n")[0])),
        "label": CODES.index(r.expected),
        "features": {name: {key(token): v for token, v in x.items()} for name, x in attrs.items()},
    }


def main():
    WORK.mkdir(exist_ok=True)
    enc = Encoder(Challenger())
    seen = set()
    with (WORK / "design.jsonl").open("w") as f:
        for name, rows in inputs().items():
            section = "added" if name in ("compact", "boundaries", "context") else name
            for r in rows:
                if r.id in seen:
                    raise ValueError("Development ID collision")
                seen.add(r.id)
                f.write(json.dumps(encode_row(enc, r, section)) + "\n")
    (WORK / "codes.json").write_text(json.dumps(labels()))
    print(len(seen))


if __name__ == "__main__":
    main()
