"""Seal the shared ranking rule and all source dependencies before preparing test B."""

import hashlib
import json
import sys
from datetime import UTC, datetime

from calibration import HOME, cases  # isort: split

from ceiling import LOCK as OTHER
from ceiling import identity as projection_identity
from evaluation.records import write_json
from ranker import WORK, Ranker


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def identity():
    cases.verify()
    if projection_identity() != json.loads(OTHER.read_text())["identity"]:
        raise ValueError("Upstream projection changed")
    return {
        "artifacts": {
            name: digest(WORK / name)
            for name in (
                "coefficients.json",
                "selection.json",
                "lexical/projection.f32",
                "lexical/projection.json",
            )
        },
        "previous": digest(OTHER),
        "previous_audit": digest(cases.LOCK),
        "sources": {
            p.name: digest(p)
            for p in [*sorted(HOME.glob("*.py")), HOME / "DESIGN.md", HOME / "calibration.tsv"]
        },
    }


LOCK = HOME / "sealed.json"


def verify():
    decision = json.loads(LOCK.read_text())
    if identity() != decision["identity"]:
        raise ValueError("Candidate or predecessor changed")
    return decision


def freeze():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    config = json.loads((WORK / "coefficients.json").read_text())
    if not config["eligible"]:
        raise ValueError("No eligible ranking")
    selection = json.loads((WORK / "selection.json").read_text())
    winner = next(r for r in selection["trials"] if r["eligible"])
    if winner != {k: v for k, v in config.items() if k != "weights"}:
        raise ValueError("Selected ranking does not match the leading eligible candidate")
    engine = Ranker()
    write_json(
        LOCK,
        {
            "frozen_utc": datetime.now(UTC).isoformat(),
            "objective": "Score all candidates by shared evidence. Matched independent audit B is primary.",
            "identity": identity(),
            "weight_count": len(engine.weights),
            "profiles": len(selection["trials"]),
            "eligible": sum(r["eligible"] for r in selection["trials"]),
            "reference": selection["calibration"],
            "best": winner,
        },
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        freeze()
    print("Selected", verify()["frozen_utc"])
