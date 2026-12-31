"""The only experimental inputs are development rows and local probes."""

import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from combinations import combinations  # noqa: E402
from evaluate import development_sets  # noqa: E402
from paths import ROOT as ROOT  # noqa: E402

from semantic_classifier.evaluation import Case  # noqa: E402


def read_group(file):
    with (HERE / file).open("rb") as source:
        groups = tomllib.load(source)
    return {
        key: [
            Case(f"{key}.{label}.{i}", text, label)
            for label, rows in items.items()
            for i, text in enumerate(rows)
        ]
        for key, items in groups.items()
    }


def inputs():
    groups = development_sets()
    original = groups.pop("dev")
    return {
        "development": original,
        "previous": [case for rows in groups.values() for case in rows],
        "pairs": [case for rows in combinations().values() for case in rows],
        **read_group("challenge.toml"),
        **read_group("conversation.toml"),
    }
