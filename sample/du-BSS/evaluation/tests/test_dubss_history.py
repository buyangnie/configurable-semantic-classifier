"""The published class count is defined by the active codes in intents.csv."""

import csv
import json
from pathlib import Path

from evaluation.records import dataset, labels

ROOT = Path(__file__).resolve().parents[2]


def test_official_denominators_and_active_set():
    with (ROOT / "data/intents.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 93
    assert {r["意图编码"] for r in rows if r["绑定识别提示词"] != "是"} == {
        "SYS_MULTI_INTENT",
        "SYS_ERROR",
    }
    assert len(labels()) == 91
    uat = dataset("uat")
    assert len(uat) == 585
    assert sum(c.id.startswith("M") for c in uat) == 99
    assert sum(c.id.startswith("S") for c in uat) == 486
    assert len(dataset("checks")) == 72
    assert len({c.expected for c in uat}) == 87


def test_priority_is_a_route_with_only_two_existing_intents():
    config = ROOT / "engine-systemone/config/priority.json"
    codes = {o["id"] for o in json.loads(config.read_text())["options"]}
    assert codes == {"PASS", "BOT_LANGUAGE", "BOT_EMERGENCY"}
    assert codes - set(labels()) == {"PASS"}
