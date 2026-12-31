"""Lock a candidate, then its mechanism test. Infer only after both locks exist."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime

from develop import HERE, HOME, batches, create, qualify  # isort: split

sys.path.insert(0, str(HERE.parents[1] / "audit_c"))
import third  # noqa: E402
from comparison import changes, summarize, uncertainty  # noqa: E402
from evaluation.records import data_id, labels, write_json  # noqa: E402

from semantic_classifier.evaluation import Case  # noqa: E402

PROGRAM = HERE / "frozen.json"
CASES = HERE / "contrasts.json"
DEV = HERE / "qualification.json"
TEST = HERE / "contrasts.tsv"
RESULT = HOME / "binding-mechanism.json"
REJECT = "BOT_REFUSAL"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, payload):
    if path.exists():
        raise FileExistsError(path)
    write_json(path, {"frozen_utc": datetime.now(UTC).isoformat(), "identity": payload})


def identity():
    third.suite.lock.verify()
    dev = json.loads(DEV.read_text())
    groups = batches()
    if not all(qualify(dev["groups"]).values()) or any(
        data_id(rows) != dev["groups"][key]["id"] for key, rows in groups.items()
    ):
        raise ValueError("Unqualified or stale development evidence")
    return {
        k: sha(HERE / k)
        for k in (
            "binding.py",
            "run_binding.py",
            "knowledge.toml",
            "develop.py",
            "seal_binding.py",
            "PROTOCOL.md",
            "qualification.json",
            "../ordering/sealed.json",
        )
    }


def check_program():
    if json.loads(PROGRAM.read_text())["identity"] != identity():
        raise ValueError("Frozen candidate changed")


def used():
    return (
        third.suite.used() + third.suite.read()[0] + third.qualify.contrast()[0] + third.read()[0]
    )


def read():
    rows = []
    clusters = {}
    pairs = {}
    for i, line in enumerate(TEST.read_text().splitlines(), 1):
        if line and not line.startswith("#"):
            family, pair, label, item = line.split("\t")
            cid = f"mechanism-{i:03}"
            rows.append(Case(cid, item.replace(" || ", "\n"), label))
            clusters[cid] = family
            pairs[cid] = family + "/" + pair
    return rows, clusters, pairs


def inputs():
    third.verify()
    rows, groups, pairs = read()
    seen = {third.suite.cases.key(c.text) for c in used()}
    for r in rows:
        s = third.suite.cases.key(r.text)
        if s in seen or not s or r.expected not in labels():
            raise ValueError(f"Duplicate or unknown reference at {r.id}")
        seen.add(s)
    if (
        len(set(groups.values())) < 20
        or len(rows) < 120
        or set(Counter(pairs.values()).values()) != {2}
    ):
        raise ValueError("Too few groups or invalid pairs")
    for pair in set(pairs.values()):
        if len({r.expected for r in rows if pairs[r.id] == pair}) != 2:
            raise ValueError(f"Same-label pair {pair}")
    return dict(
        program=sha(PROGRAM),
        file=sha(TEST),
        data=data_id(rows),
        counts=dict(Counter(groups.values())),
        questions=len(rows),
        pairs=len(rows) // 2,
        groups=len(set(groups.values())),
    )


def verify():
    check_program()
    saved = json.loads(CASES.read_text())
    if (
        saved["identity"] != inputs()
        or saved["frozen_utc"] <= json.loads(PROGRAM.read_text())["frozen_utc"]
    ):
        raise ValueError("Unverified probe")
    return saved


def both(rows, ranks, pairs):
    correct = Counter(pairs[r.id] for r in rows if ranks[r.id][0] == r.expected)
    return sum(n == 2 for n in correct.values())


def run():
    manifest = verify()
    rows, groups, pairs = read()
    reports = {}
    ranks = {}
    model = create()
    for name, engine in (
        ("ordering", model.base),
        ("flat", create(base=model.base, located=False)),
        ("binding", model),
    ):
        pred = {r.id: engine.classify(r.text)["ranking"] for r in rows}
        ranks[name] = pred
        m = summarize(rows, pred)
        m["pairs"] = both(rows, pred, pairs)
        m["missed"] = sum(r.expected == REJECT and pred[r.id][0] != REJECT for r in rows)
        m["over"] = sum(r.expected != REJECT and pred[r.id][0] == REJECT for r in rows)
        reports[name] = m
    deltas = {
        k: {
            **changes(rows, ranks["binding"], ranks[k]),
            **uncertainty(rows, ranks["binding"], ranks[k], groups, 5000),
        }
        for k in ("ordering", "flat")
    }
    v = reports["binding"]
    old = reports["ordering"]
    test = deltas["ordering"]
    conditions = dict(
        pairs=v["pairs"] > old["pairs"],
        ci=test["top1_ci95"][0] > 0,
        macro=v["macro_f1"] > old["macro_f1"],
        missed=v["missed"] <= old["missed"],
        over=v["over"] <= old["over"],
        vs_flat=v["pairs"] > reports["flat"]["pairs"],
    )
    record = {
        "identity": manifest,
        "measured": reports,
        "contrasts": deltas,
        "checks": conditions,
        "qualifies": all(conditions.values()),
    }
    verify()
    write_json(RESULT, record)
    write_json(HOME / "binding-by-case.json", ranks)
    print(json.dumps({k: v for k, v in record.items() if k != "identity"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "check", "lock-probes", "measure"])
    action = parser.parse_args().action
    if action == "freeze":
        freeze(PROGRAM, identity())
    check_program()
    print("Program verified")
    if action == "lock-probes":
        freeze(CASES, inputs())
    if CASES.exists():
        print("Questions verified", verify()["identity"]["questions"])
    if action == "measure":
        run()
