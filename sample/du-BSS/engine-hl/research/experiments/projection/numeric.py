"""Only offline builder requiring NumPy/SciPy. Training is a linear system solve."""

import json
from pathlib import Path

import numpy as np
from scipy import linalg, sparse

WORK = Path(__file__).resolve().parents[3] / "results/projection"
LAYERS = {
    "words": {"words": 1.0, "phrases": 0.25},
    "grams": {"char": 1},
    "tags": {"tags": 1, "relations": 0.15, "context": 0.2},
    "lexical": {"content": 0.8, "words": 0.3, "char": 1, "phrases": 0.4},
    "joint": {
        "content": 0.6,
        "char": 0.55,
        "words": 0.3,
        "phrases": 0.2,
        "tags": 1,
        "context": 0.24,
        "relations": 0.1,
        "shape": 0.04,
    },
    "joint2": {
        "content": 0.45,
        "char": 0.6,
        "words": 0.15,
        "phrases": 0.12,
        "tags": 1,
        "context": 0.24,
        "relations": 0.1,
        "shape": 0.03,
    },
}


def read(path=WORK):
    return [json.loads(line) for line in (path / "design.jsonl").read_text().splitlines()]


def matrices(rows):
    """Indexing only assigns column numbers. No fit statistic uses the test side."""
    blocks = {}
    vocab = {}
    for layer in rows[0]["features"]:
        indptr = [0]
        indices = []
        data = []
        names = {}
        for row in rows:
            for word, freq in row["features"][layer].items():
                indices.append(names.setdefault(word, len(names)))
                data.append(freq)
            indptr.append(len(data))
        blocks[layer] = sparse.csr_matrix((data, indices, indptr), shape=(len(rows), len(names)))
        vocab[layer] = list(names)
    return blocks, vocab


def kernel(grams, recipe):
    params = LAYERS[recipe]
    k = sum(w * grams[name] for name, w in params.items()) / sum(params.values())
    if recipe == "joint2":
        k = 0.65 * k + 0.35 * k * k
    return k


def coefficients(train, targets, penalty):
    # (X X^T + lambda I) * C = Y, hence predictions are the cross Gram times C.
    regularized = train.copy()
    regularized.flat[:: len(regularized) + 1] += penalty
    return linalg.solve(regularized, targets, assume_a="pos", check_finite=True)


def metrics(y, s):
    ordered = np.argsort(-s, axis=1, kind="stable")
    guess = ordered[:, 0]
    hits = [int((ordered[:, :k] == y[:, None]).any(axis=1).sum()) for k in [1, 3, 5, 10]]
    nc = s.shape[1]
    tp = np.bincount(y[guess == y], minlength=nc)
    target = np.bincount(y, minlength=nc)
    denom = target + np.bincount(guess, minlength=nc)
    selected = target > 0
    return {
        "n": len(y),
        "hits": hits,
        "macro_f1": float((2 * tp[selected] / denom[selected]).mean()),
    }


def train_test_indices(rows, hold, extra):
    test = [i for i, r in enumerate(rows) if r["part"] == hold]
    exclude = {rows[i]["opening"] for i in test}
    train = [
        i
        for i, r in enumerate(rows)
        if r["part"] != hold and r["opening"] not in exclude and (extra or r["part"] != "pairs")
    ]
    return np.array(train), np.array(test)


def study():
    rows = read()
    labels = json.loads((WORK / "codes.json").read_text())
    blocks, _ = matrices(rows)
    y = np.asarray([r["label"] for r in rows])
    targets = np.eye(len(labels))[y]
    grams = {name: (M @ M.T).toarray() for name, M in blocks.items()}
    records = []
    for recipe in LAYERS:
        G = kernel(grams, recipe)
        for hold in ("development", "previous", "added", "pairs"):
            for extra in [False] if hold == "pairs" else [False, True]:
                fit, test = train_test_indices(rows, hold, extra)
                train = G[np.ix_(fit, fit)]
                pred = G[np.ix_(test, fit)]
                for penalty in (0.04, 0.25, 1.0):
                    coeff = coefficients(train, targets[fit], penalty)
                    s = pred @ coeff
                    for balance in (0, 0.25):
                        counts = np.bincount(y[fit], minlength=len(labels))
                        adjusted = s / (counts + 2.0) ** balance
                        result = metrics(y[test], adjusted)
                        records.append(
                            {
                                "formula": recipe,
                                "held": hold,
                                "extra_pairs": extra,
                                "penalty": penalty,
                                "class_power": balance,
                                "fit_n": len(fit),
                                **result,
                            }
                        )
        print(recipe, "complete", flush=True)
    (WORK / "study.json").write_text(json.dumps(records, indent=2) + "\n")
    for name in ("development", "previous", "added", "pairs"):
        print(name)
        for recipe in LAYERS:
            tests = [r for r in records if r["formula"] == recipe and r["held"] == name]
            default = next(
                r
                for r in tests
                if r["penalty"] == 0.25 and r["class_power"] == 0 and not r["extra_pairs"]
            )
            best = max(tests, key=lambda r: r["macro_f1"])
            print(
                f"{recipe:<10} fixed {default['hits'][0]}/{default['n']} f1={default['macro_f1']:.3f}; grid max {best['hits'][0]}/{best['n']} f1={best['macro_f1']:.3f}"
            )


if __name__ == "__main__":
    study()
