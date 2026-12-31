"""Offline-only linear projection to a compact float coefficient table."""

import argparse
import json

import numpy as np
from numeric import LAYERS, WORK, coefficients, kernel, matrices, read


def compile_linear(recipe, penalty, power, include_pairs=True, output=WORK):
    if recipe == "joint2":
        raise ValueError("The quadratic comparison cannot be exported as a linear map.")
    records = [r for r in read() if include_pairs or r["part"] != "pairs"]
    labels = json.loads((WORK / "codes.json").read_text())
    y = np.asarray([r["label"] for r in records])
    base = np.eye(len(labels))[y]
    blocks, vocab = matrices(records)
    kernels = {k: (blocks[k] @ blocks[k].T).toarray() for k in LAYERS[recipe]}
    gram = kernel(kernels, recipe)
    dual = coefficients(gram, base, penalty)
    dual /= (np.bincount(y, minlength=len(labels)) + 2.0) ** power
    mapping = {}
    offset = 0
    check = np.zeros_like(base)
    weights = LAYERS[recipe]
    output.mkdir(exist_ok=True, parents=True)
    with (output / "projection.f32").open("wb") as stream:
        for name, value in weights.items():
            scale = value / sum(weights.values())
            primal = (scale * (blocks[name].T @ dual)).astype("<f4")
            check += blocks[name] @ primal
            mapping[name] = {key: i + offset for i, key in enumerate(vocab[name])}
            stream.write(primal.tobytes())
            offset += len(vocab[name])
    max_error = float(np.max(np.abs(check - gram @ dual)))
    if max_error > 1e-5:
        raise ValueError("Primal projection does not match the dual solve")
    (output / "projection.json").write_text(
        json.dumps(
            {
                "labels": labels,
                "offsets": mapping,
                "recipe": recipe,
                "penalty": penalty,
                "class_power": power,
                "include_pairs": include_pairs,
                "max_error": max_error,
                "fit_n": len(records),
            },
            sort_keys=True,
        )
    )
    print("Fit", len(records), "examples;", offset, "features; maximum absolute error", max_error)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--recipe", choices=sorted(LAYERS), default="joint")
    args.add_argument("--penalty", type=float, default=0.25)
    args.add_argument("--power", type=float, default=0)
    args.add_argument("--omit-pairs", action="store_true")
    options = args.parse_args()
    compile_linear(options.recipe, options.penalty, options.power, not options.omit_pairs)
