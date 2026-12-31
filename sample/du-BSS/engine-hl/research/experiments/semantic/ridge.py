"""Small-sample linear ridge classifier using a direct dual Cholesky solve.

Only standard-library arithmetic. No gradient updates. No inputs or example vectors
need to be kept after projecting the dual solution into feature weights.
"""

import math
from collections import defaultdict


def _dot(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def solve(gram, targets, penalty):
    if len(gram) != len(targets) or not targets or not penalty > 0:
        raise ValueError("Expected one target per row and positive shrinkage")
    n = len(gram)
    lower = []
    rhs = []
    for i in range(n):
        row = []
        for j in range(i):
            product = sum(a * b for a, b in zip(row, lower[j], strict=False))
            row.append((gram[i][j] - product) / lower[j][j])
        diagonal = math.sqrt(gram[i][i] + penalty - sum(v * v for v in row))
        rhs.append((targets[i] - sum(a * b for a, b in zip(row, rhs, strict=True))) / diagonal)
        row.append(diagonal)
        lower.append(row)
    solution = [0.0] * n
    for i in reversed(range(n)):
        solution[i] = (rhs[i] - sum(lower[j][i] * solution[j] for j in range(i + 1, n))) / lower[i][
            i
        ]
    return solution


def fit(vectors, targets, penalty=0.7):
    gram = [[_dot(v, w) for w in vectors[: i + 1]] for i, v in enumerate(vectors)]
    dual = solve(gram, targets, penalty)
    weights = defaultdict(float)
    for vector, coef in zip(vectors, dual, strict=True):
        for k, v in vector.items():
            weights[k] += coef * v
    return dict(weights)


def predict(weights, vector):
    return _dot(weights, vector)
