"""Fit once, then rank without opening training data, evaluation logs, or a model service."""

import hashlib
import json
import math
from pathlib import Path

from challenger import DEFAULT, Challenger
from configuration import CONFIG


def feature_id(feature):
    return hashlib.blake2s(feature.encode(), digest_size=10).hexdigest()


def signature(base=CONFIG, config=DEFAULT):
    files = [
        *sorted(Path(base).glob("*.json")),
        *sorted(Path(base).glob("*.toml")),
        *(
            Path(config) / name
            for name in ("config.toml", "controls.toml", "semantics.toml", "focus.toml")
        ),
        *(DEFAULT / name for name in ("features.py", "ridge.py", "compiled.py")),
    ]
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def save(destination, rows, *, base=CONFIG, config=DEFAULT):
    engine = Challenger(base, config)
    if not rows or not {r.expected for r in rows} <= set(engine.labels):
        raise ValueError("Fit examples must use configured labels")
    engine.train(rows)
    weights = {feature_id(k): v for k, v in engine.weights.items()}
    if len(weights) != len(engine.weights):
        raise ValueError("Feature index collision")
    record = {"signature": signature(base, config), "samples": len(rows), "weights": weights}
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(destination)
    return record["signature"]


def load(source, *, base=CONFIG, config=DEFAULT):
    data = json.loads(Path(source).read_text())
    if data["signature"] != signature(base, config):
        raise ValueError(
            "Configuration or feature extraction changed. Rebuild the local coefficients."
        )
    coefficients = data["weights"]
    if not coefficients or not all(
        isinstance(v, (int, float)) and math.isfinite(v) for v in coefficients.values()
    ):
        raise ValueError("Invalid offline coefficients")
    engine = Challenger(base, config)
    engine.weights = coefficients
    engine.key = feature_id
    return engine
