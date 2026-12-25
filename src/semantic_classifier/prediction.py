"""A complete distribution or a partial ranking. Only serialization truncates results."""

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import pairwise
from types import MappingProxyType


def validate_top_k(top_k: int | None) -> None:
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer")


@dataclass(frozen=True, slots=True, init=False)
class Prediction:
    ranking: tuple[str, ...]
    probabilities: Mapping[str, float] | None
    label_count: int
    model_call_ms: float | None = field(compare=False)
    _meta: dict | None = field(compare=False, repr=False)

    def __init__(
        self,
        ranking: tuple[str, ...],
        probabilities: Mapping[str, float] | None = None,
        model_call_ms: float | None = None,
        meta: dict | None = None,
        *,
        label_count: int | None = None,
    ):
        if (
            not isinstance(ranking, (list, tuple))
            or not ranking
            or any(not isinstance(code, str) or not code.strip() for code in ranking)
            or len(set(ranking)) != len(ranking)
        ):
            raise ValueError("ranking must contain distinct label codes")
        count = len(ranking) if label_count is None else label_count
        if type(count) is not int or count < len(ranking):
            raise ValueError("label_count must cover ranking")
        if probabilities is not None:
            if (
                not isinstance(probabilities, Mapping)
                or set(probabilities) != set(ranking)
                or count != len(ranking)
            ):
                raise ValueError("probabilities must cover all labels")
            values = [probabilities[c] for c in ranking]
            if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in values):
                raise ValueError("Probabilities must be finite numbers in [0, 1]")
            if not math.isclose(math.fsum(values), 1.0, abs_tol=1e-5):
                raise ValueError("Probabilities do not sum to one")
            if any(a < b for a, b in pairwise(values)):
                raise ValueError("ranking must be ordered by descending probability")
            probabilities = MappingProxyType(dict(zip(ranking, values, strict=True)))
        if model_call_ms is not None and (
            type(model_call_ms) not in (int, float)
            or not math.isfinite(model_call_ms)
            or model_call_ms < 0
        ):
            raise ValueError("Invalid model_call_ms")
        object.__setattr__(self, "ranking", tuple(ranking))
        object.__setattr__(self, "label_count", count)
        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(self, "model_call_ms", model_call_ms)
        object.__setattr__(self, "_meta", deepcopy(meta))

    @property
    def choice(self) -> str:
        return self.ranking[0]

    @property
    def meta(self) -> dict | None:
        return deepcopy(self._meta)

    def to_dict(self, top_k: int | None = None) -> dict:
        validate_top_k(top_k)
        codes = list(self.ranking[:top_k])
        data = {
            "choice": self.choice,
            "ranking": codes,
            "probabilities": None
            if self.probabilities is None
            else {code: self.probabilities[code] for code in codes},
            "label_count": self.label_count,
            "model_call_ms": self.model_call_ms,
        }
        if self._meta is not None:
            data["meta"] = self.meta
        return data
