"""Per-request latency in milliseconds. Only observed durations enter statistics."""

import csv
import json
import math
from pathlib import Path
from typing import Self


class CallTimings:
    """Keep timings in case order, including gaps in older checkpoints."""

    def __init__(self) -> None:
        self._times: dict[str, float | None] = {}

    @classmethod
    def from_log(cls, path: Path) -> Self:
        """Read an evaluation log without loading the rules, dataset or model."""
        timings = cls()
        with path.open(encoding="utf-8-sig") as rows:
            for n, line in enumerate(rows, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {n}") from exc
                if not isinstance(row, dict) or "id" not in row:
                    raise ValueError(f"Missing case id on line {n}")
                if n == 1:
                    run_id = row.get("run_id")
                elif row.get("run_id") != run_id:
                    raise ValueError(f"Mixed evaluation runs on line {n}")
                timings.add(row["id"], row.get("model_call_ms"))
        if not timings._times:
            raise ValueError("Empty evaluation log")
        return timings

    def write_csv(self, path: Path) -> None:
        """Export only case ids and durations, never the prompt or scores."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["id", "model_call_ms"])
            for case_id, elapsed in self._times.items():
                # Input ids are user-defined. Prevent execution as spreadsheet formulas.
                if case_id.lstrip().startswith(("=", "+", "-", "@")):
                    case_id = "'" + case_id
                writer.writerow([case_id, "" if elapsed is None else f"{elapsed:.3f}"])

    def add(self, case_id: str, elapsed: float | None) -> None:
        if not isinstance(case_id, str) or not case_id.strip() or case_id in self._times:
            raise ValueError("Expected unique nonempty case ids in timing data")
        if elapsed is not None and (
            type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
        ):
            raise ValueError(f"Invalid model_call_ms for case {case_id}")
        self._times[case_id] = elapsed

    def summary(self) -> dict:
        measured = {key: ms for key, ms in self._times.items() if ms is not None}
        times = sorted(measured.values())
        count = len(times)

        def percentile(p: int) -> float | None:
            # Nearest rank: report an observed request even for small batches.
            return times[math.ceil(count * p / 100) - 1] if count else None

        total = math.fsum(times)
        return {
            "count": count,
            "missing": len(self._times) - count,
            "total_ms": round(total, 3) if count else None,
            "mean_ms": round(total / count, 3) if count else None,
            "min_ms": times[0] if count else None,
            "p50_ms": percentile(50),
            "p95_ms": percentile(95),
            "p99_ms": percentile(99),
            "max_ms": times[-1] if count else None,
            "slowest_id": max(measured, key=measured.__getitem__, default=None),
        }
