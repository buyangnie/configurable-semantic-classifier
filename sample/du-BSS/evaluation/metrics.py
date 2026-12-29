"""Score the fixed reference set. Missing cases count as misses at every K."""

import hashlib
import math
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

KS = (1, 3, 5, 10)


def development(case) -> bool:
    """Keep repeated inputs and all turns with the same opening on one side."""
    opening = case.text.split("\n", 1)[0].strip().casefold()
    return int(hashlib.sha256(opening.encode()).hexdigest(), 16) % 100 < 40


def score(cases, ranks):
    expected = Counter(c.expected for c in cases)
    predicted = Counter()
    correct = Counter()
    hits = dict.fromkeys(KS, 0)
    for case in cases:
        ranking = ranks.get(case.id, ())
        if not ranking:
            continue
        predicted[ranking[0]] += 1
        if case.expected == ranking[0]:
            correct[case.expected] += 1
        for k in KS:
            hits[k] += case.expected in ranking[:k]

    per_label = {}
    for code in sorted(expected.keys() | predicted.keys()):
        tp, support, n = correct[code], expected[code], predicted[code]
        per_label[code] = {
            "support": support,
            "predicted": n,
            "correct": tp,
            "missed": support - tp,
            "false_positives": n - tp,
            "precision": tp / n if n else None,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (support + n),
        }
    return {
        "total": len(cases),
        "missing": len(cases) - predicted.total(),
        "hits": hits,
        "macro_f1": mean(per_label[k]["f1"] for k in expected) if expected else None,
        "classes": len(expected),
        "per_label": per_label,
    }


def _routes(calls):
    """Provider latency is per attempt, not per user input."""
    groups = defaultdict(list)
    for call in calls:
        if call.get("provider"):
            groups[call["provider"]].append(call)
    result = {}
    for provider, group in groups.items():
        times = sorted(c["ms"] for c in group)
        costs = [c["cost"] for c in group if "cost" in c]
        result[provider] = {
            "count": len(group),
            "failed_calls": sum(not c["ok"] for c in group),
            "p50_ms": times[math.ceil(len(times) * 0.5) - 1],
            "p95_ms": times[math.ceil(len(times) * 0.95) - 1],
            "recorded_cost": math.fsum(costs) if costs else None,
            "cost_samples": len(costs),
        }
    return result


def resources(rows):
    from semantic_classifier.timing import CallTimings

    sessions = defaultdict(list)
    by_case = defaultdict(list)
    calls = []
    for row in rows:
        sessions[row["session"]].append(row)
        by_case[row["id"]].extend(row["calls"])
        calls.extend(row["calls"])

    windows = sorted(
        (min(r["start_ns"] for r in batch), max(r["end_ns"] for r in batch))
        for batch in sessions.values()
    )
    wall = sum(end - start for start, end in windows) / 1e9
    latency = CallTimings()
    for key, attempts in by_case.items():
        latency.add(key, sum(c["ms"] for c in attempts))

    def tokens(field):
        values = [c[field] for c in calls if c.get(field) is not None]
        values.sort()
        complete = len(values) == len(calls)
        return {
            "measured": len(values),
            "p50": values[math.ceil(len(values) * 0.50) - 1] if values else None,
            "p95": values[math.ceil(len(values) * 0.95) - 1] if values else None,
            "max": values[-1] if values else None,
            "total": sum(values) if complete else None,
            "per_call": mean(values) if values else None,
            "per_case": sum(values) / len(by_case) if complete and by_case else None,
        }

    successes = [r for r in rows if r["ok"]]
    sizes = [len(r["ranking"]) for r in successes]
    coverage = {k: sum(size >= k for size in sizes) for k in KS}
    success_latency = CallTimings()
    for row in successes:
        success_latency.add(row["id"], row["calls"][-1]["ms"])
    http_s = sum(call["ms"] for call in calls) / 1000
    costs = [c["cost"] for c in calls if "cost" in c]
    routes = _routes(calls)
    return {
        "providers": {provider: group["count"] for provider, group in routes.items()},
        "provider_stats": routes,
        "recorded_cost": math.fsum(costs) if costs else None,
        "cost_samples": len(costs),
        "finish_reasons": dict(
            Counter(c["finish_reason"] for c in calls if c.get("finish_reason"))
        ),
        "reasoning_tokens": tokens("reasoning_tokens"),
        "inconsistent_reasoning_counts": sum(
            c.get("reasoning_tokens") is not None
            and c.get("output_tokens") is not None
            and c["reasoning_tokens"] > c["output_tokens"]
            for c in calls
        ),
        "models": sorted({c["model"] for c in calls if c["model"]}),
        "requests": len(calls),
        "failed_calls": sum(not c["ok"] for c in calls),
        "first_call_successes": sum(attempts[0]["ok"] for attempts in by_case.values()),
        "extra_calls": len(calls) - len(by_case),
        "retried_cases": sum(len(attempts) > 1 for attempts in by_case.values()),
        "mean_rank_length": mean(sizes) if sizes else None,
        "single_candidate": sizes.count(1),
        "candidate_coverage": coverage,
        "ten_candidates": coverage[10],
        "windows_ns": windows,
        "wall_s": wall,
        "throughput": len(successes) / wall if wall else None,
        "latency": latency.summary(),
        "success_latency": success_latency.summary(),
        "serial_http_rate": len(successes) / http_s if http_s else None,
        "input_tokens": tokens("input_tokens"),
        "output_tokens": tokens("output_tokens"),
    }


def slices(cases, split):
    groups = {"all": cases}
    if split == "uat":
        groups.update(
            {
                "single": [c for c in cases if c.id.startswith("S")],
                "multi": [c for c in cases if c.id.startswith("M")],
                "development": [c for c in cases if development(c)],
                "reserved": [c for c in cases if not development(c)],
            }
        )
    groups["business"] = [c for c in cases if c.expected.startswith("SI_")]
    for label in (
        "BOT_REFUSAL",
        "BOT_EMERGENCY",
        "BOT_LANGUAGE",
        "BOT_SENSITIVE",
        "BOT_ANTIPHISHING",
    ):
        groups[label] = [c for c in cases if c.expected == label]
    return groups


def summary(cases, split, rows):
    ranks = {r["id"]: r["ranking"] for r in rows if r["ok"]}
    result = score(cases, ranks)
    result["resources"] = resources(rows)
    result["slices"] = {}
    for name, subset in slices(cases, split).items():
        if subset:
            metrics = score(subset, ranks)
            result["slices"][name] = {
                "n": len(subset),
                "hits": metrics["hits"],
                "missing": metrics["missing"],
            }
    if any("main_ranking" in r for r in rows):
        main = {r["id"]: r["main_ranking"] for r in rows if r["ok"]}
        result["main_only"] = score(cases, main)["hits"]
    return result


def overlap(cases, choices):
    """Count each model once in the overlap table, keeping controls in pairwise scores."""
    controls = {"qwen4-base"}
    for versions in (("qwen36-tuned", "qwen36-none", "qwen36"), ("qwen35-tuned", "qwen35")):
        selected = [version for version in versions if version in choices]
        controls.update(selected[1:])
    models = [m for m in choices if m not in controls]
    if len(models) < 3:
        return None
    only_correct = dict.fromkeys(models, 0)
    only_wrong = dict.fromkeys(models, 0)
    all_correct = all_wrong = 0
    middle = Counter()
    for case in cases:
        winning = [m for m in models if choices[m][case.id] == case.expected]
        if not winning:
            all_wrong += 1
        elif len(winning) == len(models):
            all_correct += 1
        elif len(winning) == 1:
            only_correct[winning[0]] += 1
        elif len(winning) == len(models) - 1:
            only_wrong[next(m for m in models if m not in winning)] += 1
        else:
            middle[len(winning)] += 1
    return {
        "all_correct": all_correct,
        "all_wrong": all_wrong,
        "only_correct": only_correct,
        "only_wrong": only_wrong,
        **({"two_correct": middle[2]} if len(models) >= 4 else {}),
        **({"three_correct": middle[3]} if len(models) >= 5 else {}),
    }


def overlapping_runs(windows):
    """Compare sessions, excluding pauses when a run was stopped before a resume."""
    return [
        [a, b]
        for a, b in combinations(windows, 2)
        if any(max(s, t) < min(e, f) for s, e in windows[a] for t, f in windows[b])
    ]
