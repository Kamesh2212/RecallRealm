"""Retrieval metrics and significance tests.

Definitions match the published MemPalace runs so numbers are comparable:
- LongMemEval "R@k"  = recall_any@k (any gold session in the top k units).
- LoCoMo "R@k"       = recall_frac@k (fraction of gold evidence ids in the top k).
"""

from __future__ import annotations

import math
import random
from typing import Sequence


def dedup_units(ranked_units: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for u in ranked_units:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def score(ranked_units: Sequence[str], gold: set[str], ks: Sequence[int]) -> dict[str, float]:
    units = dedup_units(ranked_units)
    out: dict[str, float] = {}
    for k in ks:
        top = set(units[:k])
        hits = len(gold & top)
        out[f"recall_any@{k}"] = float(hits > 0)
        out[f"recall_all@{k}"] = float(hits == len(gold))
        out[f"recall_frac@{k}"] = hits / len(gold)
        dcg = sum(1.0 / math.log2(i + 2) for i, u in enumerate(units[:k]) if u in gold)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    rr = 0.0
    for i, u in enumerate(units):
        if u in gold:
            rr = 1.0 / (i + 1)
            break
    out["mrr"] = rr
    return out


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    idx = (len(s) - 1) * p / 100
    lo, hi = math.floor(idx), math.ceil(idx)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], iters: int = 10_000, seed: int = 0):
    """Mean difference (b - a) with a 95% bootstrap CI and a two-sided p-value."""
    assert len(a) == len(b) and a
    n = len(a)
    diffs = [y - x for x, y in zip(a, b)]
    mean = sum(diffs) / n
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        samples.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    samples.sort()
    lo, hi = samples[int(0.025 * iters)], samples[int(0.975 * iters) - 1]
    # p-value: how often the resampled mean falls on the other side of zero
    if mean >= 0:
        p = 2 * sum(1 for s in samples if s <= 0) / iters
    else:
        p = 2 * sum(1 for s in samples if s >= 0) / iters
    return mean, (lo, hi), min(1.0, p)


def mcnemar_exact(a_hits: Sequence[bool], b_hits: Sequence[bool]):
    """Exact McNemar test on paired binary outcomes. Returns (b_only, a_only, p)."""
    b_only = sum(1 for x, y in zip(a_hits, b_hits) if y and not x)
    a_only = sum(1 for x, y in zip(a_hits, b_hits) if x and not y)
    n = a_only + b_only
    if n == 0:
        return b_only, a_only, 1.0
    k = min(a_only, b_only)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n * 2
    return b_only, a_only, min(1.0, p)
