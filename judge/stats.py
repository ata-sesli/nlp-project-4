"""Small statistics helpers: Cohen's kappa, confusion matrix, cluster bootstrap with percentile intervals."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict


def cohen_kappa(x: list, y: list, labels: list | None = None) -> float | None:
    """Cohen's kappa for two raters over the same items. None if there are no items."""
    n = len(x)
    if n == 0 or n != len(y):
        return None
    cats = labels or sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[c] * cy[c] for c in cats) / (n * n)
    if math.isclose(pe, 1.0):
        return 1.0 if math.isclose(po, 1.0) else 0.0
    return (po - pe) / (1 - pe)


def confusion(x: list, y: list, labels: list) -> list[list[int]]:
    idx = {c: i for i, c in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for a, b in zip(x, y):
        if a in idx and b in idx:
            m[idx[a]][idx[b]] += 1
    return m


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def bootstrap_ci(units: list, stat, groups: list | None = None, n_boot: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float | None, float | None]:
    """Percentile interval of stat(sample). With `groups` (e.g. the article URL of each item), whole groups
    are resampled, because sentences from the same article are not independent (Week 12 slide 33)."""
    if not units:
        return None, None
    rng = random.Random(seed)
    if groups is None:
        clusters = [[u] for u in units]
    else:
        by = defaultdict(list)
        for u, g in zip(units, groups):
            by[g].append(u)
        clusters = list(by.values())
    vals = []
    for _ in range(n_boot):
        sample = []
        for _ in range(len(clusters)):
            sample.extend(clusters[rng.randrange(len(clusters))])
        v = stat(sample)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return None, None
    vals.sort()
    return percentile(vals, alpha / 2), percentile(vals, 1 - alpha / 2)


def fmt(v, digits: int = 3) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


def fmt_ci(lo, hi, digits: int = 3) -> str:
    return "n/a" if lo is None else f"[{lo:.{digits}f}, {hi:.{digits}f}]"
