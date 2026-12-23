# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Small, dependency-free statistics for comparing plans on trials.

Student-t intervals and one-sided p-values for a mean gain, paired (the mean of per-trial differences) or
unpaired (Welch's two-sample interval), and Holm's step-down procedure for many comparisons at once. The t
distribution is computed from the regularized incomplete beta function (a continued fraction) and inverted by
bisection, so every result is a deterministic function of its inputs and needs nothing beyond the standard
library.

For a share of trials (the share with a shortfall), :func:`proportion_interval` gives the exact
(Clopper-Pearson) interval from the same beta function. Its upper end is what a tolerance is checked against:
:func:`within_tolerance` says a share is within a tolerance only when the whole interval is, and
:func:`resolvable_share` is the smallest tolerance ``n`` trials can ever show (the upper end with no shortfall at
all): below it, no number of clean trials short of more trials can show a household is within tolerance.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "Interval",
    "Proportion",
    "beta_ppf",
    "holm",
    "max_passing_count",
    "paired_interval",
    "proportion_interval",
    "resolvable_share",
    "t_cdf",
    "t_ppf",
    "welch_interval",
    "within_tolerance",
]


def _betacf(a: float, b: float, x: float) -> float:
    """The continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """``P(T <= t)`` for Student's t with ``df`` degrees of freedom (``df = inf``: the standard normal)."""
    if math.isinf(t):
        return 1.0 if t > 0 else 0.0
    if math.isinf(df):
        return 0.5 * math.erfc(-t / math.sqrt(2.0))
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


@lru_cache(maxsize=4096)
def t_ppf(p: float, df: float) -> float:
    """The ``p`` quantile of Student's t with ``df`` degrees of freedom (bisection on :func:`t_cdf`)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p!r}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e12:
            return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class Interval:
    """A mean gain, its two-sided interval at ``level`` and the one-sided p-value of "the gain is above zero".

    ``n`` is the number of trials (per plan); ``paired`` says which interval it is.
    """

    mean: float
    low: float
    high: float
    level: float
    p_value: float
    n: int
    paired: bool


def _p_greater(mean: float, se: float, df: float) -> float:
    if se == 0.0:
        return 0.0 if mean > 0 else 1.0
    return 1.0 - t_cdf(mean / se, df)


def paired_interval(diffs: Sequence[float], level: float = 0.95) -> Interval:
    """The t interval for the mean of paired per-trial differences. With fewer than two trials, or differences
    that are all equal, the interval is the mean itself (no spread is seen)."""
    values = [float(d) for d in diffs]
    n = len(values)
    if n == 0:
        return Interval(0.0, 0.0, 0.0, level, 1.0, 0, True)
    mean = math.fsum(values) / n
    if n < 2 or all(v == values[0] for v in values):
        return Interval(mean, mean, mean, level, 0.0 if mean > 0 else 1.0, n, True)
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    se = math.sqrt(var / n)
    half = t_ppf(1.0 - (1.0 - level) / 2.0, n - 1) * se
    return Interval(mean, mean - half, mean + half, level, _p_greater(mean, se, n - 1), n, True)


def welch_interval(treated: Sequence[float], control: Sequence[float], level: float = 0.95) -> Interval:
    """Welch's interval for ``mean(treated) - mean(control)`` from two independent samples."""
    a = [float(v) for v in treated]
    b = [float(v) for v in control]
    if not a or not b:
        return Interval(0.0, 0.0, 0.0, level, 1.0, min(len(a), len(b)), False)
    ma, mb = math.fsum(a) / len(a), math.fsum(b) / len(b)
    mean = ma - mb
    va = math.fsum((v - ma) ** 2 for v in a) / (len(a) - 1) if len(a) > 1 else 0.0
    vb = math.fsum((v - mb) ** 2 for v in b) / (len(b) - 1) if len(b) > 1 else 0.0
    sa, sb = va / len(a), vb / len(b)
    se = math.sqrt(sa + sb)
    n = min(len(a), len(b))
    if se == 0.0:
        return Interval(mean, mean, mean, level, 0.0 if mean > 0 else 1.0, n, False)
    denom = (sa * sa / (len(a) - 1) if len(a) > 1 else 0.0) + (sb * sb / (len(b) - 1) if len(b) > 1 else 0.0)
    df = (sa + sb) ** 2 / denom if denom > 0 else float(n - 1)
    df = max(df, 1.0)
    half = t_ppf(1.0 - (1.0 - level) / 2.0, df) * se
    return Interval(mean, mean - half, mean + half, level, _p_greater(mean, se, df), n, False)


def holm(p_values: Sequence[float], alpha: float) -> list[bool]:
    """Holm's step-down procedure: which hypotheses are rejected with the family-wise error rate held at
    ``alpha`` under any dependence between the tests. The ``j``-th smallest p-value (from 0) is compared with
    ``alpha / (m - j)``; testing stops at the first one that fails."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (p_values[i], i))
    rejected = [False] * m
    for rank, index in enumerate(order):
        if p_values[index] <= alpha / (m - rank):
            rejected[index] = True
        else:
            break
    return rejected


# --------------------------------------------------------------------------------------------------
# Shares of trials
# --------------------------------------------------------------------------------------------------


@lru_cache(maxsize=8192)
def beta_ppf(p: float, a: float, b: float) -> float:
    """The ``p`` quantile of the Beta(``a``, ``b``) distribution (bisection on the regularized incomplete beta)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p!r}")
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13:
            break
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class Proportion:
    """A share ``k / n`` and its exact two-sided interval at ``level`` (each end has error ``(1 - level) / 2``)."""

    k: int
    n: int
    share: float
    low: float
    high: float
    level: float


@lru_cache(maxsize=8192)
def proportion_interval(k: int, n: int, level: float = 0.90) -> Proportion:
    """The Clopper-Pearson interval of a share of ``k`` successes in ``n`` trials. With no trials the interval is
    ``[0, 1]``."""
    k, n = int(k), int(n)
    if n < 0 or not 0 <= k <= max(n, 0):
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level!r}")
    if n == 0:
        return Proportion(0, 0, 0.0, 0.0, 1.0, level)
    tail = (1.0 - level) / 2.0
    low = 0.0 if k == 0 else beta_ppf(tail, k, n - k + 1)
    high = 1.0 if k == n else beta_ppf(1.0 - tail, k + 1, n - k)
    return Proportion(k, n, k / n, low, high, level)


def within_tolerance(k: int, n: int, tolerance: float, level: float = 0.90) -> bool:
    """Whether ``k`` of ``n`` trials shows a share at most ``tolerance``: the interval's upper end is at or below
    it (a one-sided test at error ``(1 - level) / 2``)."""
    return n > 0 and proportion_interval(k, n, level).high <= tolerance


def max_passing_count(n: int, tolerance: float, level: float = 0.90) -> int:
    """The most successes in ``n`` trials still :func:`within_tolerance` (-1 when even none is)."""
    best = -1
    for k in range(n + 1):
        if not within_tolerance(k, n, tolerance, level):
            break
        best = k
    return best


def resolvable_share(n: int, level: float = 0.90) -> float:
    """The smallest tolerance ``n`` trials can show a share within: the upper end of the interval with no
    successes, ``1 - ((1 - level) / 2) ** (1 / n)`` (1 with no trials)."""
    return proportion_interval(0, n, level).high if n > 0 else 1.0
