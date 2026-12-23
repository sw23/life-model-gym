# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""A bootstrap interval over households: the independent unit of every score. Futures of one household move together, so
they are drawn together."""

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["household_interval"]

#: Decimal places of a reported mean and interval.
_DP = 4


def _clusters(values: Sequence[tuple[int, float]]) -> tuple[np.ndarray, np.ndarray]:
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for household, value in values:
        sums[household] = sums.get(household, 0.0) + value
        counts[household] = counts.get(household, 0) + 1
    keys = sorted(sums)
    return np.array([sums[h] for h in keys]), np.array([counts[h] for h in keys], dtype=float)


def _summary(values: Sequence[tuple[int, float]], draws: np.ndarray | None) -> dict[str, Any]:
    if not values:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "households": 0}
    sums, counts = _clusters(values)
    mean = sums.sum() / counts.sum()
    lo = hi = None
    if draws is not None and len(sums) > 1:
        idx = draws[:, : len(sums)] % len(sums)
        boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return {
        "mean": round(float(mean), _DP),
        "lo": None if lo is None else round(lo, _DP),
        "hi": None if hi is None else round(hi, _DP),
        "n": len(values),
        "households": len(sums),
    }


def _draws(bootstrap: int, seed: int, households: int) -> np.ndarray | None:
    if bootstrap <= 0:
        return None
    rng = np.random.default_rng(seed)
    # one matrix of draws per report: column j of a row picks household (draw mod count) for every summary
    return rng.integers(0, 2**31 - 1, size=(bootstrap, max(1, households)))


def household_interval(values: Sequence[tuple[Any, float]], *, bootstrap: int = 2000, seed: int = 0) -> dict[str, Any]:
    """A household-bootstrap 95% percentile interval of the mean of ``(household, value)`` pairs (every value of a
    household drawn together): ``{"mean", "lo", "hi", "n", "households"}``
    (values rounded to 4 places)."""
    ids = {key: i for i, key in enumerate(dict.fromkeys(h for h, _ in values))}
    out = _summary([(ids[h], float(v)) for h, v in values], _draws(bootstrap, seed, len(ids)))
    return out
