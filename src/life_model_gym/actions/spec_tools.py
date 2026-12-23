# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Small helpers that write or identify a household spec, shared by the adviser, the intake and the generator."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

__all__ = [
    "EARLIEST_CLAIM_AGE",
    "FIRST_EARNINGS_YEAR",
    "MEDICARE_AGE",
    "RUN_TO_AGE",
    "SPOUSE_SPENDING_SHARE",
    "START_YEAR",
    "canonical_json",
    "economy_block",
    "spec_digest",
]

#: The first simulated year of a household written here (a constant, never the clock).
START_YEAR = 2026
#: The age the run follows the youngest adult to (the run ends the year they reach it).
RUN_TO_AGE = 95
#: The first year an earnings record may hold (a test checks it against the engine's Social Security tables).
FIRST_EARNINGS_YEAR = 1978
#: The earliest Social Security claiming age (a test checks it against the engine's configuration).
EARLIEST_CLAIM_AGE = 62
#: The age Medicare starts (a test checks it against the engine's configuration).
MEDICARE_AGE = 65
#: A couple's living spending is split evenly between the two adults, the first holding this share, and both
#: carry the same ``survivor_pct``: when one dies, that percent of their budget joins the survivor's, so the
#: survivor keeps ``SPOUSE_SPENDING_SHARE + (1 - SPOUSE_SPENDING_SHARE) * survivor_pct / 100`` of what the couple
#: spent, whichever spouse dies first.
SPOUSE_SPENDING_SHARE = 0.5

#: The stochastic-mode name of each economy rate an override may set.
_STOCHASTIC_MEANS = {
    "inflation_pct": "inflation_mean_pct",
    "wage_growth_pct": "wage_growth_mean_pct",
    "equity_return_pct": "equity_mean_pct",
    "bond_return_pct": "bond_mean_pct",
    "cash_yield_pct": "cash_yield_mean_pct",
    "home_appreciation_pct": "home_appreciation_mean_pct",
}


def economy_block(overrides: Mapping[str, float]) -> dict[str, Any]:
    """A spec ``economy`` block that sets each rate in ``overrides`` (percent a year) as the fixed-mode rate and
    the stochastic mean alike, so it holds on the fixed economy and under the ``stochastic`` scenario."""
    block: dict[str, Any] = dict(overrides)
    block["stochastic"] = {_STOCHASTIC_MEANS[name]: value for name, value in overrides.items()}
    return block


def canonical_json(data: Any) -> str:
    """``data`` as JSON with sorted keys and no spaces."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def spec_digest(spec: Mapping[str, Any]) -> str:
    """``"sha256:"`` and the hex digest of the canonical JSON (sorted keys, no spaces, UTF-8) of ``spec``."""
    return "sha256:" + hashlib.sha256(canonical_json(spec).encode("utf-8")).hexdigest()
