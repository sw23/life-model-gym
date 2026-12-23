# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Seeded generation of synthetic households as validated household specs."""

from typing import Any

from .facets import FACETS, IMPOSSIBLE, is_possible
from .holdout import HELD_OUT, HELD_OUT_ECONOMY, is_held_out
from .sampler import (
    GENERATOR_VERSION,
    SamplerConfig,
    ScenarioHousehold,
    sample_household,
    sample_households,
)

__all__ = [
    "FACETS",
    "GENERATOR_VERSION",
    "HELD_OUT",
    "HELD_OUT_ECONOMY",
    "IMPOSSIBLE",
    "SamplerConfig",
    "ScenarioHousehold",
    "coverage_report",
    "is_held_out",
    "is_possible",
    "sample_household",
    "sample_households",
]


def __getattr__(name: str) -> Any:
    # The coverage module is imported on first use, so `python -m life_model_gym.households.coverage` runs it fresh.
    if name == "coverage_report":
        from .coverage import coverage_report

        return coverage_report
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
