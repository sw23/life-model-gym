# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Which generated households are for training, and which for judging.

Every household seed belongs to exactly one split, by a hash of the seed alone (:func:`split_of_seed`), so no two splits
share a household whatever root seeds they are drawn from. :func:`split_household_seeds` lists a split's households in a
fixed order, so its first ``n`` do not depend on how many are drawn. :func:`draw_household` builds one.

``train``, ``validation`` and ``test`` are drawn alike. ``heldout_combo`` holds combinations of facets that training never
sees, and ``heldout_economy`` puts training's kinds of household in an economy it never sees."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DATASET_PROFILES",
    "PROFILE_POLICIES",
    "SPLITS",
    "SPLIT_BUCKETS",
    "GeneratedHousehold",
    "draw_household",
    "profiles_for",
    "split_household_seeds",
    "split_of_seed",
]

#: The splits: in-distribution train, validation and test households, held-out
#: facet combinations, and training combinations under the held-out economy.
SPLITS = ("train", "validation", "test", "heldout_combo", "heldout_economy")


#: The profiles a dataset covers, in the order ``--profiles all`` searches them. Fixed here (not read from
#: ``PROFILES``) so that adding a preset does not silently change which profile a household was assigned.
DATASET_PROFILES = ("security_first", "balanced", "spend_more", "legacy")
PROFILE_POLICIES = ("one", "all")


#: Each split's half-open range of the seed bucket (0..999); see the module docstring.
SPLIT_BUCKETS: dict[str, tuple[int, int]] = {
    "train": (0, 700),
    "validation": (700, 800),
    "test": (800, 900),
    "heldout_combo": (900, 950),
    "heldout_economy": (950, 1000),
}


def _bucket(seed: int, purpose: str, modulus: int) -> int:
    digest = hashlib.sha256(f"life-model-dataset:{purpose}:{int(seed)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % modulus


def split_of_seed(seed: int) -> str:
    """The one split a household seed belongs to (a hash of the seed alone)."""
    bucket = _bucket(seed, "split", 1000)
    return next(name for name, (low, high) in SPLIT_BUCKETS.items() if low <= bucket < high)


def split_household_seeds(split: str, root_seed: int, n: int) -> list[int]:
    """The first ``n`` household seeds of ``split`` drawn from ``root_seed`` (see the module docstring)."""
    from .sampler import household_seed

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if n < 0:
        raise ValueError("the number of households must not be negative")
    out: list[int] = []
    index = 0
    while len(out) < n:
        seed = household_seed(int(root_seed), index)
        if split_of_seed(seed) == split:
            out.append(seed)
        index += 1
    return out


@dataclass(frozen=True)
class GeneratedHousehold:
    """A household of a split: what the sampler drew, with the spec as it is searched."""

    split: str
    seed: int
    scenario_id: str
    facets: dict[str, str]
    spec: dict[str, Any]
    economy: str


def _held_out_economy(spec: Mapping[str, Any]) -> dict[str, Any]:
    from . import holdout, sampler

    function = getattr(holdout, "with_held_out_economy", None) or sampler.with_held_out_economy
    return function(spec)


def draw_household(split: str, seed: int) -> GeneratedHousehold:
    """The household of ``seed`` in ``split``; a seed outside the split's bucket raises ``ValueError``."""
    from . import SamplerConfig, is_held_out, sample_household

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split_of_seed(seed) != split:
        raise ValueError(f"household seed {seed} belongs to the {split_of_seed(seed)!r} split, not {split!r}")
    config = SamplerConfig(split="heldout" if split == "heldout_combo" else "train")
    household = sample_household(int(seed), config)
    if is_held_out(household.facets) != (split == "heldout_combo"):
        raise AssertionError(f"household {seed} of the {split!r} split has the wrong kind of facet combination")
    spec, economy = household.spec, "training"
    if split == "heldout_economy":
        spec, economy = _held_out_economy(spec), "held_out"
    return GeneratedHousehold(split, int(seed), household.scenario_id, dict(household.facets), spec, economy)


def profiles_for(seed: int, policy: str = "one") -> tuple[str, ...]:
    """The profiles a household is searched under: one chosen from its seed, or all of :data:`DATASET_PROFILES`."""
    if policy == "all":
        return DATASET_PROFILES
    if policy != "one":
        raise ValueError(f"profile policy must be one of {PROFILE_POLICIES}, got {policy!r}")
    return (DATASET_PROFILES[_bucket(seed, "profile", len(DATASET_PROFILES))],)
