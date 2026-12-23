# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The episodes a policy is trained, selected and scored on: which households, and which simulated futures of each.

Each household gets futures of its own, from a stable hash of a root seed and the household, and never one of the seeds the
environment measures its reference on (:func:`reserved_seeds`). Two policies given the same root meet the same futures, so
their scores can be compared episode by episode."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

__all__ = ["episode_profile", "episode_trial_seeds", "evaluation_episodes", "household_trial_seeds", "reserved_seeds"]


def household_trial_seeds(
    trial_root_seed: int | str, household: int | str, n: int, reserved: Iterable[int] = ()
) -> list[int]:
    """``n`` distinct trial seeds of one household: seed ``i`` is a stable hash (SHA-256) of the root, the household
    (its seed, or a generated spec's digest) and an index, skipping ``reserved`` seeds (the environment's reference
    seeds) and repeats. The first ``k`` do not depend on ``n``, and two households (or two roots) share none but by
    chance."""
    if n < 0:
        raise ValueError("n must not be negative")
    skip = {int(s) for s in reserved}
    out: list[int] = []
    index = 0
    while len(out) < n:
        digest = hashlib.sha256(f"life-model-futures:{trial_root_seed}:{household}:{index}".encode()).digest()
        seed = int.from_bytes(digest[:4], "big")
        index += 1
        if seed not in skip:
            skip.add(seed)
            out.append(seed)
    return out


def reserved_seeds(reference_trials: int | None = None) -> frozenset[int]:
    """The reference seeds of the environment's default reference (an episode never uses one)."""
    from .spec_env import REFERENCE_TRIALS, SimulationCache

    return frozenset(SimulationCache(reference_trials=reference_trials or REFERENCE_TRIALS).reference_seeds)


def episode_trial_seeds(
    trial_root_seed: int | str, household_seed: int, n: int, reserved: Sequence[int] = ()
) -> list[int]:
    """``n`` distinct trial seeds of one household (:func:`life_model_gym.envs.episodes.household_trial_seeds`: a stable hash
    of the root, the household and an index), none of them in ``reserved``. The first ``k`` do not depend on ``n``."""

    return household_trial_seeds(trial_root_seed, int(household_seed), n, reserved)


def episode_profile(profile: str, household_seed: int) -> str:
    """The episode's profile: ``profile``, or with ``"mixed"`` the one the dataset assigns the household."""
    if profile == "mixed":
        from life_model_gym.households.splits import profiles_for

        return profiles_for(int(household_seed))[0]
    from life_model_gym.reward.objective import get_profile

    return get_profile(profile).name


def evaluation_episodes(
    split: str,
    households: int,
    futures: int,
    profile: str,
    *,
    root_seed: int,
    trial_root_seed: int,
    reserved: Sequence[int] = (),
) -> list[tuple[int, list[tuple[int, str]]]]:
    """``[(household seed, [(trial seed, profile), ...]), ...]``: the first ``households`` of ``split`` from
    ``root_seed``, each with its own ``futures`` trial seeds."""
    from life_model_gym.households.splits import split_household_seeds

    out = []
    for household in split_household_seeds(split, int(root_seed), int(households)):
        name = episode_profile(profile, household)
        seeds = episode_trial_seeds(trial_root_seed, household, futures, reserved)
        out.append((household, [(s, name) for s in seeds]))
    return out
