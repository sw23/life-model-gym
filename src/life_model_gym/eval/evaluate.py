# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Paired evaluation of a policy over households, on common random numbers.

:func:`evaluate_policy` plays a policy on given households and trial seeds with the paired reward and returns one
paired difference per episode (the policy's utility minus the household as written on the same future). Each
household gets futures of its own (:func:`household_trial_seeds`: a stable hash of a root trial seed, the household
and an index): households that share an economy block meet the same economy path on the same trial seed, so one seed
list shared by every household would make the households' outcomes move together while the household bootstrap
treats them as independent. Every policy evaluated with the same root meets the same futures on each household;
:meth:`PolicyEvaluation.summary` gives the mean, its standard errors and a household-bootstrap interval
(:func:`household_interval`).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from life_model_gym.actions.spec_tools import spec_digest
from life_model_gym.baselines.policies import Episode, Policy, play_episode
from life_model_gym.envs.episodes import household_trial_seeds
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
from life_model_gym.envs.spec_env import SimulationCache
from life_model_gym.reward.bootstrap import household_interval

__all__ = [
    "PolicyEvaluation",
    "SharedFuturesWarning",
    "evaluate_policy",
]


@dataclass(frozen=True)
class PolicyEvaluation:
    """A policy's episodes on common random numbers (every policy evaluated on the same households and trial seeds
    meets the same futures, and each episode is paired against the household as written on its own future)."""

    policy: str
    episodes: tuple[Episode, ...]

    def paired(self) -> np.ndarray:
        return np.array([e.paired for e in self.episodes], dtype=float)

    def summary(self, *, bootstrap: int = 2000, seed: int = 0) -> dict[str, Any]:
        """Mean paired difference, its standard error over episodes and over households (the household means'
        standard deviation over the square root of their number: households are the independent units), the
        mean in household standard errors, and the household-bootstrap interval."""
        diffs = self.paired()
        by_household: dict[str, list[float]] = {}
        for e in self.episodes:
            by_household.setdefault(e.household, []).append(e.paired)
        means = np.array([np.mean(v) for v in by_household.values()], dtype=float)
        n, h = len(diffs), len(means)
        mean = float(diffs.mean()) if n else math.nan
        se_episode = float(diffs.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
        se_household = float(means.std(ddof=1) / math.sqrt(h)) if h > 1 else math.nan
        interval = household_interval([(e.household, e.paired) for e in self.episodes], bootstrap=bootstrap, seed=seed)
        z = mean / se_household if se_household and math.isfinite(se_household) and se_household > 0 else math.nan
        return {
            "policy": self.policy,
            "episodes": n,
            "households": h,
            "mean": mean,
            "se_episode": se_episode,
            "se_household": se_household,
            "z_household": z,
            "lo": interval["lo"],
            "hi": interval["hi"],
            "mean_years": float(np.mean([e.years for e in self.episodes])) if n else math.nan,
        }


class SharedFuturesWarning(UserWarning):
    """One list of trial seeds was given for several households: they meet the same futures (see the module
    docstring)."""


def _household_key(household: Any) -> int | str:
    """A household's identity for its futures: its seed, or a generated spec's digest."""
    if isinstance(household, (int, np.integer)) and not isinstance(household, bool):
        return int(household)
    from life_model_gym.actions.steps import spec_data

    if isinstance(household, (str, bytes)) or hasattr(household, "__fspath__"):
        from life_model_gym.guards import require_synthetic_source

        return spec_digest(spec_data(str(require_synthetic_source(household))))
    spec = household.spec if hasattr(household, "spec") and isinstance(household.spec, Mapping) else household
    return spec_digest(spec)


def evaluate_policy(
    policy: Policy,
    households: Iterable[Any],
    trial_seeds: int | Mapping[Any, Iterable[int]] | Iterable[int],
    profile: Any = "balanced",
    *,
    levers: str = "all",
    split: str = "train",
    env: SampledEnv | None = None,
    cache: SimulationCache | None = None,
    trial_root_seed: int = 0,
    cadence: str = "year",
) -> PolicyEvaluation:
    """Play ``policy`` on every (household, trial seed) with the paired reward.

    ``households``: household seeds (drawn through ``split`` by the generator's split rule) or generated specs (a
    mapping, a generated household, or a path, which :func:`life_model_gym.guards.require_synthetic_source` checks).
    ``trial_seeds``: a count ``n``, giving every household its own ``n`` futures
    (:func:`household_trial_seeds` from ``trial_root_seed``, never a reference seed); a mapping from each household
    (as given) to its seeds; or one sequence of seeds played on every household, for replaying given futures (with
    several households this shares their futures and warns :class:`SharedFuturesWarning`).
    ``env``: an environment to play in (its levers, reward settings and cadence apply; ``levers``, ``split``,
    ``cadence`` and ``cache`` are then ignored); else one is made, sharing ``cache`` when given. Episodes run in this process, households in
    the order given and each household's trial seeds in order.
    """
    if env is None:
        config = SampledConfig(levers=levers, split=split, profile=profile, cadence=cadence)
        env = SampledEnv(config, cache=cache)
    households = list(households)
    if isinstance(trial_seeds, (int, np.integer)) and not isinstance(trial_seeds, bool):
        reserved = env.cache.reference_seeds
        per_household = [
            household_trial_seeds(trial_root_seed, _household_key(h), int(trial_seeds), reserved) for h in households
        ]
    elif isinstance(trial_seeds, Mapping):
        per_household = [[int(s) for s in trial_seeds[h]] for h in households]
    else:
        shared = [int(s) for s in trial_seeds]
        if len(households) > 1:
            warnings.warn(
                "one list of trial seeds for several households gives them the same futures; pass a count for "
                "futures of their own",
                SharedFuturesWarning,
                stacklevel=2,
            )
        per_household = [shared] * len(households)
    episodes = []
    for household, seeds in zip(households, per_household):
        options: dict[str, Any] = {"profile": profile}
        if isinstance(household, (int, np.integer)) and not isinstance(household, bool):
            options["household_seed"] = int(household)
        else:
            options["spec"] = household
        for seed in seeds:
            episode, _ = play_episode(env, policy, {**options, "trial_seed": seed})
            episodes.append(episode)
    return PolicyEvaluation(getattr(policy, "name", type(policy).__name__), tuple(episodes))
