# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The decision environment on generated households: :class:`~life_model_gym.envs.spec_env.SpecEnv` with a stream of them to draw from.

An episode's household is ``options["household_seed"]`` (a seed of the configured split), ``options["spec"]`` (a spec, a
generated household or a path, which :func:`life_model_gym.guards.require_synthetic_source` checks) or, when neither is given,
drawn uniformly from the split's first ``households`` seeds. Everything about playing it is the adviser's environment.

**Households and the split rule.** A household seed belongs to one split by the generator's own rule
(:func:`life_model_gym.households.splits.split_of_seed`), and the environment draws its households as the dataset generator does
(:func:`life_model_gym.households.splits.split_household_seeds` and :func:`~life_model_gym.households.splits.draw_household`): ``split="train"``
never sees a validation, test or held-out household, and ``heldout_combo`` / ``heldout_economy`` draw only theirs.
``options={"household_seed": s}`` must name a seed of the environment's split. ``options={"spec": ...}`` takes a
generated spec (a mapping, a :class:`~life_model_gym.households.ScenarioHousehold` or a generated household of
:mod:`life_model_gym.oracle.generate`) or a path, which goes through :func:`life_model_gym.guards.require_synthetic_source`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import gymnasium as gym

from life_model_gym.actions.steps import spec_data
from life_model_gym.guards import require_synthetic_source
from life_model_gym.households.splits import SPLITS, draw_household, split_household_seeds

from .spec_env import EnvConfig, SimulationCache, SpecEnv

__all__ = ["SampledConfig", "SampledEnv", "make_vec_env"]


@dataclass(frozen=True)
class SampledConfig(EnvConfig):
    """An :class:`~life_model_gym.envs.spec_env.EnvConfig` and the generated households to draw from.

    Attributes:
        split: The generator split households are drawn from (:data:`life_model_gym.households.splits.SPLITS`).
        root_seed: Root of the household seed stream.
        households: How many households of the split the stream holds (episodes draw uniformly among them).
    """

    split: str = "train"
    root_seed: int = 0
    households: int = 1000

    def __post_init__(self):
        super().__post_init__()
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        if self.households < 1:
            raise ValueError("households must be at least 1")


class SampledEnv(SpecEnv):
    """:class:`~life_model_gym.envs.spec_env.SpecEnv` drawing its households from a split (see the module docstring)."""

    def __init__(self, config: SampledConfig | None = None, *, cache: SimulationCache | None = None, **overrides: Any):
        super().__init__(replace(config or SampledConfig(), **overrides), cache=cache)
        self._seed_pool: list[int] | None = None

    def household_seeds(self) -> list[int]:
        """The household seeds of the environment's stream (:attr:`SampledConfig.households` of its split)."""
        if self._seed_pool is None:
            self._seed_pool = split_household_seeds(self.config.split, self.config.root_seed, self.config.households)
        return self._seed_pool

    def _spec_of(self, options: Mapping[str, Any]) -> tuple[Mapping[str, Any], int | None]:
        if "spec" in options:
            spec = options["spec"]
            if isinstance(spec, (str, bytes)) or hasattr(spec, "__fspath__"):
                return spec_data(str(require_synthetic_source(spec))), None
            return super()._spec_of(options)
        if "household_seed" in options:
            seed = int(options["household_seed"])
        else:
            pool = self.household_seeds()
            seed = pool[int(self.np_random.integers(len(pool)))]
        return draw_household(self.config.split, seed).spec, seed


def make_vec_env(
    n: int, config: SampledConfig | None = None, *, cache: SimulationCache | None = None, **overrides: Any
) -> gym.vector.SyncVectorEnv:
    """``n`` copies of :class:`SampledEnv` in one :class:`gymnasium.vector.SyncVectorEnv` (one process: no subprocess
    workers), sharing one :class:`SimulationCache`. Seed them with ``reset(seed=s)`` (copy ``i`` gets ``s + i``)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    if config is None:
        config = SampledConfig(**overrides)
    elif overrides:
        config = replace(config, **overrides)
    if cache is None:
        cache = SimulationCache(
            reference_trials=config.reference_trials,
            reference_root_seed=config.reference_root_seed,
            scenario=config.scenario,
            heir_tax_rate=config.heir_tax_rate,
        )
    shared = cache
    return gym.vector.SyncVectorEnv([lambda: SampledEnv(config, cache=shared) for _ in range(n)])
