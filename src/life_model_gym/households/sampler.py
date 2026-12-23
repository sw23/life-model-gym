# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Seeded sampling of synthetic households.

:func:`sample_household` draws one facet combination and builds its household spec from a seed and a
:class:`SamplerConfig`, and nothing else: no file, environment variable or clock is read, so the same
seed and config always give a byte-identical spec (``json.dumps(spec, sort_keys=True)``), whatever else
was sampled before or alongside it. :func:`sample_households` derives one seed per household from a root
seed and its index, so a household does not depend on how many are drawn or in what order.

The facets are drawn one at a time in :data:`~life_model_gym.households.facets.FACETS` order, each uniformly
among the values that still leave a possible combination (and, for the training split, one that is not
held out). Forced values (``SamplerConfig(force=...)``) are fixed first. Every number in the spec comes
from :mod:`life_model_gym.households.ranges`, whose ranges are design choices for coverage, not population
estimates.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from life_model_gym.actions.spec_tools import economy_block

from .build import build_spec
from .facets import FACETS, IMPOSSIBLE, check_values, feasible
from .holdout import HELD_OUT, HELD_OUT_ECONOMY

#: Bumped whenever a change to the generator changes any household it emits for some seed.
GENERATOR_VERSION = 6

SPLITS = ("train", "heldout", "any")


@dataclass(frozen=True)
class SamplerConfig:
    """How households are drawn.

    Attributes:
        force: Facet values every household takes (``{"housing": "plans_to_buy"}``); a combination of
            forced values that cannot exist (or, in a split, has no household in it) raises ``ValueError``.
        split: ``"train"`` (the default) never draws a held-out combination, ``"heldout"`` draws only
            held-out combinations, ``"any"`` draws every possible combination.
    """

    force: Mapping[str, str] = field(default_factory=dict)
    split: str = "train"

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        check_values(self.force)
        object.__setattr__(self, "force", MappingProxyType(dict(self.force)))

    def key(self) -> str:
        """A canonical text form (part of a household's ``scenario_id``)."""
        return json.dumps({"force": dict(sorted(self.force.items())), "split": self.split}, sort_keys=True)


@dataclass(frozen=True)
class ScenarioHousehold:
    """One generated household.

    Attributes:
        scenario_id: Stable for the generator version, the seed and the config.
        seed: The seed it was drawn from.
        facets: Every facet name and the value drawn.
        spec: The household spec as plain JSON-serializable data (``life_model.api`` accepts it).
    """

    scenario_id: str
    seed: int
    facets: dict[str, str]
    spec: dict[str, Any]


def _rng(seed: int, config: SamplerConfig) -> random.Random:
    # A string seed is hashed with SHA-512 (random.seed version 2): the same on every platform and run, and
    # independent of PYTHONHASHSEED.
    return random.Random(f"life-model-scenarios:v{GENERATOR_VERSION}:{seed}:{config.key()}")


def scenario_id(seed: int, config: SamplerConfig) -> str:
    """The id of the household ``seed`` and ``config`` give."""
    digest = hashlib.sha256(f"v{GENERATOR_VERSION}:{seed}:{config.key()}".encode()).hexdigest()[:12]
    return f"g{GENERATOR_VERSION}-{digest}"


def household_seed(root_seed: int, index: int) -> int:
    """The seed of the ``index``-th household of a dataset drawn from ``root_seed``."""
    digest = hashlib.sha256(f"household:{root_seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def draw_facets(rng: random.Random, config: SamplerConfig) -> dict[str, str]:
    """One facet combination: forced values first, then each facet uniformly among the values that leave a
    possible combination in the config's split.

    The held-out split first picks a reserved combination (uniformly among those the forced values allow)
    and one of its cells, and fixes those values like forced ones."""
    fixed = dict(config.force)
    rules = IMPOSSIBLE + HELD_OUT if config.split == "train" else IMPOSSIBLE
    if config.split == "heldout":
        cells = [cell for rule in HELD_OUT for cell in _rule_cells(rule, fixed)]
        if not cells:
            raise ValueError(f"no held-out combination has the forced values {fixed}")
        fixed.update(rng.choice(cells))
    if not feasible(fixed, rules):
        raise ValueError(f"the forced values {dict(config.force)} leave no household in the {config.split!r} split")
    facets: dict[str, str] = {}
    for name, values in FACETS.items():
        if name in fixed:
            facets[name] = fixed[name]
            continue
        partial = {**fixed, **facets}
        options = [value for value in values if feasible({**partial, name: value}, rules)]
        facets[name] = rng.choice(options)
    return facets


def _rule_cells(rule: Mapping[str, frozenset[str]], fixed: Mapping[str, str]) -> list[dict[str, str]]:
    """The cells of a held-out rule (one value per facet it names) that agree with ``fixed`` and extend to a
    possible combination, in a fixed order."""
    names = [name for name in FACETS if name in rule]
    cells: list[dict[str, str]] = [{}]
    for name in names:
        values = [fixed[name]] if name in fixed else sorted(rule[name])
        cells = [{**cell, name: value} for cell in cells for value in values if value in rule[name]]
    return [cell for cell in cells if feasible({**fixed, **cell}, IMPOSSIBLE)]


def sample_facets(seed: int, config: SamplerConfig | None = None) -> dict[str, str]:
    """The facets of the household ``seed`` and ``config`` give, without building its spec (the facets are
    drawn first from the same stream, so they equal ``sample_household(seed, config).facets``)."""
    config = config or SamplerConfig()
    return draw_facets(_rng(seed, config), config)


def sample_household(seed: int, config: SamplerConfig | None = None) -> ScenarioHousehold:
    """The household of ``seed`` under ``config`` (default: :class:`SamplerConfig()`, the training split)."""
    config = config or SamplerConfig()
    rng = _rng(seed, config)
    facets = draw_facets(rng, config)
    spec = build_spec(facets, rng, seed)
    return ScenarioHousehold(scenario_id=scenario_id(seed, config), seed=seed, facets=facets, spec=spec)


def sample_households(
    n: int, root_seed: int, config: SamplerConfig | None = None, *, split: str = "train"
) -> list[ScenarioHousehold]:
    """``n`` households drawn from ``root_seed`` in ``split`` (which replaces ``config.split``). The
    ``i``-th is ``sample_household(household_seed(root_seed, i), config)``."""
    config = replace(config or SamplerConfig(), split=split)
    return [sample_household(household_seed(root_seed, index), config) for index in range(n)]


def with_held_out_economy(spec: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``spec`` that runs under :data:`~life_model_gym.households.holdout.HELD_OUT_ECONOMY`: its ``economy``
    block replaced by the held-out one (fixed rates and stochastic means alike, as a training economy facet is
    written), so trials under the ``stochastic`` scenario still draw a random economy around it. ``meta`` names
    no scenario. For evaluation only; training never runs a household this way."""
    data = json.loads(json.dumps(spec))
    data["meta"].pop("scenario", None)
    data["economy"] = economy_block(HELD_OUT_ECONOMY)
    return data
