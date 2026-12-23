# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The whole lever catalogue.

Importing this module registers every family in :data:`life_model_gym.envs.levers.REGISTRY` (in registry order: the
contribution, cash, debt, order and card families of :mod:`~life_model_gym.envs.levers.families`, those of
:mod:`~life_model_gym.envs.levers.more_families`, the five rule-executor families and the per-account allocation of
:mod:`~life_model_gym.envs.levers.rule_families`, then the work, housing, home-equity and refinance families of
:mod:`~life_model_gym.envs.levers.builder_families`).
:data:`FAMILY_KINDS` classes every family as efficiency or preference.

:func:`catalogue_env_config` is the monthly decision environment with every family attached and lever-ready
episodes.
"""

from typing import Any

from . import builder_families, families, more_families, rule_families  # noqa: F401 - registers the lever families
from .base import REGISTRY

__all__ = ["FAMILY_KINDS", "KINDS", "RULE_FAMILY_MODES", "catalogue_env_config", "families_of_kind"]

#: How :func:`catalogue_env_config` carries the five rule-executor families (its ``rule_mode``).
RULE_FAMILY_MODES = ("builtin", "registry")

#: A family's class (the catalogue's): ``efficiency`` finances the same life better; ``preference`` changes how
#: much is spent, how long anyone works or how the household lives (work and housing choices are here, as are
#: borrowing to spend and planned purchases); an efficiency search takes only the first by default.
KINDS = ("efficiency", "preference")
FAMILY_KINDS: dict[str, str] = {
    **dict.fromkeys(
        (
            "k401",
            "ira",
            "hsa",
            "sweep",
            "extra",
            "prepay",
            "order",
            "save",
            "lump",
            "card",
            "college",
            "aftertax",
            "floor",
            "sep",
            "pension",
            "alloc",
            "location",
            "claim",
            "roth",
            "refi",
        ),
        "efficiency",
    ),
    **dict.fromkeys(
        (
            "spend",
            "retire",
            "line",
            "purchase",
            "parttime",
            "bridge",
            "rework",
            "sell",
            "downsize",
            "state",
            "buy",
            "heloc",
        ),
        "preference",
    ),
}


def families_of_kind(kind: str = "efficiency") -> tuple[str, ...]:
    """The registered families of ``kind`` (:data:`KINDS`), in registry order."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return tuple(name for name in REGISTRY if FAMILY_KINDS.get(name) == kind)


def catalogue_env_config(
    rule_mode: str = "registry",
    slots: "dict[str, int] | None" = None,
    refuse: "tuple[str, ...]" = (),
    config_class: Any = None,
    **overrides: Any,
):
    """An :class:`life_model_gym.envs.spec_env.EnvConfig` of the monthly environment with the whole catalogue: a
    :class:`~life_model_gym.envs.levers.provider.RegistryProvider` over every registered family and lever-ready episodes
    (``lever_ready=True``: each episode is built from :func:`~life_model_gym.envs.levers.lever_ready_spec` of its spec).

    ``rule_mode`` says how the five rule-executor families come in:

    * ``"registry"`` (default): the environment keeps its own ``spend`` slot (``levers="spend"``) and the registry
      gives ``alloc``, ``claim``, ``retire`` and ``roth`` with their values beyond the built-in grid (a glide path,
      ``retire`` now and by months, conversions). The environment's per-adult lever features (``a<k>_prev_alloc``,
      ``a<k>_claim_legal``, ``a<k>_retire_legal``, ``a<k>_prev_roth_skip``, ``a<k>_roth_scheduled``) read its own
      executor, which then has no slots, so they no longer follow these edits; the slots' own features
      (:mod:`life_model_gym.envs.levers.features`: the equity held, the delays used, the time to the claim) do;
    * ``"builtin"``: the environment's five built-in families (``levers="all"``, with their features) and the
      registry's other families.

    ``refuse`` leaves families out (what a household rules out: :class:`life_model_gym.oracle.limits.HouseholdLimits`); ``slots``
    overrides the provider's slot counts; ``overrides`` go to ``config_class``
    (``EnvConfig`` unless given; ``cadence`` stays ``"month"``)."""
    from life_model_gym.envs.spec_env import EnvConfig

    from .provider import RegistryProvider

    if rule_mode not in RULE_FAMILY_MODES:
        raise ValueError(f"rule_mode must be one of {RULE_FAMILY_MODES}, got {rule_mode!r}")
    if rule_mode == "registry":
        taken, levers = ("alloc", "claim", "retire", "roth"), "spend"
    else:
        taken, levers = (), "all"
    provider = RegistryProvider(slots=slots, builtin=taken, lever_ready=True)
    if refuse:
        kept = [f for f in provider.families if f not in refuse]
        provider = RegistryProvider(kept, slots=slots, lever_ready=True)
    config: dict[str, Any] = {"levers": levers, **overrides, "cadence": "month"}
    config["lever_providers"] = (provider, *tuple(overrides.get("lever_providers", ())))
    return (config_class or EnvConfig)(**config)
