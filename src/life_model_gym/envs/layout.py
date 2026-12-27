# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The one description of the environment a policy is made for, so training, validation, demonstrations, evaluation and
loading cannot disagree about it.

A policy's network is laid out by its observation features and its actions. Both follow from three choices: the built-in
``levers``, the ``cadence`` and the ``catalogue`` (which further levers the monthly environment has).
:func:`policy_env_config` turns them into an :class:`~life_model_gym.envs.spec_env.EnvConfig` and :func:`layout` names every feature and
action of one, in order. A saved policy keeps its layout, and is refused when the code's layout for the same choices is
another (:func:`check_layout`).

``catalogue``:

* ``none``: the environment's own levers (33 monthly actions with ``levers="all"``);
* ``builtin``: those five families and the registry's others;
* ``registry``: every family from the registry with its full range of values, ``spend`` from the environment
  (:func:`life_model_gym.envs.levers.catalogue.catalogue_env_config`); 232 actions. ``levers`` is then ``"spend"``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["CATALOGUES", "LayoutMismatch", "check_layout", "layout", "policy_env_config"]

CATALOGUES = ("none", "builtin", "registry")


class LayoutMismatch(ValueError):
    """A saved policy's features or actions are not the ones the environment has now."""


def policy_env_config(
    *,
    levers: str = "all",
    cadence: str = "year",
    catalogue: str = "none",
    refuse: tuple[str, ...] = (),
    **overrides: Any,
) -> Any:
    """The :class:`~life_model_gym.envs.sampled_env.SampledConfig` of a policy (see the module docstring); ``overrides`` are its other fields
    (``split``, ``reward``, ``reference_trials``, ...) and ``refuse`` leaves out lever families a household rules out
    (:class:`life_model_gym.oracle.limits.HouseholdLimits`; catalogues only)."""
    from .sampled_env import SampledConfig

    if catalogue not in CATALOGUES:
        raise ValueError(f"catalogue must be one of {CATALOGUES}, got {catalogue!r}")
    if catalogue == "none":
        if refuse:
            raise ValueError("refuse needs a catalogue")
        return SampledConfig(levers=levers, cadence=cadence, **overrides)
    if cadence != "month":
        raise ValueError("the lever catalogue needs cadence='month' (the yearly action space is fixed)")
    from .levers.catalogue import catalogue_env_config

    return catalogue_env_config(rule_mode=catalogue, refuse=refuse, config_class=SampledConfig, **overrides)


def layout(config: Any) -> dict[str, list[str]]:
    """``feature_names``, ``slots`` (the built-in slots) and the actions, in the order the environment of ``config`` lays
    them out: yearly ``values`` (every slot's value tokens), monthly ``edits`` (the action tokens after ``advance``)."""
    from .spec_env import edit_tokens, feature_names, slot_names

    features = list(feature_names(config.cadence))
    out = {"feature_names": features, "slots": list(slot_names(config.levers))}
    if config.cadence == "month":
        features.extend(n for provider in config.lever_providers for n in provider.feature_names())
        out["edits"] = list(edit_tokens(config.levers, config.lever_providers))
    else:
        out["values"] = list(edit_tokens(config.levers))
    return out


def check_layout(saved: Mapping[str, Any], config: Any, what: str) -> None:
    """Raise :class:`LayoutMismatch` naming the first difference when ``saved`` (a manifest) was not made for the
    layout of ``config``."""
    for name, now in layout(config).items():
        then = saved.get(name)
        if then == now:
            continue
        kind = {"feature_names": "observation features", "slots": "action slots", "values": "action values",
                "edits": "edit catalogue"}[name]  # fmt: skip
        detail = ""
        if isinstance(then, list):
            at = next((i for i, (a, b) in enumerate(zip(then, now)) if a != b), min(len(then), len(now)))
            pair = [str(x[at]) if at < len(x) else "nothing" for x in (then, now)]
            detail = f" ({len(then)} then, {len(now)} now; entry {at} was {pair[0]}, is {pair[1]})"
        raise LayoutMismatch(f"{what} was trained on another set of {kind}{detail}; retrain it")
