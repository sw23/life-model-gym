# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Live levers: household decisions applied to a running model between months.

``docs/levers.md`` holds the catalogue of what a household can decide (what the engine models, what is
well defined mid-run, each action's class and grid) and the reference for every live lever. In short:

* :func:`bind` binds the registered lever families (:data:`REGISTRY`) to a built model once per trial, giving a
  :class:`LeverSet`: its legal edits now (:meth:`LeverSet.edits`), the setting in force per ``(family, target)``
  (:meth:`LeverSet.settings`) and :meth:`LeverSet.apply`.
* An :class:`Edit` is ``(family, target, value)`` with the token ``<family>:<target>:<value>``.
* :func:`run_schedule` runs one trial with a schedule of edits by month (or a callable) and returns its
  :class:`~life_model_gym.reward.trials.TrialRecord`; :func:`lever_ready_spec` opens the empty accounts the levers need.
* :func:`catalogue_env_config` is the monthly decision environment with the whole catalogue attached.
"""

from .base import REGISTRY, WRITTEN, Edit, IllegalEdit, LeverSet, LiveLever, bind, register
from .catalogue import catalogue_env_config
from .driver import LiveTrial, lever_ready_spec, run_schedule

__all__ = [
    "REGISTRY",
    "WRITTEN",
    "Edit",
    "IllegalEdit",
    "LeverSet",
    "LiveLever",
    "LiveTrial",
    "bind",
    "catalogue_env_config",
    "lever_ready_spec",
    "register",
    "run_schedule",
]
