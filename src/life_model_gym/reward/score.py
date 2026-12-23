# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The reward of a plan: how much better a household does with it than without it.

::

    from life_model_gym.reward.score import score_plan

    score = score_plan(spec, "k401:k401_1:15,pre@now+sweep:adult1:3@now", profile="balanced", futures=16)
    score.gain    # the mean gain over 16 simulated futures, in years of the household's own consumption
    score.error   # why a plan could not be run, else None

The plan and the household as written meet the same futures, so the empty plan scores exactly 0. The gain is the same
number :class:`~life_model_gym.envs.spec_env.SpecEnv` pays with its default ``paired`` reward.

A plan that does not parse, does not fit the household or contradicts itself is not an exception: a model being trained
writes many of those. It comes back with ``gain`` None and the reason in ``error``, and the caller decides what that costs.

:class:`PlanScorer` scores many plans of one household and simulates the household as written once.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.rules import compile_with_rules
from life_model_gym.actions.steps import Plan

from .objective import DEFAULT_PROFILE, PreferenceProfile, Reference, get_profile, reference_from_records, utility
from .stats import paired_interval
from .trials import TrialRecord, prepare_trial_spec, run_paired, run_trials, trial_seeds

__all__ = ["REFERENCE_ROOT_SEED", "REFERENCE_TRIALS", "PlanScore", "PlanScorer", "reference_seeds", "score_plan"]

#: Root of the seeds a household's reference is measured on; no score uses one of them.
REFERENCE_ROOT_SEED = 1_000_003
#: Trials of the household as written that make its reference.
REFERENCE_TRIALS = 16


def reference_seeds(n: int = REFERENCE_TRIALS, root_seed: int = REFERENCE_ROOT_SEED) -> tuple[int, ...]:
    """The ``n`` distinct trial seeds a household's reference is measured on."""
    return tuple(dict.fromkeys(trial_seeds(int(root_seed), 4 * n)))[:n]


@dataclass(frozen=True)
class PlanScore:
    """What a plan was worth to one household.

    Attributes:
        plan: The plan's canonical token, or the text given when it does not parse.
        profile: The preference profile it was scored under.
        gain: The mean gain over the household as written, or None when the plan could not be run.
        low, high: The 95% interval of the mean (None with fewer than two futures).
        gains: The gain in each future.
        shortfall_added: The share of futures with unpaid bills, less the same share without the plan.
        error: Why the plan could not be run.
    """

    plan: str
    profile: str
    gain: float | None = None
    low: float | None = None
    high: float | None = None
    gains: tuple[float, ...] = ()
    shortfall_added: float | None = None
    error: str | None = None


class PlanScorer:
    """Scores plans for one household on one fixed set of futures.

    Args:
        spec: The household: a spec mapping, or a path to one.
        profile: A profile name or a :class:`~life_model_gym.reward.objective.PreferenceProfile`.
        futures: How many futures each plan is simulated on.
        root_seed: Which futures. Score with another root than the one a plan was chosen on.
        workers: Processes to simulate in.
    """

    def __init__(
        self,
        spec: Mapping[str, Any] | str,
        *,
        profile: str | PreferenceProfile = DEFAULT_PROFILE,
        futures: int = 16,
        root_seed: int = 0,
        workers: int = 1,
    ):
        if futures < 1:
            raise ValueError("futures must be at least 1")
        prepare_trial_spec(spec)  # a household that cannot be run is the caller's error, not the plan's
        self.spec = spec
        self.profile = get_profile(profile) if isinstance(profile, str) else profile
        self.workers = workers
        taken = set(reference_seeds())
        drawn = dict.fromkeys(trial_seeds(int(root_seed), 4 * futures + len(taken)))
        self.seeds: tuple[int, ...] = tuple(s for s in drawn if s not in taken)[:futures]

    @cached_property
    def _written(self) -> tuple[Reference, list[TrialRecord]]:
        seeds = [*reference_seeds(), *self.seeds]
        records = run_trials(self.spec, seeds, workers=self.workers)
        return reference_from_records(records[:REFERENCE_TRIALS]), records[REFERENCE_TRIALS:]

    def score(self, plan: str | Plan) -> PlanScore:
        """The plan's :class:`PlanScore`."""
        text = plan if isinstance(plan, str) else plan.token()
        try:
            parsed = Plan.parse(plan) if isinstance(plan, str) else plan
            conditional = any(step.timing.kind == "condition" for step in parsed.steps)
            changed = compile_with_rules(self.spec, parsed).spec if conditional else compile_plan(self.spec, parsed)
            prepare_trial_spec(changed)
        except ValueError as error:
            return PlanScore(text, self.profile.name, error=str(error))
        reference, written = self._written
        records = run_paired(self.spec, [parsed], self.seeds, workers=self.workers)[parsed.token()]
        after = [utility(r, self.profile, reference) for r in records]
        before = [utility(r, self.profile, reference) for r in written]
        gains = tuple(a - b for a, b in zip(after, before, strict=True))
        interval = paired_interval(gains) if len(gains) > 1 else None
        short = sum(bool(r.shortfall_years) for r in records) - sum(bool(r.shortfall_years) for r in written)
        return PlanScore(
            parsed.token(),
            self.profile.name,
            gain=sum(gains) / len(gains),
            low=interval and interval.low,
            high=interval and interval.high,
            gains=gains,
            shortfall_added=short / len(records),
        )


def score_plan(spec: Mapping[str, Any] | str, plan: str | Plan, **options: Any) -> PlanScore:
    """Score one plan for one household; ``options`` are :class:`PlanScorer`'s."""
    return PlanScorer(spec, **options).score(plan)
