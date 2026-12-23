# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The search oracle: where a household stands, and the plan the simulated evidence supports.

:func:`search_household` evaluates one household on paired trials and returns a :class:`SearchResult` with three
kinds of output per preference profile:

* **Efficiency steps** (:data:`life_model_gym.actions.steps.EFFICIENCY_FAMILIES`, or those of the vocabulary named by
  ``vocabulary=``; see "Vocabularies" in :mod:`life_model_gym.actions.steps`): changes to how the same living spending and
  the same working years are financed. Only these form the ``plan``, the ``next_step`` and the ``future_steps``,
  and each is proven by the evidence rule below.
* **Remedies** (spending less, working longer): considered only when the household is not on track even with the
  proven efficiency steps; the smallest sufficient change is reported with the alternatives tried.
* **Headroom** (spending more, retiring earlier): for a household that is on track, how far it could go and stay
  within the profile's tolerance for running short. Headroom is part of the evaluation and is never a step.

How a household uses slack (spending more, stopping work sooner, leaving more behind) is a preference, not
something a simulation proves, so spending and retirement changes are never proposed as steps.

The adviser runs it for every household it advises, and a dataset record stores its result;
``python -m life_model_gym.oracle`` prints one.

Seeds
-----

Three disjoint lists of trial seeds are drawn from ``root_seed``: **screening seeds** ``A`` (``screen_max``),
**confirmation seeds** ``B`` (``confirm_trials``) and further **evaluation seeds** ``C``; the evaluation set is
``E = B + C`` (``evaluation_trials`` seeds, disjoint from ``A``). Every plan is compiled
(:func:`~life_model_gym.actions.compile.compile_plan`) and its trials are cached by the compiled spec and the seed, so nothing is
simulated twice and every profile is scored from the same trials.

Status
------

A plan's **status** comes from the share of its trials on ``E`` with any shortfall year, ``k`` of ``n``, and its
exact (Clopper-Pearson) two-sided interval at ``status_level`` (90%: each end has error 5%), against the profile's
``shortfall_tolerance`` ``t`` and ``failing_share`` ``f`` (:class:`~life_model_gym.reward.objective.PreferenceProfile`):

* ``on_track``: the interval's upper end is at most ``t`` (the trials show the share is within tolerance);
* ``failing``: the interval's lower end is at least ``f`` (the trials show at least that share runs short);
* ``at_risk``: anything else, including an interval that straddles ``t``.

So a household is called on track only when its trials show it, not when the point estimate happens to be low.
The smallest share ``n`` trials can show is ``1 - 0.05 ** (1 / n)`` (no shortfall at all), recorded as
``resolution``: 4.6% at the default 64 evaluation trials, so a tolerance below it is never reached and the status
says so. With 64 trials, ``balanced`` (``t`` 10%) is on track with at most 2 trials short (3.1%),
``security_first`` (5%) only with none, ``spend_more`` (15%) with at most 4. Every result carries the status of
the household as written (``status_before``) and with the efficiency plan (``status_after``).

Efficiency search
-----------------

Steps are ranked by :func:`~life_model_gym.reward.objective.efficiency_utility` (the shortfall and terminal-wealth terms: with
spending and working years fixed, plans differ only there).

1. **Reference.** The household as written (``base``) runs on ``A`` (its trials give the
   :class:`~life_model_gym.reward.objective.Reference`) and on ``E`` (its status).
2. **Screening.** Every efficiency candidate (:func:`~life_model_gym.actions.steps.applicable_steps` restricted to the efficiency
   families, or the ones given; a given ``spend`` or ``retire`` candidate is listed as ``preference`` and not
   scored) runs on the first ``screen_start`` seeds of ``A``. A candidate that compiles to exactly the household
   as written is ``no_effect`` without being simulated. A pilot look on the first ``screen_pilot`` seeds comes
   first: a candidate that does nothing or is clearly worse there (``no_effect`` or ``ruled_out`` below) stops; the
   pilot is not a screening look and screens nothing in, so it cannot add a false finding. After each look, per
   profile, each candidate's gain
   over ``base`` gets an interval and a one-sided p-value (paired, or Welch's unpaired interval when its trials did
   not meet the same draws as ``base``'s). A candidate is
   * ``no_effect`` when every paired difference is exactly zero,
   * ``ruled_out`` when the upper end of its plain 95% interval is below zero (clearly not better),
   * ``screened_in`` when it is *carried* to confirmation (below),
   * else ``not_proven``.
   Screening only selects; it controls no error. A candidate with a positive mean gain and a one-sided p-value
   below :data:`PROMISING_P` under some profile doubles its trials, up to ``screen_max``, unless it is already
   clearly ahead (p-value below :data:`CLEAR_P`); every other candidate stops. Candidates of one family and target
   set the same thing, so at most one of them can enter a plan: per profile only the ``promising_per_target`` with
   the largest gains keep doubling, counting those already clearly ahead. After the last look, per profile, the
   ``max_attempts`` candidates with a positive mean gain that are not ruled out and have the smallest p-values,
   at most one per family and target and one per compiled spec, are carried.
3. **Greedy plan.** Per profile, starting from ``base``, the carried candidates are tried in order of their
   screening gain. A step that conflicts with the plan so far is skipped. After the first step, the combined plan
   must have a positive mean gain over the current plan on the screening seeds the candidate had (a selection
   check). Each step that gets this far is **confirmed** on the confirmation seeds ``B'`` (``confirm_max`` of them,
   disjoint from ``A``; their first ``evaluation_trials`` are ``E``) in looks (:func:`confirm_in_looks`): a first
   look at ``confirm_trials`` (24) that can only stop the test for futility, then the ``L`` accepting looks
   (:attr:`SearchBudget.accept_looks`: ``evaluation_trials``, doubled, ..., ``confirm_max``; 64 and 96 by
   default). At each look the combined plan's paired gain over the current plan gets a two-sided
   ``1 - alpha / (max_attempts * L)`` interval; the step is accepted at the first accepting look whose interval
   lies above zero, stops for futility at the first look whose mean gain is not positive, and is ``not_confirmed``
   after the last look. A step is therefore accepted only on all of ``E``, the trials that give the status with
   the plan, so a result cannot report an accepted step whose own evaluation trials show it raising shortfalls
   without counting them. A confirmed step joins the plan with the gain and interval of the look that accepted
   it, from confirmation seeds only. After a
   step is accepted, conversion (``roth``) candidates that only the changed household has (a conversion of the
   pre-tax money a deferral step starts) join the end of the list; having no screening, each must have a positive
   mean gain over the current plan on all of ``A`` before its confirmation, which counts as one of the
   ``max_attempts``. The plan stops at ``max_steps`` steps, ``max_attempts`` confirmation tests, or its budget;
   the plan stage may use everything the profile's budget holds except what the plan's status needs, so leftover
   budget goes to confirmation first.
4. **Plan check.** The whole plan's paired efficiency-utility gain over the household as written on ``E`` is
   recorded (:class:`PlanCheck`, with the trials in which the plan adds a shortfall and removes one). While its mean
   is not positive, the last step is dropped (``dropped_by_plan_check`` in ``attempts``). Every prefix was run on
   ``E`` when its last step was accepted, so the check simulates nothing new; it only ever removes steps.

Error control
-------------

Per household and per profile, the family is the confirmation tests run for that profile: at most
``max_attempts`` tests (the carried candidates and any conversion follow-ups), each of the hypothesis "adding the
step to the plan accepted so far does not raise the expected efficiency utility". Each test can reject at its
``L`` accepting looks only (a futility look never rejects, so it spends no error), and rejects at one only when its
two-sided ``1 - alpha / (max_attempts * L)`` paired t-interval lies above zero, a one-sided error of at most
``alpha / (2 * max_attempts * L)`` per accepting look under that hypothesis. By the union bound over tests and
accepting looks, the probability that the profile's plan contains any step whose hypothesis is
true is at most ``alpha / 2`` (2.5% at the default ``alpha``), however many candidates were screened and whatever
the screening found: which candidates are carried, their order, the selection check on the screening seeds and
the follow-ups are decided from the screening seeds ``A`` and from earlier confirmation decisions, never from the
trials a test is about to use beyond those of earlier tests. The guarantee is nominal in two respects: it rests
on the paired t-interval holding at each look (the slow test ``test_search_false_positives.py`` and the
confirmation tests in ``test_search.py`` check it on do-nothing candidates, symmetric and heavy-tailed noise and
positively skewed noise), which fails for a step whose gains are small and frequent and whose losses are large and
rare; and
a later step is tested on the same confirmation seeds that accepted the earlier steps, with the plan accepted so
far taken as given. Profiles are separate families (each has its own ``alpha / 2``). A step's reported gain and
interval come from confirmation seeds, which no selection used.

**What the trials cannot see.** A step that harms a future (a shortfall it adds, a large loss) in a small share of
futures can still be accepted when the harmed futures are missing from, or too few in, the 64 to 96 accepting
trials. The chance that 64 trials hold no harmed future at all is 53% for a harm in 1% of futures, 27% at 2%, 3.7%
at 5% and 0.1% at 10% (with 96 trials: 38%, 14%, 0.7% and under 0.01%). Seeing one does not settle it either: in
simulation, steps whose gain is nothing on average but made of a small gain in most trials and a large loss in a
few are accepted by a profile's confirmation stage (6 tests) at rates of 4.4% with losses in 30% of trials, 19% at
10% and 61% at 3%, against 0 to 1.9% for do-nothing steps, normal and heavy-tailed noise. Raising the equity share
or paying a mortgage down can have that shape. No margin or family-specific rule is added for it; the plan check
(step 4) is the backstop on the evaluation trials.

Remedies
--------

When ``status_after`` is not ``on_track``, remedies are tried on top of the efficiency plan
(:func:`~life_model_gym.actions.steps.remedy_steps`): living spending cut by 5, 10, 15, 20 or 25%; each working adult retiring
1 to 5 years after their planned retirement; with two working adults, both together. For each such lever the
levels are searched on ``E`` (see "Ladders"), the most severe checked first. A level is **sufficient** when the
plan with it is ``on_track`` (the interval's upper end at most the tolerance); the lever's answer is its least
severe sufficient level, wrong with probability at most 5% (one end of the 90% interval).
Each lever's answer is an *option*; options are ranked by the profile's full :func:`~life_model_gym.reward.objective.utility`
(which values consumption and time not working), paired against the plan on ``E``, and the first is the chosen
remedy. When no single lever suffices, the combination of the ``i``-th spending cut with every working adult
working the ``i``-th number of years longer is walked the same way. When nothing on the grid suffices, the result
says so and reports the best level found (the smallest upper end of its interval). A level whose first half of
``E`` already has more shortfalls than a sufficient level may have stops there (it cannot pass), so a failing
level costs half the trials of a passing one.

Headroom
--------

When ``status_after`` is ``on_track``, headroom ladders are searched on ``E`` (see "Ladders"), the largest change
checked first (:func:`~life_model_gym.actions.steps.headroom_steps`): living spending 5, 10, 20, 30, 50, 75 and 100% higher, and,
separately for each working adult, retiring 1, 2, 3 or 5 years earlier (or now). The headroom is the largest level
within tolerance (0 when the smallest is not), reported with its shortfall share and interval and those of the
next level up, so the reader sees how sharp the limit is; it is beyond what holds with probability at most 5% per
ladder, and it can never claim a share below ``resolution``. A ladder the budget stops before any level settles
it has the value None (not evaluated), never 0; one the budget's ``headroom`` setting leaves out is listed in
``not_evaluated``.

Ladders
-------

A ladder's levels are ordered so that a level can hold only if every level before it does: more spending, less
work or a milder cut never runs short less often. :func:`bisect_levels` checks the far end first (headroom: the
largest change; a remedy: the most severe), then the near end, then halves the gap between the last level known
to hold and the first known not to, so a ladder of five levels costs one check when its far end settles it and at
most four otherwise (a linear walk from the near end costs up to five). Every level is checked on the same seeds
``E`` with its own test at the full level (the upper end of the 90% interval against the tolerance).

The error bound rests on monotonicity in each trial: a trial that runs short at a level also runs short at every
later level on the same seed (spending more, or stopping work sooner, in the same economy and with the same death
dates). Then the count of trials short can only grow along the ladder, so a level passes its test only if every
earlier level would, the answer is exactly the one the linear walk from the near end gives (a fixed-sequence
test), and it is wrong only when the first level that truly fails passes its test: probability at most 5%,
whatever the number of levels or checks. Without monotonicity in each trial (only in the share), a union bound over
the checks on the path gives at most 5% times their number. Every result counts the breaks it can see
(:attr:`LeverResult.violations`: a trial short at an earlier level checked but not at a later one on the same
seed); the sample in ``docs/oracle.md`` reports how often they occur. A level whose first half of ``E``
already has more shortfalls than a level within tolerance may have stops there (it cannot pass), so a failing
level costs half.

Budget
------

``max_trials`` caps the trials simulated for the household (every plan and seed; a cached trial counts once) and is
never exceeded. Each profile has its own allowance (``profile_allowance``): the reference and screening stages
may use ``max_trials - profiles * profile_allowance``, and profile ``i`` (in the order given) may use everything
not reserved for the profiles after it, so what screening or an earlier profile leaves unused passes on, and no
profile can leave a later one without its confirmation runs. Within a profile the plan stage keeps back what the
status of the plan needs. :attr:`SearchResult.budget_use` reports the trials each stage simulated: ``reference``,
``screening`` and, per profile, ``plan`` (re-scoring and confirmation), ``status``, ``remedies`` and ``headroom``.
:meth:`SearchBudget.for_dataset` is a cheaper budget for generating a dataset: the same evidence settings, the
spending headroom ladder only (the retirement ladders are listed as not evaluated), one promising candidate per
family and target and a smaller allowance.

Reading a result
----------------

Gains are in utility units, about years of the household's reference consumption (see
:mod:`life_model_gym.reward.objective`). For each profile the result gives the ``status_before`` and ``status_after``, the
``plan`` (efficiency steps in the order added, each with its marginal gain on ``B``), the ``next_step`` (the
proven step timed ``now`` with the largest marginal gain, or none), the ``future_steps`` (the other plan steps in
the order they take effect), the ``headroom`` or the ``remedies`` and a ``basis``:

* ``clear``: an efficiency step is proven, or every efficiency candidate was shown not to help;
* ``equivalent``: nothing was proven but something was not ruled out; the plan is the household as written;
* ``no_viable``: the household is ``failing`` even with the best remedy on the grid (or with the plan, when no
  remedy applies). The proven steps stay in ``plan``, but there is no ``next_step`` and no ``future_steps``.

Numbers are rounded when the result is made (utilities to 4 places, money to cents, shares to 4 places), so a result
is deterministic for a given input and seed whatever the number of workers (apart from its timing, which
``to_dict(timing=False)`` leaves out) and round-trips exactly through JSON.
"""

import hashlib
import json
import math
import statistics
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from life_model_gym.actions.compile import compile_plan, step_time
from life_model_gym.actions.steps import (
    BASE_VOCABULARY,
    ConflictingSteps,
    Lever,
    Plan,
    Step,
    applicable_steps,
    combined_remedy,
    efficiency_families,
    headroom_steps,
    in_vocabulary,
    is_efficiency,
    remedy_steps,
    spec_data,
    vocabulary_families,
)
from life_model_gym.reward.objective import (
    DEFAULT_PROFILE,
    PreferenceProfile,
    Reference,
    efficiency_utility,
    get_profile,
    reference_from_records,
    utility,
)
from life_model_gym.reward.stats import (
    Interval,
    max_passing_count,
    paired_interval,
    proportion_interval,
    welch_interval,
)
from life_model_gym.reward.trials import (
    HEIR_TAX_RATE,
    TrialRecord,
    prepare_trial_spec,
    run_jobs,
    split_seeds,
    trial_scenario,
)

from .limits import NO_LIMITS, HouseholdLimits

__all__ = [
    "BASES",
    "HEALTH",
    "Attempt",
    "CandidateScore",
    "Evidence",
    "Headroom",
    "LevelCheck",
    "LeverResult",
    "Outcomes",
    "PlanCheck",
    "PlanStep",
    "ProfileResult",
    "Remedies",
    "RemedyOption",
    "SearchBudget",
    "SearchHooks",
    "SearchResult",
    "SearchSeeds",
    "Status",
    "bisect_levels",
    "confirm_in_looks",
    "evaluation_seeds",
    "final_seeds",
    "format_result",
    "outcome_stats",
    "search_household",
    "search_seeds",
    "shortfall_status",
    "trim_plan",
    "walk_levels",
]

#: Version of the result: its format, and the engine and objective that made its numbers. Bumped when either
#: changes, so a stored result of another version holds other numbers for the same seeds.
RESULT_VERSION = 7
#: The basis values a profile's result can take.
BASES = ("clear", "equivalent", "no_viable")
#: The status values of a household or plan, best first.
HEALTH = ("on_track", "at_risk", "failing")
#: Screening statuses (``preference``: a given ``spend`` or ``retire`` candidate, which is not an efficiency step).
STATUSES = ("screened_in", "not_proven", "ruled_out", "no_effect", "not_scored", "invalid", "preference")

#: One-sided p-value below which a candidate not yet clearly ahead is promising enough for more screening trials.
PROMISING_P = 0.25
#: One-sided screening p-value below which a candidate is clearly ahead and needs no more screening trials.
CLEAR_P = 0.01
#: Trials for the reference and screening stages in the default budget (:meth:`SearchBudget.for_profiles`).
SHARED_TRIALS = 1000
#: Trials per profile in :meth:`SearchBudget.for_dataset`.
DATASET_ALLOWANCE = 600
#: The values of :attr:`SearchBudget.headroom`.
HEADROOM_SCOPES = ("all", "spending", "none")

_GAIN_DP = 4
_SHARE_DP = 4
_MONEY_DP = 2


def _r(value: float, dp: int) -> float:
    value = round(float(value), dp)
    return 0.0 if value == 0 else value


# --------------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchBudget:
    """How much the search may simulate and how strict its evidence rules are.

    Attributes:
        max_trials: Most trials simulated for the household (every plan and seed; a cached trial counts once).
        profile_allowance: Trials reserved for each profile's own stages (plan, status, remedies, headroom).
        screen_start: Trials per candidate at the first screening look.
        screen_max: Most screening trials per candidate (screening doubles from ``screen_start`` up to this);
            the household as written runs on all of them.
        confirm_trials: Confirmation trials per plan, on seeds disjoint from the screening seeds.
        evaluation_trials: Trials a status, a remedy level or a headroom level is measured on (the confirmation
            seeds and more, disjoint from the screening seeds).
        max_steps: Most steps in a plan.
        max_attempts: Most confirmation tests per profile (the Bonferroni divisor of the confirmation stage).
        alpha: Nominal error rate: the family-wise error of screening, and the two-sided level of a single
            uncorrected interval (``1 - alpha``).
        status_level: Two-sided level of the interval of a shortfall share (each end has error
            ``(1 - status_level) / 2``).
        screen_pilot: Trials of a pilot look before the first screening look (0: none). The pilot only stops
            candidates that are clearly worse or do nothing; it is not a screening look and screens nothing in.
        promising_per_target: Most candidates of one family and target, per profile, that double their screening
            trials (counting those already clearly ahead; 0: no limit).
        headroom: Which headroom ladders are measured: ``all``, ``spending`` (not the retirement ladders) or
            ``none``. A ladder left out is listed in :attr:`Headroom.not_evaluated`, never reported as zero.
        confirm_max: Most confirmation trials per test: a test looks at ``confirm_trials``, doubled, ... up to this
            many (the first ``evaluation_trials`` of them are the evaluation seeds).
    """

    max_trials: int = SHARED_TRIALS + 1000
    profile_allowance: int = 1000
    screen_start: int = 8
    screen_max: int = 32
    confirm_trials: int = 24
    evaluation_trials: int = 64
    max_steps: int = 4
    max_attempts: int = 6
    alpha: float = 0.05
    status_level: float = 0.90
    screen_pilot: int = 4
    promising_per_target: int = 2
    headroom: str = "all"
    confirm_max: int = 96

    def __post_init__(self):
        for name in (
            "max_trials",
            "profile_allowance",
            "screen_start",
            "screen_max",
            "confirm_trials",
            "evaluation_trials",
            "max_steps",
            "max_attempts",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.screen_start < 2 or self.confirm_trials < 2:
            raise ValueError("screen_start and confirm_trials must be at least 2 (an interval needs a spread)")
        if self.screen_max < self.screen_start:
            raise ValueError("screen_max must be at least screen_start")
        if self.evaluation_trials < self.confirm_trials:
            raise ValueError("evaluation_trials must be at least confirm_trials (the confirmation seeds are a part)")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not 0 < self.status_level < 1:
            raise ValueError("status_level must be in (0, 1)")
        for name in ("screen_pilot", "promising_per_target"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if self.screen_pilot and not 2 <= self.screen_pilot < self.screen_start:
            raise ValueError("screen_pilot must be 0 (no pilot) or from 2 to below screen_start")
        if (
            not isinstance(self.confirm_max, int)
            or isinstance(self.confirm_max, bool)
            or (self.confirm_max < max(self.confirm_trials, self.evaluation_trials))
        ):
            raise ValueError(f"confirm_max must be an integer of at least evaluation_trials, got {self.confirm_max!r}")
        if self.headroom not in HEADROOM_SCOPES:
            raise ValueError(f"headroom must be one of {HEADROOM_SCOPES}, got {self.headroom!r}")
        if self.profile_allowance < self.reserve:
            raise ValueError(
                f"profile_allowance must be at least {self.reserve} (each combined plan on the confirmation and "
                "screening seeds, and the plan's status on the evaluation seeds)"
            )
        if self.max_trials < self.shared_minimum + self.profile_allowance:
            raise ValueError(
                f"max_trials must be at least {self.shared_minimum + self.profile_allowance} (the household as "
                "written on the screening and evaluation seeds, and one profile's allowance)"
            )

    @property
    def reserve(self) -> int:
        """The least a profile's allowance must hold: each of up to ``max_steps`` combined plans on the
        confirmation seeds and re-scored on the screening seeds, and the plan on the rest of the evaluation
        seeds (its status)."""
        return (self.confirm_trials + self.screen_max) * self.max_steps + self.evaluation_trials - self.confirm_trials

    @property
    def confirm_looks(self) -> list[int]:
        """The confirmation looks: ``confirm_trials`` (when below ``evaluation_trials``; it can only stop a test for
        futility), then the accepting looks (:attr:`accept_looks`)."""
        early = [self.confirm_trials] if self.confirm_trials < self.evaluation_trials else []
        return early + self.accept_looks

    @property
    def accept_looks(self) -> list[int]:
        """The looks at which a step may be accepted: ``evaluation_trials`` (so the trials that accept a step are
        the trials that give the status with it), doubled, ..., ``confirm_max``."""
        return _look_sizes(self.evaluation_trials, self.confirm_max)

    @property
    def confirm_level(self) -> float:
        """Two-sided level of a confirmation interval at an accepting look: ``1 - alpha / (max_attempts * L)`` with
        ``L`` the number of accepting looks, so each has one-sided error ``alpha / (2 * max_attempts * L)`` and the
        profile's whole confirmation stage at most ``alpha / 2`` (see the module docstring, "Error control")."""
        return 1 - self.alpha / (self.max_attempts * len(self.accept_looks))

    @property
    def shared_minimum(self) -> int:
        """Trials the household as written needs before any candidate runs (screening and evaluation seeds)."""
        return self.screen_max + self.evaluation_trials

    @property
    def looks(self) -> int:
        """How many screening looks a candidate can take (``screen_start``, doubled, ..., ``screen_max``)."""
        return len(_look_sizes(self.screen_start, self.screen_max))

    def screening_cap(self, profiles: int) -> int:
        """Trials the reference and screening stages may use with ``profiles`` profiles."""
        return self.max_trials - profiles * self.profile_allowance

    def check_profiles(self, profiles: int) -> None:
        """Raise ``ValueError`` when the budget cannot serve ``profiles`` profiles."""
        if self.screening_cap(profiles) < self.shared_minimum:
            raise ValueError(
                f"max_trials={self.max_trials} cannot serve {profiles} profiles: it needs at least "
                f"{self.shared_minimum + profiles * self.profile_allowance} ({self.shared_minimum} for the household "
                f"as written and {self.profile_allowance} per profile); use SearchBudget.for_profiles({profiles})"
            )

    @classmethod
    def for_profiles(cls, profiles: int, **changes: Any) -> "SearchBudget":
        """The default budget for ``profiles`` profiles: :data:`SHARED_TRIALS` for the reference and screening
        and each profile's allowance (``changes`` override any field; ``max_trials`` follows the allowance)."""
        allowance = changes.get("profile_allowance", cls.profile_allowance)
        changes.setdefault("max_trials", SHARED_TRIALS + max(1, int(profiles)) * allowance)
        return cls(**changes)

    @classmethod
    def for_dataset(cls, profiles: int = 1, **changes: Any) -> "SearchBudget":
        """A cheaper budget for generating a dataset: the same evidence settings, with only the spending
        headroom ladder measured (the retirement ladders, the costliest part of a two-earner couple's search, are
        listed as not evaluated), only the best promising candidate of each family and target doubling its
        screening trials (the others could enter a plan only if it failed its confirmation), and a smaller
        allowance per profile."""
        changes.setdefault("headroom", "spending")
        changes.setdefault("promising_per_target", 1)
        changes.setdefault("profile_allowance", DATASET_ALLOWANCE)
        return cls.for_profiles(profiles, **changes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SearchBudget":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def _look_sizes(start: int, cap: int) -> list[int]:
    sizes = [start]
    while sizes[-1] < cap:
        sizes.append(min(sizes[-1] * 2, cap))
    return sizes


@dataclass(frozen=True)
class SearchHooks:
    """Test hooks: they change what is simulated, so a search run with them is not evidence about a household.

    Attributes:
        compiler: Replaces :func:`~life_model_gym.actions.compile.compile_plan` (``(spec, plan) -> spec data``).
        seed_for: Maps ``(plan token, trial seed)`` to the seed the plan's trial actually runs on.
        assume_paired: Treat every comparison as paired, without checking that the trials met the same draws.
    """

    compiler: Callable[[Any, Plan], dict] | None = None
    seed_for: Callable[[str, int], int] | None = None
    assume_paired: bool = False


# --------------------------------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Evidence:
    """A gain in utility units with its two-sided interval at ``level``, over ``trials`` trials per plan."""

    mean: float
    low: float
    high: float
    level: float
    trials: int
    paired: bool

    @classmethod
    def of(cls, interval: Interval) -> "Evidence":
        return cls(
            mean=_r(interval.mean, _GAIN_DP),
            low=_r(interval.low, _GAIN_DP),
            high=_r(interval.high, _GAIN_DP),
            level=_r(interval.level, 6),
            trials=int(interval.n),
            paired=bool(interval.paired),
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Evidence":
        return cls(**dict(data))


@dataclass(frozen=True)
class Status:
    """Where a plan stands: the share of its trials with any shortfall year and that share's exact interval,
    against a profile's tolerance (see the module docstring, "Status").

    Attributes:
        status: ``on_track``, ``at_risk`` or ``failing``.
        shortfall_share: Share of the trials with at least one shortfall year.
        low, high: The share's two-sided interval at ``level``.
        trials: Trials the share is measured on.
        level: The interval's level.
        tolerance: The profile's ``shortfall_tolerance``.
        failing_share: The profile's ``failing_share``.
        resolution: The smallest share these trials can show (the upper end with no shortfall at all); a
            tolerance below it cannot be shown.
    """

    status: str
    shortfall_share: float
    low: float
    high: float
    trials: int
    level: float
    tolerance: float
    failing_share: float
    resolution: float

    @property
    def within(self) -> bool:
        """Whether the trials show the share within the tolerance (``on_track``)."""
        return self.status == "on_track"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Status":
        return cls(**dict(data))


def shortfall_status(k: int, n: int, profile: PreferenceProfile, level: float = 0.90) -> Status:
    """The :class:`Status` of ``k`` trials with a shortfall out of ``n`` under ``profile``."""
    interval = proportion_interval(k, n, level)
    if n > 0 and interval.high <= profile.shortfall_tolerance:
        status = "on_track"
    elif n > 0 and interval.low >= profile.failing_share:
        status = "failing"
    else:
        status = "at_risk"
    return Status(
        status=status,
        shortfall_share=_r(interval.share, _SHARE_DP),
        low=_r(interval.low, _SHARE_DP),
        high=_r(interval.high, _SHARE_DP),
        trials=int(n),
        level=_r(level, 6),
        tolerance=_r(profile.shortfall_tolerance, 6),
        failing_share=_r(profile.failing_share, 6),
        resolution=_r(proportion_interval(0, n, level).high if n else 1.0, _SHARE_DP),
    )


@dataclass(frozen=True)
class Outcomes:
    """What a plan's trials look like, in readable terms.

    Attributes:
        trials: Trials summarized.
        shortfall_share: Share of trials with at least one shortfall year.
        terminal_p10, terminal_p50, terminal_p90: Percentiles of terminal net worth after an heir's tax on
            tax-deferred money (start-year money).
        consumption_ratio: Median over the trials of each trial's median yearly consumption (the objective's,
            :func:`~life_model_gym.reward.objective.consumption_of`; full-year rate) relative to the reference consumption ``R``.
    """

    trials: int
    shortfall_share: float
    terminal_p10: float
    terminal_p50: float
    terminal_p90: float
    consumption_ratio: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Outcomes":
        return cls(**dict(data))


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (``q`` in 0..100)."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q / 100.0
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def outcome_stats(records: Sequence[TrialRecord], reference: Reference) -> Outcomes:
    """:class:`Outcomes` of ``records``, consumption measured against ``reference.consumption``."""
    from life_model_gym.reward.objective import _year_fractions, consumption_of

    wealth = [float(r.terminal_net_worth_after_tax) for r in records]
    ratios = []
    for r in records:
        yearly = [float(c) / share / reference.consumption for c, share in zip(consumption_of(r), _year_fractions(r))]
        ratios.append(statistics.median(yearly) if yearly else 0.0)
    return Outcomes(
        trials=len(records),
        shortfall_share=_r(sum(1 for r in records if r.shortfall_years) / len(records), _SHARE_DP) if records else 0.0,
        terminal_p10=_r(_percentile(wealth, 10), _MONEY_DP),
        terminal_p50=_r(_percentile(wealth, 50), _MONEY_DP),
        terminal_p90=_r(_percentile(wealth, 90), _MONEY_DP),
        consumption_ratio=_r(statistics.median(ratios), _SHARE_DP) if ratios else 0.0,
    )


@dataclass(frozen=True)
class ProfileGain:
    """A candidate's screening gain over the household as written under one profile, and its status."""

    status: str
    evidence: Evidence | None

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "evidence": None if self.evidence is None else asdict(self.evidence)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProfileGain":
        evidence = data.get("evidence")
        return cls(status=data["status"], evidence=None if evidence is None else Evidence.from_dict(evidence))


@dataclass(frozen=True)
class CandidateScore:
    """One scored candidate step: its screening trials, outcomes and gain under each profile."""

    step: str
    family: str
    trials: int
    paired: bool
    outcomes: Outcomes | None
    gains: dict[str, ProfileGain]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "family": self.family,
            "trials": self.trials,
            "paired": self.paired,
            "outcomes": None if self.outcomes is None else asdict(self.outcomes),
            "gains": {name: gain.to_dict() for name, gain in self.gains.items()},
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CandidateScore":
        return cls(
            step=data["step"],
            family=data["family"],
            trials=int(data["trials"]),
            paired=bool(data["paired"]),
            outcomes=None if data.get("outcomes") is None else Outcomes.from_dict(data["outcomes"]),
            gains={name: ProfileGain.from_dict(g) for name, g in data["gains"].items()},
            error=data.get("error"),
        )


@dataclass(frozen=True)
class PlanStep:
    """A proven step of a plan: when it takes effect and its marginal gain on the confirmation seeds."""

    step: str
    year: int
    month: int
    evidence: Evidence

    @property
    def now(self) -> bool:
        return Step.parse(self.step).timing.kind == "now"

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "year": self.year, "month": self.month, "evidence": asdict(self.evidence)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlanStep":
        return cls(data["step"], int(data["year"]), int(data["month"]), Evidence.from_dict(data["evidence"]))


@dataclass(frozen=True)
class Attempt:
    """One try at adding a step to a profile's plan: the plan tried and what happened.

    ``result`` is ``accepted``, ``not_confirmed`` (the confirmation interval was not above zero),
    ``not_better_combined`` (on the screening seeds the combined plan did not beat the current one),
    ``conflict`` (the step sets something the plan already sets), ``invalid`` (the combined plan does not
    compile or validate), ``budget`` (the trials it needed would pass the budget) or ``dropped_by_plan_check``
    (accepted, then removed because the whole plan did not gain over the household as written on the evaluation
    trials; the evidence is the plan's gain up to and including the step).
    """

    step: str
    plan: str
    result: str
    evidence: Evidence | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "plan": self.plan,
            "result": self.result,
            "evidence": None if self.evidence is None else asdict(self.evidence),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Attempt":
        evidence = data.get("evidence")
        return cls(
            data["step"], data["plan"], data["result"], None if evidence is None else Evidence.from_dict(evidence)
        )


@dataclass(frozen=True)
class LevelCheck:
    """One level of a remedy or headroom ladder, checked on the evaluation seeds.

    Attributes:
        value: The level (spending: percent change, negative for a cut; retirement: years later, negative for
            earlier).
        steps: The step tokens the level adds to the plan.
        plan: The token of the plan checked (the efficiency plan and the level's steps).
        status: Its :class:`Status` (``on_track``: within tolerance). None when it could not be run.
        error: Why it could not be run (it does not compile or validate), else None.
    """

    value: float
    steps: tuple[str, ...]
    plan: str
    status: Status | None
    error: str | None = None

    @property
    def within(self) -> bool:
        return self.status is not None and self.status.within

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "steps": list(self.steps),
            "plan": self.plan,
            "status": None if self.status is None else asdict(self.status),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LevelCheck":
        status = data.get("status")
        return cls(
            value=float(data["value"]),
            steps=tuple(data["steps"]),
            plan=data["plan"],
            status=None if status is None else Status.from_dict(status),
            error=data.get("error"),
        )


@dataclass(frozen=True)
class LeverResult:
    """A ladder walked for a remedy or for headroom.

    Attributes:
        lever: ``spending``, ``retirement`` or ``combined``.
        target: ``hh``, a person id, or ``+``-joined ids of what moves together.
        unit: ``pct`` or ``years``.
        planned_age: The person's planned retirement age (a one-person retirement ladder), else None.
        tried: The levels checked, in the order checked.
        value: Headroom: the largest level within tolerance (0 when none was; None when the budget stopped the
            ladder before any level settled it: not evaluated). A remedy: the least severe sufficient level, or
            None when none was (or, with ``complete`` False, none was shown before the budget ran out).
        complete: False when the budget stopped the search before its answer was settled.
        order: Every level's value in ladder order (headroom: smallest change first; a remedy: most severe
            first); a level holds only if every level before it does.
        violations: Trials that ran short at a level earlier in ``order`` but not at a later one checked on the same
            seed (a break of the monotonicity the search relies on; see the module docstring, "Ladders").
    """

    lever: str
    target: str
    unit: str
    planned_age: float | None
    tried: tuple[LevelCheck, ...]
    value: float | None
    complete: bool = True
    order: tuple[float, ...] = ()
    violations: int = 0

    @property
    def at(self) -> LevelCheck | None:
        """The check at :attr:`value` (None when the value is no change, or no level was within tolerance)."""
        return next((c for c in self.tried if c.within and c.value == self.value), None)

    @property
    def beyond(self) -> LevelCheck | None:
        """The level that bounds the answer (the next level up for headroom, the next milder one for a remedy),
        or None when every level checked was within tolerance."""
        failing = [c for c in self.tried if not c.within]
        if not failing:
            return None
        if self.order:
            return min(failing, key=lambda c: self.order.index(c.value) if c.value in self.order else len(self.order))
        return failing[-1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "lever": self.lever,
            "target": self.target,
            "unit": self.unit,
            "planned_age": self.planned_age,
            "tried": [c.to_dict() for c in self.tried],
            "value": self.value,
            "complete": self.complete,
            "order": list(self.order),
            "violations": self.violations,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LeverResult":
        planned = data.get("planned_age")
        value = data.get("value")
        return cls(
            lever=data["lever"],
            target=data["target"],
            unit=data["unit"],
            planned_age=None if planned is None else float(planned),
            tried=tuple(LevelCheck.from_dict(c) for c in data["tried"]),
            value=None if value is None else float(value),
            complete=bool(data.get("complete", True)),
            order=tuple(float(v) for v in data.get("order", ())),
            violations=int(data.get("violations", 0)),
        )


@dataclass(frozen=True)
class Headroom:
    """How far a household on track could go and stay within its tolerance (see the module docstring).

    Attributes:
        trials: Evaluation trials per level.
        resolution: The smallest shortfall share those trials can show.
        spending: The spending ladder (None without living spending, or not evaluated).
        retirement: One ladder per working adult (those evaluated).
        not_evaluated: The ladders the budget's ``headroom`` setting left out (``spending``,
            ``retirement:<person id>``): not measured, which is not the same as no headroom.
    """

    trials: int
    resolution: float
    spending: LeverResult | None
    retirement: tuple[LeverResult, ...]
    not_evaluated: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "resolution": self.resolution,
            "spending": None if self.spending is None else self.spending.to_dict(),
            "retirement": [r.to_dict() for r in self.retirement],
            "not_evaluated": list(self.not_evaluated),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Headroom":
        spending = data.get("spending")
        return cls(
            trials=int(data["trials"]),
            resolution=float(data["resolution"]),
            spending=None if spending is None else LeverResult.from_dict(spending),
            retirement=tuple(LeverResult.from_dict(r) for r in data["retirement"]),
            not_evaluated=tuple(data.get("not_evaluated", ())),
        )


@dataclass(frozen=True)
class RemedyOption:
    """A lever's least severe sufficient level (or the best level found when none suffices).

    Attributes:
        lever, target, unit, value: As in :class:`LeverResult`.
        steps: The step tokens of the change.
        plan: The token of the efficiency plan with the change.
        status: The plan's :class:`Status` with the change.
        gain: The profile's full utility of the change over the efficiency plan, paired on the evaluation seeds
            (how the profile ranks the options).
    """

    lever: str
    target: str
    unit: str
    value: float
    steps: tuple[str, ...]
    plan: str
    status: Status
    gain: Evidence | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lever": self.lever,
            "target": self.target,
            "unit": self.unit,
            "value": self.value,
            "steps": list(self.steps),
            "plan": self.plan,
            "status": asdict(self.status),
            "gain": None if self.gain is None else asdict(self.gain),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RemedyOption":
        gain = data.get("gain")
        return cls(
            lever=data["lever"],
            target=data["target"],
            unit=data["unit"],
            value=float(data["value"]),
            steps=tuple(data["steps"]),
            plan=data["plan"],
            status=Status.from_dict(data["status"]),
            gain=None if gain is None else Evidence.from_dict(gain),
        )


@dataclass(frozen=True)
class Remedies:
    """What it takes to bring a household that is not on track within its tolerance.

    Attributes:
        levers: Every ladder walked (single levers, then the combination when no single lever sufficed).
        options: Each lever's least severe sufficient level, best for the profile first.
        sufficient: Whether any level on the grid brought the household within tolerance.
        chosen: The recommended remedy (the first option), or None.
        best: The chosen remedy, or when none suffices the level with the smallest upper end of its interval.
        status: The plan's status with ``best`` (with the efficiency plan alone when nothing could be tried).
        complete: False when the budget stopped some walk.
        not_worth_it: True when the chosen remedy's gain under the profile's full utility has an interval entirely
            below zero: reaching the tolerance costs the profile more (in spending or time not working) than the
            reduced risk of running short is worth to it. The remedy is still the smallest that suffices.
    """

    levers: tuple[LeverResult, ...]
    options: tuple[RemedyOption, ...]
    sufficient: bool
    chosen: RemedyOption | None
    best: RemedyOption | None
    status: Status
    complete: bool = True
    not_worth_it: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "not_worth_it": self.not_worth_it,
            "levers": [lever.to_dict() for lever in self.levers],
            "options": [o.to_dict() for o in self.options],
            "sufficient": self.sufficient,
            "chosen": None if self.chosen is None else self.chosen.to_dict(),
            "best": None if self.best is None else self.best.to_dict(),
            "status": asdict(self.status),
            "complete": self.complete,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Remedies":
        chosen, best = data.get("chosen"), data.get("best")
        return cls(
            levers=tuple(LeverResult.from_dict(lever) for lever in data["levers"]),
            options=tuple(RemedyOption.from_dict(o) for o in data["options"]),
            sufficient=bool(data["sufficient"]),
            chosen=None if chosen is None else RemedyOption.from_dict(chosen),
            best=None if best is None else RemedyOption.from_dict(best),
            status=Status.from_dict(data["status"]),
            complete=bool(data.get("complete", True)),
            not_worth_it=bool(data.get("not_worth_it", False)),
        )


@dataclass(frozen=True)
class PlanCheck:
    """The whole plan against the household as written on the evaluation trials (the trials that accept every step
    and give the status), from trials already run.

    Attributes:
        evidence: The paired efficiency-utility gain of the plan as it stands over the household as written (plain
            two-sided ``1 - alpha`` interval); of the plan as assembled when every step was dropped.
        adds_shortfall: Evaluation trials with a shortfall with the plan and none as written.
        removes_shortfall: Evaluation trials with a shortfall as written and none with the plan.
        dropped: Steps removed from the end of the plan because the whole plan's mean gain was not positive (the
            check never accepts anything).
    """

    evidence: Evidence | None
    adds_shortfall: int
    removes_shortfall: int
    dropped: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence": None if self.evidence is None else asdict(self.evidence),
            "adds_shortfall": self.adds_shortfall,
            "removes_shortfall": self.removes_shortfall,
            "dropped": list(self.dropped),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlanCheck":
        evidence = data.get("evidence")
        return cls(
            evidence=None if evidence is None else Evidence.from_dict(evidence),
            adds_shortfall=int(data["adds_shortfall"]),
            removes_shortfall=int(data["removes_shortfall"]),
            dropped=tuple(data.get("dropped", ())),
        )


def trim_plan(steps: Sequence[Any], gain_of: Callable[[int], float]) -> tuple[list[Any], list[Any]]:
    """Drop steps from the end of a plan until ``gain_of(k)`` (the mean gain of its first ``k`` steps over the
    household as written) is positive, or none is left: ``(kept, dropped)``. An empty plan is kept as is."""
    kept = list(steps)
    dropped: list[Any] = []
    while kept and not gain_of(len(kept)) > 0:
        dropped.insert(0, kept.pop())
    return kept, dropped


@dataclass(frozen=True)
class ProfileResult:
    """The search's answer under one profile (see the module docstring, "Reading a result")."""

    profile: PreferenceProfile
    basis: str
    plan: tuple[PlanStep, ...]
    next_step: str | None
    future_steps: tuple[str, ...]
    outcomes: Outcomes
    shortfall_share: float
    attempts: tuple[Attempt, ...]
    status_before: Status | None = None
    status_after: Status | None = None
    headroom: Headroom | None = None
    remedies: Remedies | None = None
    plan_check: PlanCheck | None = None

    @property
    def plan_token(self) -> str:
        return Plan.of(*(s.step for s in self.plan)).token()

    @property
    def final_status(self) -> Status | None:
        """The status with the plan and, when one was needed, the best remedy."""
        return self.remedies.status if self.remedies is not None else self.status_after

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile.to_dict(),
            "basis": self.basis,
            "plan": [s.to_dict() for s in self.plan],
            "plan_token": self.plan_token,
            "next_step": self.next_step,
            "future_steps": list(self.future_steps),
            "outcomes": asdict(self.outcomes),
            "shortfall_share": self.shortfall_share,
            "attempts": [a.to_dict() for a in self.attempts],
            "status_before": None if self.status_before is None else asdict(self.status_before),
            "status_after": None if self.status_after is None else asdict(self.status_after),
            "headroom": None if self.headroom is None else self.headroom.to_dict(),
            "remedies": None if self.remedies is None else self.remedies.to_dict(),
            "plan_check": None if self.plan_check is None else self.plan_check.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProfileResult":
        before, after = data.get("status_before"), data.get("status_after")
        headroom, remedies = data.get("headroom"), data.get("remedies")
        return cls(
            profile=PreferenceProfile.from_dict(data["profile"]),
            basis=data["basis"],
            plan=tuple(PlanStep.from_dict(s) for s in data["plan"]),
            next_step=data.get("next_step"),
            future_steps=tuple(data["future_steps"]),
            outcomes=Outcomes.from_dict(data["outcomes"]),
            shortfall_share=float(data["shortfall_share"]),
            attempts=tuple(Attempt.from_dict(a) for a in data["attempts"]),
            status_before=None if before is None else Status.from_dict(before),
            status_after=None if after is None else Status.from_dict(after),
            headroom=None if headroom is None else Headroom.from_dict(headroom),
            remedies=None if remedies is None else Remedies.from_dict(remedies),
            plan_check=None if data.get("plan_check") is None else PlanCheck.from_dict(data["plan_check"]),
        )


@dataclass(frozen=True)
class SearchResult:
    """Everything one household's search found and scored (see the module docstring, "Reading a result").

    ``budget_use`` holds the trials each stage simulated: ``{"reference": n, "screening": n, "profiles": {name:
    {"plan": n, "status": n, "remedies": n, "headroom": n}}}``. ``budget_stopped`` says, in the same shape, whether
    the budget stopped each stage before it finished: ``{"screening": bool, "profiles": {name: {"plan": bool,
    "status": bool, "remedies": bool, "headroom": bool}}}`` (False for a stage that did not run). Screening is
    stopped when a candidate's look did not fit; a plan when a step's trials did not fit; remedies or headroom when
    a ladder was cut short (:attr:`LeverResult.complete`). A headroom ladder that the budget's ``headroom`` setting
    leaves out is not a stop: it is listed in :attr:`Headroom.not_evaluated`. Empty in a result made before the
    field existed.
    """

    household: dict[str, Any]
    root_seed: int
    scenario: str | None
    budget: SearchBudget
    reference: Reference
    baseline: Outcomes
    candidates: tuple[CandidateScore, ...]
    profiles: dict[str, ProfileResult]
    trials: int
    budget_exhausted: bool
    budget_use: dict[str, Any] = field(default_factory=dict)
    budget_stopped: dict[str, Any] = field(default_factory=dict)
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0
    workers: int = 1
    hooks: bool = False
    version: int = RESULT_VERSION
    #: The vocabulary the candidates came from (:data:`life_model_gym.actions.steps.VOCABULARIES`). Written to :meth:`to_dict`
    #: only when it is not ``base``, so a base result reads exactly as before the field existed.
    vocabulary: str = BASE_VOCABULARY
    #: What the household ruled out; written to :meth:`to_dict` only when it ruled something out.
    limits: HouseholdLimits = NO_LIMITS
    #: Whether :data:`ADD_ONS` were tried on top of the plan; written to :meth:`to_dict` only when they were.
    add_ons: bool = False
    #: The household as written on the evaluation seeds, one :class:`~life_model_gym.reward.trials.TrialRecord` per seed in
    #: order, for a caller in the same process (an adviser reading shortfall years, deaths and work stops without
    #: simulating again). Left out of :meth:`to_dict` unless asked for, and of comparisons.
    evaluation_records: tuple[TrialRecord, ...] = field(default=(), compare=False, repr=False)

    def to_dict(self, *, timing: bool = True, records: bool = False) -> dict[str, Any]:
        """Plain JSON-ready data; ``timing=False`` leaves out the wall time, the CPU time and the worker count (the
        only parts that depend on the machine and the number of workers); ``records=True`` adds
        :attr:`evaluation_records`."""
        out = {
            "version": self.version,
            "household": dict(self.household),
            "root_seed": self.root_seed,
            "scenario": self.scenario,
            "budget": self.budget.to_dict(),
            "hooks": self.hooks,
            "reference": self.reference.to_dict(),
            "baseline": asdict(self.baseline),
            "candidates": [c.to_dict() for c in self.candidates],
            "profiles": {name: p.to_dict() for name, p in self.profiles.items()},
            "trials": self.trials,
            "budget_exhausted": self.budget_exhausted,
            "budget_use": json.loads(json.dumps(self.budget_use)),
            "budget_stopped": json.loads(json.dumps(self.budget_stopped)),
        }
        if self.vocabulary != BASE_VOCABULARY:
            out["vocabulary"] = self.vocabulary
        if self.limits:
            out["limits"] = self.limits.to_dict()
        if self.add_ons:
            out["add_ons"] = True
        if records:
            out["evaluation_records"] = [r.to_dict() for r in self.evaluation_records]
        if timing:
            out["wall_seconds"] = self.wall_seconds
            out["cpu_seconds"] = self.cpu_seconds
            out["workers"] = self.workers
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SearchResult":
        return cls(
            household=dict(data["household"]),
            root_seed=int(data["root_seed"]),
            scenario=data.get("scenario"),
            budget=SearchBudget.from_dict(data["budget"]),
            reference=Reference.from_dict(data["reference"]),
            baseline=Outcomes.from_dict(data["baseline"]),
            candidates=tuple(CandidateScore.from_dict(c) for c in data["candidates"]),
            profiles={name: ProfileResult.from_dict(p) for name, p in data["profiles"].items()},
            trials=int(data["trials"]),
            budget_exhausted=bool(data["budget_exhausted"]),
            budget_use=json.loads(json.dumps(data.get("budget_use", {}))),
            budget_stopped=json.loads(json.dumps(data.get("budget_stopped", {}))),
            wall_seconds=float(data.get("wall_seconds", 0.0)),
            cpu_seconds=float(data.get("cpu_seconds", 0.0)),
            workers=int(data.get("workers", 1)),
            hooks=bool(data.get("hooks", False)),
            version=int(data.get("version", RESULT_VERSION)),
            vocabulary=str(data.get("vocabulary", BASE_VOCABULARY)),
            limits=HouseholdLimits.from_dict(data.get("limits")),
            add_ons=bool(data.get("add_ons", False)),
            evaluation_records=tuple(TrialRecord.from_dict(r) for r in data.get("evaluation_records", ())),
        )

    def to_json(self, *, timing: bool = True, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(timing=timing), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "SearchResult":
        return cls.from_dict(json.loads(text))

    def candidate(self, step: str) -> CandidateScore:
        for c in self.candidates:
            if c.step == step:
                return c
        raise KeyError(step)


# --------------------------------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------------------------------


class _BudgetExceeded(Exception):
    pass


def _cpu_seconds() -> float:
    """CPU seconds used by this process and its finished child processes (a closed pool's workers)."""
    try:
        import resource
    except ImportError:  # not on every platform
        return time.process_time()
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def _digest(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:20]


@dataclass(frozen=True)
class SearchSeeds:
    """The trial seeds of a search (see the module docstring, "Seeds").

    Attributes:
        screening: ``A``, the screening seeds.
        evaluation: ``E``, the seeds every status, remedy level and headroom level is measured on; also the first
            seeds of ``confirmation``.
        confirmation: The confirmation seeds, ``E`` and then more, up to ``confirm_max``.
    """

    screening: tuple[int, ...]
    evaluation: tuple[int, ...]
    confirmation: tuple[int, ...]


def search_seeds(root_seed: int, budget: "SearchBudget | None" = None) -> SearchSeeds:
    """The seeds :func:`search_household` uses for ``root_seed`` and ``budget`` (default :class:`SearchBudget`)."""
    budget = budget or SearchBudget()
    screen, confirm, extra, more = split_seeds(
        root_seed,
        budget.screen_max,
        budget.confirm_trials,
        budget.evaluation_trials - budget.confirm_trials,
        max(0, budget.confirm_max - budget.evaluation_trials),
    )
    evaluation = tuple(confirm + extra)
    return SearchSeeds(tuple(screen), evaluation, tuple((confirm + extra + more)[: budget.confirm_max]))


def evaluation_seeds(root_seed: int, budget: "SearchBudget | None" = None) -> tuple[int, ...]:
    """The evaluation seeds ``E`` of :func:`search_seeds`."""
    return search_seeds(root_seed, budget).evaluation


def final_seeds(root_seed: int, budget: "SearchBudget | None", n: int) -> tuple[int, ...]:
    """``n`` seeds of the same stream after every seed :func:`search_seeds` may use, so no search and no stage that
    runs on its seeds has seen them (:mod:`life_model_gym.baselines.adviser.final_check`)."""
    budget = budget or SearchBudget()
    used = budget.screen_max + max(budget.evaluation_trials, budget.confirm_max)
    return tuple(split_seeds(root_seed, used, int(n))[1])


class PlanNotRunnable(Exception):
    """A compiled plan whose spec does not validate (the message names the validation error)."""


def _prepare(args: tuple[Any, str | None]) -> tuple[Any, str | None]:
    """Process-pool worker: ``(prepared spec, None)`` or ``(None, the validation error as text)``."""
    data, scenario = args
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return prepare_trial_spec(data, scenario=scenario), None
    except Exception as error:  # noqa: BLE001 - reported per plan
        return None, f"{type(error).__name__}: {error}"


class _Engine:
    """Compiles plans, runs and caches their trials within the budget, and computes cached utilities."""

    def __init__(
        self,
        spec,
        *,
        scenario,
        budget,
        executor,
        workers,
        hooks,
        heir_tax_rate,
        vocabulary=BASE_VOCABULARY,
        limits=NO_LIMITS,
        add_ons=False,
    ):
        self.spec = spec
        self.add_ons = add_ons
        self.limits = limits
        self.vocabulary = vocabulary
        self.scenario = scenario
        self.budget = budget
        self.executor = executor
        self.workers = workers
        self.hooks = hooks or SearchHooks()
        self.heir_tax_rate = heir_tax_rate
        self.compiler = self.hooks.compiler or compile_plan
        self.plans: dict[str, tuple[str, Any]] = {}  # token -> (spec digest, prepared spec)
        self.prepared: dict[str, Any] = {}  # spec digest -> prepared spec
        self.records: dict[tuple[str, int], TrialRecord] = {}  # (spec digest, actual seed) -> record
        self.errors: dict[str, Exception] = {}  # token -> why it cannot be run
        self.failed: dict[str, Exception] = {}  # spec digest -> why it failed to validate
        self.used = 0
        self.by_stage: dict[tuple[str, ...], int] = {}
        self.utility_cache: dict[tuple[str, int, str, bool], float] = {}

    def compile(self, plan: Plan) -> str:
        """The plan's spec digest (compiling and validating it once); raises on a plan that cannot be run."""
        error = self.compile_many([plan])[plan.token()]
        if error is not None:
            raise error
        return self.plans[plan.token()][0]

    def compile_many(self, plans: Sequence[Plan]) -> dict[str, Exception | None]:
        """Compile and validate several plans (the validation in the pool when there is one): ``{token: None}``
        for a plan that can be run, else the exception that stopped it."""
        out: dict[str, Exception | None] = {}
        fresh: dict[str, Any] = {}  # spec digest -> compiled data, to prepare
        pending: dict[str, str] = {}  # token -> spec digest
        for plan in plans:
            token = plan.token()
            if token in self.plans:
                out[token] = None
                continue
            if token in self.errors:
                out[token] = self.errors[token]
                continue
            try:
                data = self.compiler(self.spec, plan)
            except Exception as error:  # noqa: BLE001 - reported per plan
                self.errors[token] = out[token] = error
                continue
            digest = _digest(data)
            pending[token] = digest
            if digest not in self.prepared and digest not in self.failed:
                fresh.setdefault(digest, data)
        if fresh:
            digests = list(fresh)
            args = [(fresh[d], self.scenario) for d in digests]
            prepared = map(_prepare, args) if self.executor is None else self.executor.map(_prepare, args)
            for digest, (spec, error) in zip(digests, prepared):
                if error is None:
                    self.prepared[digest] = spec
                else:
                    self.failed[digest] = PlanNotRunnable(error)
        for token, digest in pending.items():
            if digest in self.prepared:
                self.plans[token] = (digest, self.prepared[digest])
                out[token] = None
            else:
                self.errors[token] = out[token] = self.failed[digest]
        return out

    def _actual(self, token: str, seed: int) -> int:
        return int(self.hooks.seed_for(token, seed)) if self.hooks.seed_for else int(seed)

    def missing(self, requests: Iterable[tuple[str, Sequence[int]]]) -> dict[str, set[int]]:
        out: dict[str, set[int]] = {}
        for token, seeds in requests:
            digest = self.plans[token][0]
            for seed in seeds:
                actual = self._actual(token, seed)
                if (digest, actual) not in self.records:
                    out.setdefault(digest, set()).add(actual)
        return out

    def cost(self, requests: Iterable[tuple[str, Sequence[int]]]) -> int:
        return sum(len(s) for s in self.missing(requests).values())

    def has(self, token: str, seeds: Sequence[int]) -> bool:
        return token in self.plans and not self.cost([(token, seeds)])

    def run(self, requests: Sequence[tuple[str, Sequence[int]]], *, stage: tuple[str, ...], cap: int) -> None:
        """Simulate every missing trial of ``requests`` (``(token, seeds)``), counted against ``stage``; raises
        :class:`_BudgetExceeded` without simulating anything when the trials used would pass ``cap`` (or the
        household's budget)."""
        missing = self.missing(requests)
        needed = sum(len(s) for s in missing.values())
        if self.used + needed > min(cap, self.budget.max_trials):
            raise _BudgetExceeded
        if not needed:
            return
        jobs = {digest: (self.prepared[digest], sorted(seeds)) for digest, seeds in sorted(missing.items())}
        out = run_jobs(
            jobs, workers=self.workers, executor=self.executor, heir_tax_rate=self.heir_tax_rate, checks="off"
        )
        for digest, records in out.items():
            for record in records:
                self.records[(digest, record.seed)] = record
        self.used += needed
        self.by_stage[stage] = self.by_stage.get(stage, 0) + needed

    def get(self, token: str, seeds: Sequence[int]) -> list[TrialRecord]:
        digest = self.plans[token][0]
        return [self.records[(digest, self._actual(token, s))] for s in seeds]

    def utilities(
        self, token: str, seeds: Sequence[int], profile: PreferenceProfile, reference: Reference, efficiency: bool
    ) -> list[float]:
        digest = self.plans[token][0]
        score = efficiency_utility if efficiency else utility
        out = []
        for seed in seeds:
            actual = self._actual(token, seed)
            key = (digest, actual, profile.name, efficiency)
            if key not in self.utility_cache:
                self.utility_cache[key] = score(self.records[(digest, actual)], profile, reference)
            out.append(self.utility_cache[key])
        return out

    def paired(self, token: str, other: str, seeds: Sequence[int]) -> bool:
        if self.hooks.assume_paired:
            return True
        return all(
            a.economy_digest == b.economy_digest and a.deaths == b.deaths
            for a, b in zip(self.get(token, seeds), self.get(other, seeds))
        )

    def compare(
        self, token, other, seeds, profile, reference, level, *, efficiency: bool = True
    ) -> tuple[Interval, list[float]]:
        """The gain of ``token`` over ``other`` on ``seeds``: paired when their trials met the same draws, else
        Welch's interval. Also the per-trial differences (empty when unpaired)."""
        mine = self.utilities(token, seeds, profile, reference, efficiency)
        theirs = self.utilities(other, seeds, profile, reference, efficiency)
        if self.paired(token, other, seeds):
            diffs = [a - b for a, b in zip(mine, theirs)]
            return paired_interval(diffs, level), diffs
        return welch_interval(mine, theirs, level), []

    def shortfalls(self, token: str, seeds: Sequence[int]) -> int:
        return sum(1 for r in self.get(token, seeds) if r.shortfall_years)


# --------------------------------------------------------------------------------------------------
# Ladders
# --------------------------------------------------------------------------------------------------


def walk_levels(levels: Sequence[Any], check: Callable[[Any], bool]) -> tuple[list[bool], int | None]:
    """Check ``levels`` in order until the first that fails: ``(results, index of the last level that held)``
    (None when the first failed). With levels ordered so that a later one can hold only if the earlier ones do
    (a fixed sequence), the last level that held is wrong only when the first wrong level checked passed its
    test, so the walk's error is that of one test, whatever the number of levels."""
    results: list[bool] = []
    last = None
    for index, level in enumerate(levels):
        ok = bool(check(level))
        results.append(ok)
        if not ok:
            break
        last = index
    return results, last


def bisect_levels(
    levels: Sequence[Any], check: Callable[[Any], bool], *, first: str = "end"
) -> tuple[list[tuple[int, bool]], int | None]:
    """The last level of a ladder that holds, where a level holds only if every level before it does:
    ``([(index, held), ...] in the order checked, index of the last level that held)`` (None when the first does
    not hold). The end (``first="end"``) or the start (``first="start"``) of the ladder is checked first, then the
    other, then the gap is halved; every level checked lies between the last one known to hold and the first known
    not to, so at most ``2 + ceil(log2(len(levels)))`` levels are checked, and with counts that only grow along the
    ladder the answer is the one :func:`walk_levels` gives."""
    tested: list[tuple[int, bool]] = []
    n = len(levels)
    lo, hi = -1, n

    def probe(index: int) -> None:
        nonlocal lo, hi
        ok = bool(check(levels[index]))
        tested.append((index, ok))
        if ok:
            lo = index
        else:
            hi = index

    if n:
        for index in (n - 1, 0) if first == "end" else (0, n - 1):
            if lo < index < hi:
                probe(index)
        while hi - lo > 1:
            probe((lo + hi) // 2)
    return tested, (lo if lo >= 0 else None)


class _Evaluator:
    """Checks plans' shortfall shares on the evaluation seeds for one profile, within its budget."""

    def __init__(self, engine: _Engine, profile: PreferenceProfile, seeds: Sequence[int], budget: SearchBudget):
        self.engine = engine
        self.profile = profile
        self.seeds = list(seeds)
        self.level = budget.status_level
        self.kmax = max_passing_count(len(self.seeds), profile.shortfall_tolerance, self.level)

    def status(self, token: str, *, stage: tuple[str, ...], cap: int, early_stop: bool = True) -> Status:
        """The plan's status on the evaluation seeds. With ``early_stop``, a plan whose first half already has more
        shortfalls than an on-track plan may have stops there (its status is measured on that half)."""
        seeds = self.seeds
        if early_stop and not self.engine.has(token, seeds):
            half = seeds[: max(2, len(seeds) // 2)]
            self.engine.run([(token, half)], stage=stage, cap=cap)
            k = self.engine.shortfalls(token, half)
            if k > self.kmax:
                return shortfall_status(k, len(half), self.profile, self.level)
        self.engine.run([(token, seeds)], stage=stage, cap=cap)
        return shortfall_status(self.engine.shortfalls(token, seeds), len(seeds), self.profile, self.level)

    def check(self, base: Plan, value: float, steps: Sequence[Step], *, stage, cap) -> LevelCheck:
        """One ladder level on top of ``base``; raises :class:`_BudgetExceeded`."""
        plan = Plan((*base.steps, *steps))
        token = plan.token()
        tokens = tuple(s.token() for s in steps)
        try:
            self.engine.compile(plan)
        except Exception as error:  # noqa: BLE001 - a level that does not compile or validate stops its ladder
            return LevelCheck(_r(value, 4), tokens, token, None, f"{type(error).__name__}: {error}")
        return LevelCheck(_r(value, 4), tokens, token, self.status(token, stage=stage, cap=cap))


def _walk(
    evaluator: _Evaluator, base: Plan, lever: Lever, order: Sequence[int], *, first: str, stage, cap
) -> LeverResult:
    """Search ``lever``'s levels in ``order`` (indexes into its levels; a level holds only if the ones before it
    do) for the last within tolerance, with :func:`bisect_levels`, within the budget."""
    tried: list[LevelCheck] = []
    positions: list[int] = []  # each check's position in ``order``
    complete = True
    held: dict[int, bool] = {}

    def check(position: int) -> bool:
        value, steps = lever.levels[order[position]]
        result = evaluator.check(base, value, steps, stage=stage, cap=cap)
        tried.append(result)
        positions.append(position)
        held[position] = result.within
        return result.within

    try:
        _, last = bisect_levels(list(range(len(order))), check, first=first)
    except _BudgetExceeded:
        # The answer so far: the last level known to hold, unless a later one is still unsettled.
        complete = False
        passed = [p for p, ok in held.items() if ok]
        last = max(passed) if passed else None
    value = None if last is None else lever.levels[order[last]][0]
    return LeverResult(
        lever=lever.name,
        target=lever.target,
        unit=lever.unit,
        planned_age=None if lever.planned_age is None else _r(lever.planned_age, 4),
        tried=tuple(tried),
        value=None if value is None else _r(value, 4),
        complete=complete,
        order=tuple(_r(lever.levels[i][0], 4) for i in order),
        violations=_violations(evaluator.engine, tried, positions),
    )


def _violations(engine: _Engine, tried: Sequence[LevelCheck], positions: Sequence[int]) -> int:
    """Trials short at a level earlier in the ladder but not at a later checked level, on a seed both ran."""
    runs = []
    for check, position in zip(tried, positions):
        if check.status is None or check.plan not in engine.plans:
            continue
        digest = engine.plans[check.plan][0]
        short = {seed: bool(r.shortfall_years) for (d, seed), r in engine.records.items() if d == digest}
        runs.append((position, short))
    count = 0
    for i, (pa, a) in enumerate(runs):
        for pb, b in runs[i + 1 :]:
            early, late = (a, b) if pa < pb else (b, a)
            count += sum(1 for seed in early.keys() & late.keys() if early[seed] and not late[seed])
    return count


def _headroom(evaluator: _Evaluator, data: dict, plan: Plan, scope: str, *, stage, cap) -> Headroom:
    spending = None
    retirement = []
    skipped = []
    for lever in headroom_steps(data):
        if scope == "none" or (scope == "spending" and lever.name != "spending"):
            skipped.append(lever.name if lever.name == "spending" else f"retirement:{lever.target}")
            continue
        result = _walk(evaluator, plan, lever, list(range(len(lever.levels))), first="end", stage=stage, cap=cap)
        if result.value is None and result.complete:
            result = replace(result, value=0.0)  # shown: the first level is already outside the tolerance
        if lever.name == "spending":
            spending = result
        else:
            retirement.append(result)
    n = len(evaluator.seeds)
    return Headroom(
        trials=n,
        resolution=_r(proportion_interval(0, n, evaluator.level).high, _SHARE_DP),
        spending=spending,
        retirement=tuple(retirement),
        not_evaluated=tuple(skipped),
    )


def _option(evaluator, reference, lever: LeverResult, check: LevelCheck, plan_token: str, budget) -> RemedyOption:
    engine = evaluator.engine
    gain = None
    if check.status is not None and check.status.trials == len(evaluator.seeds):
        interval, _ = engine.compare(
            check.plan, plan_token, evaluator.seeds, evaluator.profile, reference, 1 - budget.alpha, efficiency=False
        )
        gain = Evidence.of(interval)
    return RemedyOption(
        lever=lever.lever,
        target=lever.target,
        unit=lever.unit,
        value=check.value,
        steps=check.steps,
        plan=check.plan,
        status=check.status,
        gain=gain,
    )


def _remedies(evaluator, data, plan: Plan, status_after: Status, reference, budget, *, stage, cap) -> Remedies:
    limits = evaluator.engine.limits
    levers = [trimmed for lever in remedy_steps(data) if (trimmed := limits.trim(data, lever)) is not None]
    walked: list[LeverResult] = []
    complete = True
    for lever in levers:
        order = list(reversed(range(len(lever.levels))))
        result = _walk(evaluator, plan, lever, order, first="start", stage=stage, cap=cap)
        walked.append(result)
        complete = complete and result.complete
        if not result.complete:
            break
    if complete and not any(r.value is not None for r in walked):
        combo = combined_remedy(data)
        combo = None if combo is None else limits.trim(data, combo)
        if combo is not None:
            order = list(reversed(range(len(combo.levels))))
            result = _walk(evaluator, plan, combo, order, first="start", stage=stage, cap=cap)
            walked.append(result)
            complete = result.complete
    token = plan.token()
    options = []
    for result in walked:
        if result.value is not None:
            options.append(_option(evaluator, reference, result, result.at, token, budget))
    options.sort(key=lambda o: -(o.gain.mean if o.gain is not None else -math.inf))
    chosen = options[0] if options else None
    best = chosen
    if best is None:
        checks = [(r, c) for r in walked for c in r.tried if c.status is not None]
        if checks:
            r, c = min(checks, key=lambda rc: (rc[1].status.high, rc[1].status.shortfall_share))
            best = _option(evaluator, reference, r, c, token, budget)
    return Remedies(
        levers=tuple(walked),
        options=tuple(options),
        sufficient=chosen is not None,
        chosen=chosen,
        best=best,
        status=best.status if best is not None else status_after,
        complete=complete,
        not_worth_it=bool(chosen is not None and chosen.gain is not None and chosen.gain.high < 0),
    )


# --------------------------------------------------------------------------------------------------
# The search
# --------------------------------------------------------------------------------------------------


@dataclass
class _Candidate:
    step: Step
    token: str
    error: str | None = None
    n: int = 0
    digest: str = ""
    identical: bool = False
    status: dict[str, str] = field(default_factory=dict)
    interval: dict[str, Interval] = field(default_factory=dict)
    no_effect: dict[str, bool] = field(default_factory=dict)


def _promising(
    ran: Sequence[_Candidate], profiles: Sequence[PreferenceProfile], screened_in: dict[str, set[str]], per_target: int
) -> list[_Candidate]:
    """The candidates that double their screening trials: not yet clearly ahead, with a positive mean gain and a
    one-sided p-value below :data:`PROMISING_P` under some profile. Candidates of one family and target set the
    same thing, so at most one of them enters a plan: under each profile only the ``per_target`` of them with the
    largest gains continue, counting those already clearly ahead (0: no limit)."""
    keep: set[str] = set()
    for profile in profiles:
        name = profile.name
        groups: dict[tuple[str, str], list[_Candidate]] = {}
        for c in ran:
            interval = c.interval[name]
            if c.token in screened_in[name] or c.no_effect[name]:
                continue
            if interval.mean > 0 and interval.p_value < PROMISING_P:
                groups.setdefault((c.step.family, c.step.target), []).append(c)
        for (family, target), members in groups.items():
            members.sort(key=lambda c: (-c.interval[name].mean, c.token))
            if per_target:
                already = sum(
                    1 for t in screened_in[name] if (Step.parse(t).family, Step.parse(t).target) == (family, target)
                )
                members = members[: max(0, per_target - already)]
            keep.update(c.token for c in members)
    return [c for c in ran if c.token in keep]


def _carry(valid: Sequence[_Candidate], profile: PreferenceProfile, most: int) -> set[str]:
    """The candidates screening carries to confirmation under ``profile``: of those scored with a positive mean
    gain that are not ruled out, the ``most`` with the smallest one-sided p-values (ties: larger gain, then
    token), at most one per family and target and one per compiled spec."""
    name = profile.name
    eligible = [
        c
        for c in valid
        if c.n
        and not c.identical
        and not c.no_effect[name]
        and c.interval[name].mean > 0
        and c.interval[name].high >= 0
    ]
    eligible.sort(key=lambda c: (c.interval[name].p_value, -c.interval[name].mean, c.token))
    out: list[str] = []
    targets: set[tuple[str, str]] = set()
    digests: set[str] = set()
    for c in eligible:
        target = (c.step.family, c.step.target)
        if target in targets or c.digest in digests:
            continue
        targets.add(target)
        digests.add(c.digest)
        out.append(c.token)
        if len(out) >= most:
            break
    return set(out)


def confirm_in_looks(
    looks: Sequence[int], interval_at: Callable[[int], Interval], *, accept_from: int = 0
) -> tuple[str, Interval | None]:
    """A confirmation test in up to ``len(looks)`` looks: ``interval_at(n)`` is the gain's interval on the first ``n``
    confirmation trials, at the per-look level. Accepted at the first look of at least ``accept_from`` trials whose
    interval lies above zero; stopped for futility at the first look whose mean gain is not positive; else
    ``not_confirmed`` after the last look. Returns ``(result, interval at the last look taken)``; a
    :class:`_BudgetExceeded` from ``interval_at`` propagates."""
    interval = None
    for size in looks:
        interval = interval_at(size)
        if size >= accept_from and interval.low > 0:
            return "accepted", interval
        if interval.mean <= 0:
            return "futile", interval
    return "not_confirmed", interval


def _screen_status(interval: Interval, no_effect: bool, screened_in: bool) -> str:
    """A scored candidate's status from its plain interval (see the module docstring)."""
    if no_effect:
        return "no_effect"
    if screened_in:
        return "screened_in"
    if interval.high < 0:
        return "ruled_out"
    return "not_proven"


def search_household(
    spec: Any,
    *,
    profiles: "Sequence[str | PreferenceProfile] | str | PreferenceProfile" = DEFAULT_PROFILE,
    root_seed: int = 0,
    budget: SearchBudget | None = None,
    workers: int = 1,
    candidates: Sequence["Step | str"] | None = None,
    scenario: str | None = "stochastic",
    heir_tax_rate: float = HEIR_TAX_RATE,
    hooks: SearchHooks | None = None,
    initializer: Callable[..., Any] | None = None,
    initargs: Sequence[Any] = (),
    executor: Executor | None = None,
    vocabulary: str = BASE_VOCABULARY,
    limits: HouseholdLimits | None = None,
    add_ons: bool = False,
) -> SearchResult:
    """Evaluate one household and search for the plan the simulated evidence supports (see the module docstring).

    Args:
        spec: The household (anything ``life_model.api.load_spec`` accepts).
        profiles: One profile or several (names or :class:`~life_model_gym.reward.objective.PreferenceProfile`); every
            profile is scored from the same trials, each within its own allowance.
        root_seed: Seed of the trial seeds; the same input and seed give the same result.
        budget: Trial budget and evidence settings (default :meth:`SearchBudget.for_profiles` for the number of
            profiles); a budget too small for the profiles raises ``ValueError``.
        workers: Processes to simulate in (one pool for the whole search); the result does not depend on it.
        candidates: The one-step candidates to score (default: :func:`~life_model_gym.actions.steps.applicable_steps` of the
            vocabulary's efficiency families). The adviser passes the steps it was asked about here; ``spend`` and
            ``retire`` steps among them are listed as ``preference`` and not scored, and an efficiency step outside
            the vocabulary is listed as ``invalid`` and not scored.
        scenario: The economy scenario of the trials (``"stochastic"``: random economy draws; None: the spec's
            own ``meta.scenario``). A spec naming another scenario raises
            :class:`~life_model_gym.reward.trials.ScenarioConflict`.
        heir_tax_rate: Tax rate an heir pays on inherited tax-deferred money.
        hooks: Test hooks (:class:`SearchHooks`); a result made with them says so.
        initializer, initargs: Run in each worker process of the pool the search creates (``workers > 1``), as
            :class:`concurrent.futures.ProcessPoolExecutor` runs them; a caller uses them to guard the workers (for
            example to disable the network there).
        executor: A pool the caller owns and keeps open, used instead of creating one (``workers`` then only sizes
            the batches). The result does not depend on it.
        vocabulary: The step vocabulary (:data:`life_model_gym.actions.steps.VOCABULARIES`): ``base`` (the default) or
            ``extended``. It decides the default candidates, which given candidates may be scored, and the
            follow-up conversions; the result records it (:attr:`SearchResult.vocabulary`).
        limits: What the household rules out (:class:`~life_model_gym.oracle.limits.HouseholdLimits`). A step or a remedy level
            outside them is dropped before anything is simulated; the result records them
            (:attr:`SearchResult.limits`). None: nothing is ruled out, and the result is what it was without them.
        add_ons: Also test each of :data:`ADD_ONS` once on top of each profile's finished plan (off by default: a
            dataset's results do not have it). The plan keeps every step it has without it.
    """
    started = time.perf_counter()
    cpu_started = _cpu_seconds()
    if isinstance(profiles, (str, PreferenceProfile)):
        profiles = [profiles]
    chosen = [get_profile(p) for p in profiles]
    if not chosen:
        raise ValueError("at least one profile is needed")
    if len({p.name for p in chosen}) != len(chosen):
        raise ValueError("profile names must be unique")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    vocabulary_families(vocabulary)  # an unknown vocabulary raises ValueError
    budget = budget or SearchBudget.for_profiles(len(chosen))
    budget.check_profiles(len(chosen))
    data = spec_data(spec)
    trial_scenario(data, scenario)  # a spec naming another economy scenario raises ScenarioConflict
    if candidates is None:
        given = applicable_steps(data, efficiency_families(vocabulary), vocabulary=vocabulary)
    else:
        given = candidates
    limits = limits or NO_LIMITS
    steps = list(dict.fromkeys(s if isinstance(s, Step) else Step.parse(s) for s in given))
    if limits:
        steps = [s for s in steps if limits.allows_step(data, s)]
    seeds = search_seeds(root_seed, budget)

    own_pool = executor is None and workers > 1
    if own_pool:
        executor = ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=tuple(initargs))
    try:
        engine = _Engine(
            data,
            scenario=scenario,
            budget=budget,
            executor=executor,
            workers=workers,
            hooks=hooks,
            heir_tax_rate=heir_tax_rate,
            vocabulary=vocabulary,
            limits=limits,
            add_ons=add_ons,
        )
        result = _search(
            engine,
            data,
            chosen,
            steps,
            list(seeds.screening),
            list(seeds.confirmation),
            list(seeds.evaluation),
            budget,
        )
    finally:
        if own_pool:
            executor.shutdown()
    household = {
        "name": str((data.get("meta") or {}).get("name") or ""),
        "spec_digest": _digest(data),
        "candidates": len(steps),
    }
    return SearchResult(
        household=household,
        root_seed=int(root_seed),
        scenario=scenario,
        budget=budget,
        reference=result["reference"],
        baseline=result["baseline"],
        candidates=result["candidates"],
        profiles=result["profiles"],
        trials=engine.used,
        budget_exhausted=result["exhausted"],
        budget_stopped=result["stopped"],
        budget_use=_budget_use(engine, chosen),
        wall_seconds=_r(time.perf_counter() - started, 2),
        cpu_seconds=_r(_cpu_seconds() - cpu_started, 2),
        workers=int(workers),
        hooks=hooks is not None,
        vocabulary=vocabulary,
        limits=limits,
        add_ons=bool(add_ons),
        evaluation_records=tuple(engine.get(Plan.EMPTY.token(), list(seeds.evaluation))),
    )


_PROFILE_STAGES = ("plan", "status", "remedies", "headroom")


def _budget_use(engine: _Engine, profiles: Sequence[PreferenceProfile]) -> dict[str, Any]:
    use = engine.by_stage
    return {
        "reference": use.get(("reference",), 0),
        "screening": use.get(("screening",), 0),
        "profiles": {p.name: {s: use.get((p.name, s), 0) for s in _PROFILE_STAGES} for p in profiles},
        "total": engine.used,
    }


def _search(engine: _Engine, data, profiles, steps, screen_seeds, confirm_seeds, eval_seeds, budget) -> dict[str, Any]:
    base = Plan.EMPTY.token()
    shared_cap = budget.screening_cap(len(profiles))
    engine.compile(Plan.EMPTY)
    engine.run([(base, screen_seeds), (base, eval_seeds)], stage=("reference",), cap=shared_cap)
    reference = reference_from_records(engine.get(base, screen_seeds))
    baseline = outcome_stats(engine.get(base, eval_seeds), reference)
    exhausted = screening_stopped = False

    # Screening (efficiency families only).
    pool = [_Candidate(step=step, token=step.token()) for step in steps]
    efficient = [c for c in pool if is_efficiency(c.step)]
    for candidate in efficient:
        if not in_vocabulary(candidate.step, engine.vocabulary):
            candidate.error = f"StepNotApplicable: {candidate.token} is not in the {engine.vocabulary} vocabulary"
    errors = engine.compile_many([Plan((c.step,)) for c in efficient if c.error is None])
    for candidate in efficient:
        error = errors.get(candidate.token)
        if error is not None:  # any compile or validation failure leaves the step out
            candidate.error = str(error) if isinstance(error, PlanNotRunnable) else f"{type(error).__name__}: {error}"
    valid = [c for c in efficient if c.error is None]
    base_digest = engine.plans[base][0]
    by_seed = engine.hooks.seed_for is not None  # a hook that moves seeds makes equal specs differ
    for candidate in valid:
        candidate.digest = engine.plans[candidate.token][0] if not by_seed else candidate.token
        candidate.identical = not by_seed and candidate.digest == base_digest
    sizes = _look_sizes(budget.screen_start, budget.screen_max)
    plain_level = 1 - budget.alpha
    screened_in: dict[str, set[str]] = {p.name: set() for p in profiles}
    active = [c for c in valid if not c.identical]

    def score(candidates: Sequence[_Candidate], size: int) -> None:
        for candidate in candidates:
            candidate.n = size
            for profile in profiles:
                interval, diffs = engine.compare(
                    candidate.token, base, screen_seeds[:size], profile, reference, plain_level
                )
                candidate.interval[profile.name] = interval
                candidate.no_effect[profile.name] = bool(diffs) and all(d == 0 for d in diffs)

    if budget.screen_pilot and active:
        # A pilot on fewer trials stops the candidates that are clearly worse or do nothing; it screens nothing in.
        ran = []
        planned = 0
        for candidate in active:
            cost = engine.cost([(candidate.token, screen_seeds[: budget.screen_pilot])])
            if engine.used + planned + cost > shared_cap:
                exhausted = screening_stopped = True
                continue
            planned += cost
            ran.append(candidate)
        if ran:
            engine.run(
                [(c.token, screen_seeds[: budget.screen_pilot]) for c in ran], stage=("screening",), cap=shared_cap
            )
        score(ran, budget.screen_pilot)
        active = [c for c in ran if any(not c.no_effect[p.name] and c.interval[p.name].high >= 0 for p in profiles)]
    for size in sizes:
        if not active:
            break
        # Run as many of the active candidates as the screening share of the budget allows, the most promising
        # (smallest p-value under any profile) first, then in candidate order.
        order = sorted(
            active,
            key=lambda c: min((c.interval[p.name].p_value for p in profiles if p.name in c.interval), default=0.0),
        )
        ran: list[_Candidate] = []
        planned = 0
        for candidate in order:
            cost = engine.cost([(candidate.token, screen_seeds[:size])])
            if engine.used + planned + cost > shared_cap:
                exhausted = screening_stopped = True
                continue
            planned += cost
            ran.append(candidate)
        if ran:
            engine.run([(c.token, screen_seeds[:size]) for c in ran], stage=("screening",), cap=shared_cap)
        score(ran, size)
        # Screening only selects: a candidate clearly ahead needs no more screening trials to be carried.
        for profile in profiles:
            for c in ran:
                interval = c.interval[profile.name]
                if not c.no_effect[profile.name] and interval.mean > 0 and interval.p_value < CLEAR_P:
                    screened_in[profile.name].add(c.token)
        if size == sizes[-1]:
            break
        active = _promising(ran, profiles, screened_in, budget.promising_per_target)

    carried = {p.name: _carry(valid, p, budget.max_attempts) for p in profiles}
    for candidate in pool:
        for profile in profiles:
            if not is_efficiency(candidate.step):
                candidate.status[profile.name] = "preference"
            elif candidate.error is not None:
                candidate.status[profile.name] = "invalid"
            elif candidate.identical:
                candidate.status[profile.name] = "no_effect"  # compiles to the household as written
            elif not candidate.n:
                candidate.status[profile.name] = "not_scored"
            else:
                candidate.status[profile.name] = _screen_status(
                    candidate.interval[profile.name],
                    candidate.no_effect[profile.name],
                    candidate.token in carried[profile.name],
                )

    results: dict[str, ProfileResult] = {}
    profile_stopped: dict[str, dict[str, bool]] = {}
    for index, profile in enumerate(profiles):
        cap = budget.max_trials - (len(profiles) - index - 1) * budget.profile_allowance
        evaluator = _Evaluator(engine, profile, eval_seeds, budget)
        status_before = evaluator.status(base, stage=(profile.name, "status"), cap=cap, early_stop=False)
        plan_cap = cap - (budget.evaluation_trials - budget.confirm_trials)
        plan, accepted, attempts, out_of_budget = _greedy(
            engine, data, profile, valid, reference, screen_seeds, confirm_seeds, budget, plan_cap
        )
        exhausted = exhausted or out_of_budget
        stopped = {"plan": bool(out_of_budget), "status": False, "remedies": False, "headroom": False}
        plan, accepted, plan_check = _check_plan(
            engine, profile, reference, base, plan, accepted, attempts, eval_seeds, budget, (profile.name, "plan"), cap
        )
        if engine.add_ons:
            plan, accepted, plan_check, out_of_budget = _add_ons(
                engine, data, profile, reference, base, plan, accepted, attempts, plan_check, confirm_seeds, eval_seeds,
                budget, plan_cap,
            )  # fmt: skip
            exhausted = exhausted or out_of_budget
            stopped["plan"] = stopped["plan"] or out_of_budget
        token = plan.token()
        status_after = evaluator.status(token, stage=(profile.name, "status"), cap=cap, early_stop=False)
        outcomes = outcome_stats(engine.get(token, eval_seeds), reference)
        headroom = remedies = None
        if status_after.status == "on_track":
            headroom = _headroom(evaluator, data, plan, budget.headroom, stage=(profile.name, "headroom"), cap=cap)
            stopped["headroom"] = not all(
                r.complete for r in ([headroom.spending] if headroom.spending else []) + list(headroom.retirement)
            )
            exhausted = exhausted or stopped["headroom"]
        else:
            remedies = _remedies(
                evaluator, data, plan, status_after, reference, budget, stage=(profile.name, "remedies"), cap=cap
            )
            stopped["remedies"] = not remedies.complete
            exhausted = exhausted or stopped["remedies"]
        profile_stopped[profile.name] = stopped
        final = remedies.status if remedies is not None else status_after
        statuses = [c.status[profile.name] for c in pool if is_efficiency(c.step)]
        if final.status == "failing":
            basis = "no_viable"
        elif accepted or all(s in ("no_effect", "ruled_out", "invalid") for s in statuses):
            basis = "clear"
        else:
            basis = "equivalent"
        next_step, future = _rank_steps(accepted) if basis != "no_viable" else (None, [])
        results[profile.name] = ProfileResult(
            profile=profile,
            basis=basis,
            plan=tuple(accepted),
            next_step=next_step,
            future_steps=tuple(future),
            outcomes=outcomes,
            shortfall_share=status_after.shortfall_share,
            attempts=tuple(attempts),
            status_before=status_before,
            status_after=status_after,
            headroom=headroom,
            remedies=remedies,
            plan_check=plan_check,
        )

    scores = []
    for candidate in pool:
        gains = {}
        for profile in profiles:
            interval = candidate.interval.get(profile.name)
            gains[profile.name] = ProfileGain(
                candidate.status[profile.name], None if interval is None else Evidence.of(interval)
            )
        outcomes = None
        paired = True
        if candidate.n:
            seeds = screen_seeds[: candidate.n]
            outcomes = outcome_stats(engine.get(candidate.token, seeds), reference)
            paired = engine.paired(candidate.token, base, seeds)
        scores.append(
            CandidateScore(
                step=candidate.token,
                family=candidate.step.family,
                trials=candidate.n,
                paired=paired,
                outcomes=outcomes,
                gains=gains,
                error=candidate.error,
            )
        )
    return {
        "reference": reference,
        "baseline": baseline,
        "candidates": tuple(scores),
        "profiles": results,
        "exhausted": exhausted,
        "stopped": {"screening": screening_stopped, "profiles": profile_stopped},
    }


def _greedy(engine, data, profile, valid, reference, screen_seeds, confirm_seeds, budget, cap):
    """The greedy efficiency plan for one profile: ``(plan, accepted steps, attempts, budget ran out)``."""
    stage = (profile.name, "plan")
    ranked = sorted(
        (c for c in valid if c.status[profile.name] == "screened_in"),
        key=lambda c: (-c.interval[profile.name].mean, c.token),
    )
    known = {c.token for c in valid}
    looks = budget.confirm_looks
    level = budget.confirm_level
    plan = Plan.EMPTY
    accepted: list[PlanStep] = []
    attempts: list[Attempt] = []
    tries = 0
    exhausted = False
    index = 0
    while index < len(ranked):
        candidate = ranked[index]
        index += 1
        if len(accepted) >= budget.max_steps or tries >= budget.max_attempts:
            break
        combined = Plan((*plan.steps, candidate.step))
        try:
            engine.compile(combined)
        except ConflictingSteps:
            attempts.append(Attempt(candidate.token, combined.token(), "conflict"))
            continue
        except Exception:  # noqa: BLE001 - a combination that does not compile or validate is skipped
            attempts.append(Attempt(candidate.token, combined.token(), "invalid"))
            continue
        current, new = plan.token(), combined.token()
        last: list[Interval] = []

        def interval_at(size: int, new=new, current=current, last=last) -> Interval:
            seeds = confirm_seeds[:size]
            engine.run([(new, seeds), (current, seeds)], stage=stage, cap=cap)
            interval, _ = engine.compare(new, current, seeds, profile, reference, level)
            last.append(interval)
            return interval

        try:
            if plan.steps:
                # Selection on the screening seeds: the step must still help on top of the plan so far.
                seeds = screen_seeds[: candidate.n]
                engine.run([(new, seeds), (current, seeds)], stage=stage, cap=cap)
                interval, _ = engine.compare(new, current, seeds, profile, reference, 1 - budget.alpha)
                if not interval.mean > 0:
                    attempts.append(Attempt(candidate.token, new, "not_better_combined", Evidence.of(interval)))
                    continue
            tries += 1
            result, interval = confirm_in_looks(looks, interval_at, accept_from=budget.evaluation_trials)
        except _BudgetExceeded:
            exhausted = True
            evidence = Evidence.of(last[-1]) if last else None
            attempts.append(Attempt(candidate.token, new, "budget", evidence))
            break
        evidence = Evidence.of(interval)
        if result == "accepted":
            year, month = step_time(data, candidate.step)
            accepted.append(PlanStep(candidate.token, int(year), int(month), evidence))
            attempts.append(Attempt(candidate.token, new, "accepted", evidence))
            plan = combined
            for step in _follow_ups(engine, plan, known):
                known.add(step.token())
                ranked.append(_Candidate(step=step, token=step.token(), n=budget.screen_max))
        else:
            attempts.append(Attempt(candidate.token, new, "not_confirmed", evidence))
    return plan, accepted, attempts, exhausted


def _check_plan(engine, profile, reference, base, plan, accepted, attempts, seeds, budget, stage, cap):
    """The plan-level check (:class:`PlanCheck`): drop steps from the end while the whole plan's mean gain over the
    household as written on the evaluation trials is not positive. Every prefix of an accepted plan was run on those
    trials when its last step was accepted, so nothing new is simulated in practice."""
    if not accepted:
        return plan, accepted, None
    assembled = len(accepted)
    intervals: dict[int, Interval] = {}

    def prefix(k: int) -> str:
        return Plan(tuple(plan.steps[:k])).token()

    def gain_of(k: int) -> float:
        if k not in intervals:
            token = prefix(k)
            engine.run([(token, seeds)], stage=stage, cap=cap)
            intervals[k], _ = engine.compare(token, base, seeds, profile, reference, 1 - budget.alpha)
        return intervals[k].mean

    try:
        kept, dropped = trim_plan(list(range(len(accepted))), gain_of)
        if kept:
            gain_of(len(kept))
    except _BudgetExceeded:
        return plan, accepted, None
    for index in reversed(dropped):
        evidence = Evidence.of(intervals[index + 1])
        attempts.append(Attempt(accepted[index].step, prefix(index + 1), "dropped_by_plan_check", evidence))
    dropped_steps = tuple(accepted[index].step for index in dropped)
    plan = Plan(tuple(plan.steps[: len(kept)]))
    accepted = accepted[: len(kept)]
    token = plan.token()
    with_plan = [bool(r.shortfall_years) for r in engine.get(token, seeds)]
    as_written = [bool(r.shortfall_years) for r in engine.get(base, seeds)]
    check = PlanCheck(
        evidence=Evidence.of(intervals[len(kept) if kept else assembled]),
        adds_shortfall=sum(1 for a, b in zip(with_plan, as_written) if a and not b),
        removes_shortfall=sum(1 for a, b in zip(with_plan, as_written) if b and not a),
        dropped=dropped_steps,
    )
    return plan, accepted, check


def add_on_steps(data: dict) -> list[Step]:
    """The steps tried on top of a finished plan (:data:`ADD_ONS`) that apply to the household."""
    out = []
    for family, value in ADD_ONS:
        steps = applicable_steps(data, (family,), vocabulary="extended")
        out += [s for s in steps if s.params == (value,)]
    return out


def _add_ons(
    engine, data, profile, reference, base, plan, accepted, attempts, check, confirm_seeds, seeds, budget, cap
):
    """Each add-on step tested once on top of the finished plan: ``(plan, accepted, plan check, budget ran out)``.

    The plan is complete when this starts, so an add-on takes no step's place and uses none of the plan's attempts;
    without one, or when none is confirmed, the plan is exactly what it is without the add-ons. Each is one more
    confirmation at the plan's own level, so ``k`` of them raise the bound on the profile's error from ``alpha / 2`` by
    ``k / max_attempts`` of it."""
    stage = (profile.name, "plan")
    for step in add_on_steps(data):
        if not engine.limits.allows_step(data, step):
            continue
        combined = Plan((*plan.steps, step))
        try:
            engine.compile(combined)
        except Exception as error:  # noqa: BLE001 - an add-on the plan rules out is skipped
            result = "conflict" if isinstance(error, ConflictingSteps) else "invalid"
            attempts.append(Attempt(step.token(), combined.token(), result))
            continue
        current, new = plan.token(), combined.token()

        def interval_at(size: int, new=new, current=current) -> Interval:
            engine.run([(new, confirm_seeds[:size]), (current, confirm_seeds[:size])], stage=stage, cap=cap)
            return engine.compare(new, current, confirm_seeds[:size], profile, reference, budget.confirm_level)[0]

        try:
            result, interval = confirm_in_looks(budget.confirm_looks, interval_at, accept_from=budget.evaluation_trials)
        except _BudgetExceeded:
            attempts.append(Attempt(step.token(), new, "budget"))
            return plan, accepted, check, True
        evidence = Evidence.of(interval)
        attempts.append(Attempt(step.token(), new, "accepted" if result == "accepted" else "not_confirmed", evidence))
        if result == "accepted":
            year, month = step_time(data, step)
            accepted = [*accepted, PlanStep(step.token(), int(year), int(month), evidence)]
            plan = combined
            interval, _ = engine.compare(new, base, seeds, profile, reference, 1 - budget.alpha)
            with_plan, as_written = ([bool(r.shortfall_years) for r in engine.get(t, seeds)] for t in (new, base))
            check = PlanCheck(
                evidence=Evidence.of(interval),
                adds_shortfall=sum(a and not b for a, b in zip(with_plan, as_written)),
                removes_shortfall=sum(b and not a for a, b in zip(with_plan, as_written)),
                dropped=() if check is None else check.dropped,
            )
    return plan, accepted, check, False


#: Steps tried once each on top of a finished plan when ``add_ons`` is on: paying a credit card in full. On its own it is
#: usually worth very little but seldom nothing, so among the plan's own candidates it took the place of a
#: step worth more.
ADD_ONS: tuple[tuple[str, str], ...] = (("card", "full"),)

#: Families whose candidates can depend on earlier steps of a plan (a conversion of the pre-tax money a deferral
#: step starts): after a step is accepted, these families' candidates for the changed household that were not
#: candidates of the household as written are tried too.
FOLLOW_UP_FAMILIES = ("roth",)


def _follow_ups(engine: _Engine, plan: Plan, known: set[str]) -> list[Step]:
    """Candidates of :data:`FOLLOW_UP_FAMILIES` that the household as changed by ``plan`` has and that are new."""
    try:
        changed = engine.compiler(engine.spec, plan)
        steps = applicable_steps(changed, FOLLOW_UP_FAMILIES, vocabulary=engine.vocabulary)
    except Exception:  # noqa: BLE001 - no follow-ups for a plan whose household cannot be read
        return []
    return [s for s in steps if s.token() not in known and engine.limits.allows_step(engine.spec, s)]


def _rank_steps(accepted: Sequence[PlanStep]) -> tuple[str | None, list[str]]:
    """The next step (the ``now`` step with the largest marginal gain) and the future steps (the rest, in the
    order they take effect; ties by larger gain, then token)."""
    now = [s for s in accepted if s.now]
    next_step = max(now, key=lambda s: (s.evidence.mean, s.step), default=None)
    rest = [s for s in accepted if s is not next_step]
    rest.sort(key=lambda s: (s.year, s.month, -s.evidence.mean, s.step))
    return (None if next_step is None else next_step.step), [s.step for s in rest]


# --------------------------------------------------------------------------------------------------
# Reading a result
# --------------------------------------------------------------------------------------------------


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}{abs(value):,.0f}"


def _evidence(e: Evidence) -> str:
    kind = "paired" if e.paired else "unpaired"
    return f"{e.mean:+.3f} [{e.low:+.3f}, {e.high:+.3f}] ({e.level:.1%} interval, {e.trials} {kind} trials each)"


def _outcomes(o: Outcomes) -> str:
    return (
        f"shortfall in {o.shortfall_share:.0%} of trials; after-tax estate median {_money(o.terminal_p50)} "
        f"(10th-90th: {_money(o.terminal_p10)} to {_money(o.terminal_p90)}); living spending "
        f"{o.consumption_ratio:.2f}x the reference (median)"
    )


def _share(s: Status) -> str:
    return (
        f"shortfall in {s.shortfall_share:.1%} of {s.trials} trials "
        f"({s.level:.0%} interval {s.low:.1%} to {s.high:.1%})"
    )


def _status_line(label: str, s: Status) -> str:
    note = ""
    if s.tolerance < s.resolution:
        note = f"; {s.trials} trials cannot show a share below {s.resolution:.1%}, so not the tolerance"
    return (
        f"{label}: {s.status.upper().replace('_', ' ')} - {_share(s)}; tolerance {s.tolerance:.0%}, failing "
        f"from {s.failing_share:.0%}{note}"
    )


def _level_name(lever: str, unit: str, target: str, value: float, planned: float | None = None) -> str:
    if lever == "spending":
        return f"spend {abs(value):g}% {'more' if value > 0 else 'less'}"
    if lever == "retirement":
        when = "" if planned is None else f", at {planned + value:g}"
        word = "later" if value > 0 else "earlier"
        return f"{target} retires {abs(value):g} year{'s' if abs(value) != 1 else ''} {word}{when}"
    return f"spend {abs(value):g}% less and {target.split('+', 1)[-1].replace('+', ', ')} work longer"


def _ladder(result: LeverResult) -> list[str]:
    lines = []
    for c in result.tried:
        name = _level_name(result.lever, result.unit, result.target, c.value, result.planned_age)
        if c.status is None:
            lines.append(f"    {name}: could not be run ({c.error})")
        else:
            mark = "within" if c.within else "outside"
            lines.append(f"    {name}: {mark} - {_share(c.status)}")
    if not result.complete:
        lines.append("    (the budget stopped this ladder)")
    return lines


def _change(lever: LeverResult, value: float) -> str:
    """A headroom level in words: ``+20%`` or ``2 years earlier (at 63)``."""
    if lever.unit == "pct":
        return f"{value:+g}%"
    years = abs(value)
    when = "" if lever.planned_age is None else f" (at {lever.planned_age + value:g})"
    return f"{years:g} year{'s' if years != 1 else ''} {'earlier' if value < 0 else 'later'}{when}"


def _headroom_lines(lever: LeverResult) -> list[str]:
    what = "spending" if lever.lever == "spending" else f"{lever.target} retiring"
    at, beyond = lever.at, lever.beyond
    if at is not None and at.status is not None:
        lines = [f"  {what} {_change(lever, at.value)}: within tolerance - {_share(at.status)}"]
    elif lever.value is None:
        lines = [f"  {what}: not evaluated (the budget ran out before any level settled it)"]
    else:
        lines = [f"  {what}: no headroom shown"]
    if beyond is not None and beyond.status is not None:
        lines.append(f"    next level, {_change(lever, beyond.value)}: {_share(beyond.status)}")
    elif beyond is not None:
        lines.append(f"    next level, {_change(lever, beyond.value)}: could not be run ({beyond.error})")
    elif lever.tried and lever.complete:
        lines.append("    every level on the grid is within tolerance (the grid's top is a lower bound)")
    if not lever.complete:
        lines.append("    (the budget stopped this ladder; the value is a lower bound)")
    return lines


def format_result(result: SearchResult, profile: str | None = None, *, ruled_out: int = 8) -> str:
    """A readable account of a result for one profile (the first when none is named): status and headroom first,
    then the next step, the future steps and their evidence, then remedies, then what was ruled out."""
    name = profile or next(iter(result.profiles))
    p = result.profiles[name]
    lines = [
        f"Household: {result.household.get('name') or '(unnamed)'}   profile: {name}   basis: {p.basis}",
        (
            f"Reference consumption: {_money(result.reference.consumption)} a year of living spending (start-year "
            f"money, {result.reference.year}); gains are in years of it."
        ),
        "",
    ]
    if p.status_before is not None:
        lines.append(_status_line("Status as written", p.status_before))
    if p.status_after is not None:
        lines.append(_status_line("Status with the plan", p.status_after))
    if p.remedies is not None and p.remedies.best is not None:
        lines.append(
            _status_line("Status with the remedy" if p.remedies.sufficient else "Best remedy found", p.remedies.status)
        )
    if p.basis == "no_viable":
        lines.append("  Failing even with the best remedy on the grid: no step is offered.")
    if p.headroom is not None:
        h = p.headroom
        lines.append(
            f"Headroom (with the plan, {h.trials} trials a level; the smallest share they can show is "
            f"{h.resolution:.1%}):"
        )
        for lever in ([h.spending] if h.spending else []) + list(h.retirement):
            lines += _headroom_lines(lever)
        if h.not_evaluated:
            lines.append(f"  not evaluated under this budget: {', '.join(h.not_evaluated)}")
    lines.append("")
    if p.next_step:
        step = next(s for s in p.plan if s.step == p.next_step)
        lines += ["Next step:", f"  {p.next_step}  gain {_evidence(step.evidence)}"]
    else:
        lines.append("Next step: none has evidence.")
    if p.future_steps:
        lines.append("Future steps:")
        for token in p.future_steps:
            step = next(s for s in p.plan if s.step == token)
            lines.append(f"  {step.year}-{step.month:02d}  {token}  gain {_evidence(step.evidence)}")
    if p.plan:
        lines += ["With the plan:", f"  {_outcomes(p.outcomes)}"]
    elif p.basis == "equivalent":
        lines.append("No change has evidence; some were not ruled out, so the household stays as written.")
    tried = [a for a in p.attempts if a.result != "accepted"]
    if tried:
        lines.append("Tried and not added:")
        for a in tried:
            extra = f" gain {_evidence(a.evidence)}" if a.evidence else ""
            lines.append(f"  {a.step}: {a.result}{extra}")
    if p.remedies is not None:
        r = p.remedies
        lines.append("")
        if r.chosen is not None:
            c = r.chosen
            lines.append(f"Remedy: {_level_name(c.lever, c.unit, c.target, c.value)} ({' + '.join(c.steps)})")
            if r.not_worth_it:
                lines.append(
                    "  Under this profile it costs more than the risk it removes is worth (utility "
                    f"{_evidence(c.gain)}); the household may prefer to accept the risk."
                )
            for o in r.options[1:]:
                gain = f", utility {_evidence(o.gain)}" if o.gain else ""
                lines.append(f"  alternative: {_level_name(o.lever, o.unit, o.target, o.value)}{gain}")
        elif r.best is not None:
            b = r.best
            lines.append(
                "Remedy: nothing on the grid brings the household within tolerance; the best found is "
                f"{_level_name(b.lever, b.unit, b.target, b.value)} ({_share(b.status)})."
            )
        else:
            lines.append("Remedy: none applies to this household.")
        lines.append("Remedies tried (from the most severe down):")
        for lever in r.levers:
            lines += _ladder(lever)
    statuses: dict[str, list[CandidateScore]] = {}
    for c in result.candidates:
        statuses.setdefault(c.gains[name].status, []).append(c)
    counts = ", ".join(f"{len(v)} {k}" for k, v in sorted(statuses.items()))
    lines += ["", f"Candidates scored: {len(result.candidates)} ({counts})."]
    out = sorted(statuses.get("ruled_out", []), key=lambda c: c.gains[name].evidence.mean)
    if out:
        lines.append("Ruled out (clearly worse than the household as written), worst first:")
        for c in out[:ruled_out]:
            lines.append(f"  {c.step}: {_evidence(c.gains[name].evidence)}")
        if len(out) > ruled_out:
            lines.append(f"  ... and {len(out) - ruled_out} more")
    use = result.budget_use
    split = ""
    if use:
        mine = use.get("profiles", {}).get(name, {})
        split = (
            f" (reference {use.get('reference', 0)}, screening {use.get('screening', 0)}; this profile: "
            + ", ".join(f"{k} {v}" for k, v in mine.items())
            + ")"
        )
    if result.vocabulary != BASE_VOCABULARY:
        lines.append(f"Candidates from the {result.vocabulary} step vocabulary.")
    lines.append(
        f"Trials simulated: {result.trials} of a budget of {result.budget.max_trials}{split}"
        f"{' (budget exhausted)' if result.budget_exhausted else ''}; wall time {result.wall_seconds:.1f}s "
        f"on {result.workers} worker(s), {result.cpu_seconds:.0f} CPU seconds."
    )
    if result.hooks:
        lines.append("This result was made with test hooks and is not evidence about the household.")
    return "\n".join(lines)
