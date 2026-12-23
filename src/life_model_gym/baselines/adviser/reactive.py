# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Reactive rules: a stage that runs after the search and asks whether a rule that changes spending, or delays a
retirement, only in some futures does what an always-on change does, and at what cost to the profile.

:func:`reactive_rules` takes a finished :class:`~life_model_gym.oracle.search.SearchResult` and the household it was run on, and
returns a :class:`ReactiveResult`. It simulates its own trials, on the search's seeds, and never changes the search
or its result. Every rule it tries is a conditional ``spend`` or ``retire`` step (:mod:`life_model_gym.actions.rules`) added to the
proven plan.

Guardrails and prosperity rules
-------------------------------

* A household that is **not on track** with its plan (``status_after`` not ``on_track``) gets **guardrail**
  candidates: spending cut by ``c``% in any year whose January finds a condition holding, for the conditions
  :data:`GUARDRAIL_CONDITIONS` (``fundlt10``, ``fundlt15``, ``fundlt20``: savings cover fewer than 10, 15 or 20 years of
  written living spending; ``bearge20``, ``bearge30``: the stock market is at least 20 or 30% below its real
  high-water mark). The cut sizes come from the search's spending remedy (:func:`guardrail_cuts`): the smallest
  unconditional cut it found sufficient and the next size up on :data:`~life_model_gym.actions.steps.REMEDY_SPEND_CUTS`, or, when
  no cut on the grid sufficed, the two largest.
* A household that **is on track** gets **prosperity** candidates: spending raised by ``r``% (:data:`PROSPERITY_RAISES`,
  10 and 20) in any year whose January finds savings covering at least 15 or 20 years (:data:`PROSPERITY_CONDITIONS`).

Retirement delays
-----------------

When they are turned on (see "Budget"), a household that is not on track and has a working adult whose planned
retirement is ahead also gets **retirement delay** candidates (:func:`retire_rule_candidates`): ``retire:<person>@if-fundltN`` for N in 10, 15 and 20
(:data:`RETIRE_CONDITIONS`). In the January of the year the person's retirement is due, when savings cover fewer than
N years of written living spending, the retirement moves a year later; the next January is checked the same way, at
most :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS` times; the first January that finds savings at N years or more
ends the delays (the person retires that year). Each working adult is tried alone; with two or more, all of them
together under the same condition (one ``retire`` step per person: the grammar allows one rule per family and
target). A delay *fires* in a future when it moves a retirement at least once; its years are the delays summed over
its people. The delays are screened, ranked and confirmed exactly as the guardrails (eligible and sufficient by the
same tests, valued with the same full utility, which counts the years of retirement given up), after the spending
rules and under their own allowance, with one difference: a delay that fired in no screening future is the plan
itself on those seeds and is not measured (``never_fired`` when none fired). The one reported (``chosen``, or the one that removes the most shortfalls) is
compared, on the evaluation seeds, with the search's always-on later retirement for the same people (its least
severe sufficient level, or the level checked with the smallest upper end of its interval when none sufficed) and
with the guardrail the stage offers, when it offers one.

Trade-off remedies
------------------

Off by default (``tradeoffs=True`` turns them on; with it off nothing here runs and the result has the layout it
always had). For a household not on track with its plan, the stage also tries the two parts of a decision rule
tuned on generated households (:mod:`life_model_gym.baselines.adviser.tradeoffs`; its thresholds as tuned, nothing tuned per household):
``delay``, a working adult's due retirement moved a year later while savings cover fewer than about 47 years of
written living spending, at most :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS` times; ``bands``, living spending
20% lower in a year that starts with savings covering fewer than about 8.2 years and 20% higher in one that starts with
at least 20 (:data:`life_model_gym.baselines.adviser.tradeoffs.RAISE_FROM_YEARS`);
and ``both``. They run through the decision environment (their thresholds are off the conditional-step grid) on the
household with its plan, after the rules above and under their own allowance (:data:`TRADEOFF_SHARE` of the search's
``max_trials``).

They are selected and confirmed by the profile's full utility rather than by reaching the tolerance: neither is an
efficiency step (one asks for more years of work, the other changes spending), and their value to the profile is
the question. Screening (the pilot seeds, then all of ``A``) makes a remedy *eligible* when it adds a shortfall to
no screening future and has a positive mean gain over the plan; eligible remedies run on ``E`` in order of screening
gain. A remedy is *confirmed*, and offered as a trade-off the person may choose, when the two-sided ``1 - alpha / m``
interval of its paired full-utility gain over the plan on ``E`` lies above zero (``m`` the remedies that apply, at
most 3, so by the union bound the chance of confirming any remedy whose expected gain is not positive is at most
``alpha / 2``) and it adds a shortfall to no future of ``E`` that had none with the plan. The result
(:class:`Tradeoffs`) gives, from ``E``, each measured remedy's status, gain, the futures it adds and removes a
shortfall in, the years of work it adds, the years it cuts and raises spending, the change of lifetime living
spending, the change of each utility term and its value against the offered guardrail.

When the stage offers a guardrail, every remedy is also tried together with it (``<kind>+guardrail``: the guardrail's
cut in a year its condition holds, the remedy otherwise), and the remedy alone and with the guardrail must then also
pass the same tests against the adviser's own offer, the plan with the guardrail: on the screening seeds a positive
mean gain over it and no future short that it keeps clear, on ``E`` the confirmation interval of the gain over it
above zero and no such future. So a remedy never replaces an offered guardrail without having been measured against
it, and ``m`` counts every remedy tried (at most 6); their allowance is then twice :data:`TRADEOFF_SHARE`.

Selection, then confirmation
----------------------------

The discipline is the search's: the screening seeds choose, the evaluation seeds measure.

1. **Reference.** The proven plan runs on the screening seeds ``A`` and on the evaluation seeds ``E``
   (:func:`~life_model_gym.oracle.search.search_seeds` of the search's root seed and budget). The search ran both already but
   does not keep their trials, so the stage runs them again; the trials are a function of the spec and the seed, so
   the plan's status the stage measures on ``E`` is the search's ``status_after`` (``plan_status`` records it).
2. **Screening selects; it measures nothing reported.** Every candidate runs on the first ``pilot`` share of ``A``;
   the ``keep`` best then run on all of ``A`` (not in the ``quick`` budget). On the seeds a candidate ran, it is
   *eligible* when its share of futures with a shortfall is at most the largest share an on-track plan can show on
   ``E`` (:func:`~life_model_gym.reward.stats.max_passing_count` of ``len(E)`` over ``len(E)``); a prosperity candidate must also
   add a shortfall to no screening future that had none and have a positive mean gain in the profile's full
   :func:`~life_model_gym.reward.objective.utility` over the plan. Candidates are ranked: eligible ones by that gain, largest
   first; then the others by fewest futures short, then by gain. Within each group, candidates that ran on all of
   ``A`` rank ahead of those that stopped at the pilot. Only eligible prosperity candidates are confirmed; a
   guardrail is confirmed in rank order whether or not it was eligible, so that a household no guardrail can bring
   on track still learns which one comes closest.
3. **Confirmation measures.** The first candidate in that order runs on ``E``. A guardrail is *sufficient* when the
   plan with it is ``on_track`` on ``E`` (the search's rule: the upper end of the exact interval at the budget's
   ``status_level`` is at most the profile's tolerance). A prosperity rule *qualifies* when the plan with it is on
   track on ``E``, adds a shortfall to no future of ``E`` that had none with the plan, and has a positive mean gain.
   When the first does not, the next eligible one runs (at most ``confirm_most`` in all); the first that does is
   offered (``chosen``). When no guardrail measured is sufficient, ``best`` is the one that removes a shortfall from
   the most futures of ``E``, and the result says that none suffices.
4. **What is reported** about a measured rule comes from ``E`` only: its status, the futures in which it adds and
   removes a shortfall, how many years per future it changed spending (from the trial records' ``rules_active``),
   and the profile's full-utility difference against the plan, paired, with the plain two-sided ``1 - alpha``
   interval. For a guardrail, also the difference against the search's unconditional remedy (its chosen remedy, or
   the closest level it found when none sufficed), run on ``E`` with the same seeds.

**Guarantees and limits.** No rule is chosen on the trials that measure it. With a second candidate confirmed, the
choice between the two reads ``E`` (the first did not reach the tolerance there), the one selection on ``E`` the
stage makes, as the search's remedies choose among levers on ``E``. Sufficiency has the search's one-sided error (5%
at the default level) for the rule measured; with two measured the bound is the sum. The gains are paired intervals
with no correction for multiplicity. A prosperity rule that adds no shortfall on 64 futures can still add one in a
rare future that is not among them (a harm in 1% of futures is missing from 64 trials 53% of the time; see "What the
trials cannot see" in ``docs/adviser.md``). A rule acts only on its January measurement, so a fall that starts
in March is met the next year.

Budget
------

:class:`ReactiveBudget` caps the trials the spending rules simulate at ``share`` of the search's ``max_trials`` (30%
by default; ``max_trials`` overrides it) and never passes the cap: a batch that does not fit is not run, and the
result says the budget stopped it (``stopped == "budget"``). The retirement delays run after them under their own
allowance, ``retire_share`` of the search's ``max_trials`` (``retire_max_trials`` overrides it; the spending rules
never use it, and the delays never use what the spending rules left), stopping the same way
(``retirement.stopped == "budget"``). The delays are off by default (``retire_share`` 0: no delay is tried,
``retirement`` is None and the stage runs exactly as without them); :meth:`ReactiveBudget.with_retire_rules` turns
them on with :data:`RETIRE_RULES_SHARE` (20%). On generated households a delay was confirmed for 1 of 29 households
not on track, and was usually worse for the profile than the search's always-on later retirement. :meth:`ReactiveBudget.quick` screens on the pilot seeds only, confirms one rule
and caps the spending rules at 20%; :meth:`ReactiveBudget.off` runs nothing. The result records the trials it used by
part (``reference``, ``screening``, ``confirmation``, ``remedy``, ``retire_reference``, ``retire_screening``,
``retire_confirmation``, ``retire_remedy``) and why it stopped.

Determinism
-----------

Every trial is a function of its spec, rules and seed, and numbers are rounded when the result is made (gains to 4
places, as the search's), so ``ReactiveResult.to_dict(timing=False)`` is the same for any number of workers.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from life_model_gym.actions.rules import compile_with_rules
from life_model_gym.actions.steps import (
    HOUSEHOLD,
    REMEDY_SPEND_CUTS,
    RETIRE_DELAY_CAP_YEARS,
    Plan,
    Step,
    Timing,
    is_working,
    people,
    planned_retirement_age,
    spec_data,
)
from life_model_gym.oracle.limits import NO_LIMITS, HouseholdLimits
from life_model_gym.oracle.search import Evidence, SearchResult, Status, search_seeds, shortfall_status
from life_model_gym.reward.objective import PreferenceProfile, Reference, utility
from life_model_gym.reward.stats import max_passing_count, paired_interval, welch_interval
from life_model_gym.reward.trials import HEIR_TAX_RATE, TrialRecord, run_paired

from .tradeoffs import BAND_CUT, TRADEOFF_KINDS, allowed_tradeoffs

__all__ = [
    "GUARDRAIL_CONDITIONS",
    "KINDS",
    "PROSPERITY_CONDITIONS",
    "PROSPERITY_RAISES",
    "REACTIVE_BUDGET_NAMES",
    "REACTIVE_VERSION",
    "READABLE_REACTIVE_VERSIONS",
    "RETIRE_CONDITIONS",
    "RETIRE_RULES_SHARE",
    "RETIRE_STOPS",
    "STOPS",
    "TRADEOFF_SHARE",
    "TRADEOFF_STOPS",
    "WITH_GUARDRAIL",
    "ReactiveBudget",
    "ReactiveResult",
    "RemedyReference",
    "RetireMeasure",
    "RetireRules",
    "RuleMeasure",
    "RuleScreen",
    "TradeoffMeasure",
    "Tradeoffs",
    "guardrail_cuts",
    "reactive_budget_named",
    "reactive_rules",
    "retire_rule_candidates",
]

#: Version of the :meth:`ReactiveResult.to_dict` layout.
REACTIVE_VERSION = 2
#: Layouts :meth:`ReactiveResult.from_dict` reads (version 1 has no ``retirement``: it loads as None).
READABLE_REACTIVE_VERSIONS = (1, REACTIVE_VERSION)
#: What the stage looked for: a guardrail (not on track) or a prosperity rule (on track).
KINDS = ("guardrail", "prosperity")
#: Why the stage stopped: it ran to the end; its trial budget stopped it; no rule applies (nobody has living
#: spending); the search gave no status with the plan; it was switched off.
STOPS = ("finished", "budget", "no_candidates", "not_applicable", "off")
#: Conditions of a guardrail cut.
GUARDRAIL_CONDITIONS = ("fundlt10", "fundlt15", "fundlt20", "bearge20", "bearge30")
#: Conditions and sizes (percent) of a prosperity raise.
PROSPERITY_CONDITIONS = ("fundge15", "fundge20")
PROSPERITY_RAISES = (10, 20)
#: Conditions of a retirement delay.
RETIRE_CONDITIONS = ("fundlt10", "fundlt15", "fundlt20")
#: The retirement delays' allowance when they are turned on (:meth:`ReactiveBudget.with_retire_rules`).
RETIRE_RULES_SHARE = 0.20
#: Why the retirement delays stopped: they ran to the end; their allowance stopped them; no delay applies; none
#: moved a retirement on the screening seeds (each is the plan itself there, so none was measured).
RETIRE_STOPS = ("finished", "budget", "no_candidates", "never_fired")
#: The budgets :func:`reactive_budget_named` knows.
REACTIVE_BUDGET_NAMES = ("default", "quick", "off")
#: Why the trade-off remedies stopped: they ran to the end; their allowance stopped them; none applies (the
#: household has more adults than the decision environment takes, or nobody with living spending); the household
#: is on track with its plan, or the stage did not get that far.
TRADEOFF_STOPS = ("finished", "budget", "no_candidates", "not_applicable")
#: The trade-off remedies' own allowance, as a share of the search's ``max_trials`` (twice that when a guardrail is
#: offered and every remedy is also tried with it).
TRADEOFF_SHARE = 0.25
#: The suffix of a trade-off remedy tried together with the offered guardrail (``delay+guardrail``).
WITH_GUARDRAIL = "+guardrail"

_GAIN_DP = 4


def _r(value: float, dp: int) -> float:
    value = round(float(value), dp)
    return 0.0 if value == 0 else value


# --------------------------------------------------------------------------------------------------
# Budget
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReactiveBudget:
    """How much the stage may simulate.

    Attributes:
        share: The spending rules' cap as a share of the search's ``max_trials`` (used when ``max_trials`` is None).
        max_trials: An explicit cap on the trials the spending rules simulate (overrides ``share``).
        pilot: The share of the screening seeds every candidate runs on first (at least 2 seeds).
        keep: Candidates that go on to all the screening seeds after the pilot.
        full_screen: Whether the ``keep`` best run on all the screening seeds (False: the pilot is the screening).
        confirm_most: Most rules measured on the evaluation seeds.
        enabled: False: the stage runs nothing.
        retire_share: The retirement delays' own allowance, simulated after the spending rules, as a share of the
            search's ``max_trials`` (used when ``retire_max_trials`` is None; 0, the default: no retirement delay
            is tried).
        retire_max_trials: An explicit allowance for the retirement delays (overrides ``retire_share``).
    """

    share: float = 0.30
    max_trials: int | None = None
    pilot: float = 0.5
    keep: int = 4
    full_screen: bool = True
    confirm_most: int = 2
    enabled: bool = True
    retire_share: float = 0.0
    retire_max_trials: int | None = None

    def __post_init__(self):
        if not 0 < self.share <= 1:
            raise ValueError(f"share must be in (0, 1], got {self.share!r}")
        if not 0 <= self.retire_share <= 1:
            raise ValueError(f"retire_share must be in [0, 1], got {self.retire_share!r}")
        for name in ("max_trials", "retire_max_trials"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None, got {value!r}")
        if not 0 < self.pilot <= 1:
            raise ValueError(f"pilot must be in (0, 1], got {self.pilot!r}")
        for name in ("keep", "confirm_most"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

    def cap(self, search_max_trials: int) -> int:
        """The most trials the spending rules may simulate after a search capped at ``search_max_trials``."""
        if self.max_trials is not None:
            return int(self.max_trials)
        return math.floor(self.share * int(search_max_trials))

    def retire_cap(self, search_max_trials: int) -> int:
        """The most trials the retirement delays may simulate after the spending rules (their own allowance)."""
        if self.retire_max_trials is not None:
            return int(self.retire_max_trials)
        return math.floor(self.retire_share * int(search_max_trials))

    @property
    def retire_rules(self) -> bool:
        """Whether retirement delays may be tried (an allowance is set)."""
        return self.retire_max_trials is not None or self.retire_share > 0

    def with_retire_rules(self) -> ReactiveBudget:
        """This budget with the retirement delays turned on: :data:`RETIRE_RULES_SHARE` of the search's trials,
        unless it already sets an allowance."""
        return self if self.retire_rules else replace(self, retire_share=RETIRE_RULES_SHARE)

    @classmethod
    def quick(cls) -> ReactiveBudget:
        """Screening on the pilot seeds only, one rule confirmed, at most 20% of the search's trials."""
        return cls(share=0.20, full_screen=False, confirm_most=1)

    @classmethod
    def off(cls) -> ReactiveBudget:
        """The stage switched off: nothing is simulated."""
        return cls(enabled=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReactiveBudget:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def reactive_budget_named(name: str) -> ReactiveBudget:
    """The budget of a name in :data:`REACTIVE_BUDGET_NAMES`."""
    if name == "default":
        return ReactiveBudget()
    if name == "quick":
        return ReactiveBudget.quick()
    if name == "off":
        return ReactiveBudget.off()
    raise ValueError(f"unknown reactive budget {name!r}; expected one of {', '.join(REACTIVE_BUDGET_NAMES)}")


# --------------------------------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------------------------------


def _evidence(data: Mapping[str, Any] | None) -> Evidence | None:
    return None if data is None else Evidence.from_dict(data)


def _status(data: Mapping[str, Any] | None) -> Status | None:
    return None if data is None else Status.from_dict(data)


def _dump(value: Status | Evidence | None) -> dict[str, Any] | None:
    return None if value is None else asdict(value)


@dataclass(frozen=True)
class RuleScreen:
    """One candidate rule on the screening seeds (it selects; nothing here is reported as evidence).

    Attributes:
        step: The conditional step token.
        plan: The token of the plan with it.
        trials: Screening trials it ran (0: not run, or ``error``).
        shortfalls: Of those, the futures with a shortfall.
        adds_shortfall, removes_shortfall: Futures short with the rule and not with the plan, and the reverse.
        gain: The profile's full-utility gain over the plan on those futures (paired), or None when not run.
        eligible: Whether it could be confirmed (see the module docstring, "Selection, then confirmation").
        rank: Its place in the order of confirmation (0 first), or None when not ranked.
        error: Why it could not be run, else None.
    """

    step: str
    plan: str
    trials: int
    shortfalls: int
    adds_shortfall: int
    removes_shortfall: int
    gain: Evidence | None
    eligible: bool
    rank: int | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "plan": self.plan,
            "trials": self.trials,
            "shortfalls": self.shortfalls,
            "adds_shortfall": self.adds_shortfall,
            "removes_shortfall": self.removes_shortfall,
            "gain": _dump(self.gain),
            "eligible": self.eligible,
            "rank": self.rank,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuleScreen:
        rank = data.get("rank")
        return cls(
            step=str(data["step"]),
            plan=str(data["plan"]),
            trials=int(data["trials"]),
            shortfalls=int(data["shortfalls"]),
            adds_shortfall=int(data["adds_shortfall"]),
            removes_shortfall=int(data["removes_shortfall"]),
            gain=_evidence(data.get("gain")),
            eligible=bool(data["eligible"]),
            rank=None if rank is None else int(rank),
            error=data.get("error"),
        )


@dataclass(frozen=True)
class RuleMeasure:
    """A rule measured on the evaluation seeds (everything here is from those trials).

    Attributes:
        step: The conditional step token (``spend:hh:<pct>@if-<condition>``).
        plan: The token of the plan with it.
        pct: The change to living spending in a year the condition holds (negative: a cut).
        condition: The condition token.
        trials: Evaluation trials.
        status: The plan's status with the rule.
        gain: The profile's full-utility difference, the plan with the rule minus the plan, with its interval.
        versus_remedy: A guardrail's full-utility difference against the search's unconditional remedy on the same
            futures (None for a prosperity rule, or when the remedy could not be run).
        adds_shortfall, removes_shortfall: Futures short with the rule and not with the plan, and the reverse.
        years_mean, years_low, years_high: Years per future in which the rule changed spending: the mean, the fewest
            and the most.
        years_simulated: Mean simulated years per future.
        qualifies: A guardrail: the plan with it is on track. A prosperity rule: on track, no shortfall added and a
            positive mean gain.
    """

    step: str
    plan: str
    pct: int
    condition: str
    trials: int
    status: Status
    gain: Evidence
    versus_remedy: Evidence | None
    adds_shortfall: int
    removes_shortfall: int
    years_mean: float
    years_low: int
    years_high: int
    years_simulated: float
    qualifies: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "plan": self.plan,
            "pct": self.pct,
            "condition": self.condition,
            "trials": self.trials,
            "status": asdict(self.status),
            "gain": asdict(self.gain),
            "versus_remedy": _dump(self.versus_remedy),
            "adds_shortfall": self.adds_shortfall,
            "removes_shortfall": self.removes_shortfall,
            "years_mean": self.years_mean,
            "years_low": self.years_low,
            "years_high": self.years_high,
            "years_simulated": self.years_simulated,
            "qualifies": self.qualifies,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuleMeasure:
        return cls(
            step=str(data["step"]),
            plan=str(data["plan"]),
            pct=int(data["pct"]),
            condition=str(data["condition"]),
            trials=int(data["trials"]),
            status=Status.from_dict(data["status"]),
            gain=Evidence.from_dict(data["gain"]),
            versus_remedy=_evidence(data.get("versus_remedy")),
            adds_shortfall=int(data["adds_shortfall"]),
            removes_shortfall=int(data["removes_shortfall"]),
            years_mean=float(data["years_mean"]),
            years_low=int(data["years_low"]),
            years_high=int(data["years_high"]),
            years_simulated=float(data["years_simulated"]),
            qualifies=bool(data["qualifies"]),
        )


@dataclass(frozen=True)
class RemedyReference:
    """The search's unconditional remedy a guardrail is compared with.

    Attributes:
        plan: The token of the plan with the remedy.
        steps: The remedy's step tokens.
        lever: ``spending``, ``retirement`` or ``combined``.
        sufficient: True for the search's chosen remedy; False for the closest level when none sufficed.
        status: The search's status with it.
    """

    plan: str
    steps: tuple[str, ...]
    lever: str
    sufficient: bool
    status: Status | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan,
            "steps": list(self.steps),
            "lever": self.lever,
            "sufficient": self.sufficient,
            "status": _dump(self.status),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RemedyReference:
        return cls(
            plan=str(data["plan"]),
            steps=tuple(data["steps"]),
            lever=str(data["lever"]),
            sufficient=bool(data["sufficient"]),
            status=_status(data.get("status")),
        )


@dataclass(frozen=True)
class RetireMeasure:
    """A retirement delay measured on the evaluation seeds (everything here is from those trials).

    Attributes:
        step: The rule's conditional ``retire`` step tokens, ``+``-joined (two or more: people delaying together).
        plan: The token of the plan with it.
        targets: The people whose retirement it may delay.
        condition: The condition token.
        trials: Evaluation trials.
        status: The plan's status with the rule.
        gain: The profile's full-utility difference, the plan with the rule minus the plan, with its interval (the
            full utility counts the years of retirement given up and the spending they pay for).
        versus_remedy: The difference against the search's always-on later retirement for the same people on the
            same futures (None when the search has none, or it could not be run).
        versus_guardrail: The difference against the spending guardrail the stage offers, on the same futures (None
            when no guardrail is offered).
        adds_shortfall, removes_shortfall: Futures short with the rule and not with the plan, and the reverse.
        fired: Futures in which it delayed a retirement at least once.
        years_mean: Years of delay per future (summed over its people), over all the futures.
        years_fired_mean: Years of delay per future over the futures in which it fired (0 when it never fired).
        years_high: The most years of delay in a future.
        qualifies: The plan with it is on track.
    """

    step: str
    plan: str
    targets: tuple[str, ...]
    condition: str
    trials: int
    status: Status
    gain: Evidence
    versus_remedy: Evidence | None
    versus_guardrail: Evidence | None
    adds_shortfall: int
    removes_shortfall: int
    fired: int
    years_mean: float
    years_fired_mean: float
    years_high: int
    qualifies: bool

    @property
    def steps(self) -> tuple[str, ...]:
        """The rule's step tokens."""
        return tuple(self.step.split("+"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "plan": self.plan,
            "targets": list(self.targets),
            "condition": self.condition,
            "trials": self.trials,
            "status": asdict(self.status),
            "gain": asdict(self.gain),
            "versus_remedy": _dump(self.versus_remedy),
            "versus_guardrail": _dump(self.versus_guardrail),
            "adds_shortfall": self.adds_shortfall,
            "removes_shortfall": self.removes_shortfall,
            "fired": self.fired,
            "years_mean": self.years_mean,
            "years_fired_mean": self.years_fired_mean,
            "years_high": self.years_high,
            "qualifies": self.qualifies,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RetireMeasure:
        return cls(
            step=str(data["step"]),
            plan=str(data["plan"]),
            targets=tuple(str(t) for t in data["targets"]),
            condition=str(data["condition"]),
            trials=int(data["trials"]),
            status=Status.from_dict(data["status"]),
            gain=Evidence.from_dict(data["gain"]),
            versus_remedy=_evidence(data.get("versus_remedy")),
            versus_guardrail=_evidence(data.get("versus_guardrail")),
            adds_shortfall=int(data["adds_shortfall"]),
            removes_shortfall=int(data["removes_shortfall"]),
            fired=int(data["fired"]),
            years_mean=float(data["years_mean"]),
            years_fired_mean=float(data["years_fired_mean"]),
            years_high=int(data["years_high"]),
            qualifies=bool(data["qualifies"]),
        )


@dataclass(frozen=True)
class RetireRules:
    """The retirement delays the stage tried for a household not on track (see the module docstring).

    Attributes:
        stopped: One of :data:`RETIRE_STOPS`: ``finished``, ``budget`` (its allowance stopped it), ``no_candidates``
            (no delay applies) or ``never_fired`` (no delay screened moved a retirement on the screening seeds, so
            none was measured).
        conditions: The conditions tried.
        cap_years: The most years a delay moves one retirement (:data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS`).
        candidates: Every candidate on the screening seeds, in candidate order (``step``: ``+``-joined tokens).
        measured: The delays measured on the evaluation seeds, in the order measured.
        chosen: The delay offered (the plan with it is on track), or None.
        best: ``chosen``, or when none measured suffices, the one that removes a shortfall from the most futures.
        remedy: The search's always-on later retirement ``best`` is compared with (None when it has none).
        guardrail: The step token of the spending guardrail ``best`` is compared with (None when none is offered).
        names: Each person's name in the spec (the report's words), by id, for the people in ``candidates``.
        planned_ages: Each of those people's planned retirement age in the spec.
        max_trials: The allowance it ran under.
    """

    stopped: str
    conditions: tuple[str, ...] = ()
    cap_years: int = RETIRE_DELAY_CAP_YEARS
    candidates: tuple[RuleScreen, ...] = ()
    measured: tuple[RetireMeasure, ...] = ()
    chosen: RetireMeasure | None = None
    best: RetireMeasure | None = None
    remedy: RemedyReference | None = None
    guardrail: str | None = None
    names: dict[str, str] = field(default_factory=dict)
    planned_ages: dict[str, float] = field(default_factory=dict)
    max_trials: int = 0

    @property
    def offered(self) -> bool:
        """Whether a delay is offered (``chosen``)."""
        return self.chosen is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stopped": self.stopped,
            "conditions": list(self.conditions),
            "cap_years": self.cap_years,
            "candidates": [c.to_dict() for c in self.candidates],
            "measured": [m.to_dict() for m in self.measured],
            "chosen": None if self.chosen is None else self.chosen.to_dict(),
            "best": None if self.best is None else self.best.to_dict(),
            "remedy": None if self.remedy is None else self.remedy.to_dict(),
            "guardrail": self.guardrail,
            "names": dict(self.names),
            "planned_ages": dict(self.planned_ages),
            "max_trials": self.max_trials,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RetireRules:
        chosen, best, remedy = data.get("chosen"), data.get("best"), data.get("remedy")
        guardrail = data.get("guardrail")
        return cls(
            stopped=str(data["stopped"]),
            conditions=tuple(str(c) for c in data.get("conditions", ())),
            cap_years=int(data.get("cap_years", RETIRE_DELAY_CAP_YEARS)),
            candidates=tuple(RuleScreen.from_dict(c) for c in data.get("candidates", ())),
            measured=tuple(RetireMeasure.from_dict(m) for m in data.get("measured", ())),
            chosen=None if chosen is None else RetireMeasure.from_dict(chosen),
            best=None if best is None else RetireMeasure.from_dict(best),
            remedy=None if remedy is None else RemedyReference.from_dict(remedy),
            guardrail=None if guardrail is None else str(guardrail),
            names={str(k): str(v) for k, v in (data.get("names") or {}).items()},
            planned_ages={str(k): float(v) for k, v in (data.get("planned_ages") or {}).items()},
            max_trials=int(data.get("max_trials", 0)),
        )


@dataclass(frozen=True)
class TradeoffMeasure:
    """A trade-off remedy measured on the evaluation seeds (everything here is from those trials; see "Trade-off
    remedies" in the module docstring).

    Attributes:
        kind: ``delay``, ``bands`` or ``both`` (:data:`life_model_gym.baselines.adviser.tradeoffs.TRADEOFF_KINDS`), alone or with the offered
            guardrail (the name ends in ``+guardrail``).
        key: The key its trials are cached under (the plan's token and the remedy).
        trials: Evaluation trials.
        status: The plan's status with it.
        gain: The profile's full-utility difference, the plan with it minus the plan, with its interval at the
            confirmation level.
        versus_guardrail: The difference against the spending guardrail the stage offers, on the same futures, at
            the plain level (None when no guardrail is offered).
        adds_shortfall, removes_shortfall: Futures short with it and not with the plan, and the reverse.
        confirmed: The interval of ``gain`` lies above zero and it adds a shortfall to no future.
        work_years_mean, work_years_high: Years of work it adds per future (summed over the household's people):
            the mean over all futures and the most.
        delayed: Futures in which it moved a retirement at least once.
        cut_years_mean, raised_years_mean: Years per future in which it cut, and raised, living spending.
        living_pct: The mean change of lifetime living spending against the plan, in percent.
        terms: The mean change of each term of the profile's utility (``consumption``, ``shortfall``, ``bequest``,
            ``leisure``) against the plan.
        guardrail: For a remedy tried with the offered guardrail (``kind`` ends in ``+guardrail``), the guardrail's
            step token; else None.
        versus_offer, adds_vs_offer, removes_vs_offer: With a guardrail offered, the difference against the adviser's
            own offer (the plan with the guardrail) at the confirmation level, and the futures short with the remedy
            and not with the offer, and the reverse; ``confirmed`` then also needs that interval above zero and no
            such future.
    """

    kind: str
    key: str
    trials: int
    status: Status
    gain: Evidence
    versus_guardrail: Evidence | None
    adds_shortfall: int
    removes_shortfall: int
    confirmed: bool
    work_years_mean: float
    work_years_high: float
    delayed: int
    cut_years_mean: float
    raised_years_mean: float
    living_pct: float
    terms: dict[str, float] = field(default_factory=dict)
    guardrail: str | None = None
    versus_offer: Evidence | None = None
    adds_vs_offer: int = 0
    removes_vs_offer: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "key": self.key,
            "trials": self.trials,
            "status": asdict(self.status),
            "gain": asdict(self.gain),
            "versus_guardrail": _dump(self.versus_guardrail),
            "adds_shortfall": self.adds_shortfall,
            "removes_shortfall": self.removes_shortfall,
            "confirmed": self.confirmed,
            "work_years_mean": self.work_years_mean,
            "work_years_high": self.work_years_high,
            "delayed": self.delayed,
            "cut_years_mean": self.cut_years_mean,
            "raised_years_mean": self.raised_years_mean,
            "living_pct": self.living_pct,
            "terms": dict(self.terms),
            "guardrail": self.guardrail,
            "versus_offer": _dump(self.versus_offer),
            "adds_vs_offer": self.adds_vs_offer,
            "removes_vs_offer": self.removes_vs_offer,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TradeoffMeasure:
        return cls(
            kind=str(data["kind"]),
            key=str(data["key"]),
            trials=int(data["trials"]),
            status=Status.from_dict(data["status"]),
            gain=Evidence.from_dict(data["gain"]),
            versus_guardrail=_evidence(data.get("versus_guardrail")),
            adds_shortfall=int(data["adds_shortfall"]),
            removes_shortfall=int(data["removes_shortfall"]),
            confirmed=bool(data["confirmed"]),
            work_years_mean=float(data["work_years_mean"]),
            work_years_high=float(data["work_years_high"]),
            delayed=int(data["delayed"]),
            cut_years_mean=float(data["cut_years_mean"]),
            raised_years_mean=float(data["raised_years_mean"]),
            living_pct=float(data["living_pct"]),
            terms={str(k): float(v) for k, v in (data.get("terms") or {}).items()},
            guardrail=data.get("guardrail"),
            versus_offer=_evidence(data.get("versus_offer")),
            adds_vs_offer=int(data.get("adds_vs_offer", 0)),
            removes_vs_offer=int(data.get("removes_vs_offer", 0)),
        )


@dataclass(frozen=True)
class Tradeoffs:
    """The trade-off remedies the stage tried for a household not on track (see "Trade-off remedies" in the module
    docstring).

    Attributes:
        stopped: One of :data:`TRADEOFF_STOPS`.
        rule: The tuned rule the remedies come from (:data:`life_model_gym.baselines.adviser.tradeoffs.TUNED_RULE`).
        band_years: Years of written living spending below which the bands cut spending.
        raise_years: Years from which they raise it (``band_years``: every year is a cut or a raise; above it,
            spending is as written in between). A result made before the field has ``band_years``.
        band_cut, band_raise: The bands' change of living spending below and from ``band_years`` (percent).
        delay_years: Years of written living spending below which a due retirement is delayed.
        delay_cap: The most delays per adult.
        level: The two-sided level of the confirmation intervals.
        candidates: Every remedy on the screening seeds, in :data:`~life_model_gym.baselines.adviser.tradeoffs.TRADEOFF_KINDS` order.
        measured: The remedies measured on the evaluation seeds, in screening rank order.
        offered: The kinds of the confirmed remedies, in screening rank order (the first is listed first).
        guardrail: The offered guardrail's step token when there is one (every remedy is then also tried with it and
            confirmed against the plan with it), else None.
        trials: Trials this part simulated.
        max_trials: Its allowance.
    """

    stopped: str
    rule: str = ""
    band_years: float = 0.0
    band_cut: int = 0
    band_raise: int = 0
    delay_years: float = 0.0
    delay_cap: int = RETIRE_DELAY_CAP_YEARS
    level: float = 0.0
    candidates: tuple[RuleScreen, ...] = ()
    measured: tuple[TradeoffMeasure, ...] = ()
    offered: tuple[str, ...] = ()
    guardrail: str | None = None
    trials: int = 0
    max_trials: int = 0
    raise_years: float = 0.0

    def measure(self, kind: str) -> TradeoffMeasure | None:
        """The measured remedy ``kind``, or None."""
        return next((m for m in self.measured if m.kind == kind), None)

    @property
    def first(self) -> TradeoffMeasure | None:
        """The first remedy offered, or None."""
        return self.measure(self.offered[0]) if self.offered else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stopped": self.stopped,
            "rule": self.rule,
            "band_years": self.band_years,
            "raise_years": self.raise_years,
            "band_cut": self.band_cut,
            "band_raise": self.band_raise,
            "delay_years": self.delay_years,
            "delay_cap": self.delay_cap,
            "level": self.level,
            "candidates": [c.to_dict() for c in self.candidates],
            "measured": [m.to_dict() for m in self.measured],
            "offered": list(self.offered),
            "guardrail": self.guardrail,
            "trials": self.trials,
            "max_trials": self.max_trials,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Tradeoffs:
        return cls(
            stopped=str(data["stopped"]),
            rule=str(data.get("rule", "")),
            band_years=float(data.get("band_years", 0.0)),
            raise_years=float(data.get("raise_years", data.get("band_years", 0.0))),
            band_cut=int(data.get("band_cut", 0)),
            band_raise=int(data.get("band_raise", 0)),
            delay_years=float(data.get("delay_years", 0.0)),
            delay_cap=int(data.get("delay_cap", RETIRE_DELAY_CAP_YEARS)),
            level=float(data.get("level", 0.0)),
            candidates=tuple(RuleScreen.from_dict(c) for c in data.get("candidates", ())),
            measured=tuple(TradeoffMeasure.from_dict(m) for m in data.get("measured", ())),
            offered=tuple(str(k) for k in data.get("offered", ())),
            guardrail=data.get("guardrail"),
            trials=int(data.get("trials", 0)),
            max_trials=int(data.get("max_trials", 0)),
        )


@dataclass(frozen=True)
class ReactiveResult:
    """What the reactive-rules stage found for one household and profile (see the module docstring).

    Attributes:
        kind: ``guardrail``, ``prosperity`` or None (the stage did not run: ``stopped`` says why).
        profile: The profile's name.
        plan: The token of the proven plan the rules were added to.
        stopped: One of :data:`STOPS`.
        sizes: The spending changes tried (percent; negative: cuts).
        conditions: The conditions tried.
        candidates: Every candidate on the screening seeds, in candidate order.
        measured: The rules measured on the evaluation seeds, in the order measured.
        chosen: The rule offered (a sufficient guardrail, or a qualifying prosperity rule), or None.
        best: ``chosen``, or for a guardrail when none measured suffices, the one that removes a shortfall from the
            most futures (None when nothing was measured).
        plan_status: The plan's status on the evaluation seeds, as the stage measured it (the search's
            ``status_after``).
        remedy: The search's unconditional remedy a guardrail is compared with (None for a prosperity rule).
        retirement: The retirement delays tried for a household not on track with a working adult whose retirement
            is ahead (:class:`RetireRules`), else None (and in a result of version 1).
        tradeoffs: The trade-off remedies tried for a household not on track when the stage ran with
            ``tradeoffs=True`` (:class:`Tradeoffs`), else None; :meth:`to_dict` writes the field only when it is set,
            so a result without them has the layout it always had.
        screening_trials: Screening seeds a candidate could run on (the pilot seeds in the ``quick`` budget).
        pilot_trials: Seeds of the pilot look.
        evaluation_trials: Evaluation seeds.
        trials: Trials the stage simulated (the spending rules and the retirement delays).
        trials_by_part: ``{"reference", "screening", "confirmation", "remedy", "retire_reference", "retire_screening",
            "retire_confirmation", "retire_remedy"}``: trials simulated for each part.
        max_trials: The cap the stage ran under (the spending rules' cap, plus the retirement delays' allowance
            when there are delays to try).
        budget: The :class:`ReactiveBudget`.
        wall_seconds, cpu_seconds, workers: Timing (left out of :meth:`to_dict` with ``timing=False``). The CPU time
            counts this process and the worker processes of a pool the stage started and closed.
    """

    kind: str | None
    profile: str
    plan: str
    stopped: str
    sizes: tuple[int, ...] = ()
    conditions: tuple[str, ...] = ()
    candidates: tuple[RuleScreen, ...] = ()
    measured: tuple[RuleMeasure, ...] = ()
    chosen: RuleMeasure | None = None
    best: RuleMeasure | None = None
    plan_status: Status | None = None
    remedy: RemedyReference | None = None
    retirement: RetireRules | None = None
    tradeoffs: Tradeoffs | None = None
    screening_trials: int = 0
    pilot_trials: int = 0
    evaluation_trials: int = 0
    trials: int = 0
    trials_by_part: dict[str, int] = field(default_factory=dict)
    max_trials: int = 0
    budget: ReactiveBudget = field(default_factory=ReactiveBudget)
    wall_seconds: float = 0.0
    cpu_seconds: float = 0.0
    workers: int = 1
    version: int = REACTIVE_VERSION

    @property
    def offered(self) -> bool:
        """Whether a rule is offered (``chosen``)."""
        return self.chosen is not None

    def to_dict(self, *, timing: bool = True) -> dict[str, Any]:
        """Plain JSON-ready data; ``timing=False`` leaves out the wall time, the CPU time and the worker count."""
        out = {
            "version": self.version,
            "kind": self.kind,
            "profile": self.profile,
            "plan": self.plan,
            "stopped": self.stopped,
            "sizes": list(self.sizes),
            "conditions": list(self.conditions),
            "candidates": [c.to_dict() for c in self.candidates],
            "measured": [m.to_dict() for m in self.measured],
            "chosen": None if self.chosen is None else self.chosen.to_dict(),
            "best": None if self.best is None else self.best.to_dict(),
            "plan_status": _dump(self.plan_status),
            "remedy": None if self.remedy is None else self.remedy.to_dict(),
            "retirement": None if self.retirement is None else self.retirement.to_dict(),
            "screening_trials": self.screening_trials,
            "pilot_trials": self.pilot_trials,
            "evaluation_trials": self.evaluation_trials,
            "trials": self.trials,
            "trials_by_part": dict(self.trials_by_part),
            "max_trials": self.max_trials,
            "budget": self.budget.to_dict(),
        }
        if self.tradeoffs is not None:
            out["tradeoffs"] = self.tradeoffs.to_dict()
        if timing:
            out["wall_seconds"] = self.wall_seconds
            out["cpu_seconds"] = self.cpu_seconds
            out["workers"] = self.workers
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReactiveResult:
        version = int(data.get("version", REACTIVE_VERSION))
        if version not in READABLE_REACTIVE_VERSIONS:
            raise ValueError(f"reactive result version {version} is not {REACTIVE_VERSION}")
        chosen, best, remedy = data.get("chosen"), data.get("best"), data.get("remedy")
        retirement = data.get("retirement")
        tradeoffs = data.get("tradeoffs")
        return cls(
            kind=data.get("kind"),
            profile=str(data["profile"]),
            plan=str(data["plan"]),
            stopped=str(data["stopped"]),
            sizes=tuple(int(v) for v in data.get("sizes", ())),
            conditions=tuple(str(c) for c in data.get("conditions", ())),
            candidates=tuple(RuleScreen.from_dict(c) for c in data.get("candidates", ())),
            measured=tuple(RuleMeasure.from_dict(m) for m in data.get("measured", ())),
            chosen=None if chosen is None else RuleMeasure.from_dict(chosen),
            best=None if best is None else RuleMeasure.from_dict(best),
            plan_status=_status(data.get("plan_status")),
            remedy=None if remedy is None else RemedyReference.from_dict(remedy),
            retirement=None if retirement is None else RetireRules.from_dict(retirement),
            tradeoffs=None if tradeoffs is None else Tradeoffs.from_dict(tradeoffs),
            screening_trials=int(data.get("screening_trials", 0)),
            pilot_trials=int(data.get("pilot_trials", 0)),
            evaluation_trials=int(data.get("evaluation_trials", 0)),
            trials=int(data.get("trials", 0)),
            trials_by_part={str(k): int(v) for k, v in (data.get("trials_by_part") or {}).items()},
            max_trials=int(data.get("max_trials", 0)),
            budget=ReactiveBudget.from_dict(data.get("budget") or {}),
            wall_seconds=float(data.get("wall_seconds", 0.0)),
            cpu_seconds=float(data.get("cpu_seconds", 0.0)),
            workers=int(data.get("workers", 1)),
            version=version,
        )

    def to_json(self, *, timing: bool = True, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(timing=timing), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> ReactiveResult:
        return cls.from_dict(json.loads(text))


# --------------------------------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------------------------------


def guardrail_cuts(remedies: Any) -> tuple[int, ...]:
    """The cut sizes (percent, positive) a guardrail tries, from the search's remedies: the smallest unconditional
    cut it found sufficient and the next size up on :data:`~life_model_gym.actions.steps.REMEDY_SPEND_CUTS` (only it when it is
    the largest), or the two largest when no cut on the grid sufficed or the spending ladder was not walked."""
    value = None
    for lever in getattr(remedies, "levers", ()) or ():
        if lever.lever == "spending" and lever.value is not None:
            value = abs(round(float(lever.value)))
    grid = tuple(sorted(REMEDY_SPEND_CUTS))
    if value is None or value not in grid:
        return grid[-2:]
    at = grid.index(value)
    return grid[at : at + 2]


def _spend_rule(pct: int, condition: str) -> Step:
    return Step("spend", HOUSEHOLD, (str(int(pct)),), Timing.when(condition))


def _remedy_reference(remedies: Any) -> RemedyReference | None:
    if remedies is None:
        return None
    option = remedies.chosen if remedies.chosen is not None else remedies.best
    if option is None:
        return None
    return RemedyReference(
        plan=str(option.plan),
        steps=tuple(option.steps),
        lever=str(option.lever),
        sufficient=remedies.chosen is not None,
        status=option.status,
    )


def _retire_rule(person_id: str, condition: str) -> Step:
    return Step("retire", person_id, (), Timing.when(condition))


def _working_adults(data: dict) -> list[dict]:
    """People with a job or business whose planned retirement is ahead of their age, in spec order."""
    return [p for p in people(data) if is_working(p) and planned_retirement_age(data, p) > float(p["age"])]


def retire_rule_candidates(spec: Any) -> list[tuple[Step, ...]]:
    """The retirement delays the stage tries for a household that is not on track: for each working adult whose
    planned retirement is ahead (a job or business, and a planned retirement age above the current age), in spec
    order, one conditional ``retire`` step per condition of :data:`RETIRE_CONDITIONS`; with two or more such adults,
    also all of them together under each condition (one step per person, which the grammar allows: one rule per
    family and target). Each candidate is a tuple of steps; empty without such an adult."""
    data = spec_data(spec)
    workers = _working_adults(data)
    out: list[tuple[Step, ...]] = [(_retire_rule(p["id"], c),) for p in workers for c in RETIRE_CONDITIONS]
    if len(workers) > 1:
        out += [tuple(_retire_rule(p["id"], c) for p in workers) for c in RETIRE_CONDITIONS]
    return out


def _retire_remedy(remedies: Any, target: str) -> RemedyReference | None:
    """The search's always-on later retirement for ``target`` (a person id, or ``+``-joined ids of people moving
    together): its least severe sufficient level, or when none sufficed the level checked with the smallest upper
    end of its interval; None when the search walked no such ladder."""
    if remedies is None:
        return None
    for option in remedies.options:
        if option.lever == "retirement" and option.target == target:
            return RemedyReference(str(option.plan), tuple(option.steps), "retirement", True, option.status)
    checks = [
        check
        for lever in remedies.levers
        if lever.lever == "retirement" and lever.target == target
        for check in lever.tried
        if check.status is not None
    ]
    if not checks:
        return None
    check = min(checks, key=lambda c: (c.status.high, c.status.shortfall_share))
    return RemedyReference(str(check.plan), tuple(check.steps), "retirement", False, check.status)


# --------------------------------------------------------------------------------------------------
# Trials
# --------------------------------------------------------------------------------------------------

#: ``runner(plan tokens, seeds) -> {plan token: [TrialRecord per seed]}``: every plan on every seed, paired.
Runner = Callable[[Sequence[str], Sequence[int]], Mapping[str, Sequence[TrialRecord]]]


class _OutOfBudget(Exception):
    pass


class _Trials:
    """Runs and caches the stage's trials by plan and seed within its cap, counting each part."""

    def __init__(self, runner: Runner, cap: int):
        self.runner = runner
        self.cap = int(cap)
        self.records: dict[tuple[str, int], TrialRecord] = {}
        self.used = 0
        self.by_part: dict[str, int] = {}

    def missing(self, plans: Sequence[str], seeds: Sequence[int]) -> dict[str, list[int]]:
        return {p: [s for s in seeds if (p, int(s)) not in self.records] for p in plans}

    def cost(self, plans: Sequence[str], seeds: Sequence[int]) -> int:
        return sum(len(s) for s in self.missing(plans, seeds).values())

    def fits(self, plans: Sequence[str], seeds: Sequence[int]) -> bool:
        return self.used + self.cost(plans, seeds) <= self.cap

    def run(self, plans: Sequence[str], seeds: Sequence[int], part: str) -> None:
        """Simulate the missing trials of every plan on ``seeds``; :class:`_OutOfBudget` (simulating nothing) when
        they do not fit under the cap."""
        missing = self.missing(plans, seeds)
        needed = sum(len(s) for s in missing.values())
        if self.used + needed > self.cap:
            raise _OutOfBudget
        groups: dict[tuple[int, ...], list[str]] = {}
        for plan, todo in missing.items():
            if todo:
                groups.setdefault(tuple(todo), []).append(plan)
        for todo, group in groups.items():
            out = self.runner(list(group), list(todo))
            for plan in group:
                records = list(out[plan])
                if len(records) != len(todo):
                    raise RuntimeError(f"the runner returned {len(records)} records for {len(todo)} seeds of {plan}")
                for seed, record in zip(todo, records):
                    self.records[(plan, int(seed))] = record
        self.used += needed
        if needed:
            self.by_part[part] = self.by_part.get(part, 0) + needed

    def get(self, plan: str, seeds: Sequence[int]) -> list[TrialRecord]:
        return [self.records[(plan, int(s))] for s in seeds]


def _paired(a: Sequence[TrialRecord], b: Sequence[TrialRecord]) -> bool:
    return all(x.economy_digest == y.economy_digest and x.deaths == y.deaths for x, y in zip(a, b))


def _compare(
    mine: Sequence[TrialRecord],
    theirs: Sequence[TrialRecord],
    profile: PreferenceProfile,
    reference: Reference,
    level: float,
) -> Evidence:
    """The profile's full-utility difference ``mine - theirs`` (paired when the trials met the same draws, else
    Welch's interval), rounded as the search rounds evidence."""
    a = [utility(r, profile, reference) for r in mine]
    b = [utility(r, profile, reference) for r in theirs]
    if _paired(mine, theirs):
        return Evidence.of(paired_interval([x - y for x, y in zip(a, b)], level))
    return Evidence.of(welch_interval(a, b, level))


def _short(records: Sequence[TrialRecord]) -> list[bool]:
    return [bool(r.shortfall_years) for r in records]


def _adds_removes(rule: Sequence[TrialRecord], plan: Sequence[TrialRecord]) -> tuple[int, int]:
    with_rule, without = _short(rule), _short(plan)
    adds = sum(1 for x, y in zip(with_rule, without) if x and not y)
    removes = sum(1 for x, y in zip(with_rule, without) if y and not x)
    return adds, removes


# --------------------------------------------------------------------------------------------------
# The stage
# --------------------------------------------------------------------------------------------------


def _cpu_seconds() -> float:
    """CPU seconds of this process and its finished child processes."""
    try:
        import resource
    except ImportError:  # not on every platform
        return time.process_time()
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


@dataclass
class _Candidate:
    #: The rule's first step (a retirement delay of several people has one step per person in ``steps``).
    step: Step
    token: str
    plan: str
    steps: tuple[Step, ...] = ()
    error: str | None = None
    trials: int = 0
    shortfalls: int = 0
    adds: int = 0
    removes: int = 0
    gain: Evidence | None = None
    eligible: bool = False
    rank: int | None = None
    #: A retirement delay: screening futures in which it moved a retirement.
    fired: int = 0


def reactive_rules(
    spec: Any,
    result: SearchResult,
    *,
    profile: str | None = None,
    budget: ReactiveBudget | str | None = None,
    workers: int = 1,
    executor: Executor | None = None,
    runner: Runner | None = None,
    initializer: Callable[..., Any] | None = None,
    initargs: Sequence[Any] = (),
    heir_tax_rate: float = HEIR_TAX_RATE,
    tradeoffs: bool = False,
    policy_runner: PolicyRunner | None = None,
    limits: HouseholdLimits | None = None,
) -> ReactiveResult:
    """Run the reactive-rules stage after a search (see the module docstring).

    Args:
        spec: The household the search was run on (anything :func:`~life_model_gym.actions.steps.spec_data` accepts).
        result: The finished search; it is read, never changed.
        profile: Which of the result's profiles (default: its only one; a result with several needs a name).
        budget: A :class:`ReactiveBudget`, a name in :data:`REACTIVE_BUDGET_NAMES`, or None (``default``).
        workers: Processes to simulate in (a pool the stage starts and closes); the result does not depend on it.
        executor: A pool the caller owns, used instead of starting one.
        runner: Replaces the simulator (``runner(plan tokens, seeds) -> {token: records}``); tests use it.
        initializer, initargs: Run in each worker of a pool the stage starts (the adviser disables the network).
        heir_tax_rate: The heir's tax rate the trials use (the search's default).
        tradeoffs: Also try the trade-off remedies for a household not on track (off by default; see "Trade-off
            remedies"). With it off the stage and its result are exactly what they are without the option.
        policy_runner: Replaces the trade-off remedies' simulator (``policy_runner(plan token, kind, seeds, the
            plan's records by seed) -> records``); tests use it.
        limits: What the household rules out (default: the search's own, :attr:`~life_model_gym.oracle.search.SearchResult.limits`).
            A rule outside them is not tried, and a trade-off remedy outside them is listed with the reason.
    """
    started, cpu_started = time.perf_counter(), _cpu_seconds()
    if isinstance(budget, str):
        budget = reactive_budget_named(budget)
    budget = budget or ReactiveBudget()
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if profile is None:
        if len(result.profiles) != 1:
            raise ValueError(f"the result has {len(result.profiles)} profiles; name one")
        profile = next(iter(result.profiles))
    p = result.profiles[profile]
    plan = Plan.parse(p.plan_token)
    cap = budget.cap(result.budget.max_trials)
    base = {"profile": profile, "plan": plan.token(), "budget": budget, "max_trials": cap, "workers": int(workers)}

    def finish(**values: Any) -> ReactiveResult:
        if tradeoffs and values.get("tradeoffs") is None:
            values["tradeoffs"] = _no_tradeoffs("not_applicable")
        return ReactiveResult(
            **base,
            **values,
            wall_seconds=_r(time.perf_counter() - started, 2),
            cpu_seconds=_r(_cpu_seconds() - cpu_started, 2),
        )

    if not budget.enabled:
        return finish(kind=None, stopped="off")
    if p.status_after is None:
        return finish(kind=None, stopped="not_applicable")
    data = spec_data(spec)
    limits = result.limits if limits is None else limits
    kind = "prosperity" if p.status_after.within else "guardrail"
    if kind == "guardrail":
        sizes = tuple(-c for c in guardrail_cuts(p.remedies))
        conditions = GUARDRAIL_CONDITIONS
    else:
        sizes, conditions = PROSPERITY_RAISES, PROSPERITY_CONDITIONS
    sizes = tuple(pct for pct in sizes if limits.allows_spending(data, pct))
    candidates = [_candidate(data, plan, (_spend_rule(pct, c),)) for pct in sizes for c in conditions]
    valid = [c for c in candidates if c.error is None]
    shape = {"kind": kind, "sizes": tuple(int(v) for v in sizes), "conditions": tuple(conditions)}
    # A limit can rule out every spending rule and leave a retirement delay acceptable: the stage then goes on.
    goes_on = bool(limits) and kind == "guardrail" and (tradeoffs or budget.retire_rules)
    if not valid and not goes_on:
        return finish(**shape, stopped="no_candidates", candidates=tuple(_screen(c) for c in candidates))
    retire_cap = budget.retire_cap(result.budget.max_trials) if kind == "guardrail" else 0
    delays = [
        _candidate(data, plan, steps)
        for steps in (retire_rule_candidates(data) if retire_cap else [])
        if all(limits.allows_step(data, s) for s in steps)
    ]
    if delays:
        base["max_trials"] = cap + retire_cap
    tradeoff_cap = math.floor(TRADEOFF_SHARE * int(result.budget.max_trials)) if tradeoffs else 0
    use_tradeoffs = bool(tradeoffs) and kind == "guardrail"
    if use_tradeoffs:
        base["max_trials"] = base["max_trials"] + tradeoff_cap

    seeds = search_seeds(result.root_seed, result.budget)
    screening = list(seeds.screening)
    pilot_n = min(len(screening), max(2, round(len(screening) * budget.pilot)))
    if not budget.full_screen:
        screening = screening[:pilot_n]
    evaluation = list(seeds.evaluation)

    own_pool = runner is None and executor is None and workers > 1
    pool = (
        ProcessPoolExecutor(max_workers=workers, initializer=initializer, initargs=tuple(initargs))
        if own_pool
        else None
    )
    active = executor or pool
    if runner is None:

        def runner(plans: Sequence[str], run_seeds: Sequence[int]) -> Mapping[str, Sequence[TrialRecord]]:
            return run_paired(
                data,
                plans,
                run_seeds,
                scenario=result.scenario,
                workers=workers,
                executor=active,
                heir_tax_rate=heir_tax_rate,
            )

    trials = _Trials(runner, cap)
    if use_tradeoffs:
        if policy_runner is None:
            from .tradeoffs import run_tradeoff

            def policy_runner(
                plan_token: str,
                remedy: str,
                run_seeds: Sequence[int],
                written: Mapping[int, TrialRecord],
                guardrail: str | None = None,
            ) -> Sequence[TrialRecord]:
                return run_tradeoff(
                    data,
                    plan_token,
                    remedy,
                    run_seeds,
                    scenario=result.scenario,
                    heir_tax_rate=heir_tax_rate,
                    written=written,
                    reference=result.reference,
                    workers=workers,
                    executor=active,
                    guardrail=guardrail,
                )

        trials.runner = _routed(trials, runner, policy_runner)
    retirement = None
    traded = None
    try:
        outcome = _stage(
            trials, kind, p, result.reference, plan.token(), valid, screening, pilot_n, evaluation, budget, result
        )
        if not valid:
            outcome["stopped"] = "no_candidates"
        if delays:
            # The retirement delays' own allowance, after the spending rules (which never use it).
            trials.cap = trials.used + retire_cap
            retirement = _retire_stage(
                trials,
                p,
                result.reference,
                plan.token(),
                delays,
                screening,
                pilot_n,
                evaluation,
                budget,
                result,
                outcome.get("chosen"),
            )
            retirement = replace(
                retirement,
                names={pid: _name(data, pid) for pid in _targets(delays)},
                planned_ages={pid: _planned_age(data, pid) for pid in _targets(delays)},
                max_trials=retire_cap,
            )
        if use_tradeoffs:
            # The trade-off remedies' own allowance, after the rules above (which never use it); twice as much when
            # a guardrail is offered, since every remedy is then also tried with it.
            if outcome.get("chosen") is not None:
                base["max_trials"] = base["max_trials"] + tradeoff_cap
                tradeoff_cap *= 2
            trials.cap = trials.used + tradeoff_cap
            traded = _tradeoff_stage(
                trials,
                data,
                p,
                result.reference,
                plan.token(),
                screening,
                pilot_n,
                evaluation,
                budget,
                result,
                outcome.get("chosen"),
                tradeoff_cap,
                limits,
            )
    finally:
        if pool is not None:
            pool.shutdown()
    return finish(
        **shape,
        **outcome,
        retirement=retirement,
        tradeoffs=traded,
        candidates=tuple(_screen(c) for c in candidates),
        screening_trials=len(screening),
        pilot_trials=pilot_n,
        evaluation_trials=len(evaluation),
        trials=trials.used,
        trials_by_part=dict(trials.by_part),
    )


def _candidate(data: dict, plan: Plan, steps: tuple[Step, ...]) -> _Candidate:
    """A candidate rule of ``steps`` added to ``plan``, with the reason it cannot apply when it cannot."""
    with_rule = Plan((*plan.steps, *steps)).token()
    token = "+".join(s.token() for s in steps)
    candidate = _Candidate(step=steps[0], token=token, plan=with_rule, steps=tuple(steps))
    try:
        compile_with_rules(data, with_rule)
    except Exception as error:  # noqa: BLE001 - a rule that cannot apply is listed with the reason
        candidate.error = f"{type(error).__name__}: {error}"
    return candidate


def _targets(candidates: Sequence[_Candidate]) -> list[str]:
    return list(dict.fromkeys(s.target for c in candidates for s in c.steps))


def _name(data: dict, person_id: str) -> str:
    person = next((p for p in people(data) if p.get("id") == person_id), {})
    return str(person.get("name") or person_id)


def _planned_age(data: dict, person_id: str) -> float:
    person = next(p for p in people(data) if p.get("id") == person_id)
    return _r(planned_retirement_age(data, person), 4)


def _score(
    c: _Candidate,
    trials: _Trials,
    plan: str,
    seeds: Sequence[int],
    profile: PreferenceProfile,
    reference: Reference,
    level: float,
    target_share: float,
    kind: str,
) -> None:
    """A candidate's screening numbers on ``seeds`` (the plan and the candidate ran on them)."""
    mine, theirs = trials.get(c.plan, seeds), trials.get(plan, seeds)
    c.trials = len(seeds)
    c.shortfalls = sum(_short(mine))
    c.adds, c.removes = _adds_removes(mine, theirs)
    c.gain = _compare(mine, theirs, profile, reference, level)
    within = c.shortfalls <= target_share * len(seeds) + 1e-9
    if kind == "prosperity":
        c.eligible = within and c.adds == 0 and c.gain.mean > 0
    else:
        c.eligible = within


def _order(pool: Sequence[_Candidate]) -> list[_Candidate]:
    """The order of confirmation: eligible candidates by gain, then the others by fewest futures short, then by
    gain; within each group those that ran on all the screening seeds first."""

    def key(c: _Candidate) -> tuple:
        gain = c.gain.mean if c.gain is not None else -math.inf
        if c.eligible:
            return (0, -c.trials, 0, -gain, c.token)
        return (1, -c.trials, c.shortfalls, -gain, c.token)

    return sorted(pool, key=key)


def _screen_candidates(
    trials: _Trials,
    valid: Sequence[_Candidate],
    plan: str,
    screening: list[int],
    pilot_n: int,
    budget: ReactiveBudget,
    scorer: Callable[[_Candidate, Sequence[int]], None],
    parts: tuple[str, str],
    out: dict[str, Any],
) -> list[_Candidate]:
    """Screen ``valid`` (a pilot look for every candidate, then all the screening seeds for the ``keep`` best) and
    rank them; ``parts`` names the trials (reference, screening). Sets ``out["stopped"]`` when the cap stops a
    batch."""
    reference_part, screening_part = parts
    pilot = screening[:pilot_n]
    trials.run([plan], pilot, reference_part)
    ran = []
    for c in valid:
        if trials.fits([*(x.plan for x in ran), c.plan], pilot):
            ran.append(c)
        else:
            out["stopped"] = "budget"
    if ran:
        trials.run([c.plan for c in ran], pilot, screening_part)
    for c in ran:
        scorer(c, pilot)
    if len(screening) > pilot_n and ran:
        trials.run([plan], screening, reference_part)
        again = []
        for c in _order(ran)[: budget.keep]:
            if trials.fits([*(x.plan for x in again), c.plan], screening):
                again.append(c)
            else:
                out["stopped"] = "budget"
        if again:
            trials.run([c.plan for c in again], screening, screening_part)
        for c in again:
            scorer(c, screening)
    ranked = _order(ran)
    for i, c in enumerate(ranked):
        c.rank = i
    return ranked


def _screen(c: _Candidate) -> RuleScreen:
    return RuleScreen(
        step=c.token,
        plan=c.plan,
        trials=c.trials,
        shortfalls=c.shortfalls,
        adds_shortfall=c.adds,
        removes_shortfall=c.removes,
        gain=c.gain,
        eligible=c.eligible,
        rank=c.rank,
        error=c.error,
    )


def _stage(
    trials: _Trials,
    kind: str,
    p: Any,
    reference: Reference,
    plan: str,
    valid: list[_Candidate],
    screening: list[int],
    pilot_n: int,
    evaluation: list[int],
    budget: ReactiveBudget,
    result: SearchResult,
) -> dict[str, Any]:
    """Screen, rank, confirm and measure; the result's fields that depend on the trials."""
    profile = p.profile
    level = 1 - result.budget.alpha
    status_level = result.budget.status_level
    kmax = max_passing_count(len(evaluation), profile.shortfall_tolerance, status_level)
    target_share = max(kmax, 0) / len(evaluation) if evaluation else 0.0
    out: dict[str, Any] = {"stopped": "finished"}
    remedy = _remedy_reference(p.remedies) if kind == "guardrail" else None
    out["remedy"] = remedy

    def score(c: _Candidate, seeds: Sequence[int]) -> None:
        _score(c, trials, plan, seeds, profile, reference, level, target_share, kind)

    try:
        # The plan on the seeds every candidate is compared on, and on the evaluation seeds.
        trials.run([plan], screening[:pilot_n], "reference")
        trials.run([plan], evaluation, "reference")
        plan_records = trials.get(plan, evaluation)
        out["plan_status"] = shortfall_status(sum(_short(plan_records)), len(evaluation), profile, status_level)

        # Screening: a pilot look for every candidate, then all the screening seeds for the best few.
        ranked = _screen_candidates(
            trials, valid, plan, screening, pilot_n, budget, score, ("reference", "screening"), out
        )

        # Confirmation on the evaluation seeds.
        measured: list[RuleMeasure] = []
        queue = [c for c in ranked if c.eligible or kind == "guardrail"]
        for c in queue[: budget.confirm_most]:
            if not trials.fits([c.plan], evaluation):
                out["stopped"] = "budget"
                break
            trials.run([c.plan], evaluation, "confirmation")
            measure = _measure(c, trials.get(c.plan, evaluation), plan_records, kind, profile, reference, level, result)
            measured.append(measure)
            if measure.qualifies:
                break
        chosen = next((m for m in measured if m.qualifies), None)
        best = chosen
        if best is None and kind == "guardrail" and measured:
            best = max(measured, key=lambda m: (m.removes_shortfall, -m.status.high, m.gain.mean))
        out["measured"], out["chosen"], out["best"] = measured, chosen, best

        # The guardrail against the always-on remedy, on the same futures.
        if kind == "guardrail" and best is not None and remedy is not None:
            if trials.fits([remedy.plan], evaluation):
                trials.run([remedy.plan], evaluation, "remedy")
                versus = _compare(
                    trials.get(best.plan, evaluation), trials.get(remedy.plan, evaluation), profile, reference, level
                )
                best = _with_versus(best, versus)
                out["measured"] = [_with_versus(m, versus) if m.plan == best.plan else m for m in measured]
                out["best"] = best
                out["chosen"] = best if chosen is not None else None
            else:
                out["stopped"] = "budget"
    except _OutOfBudget:
        out["stopped"] = "budget"
    out["measured"] = tuple(out.get("measured", ()))
    return out


def _with_versus(m: RuleMeasure, versus: Evidence) -> RuleMeasure:
    return replace(m, versus_remedy=versus)


def _retire_stage(
    trials: _Trials,
    p: Any,
    reference: Reference,
    plan: str,
    delays: list[_Candidate],
    screening: list[int],
    pilot_n: int,
    evaluation: list[int],
    budget: ReactiveBudget,
    result: SearchResult,
    guardrail: RuleMeasure | None,
) -> RetireRules:
    """Screen, rank, confirm and measure the retirement delays as the spending guardrails are (a delay is eligible
    and sufficient by the guardrail's tests; one that moved no retirement on the screening seeds is not measured,
    being the plan itself there), then compare the one reported with the search's always-on later
    retirement for the same people and with the offered guardrail, on the evaluation seeds."""
    profile = p.profile
    level = 1 - result.budget.alpha
    status_level = result.budget.status_level
    kmax = max_passing_count(len(evaluation), profile.shortfall_tolerance, status_level)
    target_share = max(kmax, 0) / len(evaluation) if evaluation else 0.0
    valid = [c for c in delays if c.error is None]
    shape: dict[str, Any] = {"conditions": RETIRE_CONDITIONS, "cap_years": RETIRE_DELAY_CAP_YEARS}
    if not valid:
        return RetireRules(stopped="no_candidates", candidates=tuple(_screen(c) for c in delays), **shape)
    out: dict[str, Any] = {"stopped": "finished"}
    measured: list[RetireMeasure] = []
    chosen: RetireMeasure | None = None
    best: RetireMeasure | None = None
    remedy: RemedyReference | None = None

    def score(c: _Candidate, seeds: Sequence[int]) -> None:
        _score(c, trials, plan, seeds, profile, reference, level, target_share, "guardrail")
        records = trials.get(c.plan, seeds)
        c.fired = sum(1 for r in records if any(r.rule_years(s.token()) for s in c.steps))

    try:
        # The plan's trials are the spending rules' (a part of them the budget stopped is run here, and counted here).
        trials.run([plan], evaluation, "retire_reference")
        plan_records = trials.get(plan, evaluation)
        ranked = _screen_candidates(
            trials, valid, plan, screening, pilot_n, budget, score, ("retire_reference", "retire_screening"), out
        )
        # A delay that moved no retirement on the screening seeds was the plan itself there: it is not measured.
        fired = [c for c in ranked if c.fired]
        if ranked and not fired and out["stopped"] == "finished":
            out["stopped"] = "never_fired"
        for c in fired[: budget.confirm_most]:
            if not trials.fits([c.plan], evaluation):
                out["stopped"] = "budget"
                break
            trials.run([c.plan], evaluation, "retire_confirmation")
            m = _retire_measure(
                c, trials.get(c.plan, evaluation), plan_records, profile, reference, level, status_level
            )
            measured.append(m)
            if m.qualifies:
                break
        chosen = next((m for m in measured if m.qualifies), None)
        best = chosen
        if best is None and measured:
            best = max(measured, key=lambda m: (m.removes_shortfall, -m.status.high, m.gain.mean))
        if best is not None:
            mine = trials.get(best.plan, evaluation)
            if guardrail is not None:
                versus = _compare(mine, trials.get(guardrail.plan, evaluation), profile, reference, level)
                best = replace(best, versus_guardrail=versus)
            remedy = _retire_remedy(p.remedies, "+".join(best.targets))
            if remedy is not None:
                if trials.fits([remedy.plan], evaluation):
                    trials.run([remedy.plan], evaluation, "retire_remedy")
                    versus = _compare(mine, trials.get(remedy.plan, evaluation), profile, reference, level)
                    best = replace(best, versus_remedy=versus)
                else:
                    out["stopped"] = "budget"
    except _OutOfBudget:
        out["stopped"] = "budget"
    if best is not None:
        measured = [best if m.plan == best.plan else m for m in measured]
        chosen = best if chosen is not None else None
    return RetireRules(
        stopped=out["stopped"],
        candidates=tuple(_screen(c) for c in delays),
        measured=tuple(measured),
        chosen=chosen,
        best=best,
        remedy=remedy,
        guardrail=None if guardrail is None else guardrail.step,
        **shape,
    )


def _retire_measure(
    c: _Candidate,
    records: Sequence[TrialRecord],
    plan_records: Sequence[TrialRecord],
    profile: PreferenceProfile,
    reference: Reference,
    level: float,
    status_level: float,
) -> RetireMeasure:
    n = len(records)
    status = shortfall_status(sum(_short(records)), n, profile, status_level)
    adds, removes = _adds_removes(records, plan_records)
    gain = _compare(records, plan_records, profile, reference, level)
    # A delay of several people counts each person's years.
    years = [sum(len(r.rule_years(s.token())) for s in c.steps) for r in records]
    fired = [y for y in years if y > 0]
    return RetireMeasure(
        step=c.token,
        plan=c.plan,
        targets=tuple(s.target for s in c.steps),
        condition=str(c.step.timing.value),
        trials=n,
        status=status,
        gain=gain,
        versus_remedy=None,
        versus_guardrail=None,
        adds_shortfall=adds,
        removes_shortfall=removes,
        fired=len(fired),
        years_mean=_r(sum(years) / n, 2) if n else 0.0,
        years_fired_mean=_r(sum(fired) / len(fired), 2) if fired else 0.0,
        years_high=max(years, default=0),
        qualifies=bool(status.within),
    )


def _measure(
    c: _Candidate,
    records: Sequence[TrialRecord],
    plan_records: Sequence[TrialRecord],
    kind: str,
    profile: PreferenceProfile,
    reference: Reference,
    level: float,
    result: SearchResult,
) -> RuleMeasure:
    n = len(records)
    status = shortfall_status(sum(_short(records)), n, profile, result.budget.status_level)
    adds, removes = _adds_removes(records, plan_records)
    gain = _compare(records, plan_records, profile, reference, level)
    years = [len(r.rule_years(c.token)) for r in records]
    simulated = [len(r.years) for r in records]
    if kind == "prosperity":
        qualifies = status.within and adds == 0 and gain.mean > 0
    else:
        qualifies = status.within
    return RuleMeasure(
        step=c.token,
        plan=c.plan,
        pct=int(c.step.params[0]),
        condition=str(c.step.timing.value),
        trials=n,
        status=status,
        gain=gain,
        versus_remedy=None,
        adds_shortfall=adds,
        removes_shortfall=removes,
        years_mean=_r(sum(years) / n, 2) if n else 0.0,
        years_low=min(years) if years else 0,
        years_high=max(years) if years else 0,
        years_simulated=_r(sum(simulated) / n, 2) if n else 0.0,
        qualifies=bool(qualifies),
    )


# --------------------------------------------------------------------------------------------------
# Trade-off remedies
# --------------------------------------------------------------------------------------------------

#: ``policy_runner(plan token, kind, seeds, the plan's records by seed, guardrail token or None) -> [TrialRecord per
#: seed]``: a trade-off remedy on the plan, alone or with a spending guardrail (:func:`life_model_gym.baselines.adviser.tradeoffs.run_tradeoff`).
PolicyRunner = Callable[[str, str, Sequence[int], Mapping[int, TrialRecord], "str | None"], Sequence[TrialRecord]]


def _routed(trials: _Trials, runner: Runner, policy_runner: PolicyRunner) -> Runner:
    """``runner`` for plan tokens and ``policy_runner`` for trade-off keys, which get the plan's records of the
    seeds the stage already holds."""
    from .tradeoffs import is_tradeoff_key, split_tradeoff_key

    def run(plans: Sequence[str], run_seeds: Sequence[int]) -> Mapping[str, Sequence[TrialRecord]]:
        plain = [p for p in plans if not is_tradeoff_key(p)]
        out: dict[str, Sequence[TrialRecord]] = dict(runner(plain, run_seeds)) if plain else {}
        for key in plans:
            if is_tradeoff_key(key):
                plan_token, remedy, guardrail = split_tradeoff_key(key)
                written = {int(s): trials.records.get((plan_token, int(s))) for s in run_seeds}
                written = {s: r for s, r in written.items() if r is not None}
                out[key] = list(policy_runner(plan_token, remedy, list(run_seeds), written, guardrail))
        return out

    return run


def _no_tradeoffs(stopped: str, **values: Any) -> Tradeoffs:
    from .tradeoffs import BAND_RAISE, TUNED_RULE, band_threshold, delay_threshold, raise_threshold

    return Tradeoffs(
        stopped=stopped,
        rule=TUNED_RULE,
        band_years=_r(band_threshold(), 4),
        band_cut=BAND_CUT,
        band_raise=BAND_RAISE,
        raise_years=_r(raise_threshold(), 4),
        delay_years=_r(delay_threshold(), 4),
        delay_cap=RETIRE_DELAY_CAP_YEARS,
        **values,
    )


def _tradeoff_candidates(
    data: dict,
    plan: str,
    guardrail: str | None = None,
    limits: HouseholdLimits = NO_LIMITS,
    kinds: Sequence[str] = TRADEOFF_KINDS,
) -> list[_Candidate]:
    """The remedies of :data:`life_model_gym.baselines.adviser.tradeoffs.TRADEOFF_KINDS` on ``plan``, with the reason one cannot apply; with
    ``guardrail`` (the offered guardrail's step token), each remedy alone and then each with the guardrail
    (``<kind>+guardrail``). ``kinds`` are the remedies the profile allows
    (:func:`life_model_gym.baselines.adviser.tradeoffs.allowed_tradeoffs`); one outside ``limits`` is listed with the reason."""
    from life_model_gym.envs.spec_env import MAX_ADULTS

    from .tradeoffs import TRADEOFF_LEVERS, guardrail_playable, tradeoff_key

    adults = len(people(data))
    working = bool(_working_adults(data))
    out = []
    options = [(remedy, None) for remedy in kinds]
    if guardrail is not None:
        options += [(remedy, guardrail) for remedy in kinds]
    for remedy, with_rule in options:
        token = remedy if with_rule is None else f"{remedy}{WITH_GUARDRAIL}"
        c = _Candidate(step=None, token=token, plan=tradeoff_key(plan, remedy, with_rule))  # type: ignore[arg-type]
        if not 1 <= adults <= MAX_ADULTS:
            c.error = f"the decision environment takes households of 1 to {MAX_ADULTS} adults, not {adults}"
        elif "retire" in TRADEOFF_LEVERS[remedy] and not working:
            c.error = "nobody works with a planned retirement ahead"
        elif "retire" in TRADEOFF_LEVERS[remedy] and not all(
            limits.allows_delay(data, p["id"]) for p in _working_adults(data)
        ):
            c.error = "it could keep someone working past the household's limit"
        elif "spend" in TRADEOFF_LEVERS[remedy] and not limits.allows_spending(data, BAND_CUT):
            c.error = "it could cut living spending below the household's limit"
        elif with_rule is not None and "spend" in TRADEOFF_LEVERS[remedy] and not guardrail_playable(with_rule):
            c.error = "the guardrail's cut is not a level of the decision environment's spending lever"
        out.append(c)
    return out


def _spend_years(record: TrialRecord) -> tuple[int, int]:
    """Years a trade-off remedy cut, and raised, living spending (from its ``rules_active``)."""
    cut = raised = 0
    for token, years in record.rules_active:
        family, _, rest = token.partition(":")
        if family != "spend":
            continue
        pct = int(rest.split("@", 1)[0].rsplit(":", 1)[-1])
        if pct < 0:
            cut += len(years)
        elif pct > 0:
            raised += len(years)
    return cut, raised


def _tradeoff_measure(
    c: _Candidate,
    records: Sequence[TrialRecord],
    plan_records: Sequence[TrialRecord],
    profile: PreferenceProfile,
    reference: Reference,
    level: float,
    plain: float,
    status_level: float,
    guardrail: Sequence[TrialRecord] | None,
    guardrail_step: str | None = None,
) -> TradeoffMeasure:
    from life_model_gym.reward.objective import utility_parts, work_years

    n = len(records)
    adds, removes = _adds_removes(records, plan_records)
    gain = _compare(records, plan_records, profile, reference, level)
    work = [work_years(r, w) for r, w in zip(records, plan_records)]
    spend = [_spend_years(r) for r in records]
    living = []
    for r, w in zip(records, plan_records):
        mine, theirs = float(sum(r.living_or_total)), float(sum(w.living_or_total))
        living.append(100.0 * (mine / theirs - 1.0) if theirs > 0 else 0.0)
    terms: dict[str, float] = {}
    for name in ("consumption", "shortfall", "bequest", "leisure"):
        diffs = [
            utility_parts(r, profile, reference)[name] - utility_parts(w, profile, reference)[name]
            for r, w in zip(records, plan_records)
        ]
        terms[name] = _r(sum(diffs) / n, _GAIN_DP) if n else 0.0
    delayed = sum(1 for r in records if any(t.startswith("retire:") and y for t, y in r.rules_active))
    confirmed = gain.low > 0 and adds == 0
    versus_offer, adds_offer, removes_offer = None, 0, 0
    if guardrail is not None:
        # Against the adviser's own offer (the plan with the guardrail), by the same rule.
        versus_offer = _compare(records, guardrail, profile, reference, level)
        adds_offer, removes_offer = _adds_removes(records, guardrail)
        confirmed = confirmed and versus_offer.low > 0 and adds_offer == 0
    return TradeoffMeasure(
        kind=c.token,
        key=c.plan,
        trials=n,
        status=shortfall_status(sum(_short(records)), n, profile, status_level),
        gain=gain,
        versus_guardrail=None if guardrail is None else _compare(records, guardrail, profile, reference, plain),
        adds_shortfall=adds,
        removes_shortfall=removes,
        confirmed=bool(confirmed),
        work_years_mean=_r(sum(work) / n, 2) if n else 0.0,
        work_years_high=_r(max(work, default=0.0), 2),
        delayed=delayed,
        cut_years_mean=_r(sum(x for x, _ in spend) / n, 2) if n else 0.0,
        raised_years_mean=_r(sum(y for _, y in spend) / n, 2) if n else 0.0,
        living_pct=_r(sum(living) / n, 2) if n else 0.0,
        terms=terms,
        guardrail=guardrail_step if c.token.endswith(WITH_GUARDRAIL) else None,
        versus_offer=versus_offer,
        adds_vs_offer=adds_offer,
        removes_vs_offer=removes_offer,
    )


def _tradeoff_stage(
    trials: _Trials,
    data: dict,
    p: Any,
    reference: Reference,
    plan: str,
    screening: list[int],
    pilot_n: int,
    evaluation: list[int],
    budget: ReactiveBudget,
    result: SearchResult,
    guardrail: RuleMeasure | None,
    cap: int,
    limits: HouseholdLimits = NO_LIMITS,
) -> Tradeoffs:
    """Screen, rank and confirm the trade-off remedies (see "Trade-off remedies" in the module docstring)."""
    profile = p.profile
    plain = 1 - result.budget.alpha
    status_level = result.budget.status_level
    offer = None if guardrail is None else guardrail.plan
    candidates = _tradeoff_candidates(
        data, plan, None if guardrail is None else guardrail.step, limits, allowed_tradeoffs(profile.name)
    )
    valid = [c for c in candidates if c.error is None]
    if not valid:
        return _no_tradeoffs("no_candidates", candidates=tuple(_screen(c) for c in candidates), max_trials=cap)
    # Each confirmation is a two-sided test at 1 - alpha / m: by the union bound the chance that any remedy whose
    # expected gain is not positive is confirmed is at most alpha / 2, as for the search's steps. With a guardrail
    # offered a remedy must also pass that test against the offer, so the bound holds against the offer too.
    level = 1 - result.budget.alpha / len(valid)
    used = trials.used
    out: dict[str, Any] = {"stopped": "finished"}
    measured: list[TradeoffMeasure] = []

    def score(c: _Candidate, seeds: Sequence[int]) -> None:
        mine, theirs = trials.get(c.plan, seeds), trials.get(plan, seeds)
        c.trials = len(seeds)
        c.shortfalls = sum(_short(mine))
        c.adds, c.removes = _adds_removes(mine, theirs)
        c.gain = _compare(mine, theirs, profile, reference, plain)
        c.eligible = c.adds == 0 and c.gain.mean > 0
        if offer is not None:
            against = trials.get(offer, seeds)
            adds, _ = _adds_removes(mine, against)
            c.eligible = c.eligible and adds == 0 and _compare(mine, against, profile, reference, plain).mean > 0

    try:
        trials.run([plan], evaluation, "tradeoff_reference")
        if offer is not None:
            trials.run([offer], [*screening, *evaluation], "tradeoff_reference")
        plan_records = trials.get(plan, evaluation)
        ranked = _screen_candidates(
            trials, valid, plan, screening, pilot_n, budget, score, ("tradeoff_reference", "tradeoff_screening"), out
        )
        guard = None if offer is None else trials.get(offer, evaluation)
        for c in [c for c in ranked if c.eligible]:
            if not trials.fits([c.plan], evaluation):
                out["stopped"] = "budget"
                break
            trials.run([c.plan], evaluation, "tradeoff_confirmation")
            measured.append(
                _tradeoff_measure(
                    c,
                    trials.get(c.plan, evaluation),
                    plan_records,
                    profile,
                    reference,
                    level,
                    plain,
                    status_level,
                    guard,
                    None if guardrail is None else guardrail.step,
                )
            )
    except _OutOfBudget:
        out["stopped"] = "budget"
    return _no_tradeoffs(
        out["stopped"],
        level=_r(level, 6),
        candidates=tuple(_screen(c) for c in candidates),
        measured=tuple(measured),
        offered=tuple(m.kind for m in measured if m.confirmed),
        guardrail=None if guardrail is None else guardrail.step,
        trials=trials.used - used,
        max_trials=cap,
    )
