# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The adviser's result types: :class:`Advice` and its parts, each with ``to_dict`` / ``from_dict``.

Every type is a frozen dataclass of plain values (statuses and evidence are :class:`life_model_gym.oracle.search.Status` and
:class:`life_model_gym.oracle.search.Evidence`), so :meth:`Advice.to_dict` is JSON-safe and :meth:`Advice.from_dict` rebuilds an
equal object. :func:`life_model_gym.baselines.adviser.advise.advise` makes them; :mod:`life_model_gym.baselines.adviser.advise_text` writes them in words.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from life_model_gym.oracle.limits import NO_LIMITS, HouseholdLimits
from life_model_gym.oracle.search import Evidence, Status

from .advise_text import render_text
from .final_check import FinalCheck
from .reactive import ReactiveResult

__all__ = [
    "ADVICE_VERSION",
    "Advice",
    "Considered",
    "Evaluation",
    "HeadroomAdvice",
    "HeadroomLadder",
    "PersonAges",
    "PlanCheckAdvice",
    "Rejection",
    "RemedyAdvice",
    "RemedyChoice",
    "ShortfallTiming",
    "Spread",
    "StepAdvice",
]

#: Version of the :meth:`Advice.to_dict` layout and of what the adviser finds. 6: the spending bands can be combined with
#: every guardrail cut, since the environment has every level.
ADVICE_VERSION = 6


# --------------------------------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------------------------------


def _status(data: Mapping[str, Any] | None) -> Status | None:
    return None if data is None else Status.from_dict(data)


def _dump(status: Status | Evidence | None) -> dict[str, Any] | None:
    return None if status is None else asdict(status)


@dataclass(frozen=True)
class Spread:
    """The lowest, median and highest of some per-future values."""

    low: float
    median: float
    high: float

    @classmethod
    def of(cls, values: Sequence[float]) -> Spread:
        ordered = sorted(float(v) for v in values)
        return cls(round(ordered[0], 2), round(float(statistics.median(ordered)), 2), round(ordered[-1], 2))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Spread:
        return cls(float(data["low"]), float(data["median"]), float(data["high"]))


@dataclass(frozen=True)
class PersonAges:
    """A person's age in the first short year of the futures that ran short while they were alive."""

    person: str
    name: str
    low: float
    median: float
    high: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PersonAges:
        return cls(
            str(data["person"]), str(data["name"]), float(data["low"]), float(data["median"]), float(data["high"])
        )


@dataclass(frozen=True)
class ShortfallTiming:
    """When the futures that run short do so, counted from their trial records.

    Attributes:
        trials: Futures examined.
        trials_short: Futures with at least one shortfall year.
        first_year: The first short year of each future that runs short.
        first_age: Each person's age in that year, over the futures in which they were alive then.
        short_years: Shortfall years over all futures.
        busiest: ``(first year, last year, short years)`` of the five-year stretch (from the start year) holding
            the most short years, or None.
        years_short: Short years per future that runs short.
        amount_short: Per future that runs short, the sum over its short years of the shortfall the engine records
            (start-year money). A balance carried into later years counts again each year, so this is a measure of
            how deep the hole gets, not a total of bills; the text report leaves it out.
        years_while_working: Short years in which someone in the household still worked.
        after_a_death: Futures that run short in which someone had died before the first short year (None for a
            one-person household).
    """

    trials: int
    trials_short: int
    first_year: Spread
    first_age: tuple[PersonAges, ...]
    short_years: int
    busiest: tuple[int, int, int] | None
    years_short: Spread
    amount_short: Spread
    years_while_working: int
    after_a_death: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "trials_short": self.trials_short,
            "first_year": asdict(self.first_year),
            "first_age": [asdict(a) for a in self.first_age],
            "short_years": self.short_years,
            "busiest": None if self.busiest is None else list(self.busiest),
            "years_short": asdict(self.years_short),
            "amount_short": asdict(self.amount_short),
            "years_while_working": self.years_while_working,
            "after_a_death": self.after_a_death,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShortfallTiming:
        busiest = data.get("busiest")
        after = data.get("after_a_death")
        return cls(
            trials=int(data["trials"]),
            trials_short=int(data["trials_short"]),
            first_year=Spread.from_dict(data["first_year"]),
            first_age=tuple(PersonAges.from_dict(a) for a in data["first_age"]),
            short_years=int(data["short_years"]),
            busiest=None if busiest is None else (int(busiest[0]), int(busiest[1]), int(busiest[2])),
            years_short=Spread.from_dict(data["years_short"]),
            amount_short=Spread.from_dict(data["amount_short"]),
            years_while_working=int(data["years_while_working"]),
            after_a_death=None if after is None else int(after),
        )


@dataclass(frozen=True)
class Evaluation:
    """Where the household as written stands under one profile.

    Attributes:
        profile: The profile's name.
        status: The status and its exact interval (:class:`life_model_gym.oracle.search.Status`).
        trials: Futures simulated.
        shortfall_share: Share of them with at least one shortfall year.
        terminal_p10, terminal_p50, terminal_p90: Percentiles of wealth left at the end, after an heir's tax on
            pre-tax money (start-year money).
        timing: When shortfalls happen, counted on the same futures as ``status`` (None when no future runs short,
            or the search gave no records to count them from).
    """

    profile: str
    status: Status
    trials: int
    shortfall_share: float
    terminal_p10: float
    terminal_p50: float
    terminal_p90: float
    timing: ShortfallTiming | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "status": asdict(self.status),
            "trials": self.trials,
            "shortfall_share": self.shortfall_share,
            "terminal_p10": self.terminal_p10,
            "terminal_p50": self.terminal_p50,
            "terminal_p90": self.terminal_p90,
            "timing": None if self.timing is None else self.timing.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Evaluation:
        timing = data.get("timing")
        return cls(
            profile=str(data["profile"]),
            status=Status.from_dict(data["status"]),
            trials=int(data["trials"]),
            shortfall_share=float(data["shortfall_share"]),
            terminal_p10=float(data["terminal_p10"]),
            terminal_p50=float(data["terminal_p50"]),
            terminal_p90=float(data["terminal_p90"]),
            timing=None if timing is None else ShortfallTiming.from_dict(timing),
        )


@dataclass(frozen=True)
class StepAdvice:
    """A supported step: its token, its meaning, when it takes effect and its evidence (the marginal gain in the
    profile's efficiency score, in years of the household's living spending, on confirmation futures)."""

    step: str
    family: str
    description: str
    year: int
    month: int
    evidence: Evidence
    basis: str = "supported"

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "family": self.family,
            "description": self.description,
            "year": self.year,
            "month": self.month,
            "evidence": asdict(self.evidence),
            "basis": self.basis,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StepAdvice:
        return cls(
            step=str(data["step"]),
            family=str(data["family"]),
            description=str(data["description"]),
            year=int(data["year"]),
            month=int(data["month"]),
            evidence=Evidence.from_dict(data["evidence"]),
            basis=str(data.get("basis", "supported")),
        )


@dataclass(frozen=True)
class PlanCheckAdvice:
    """The search's check of the whole plan against the household as written, on the evaluation futures.

    Attributes:
        evidence: The plan's paired gain in the profile's efficiency score over the household as written, on the
            evaluation futures, with the search's plain two-sided ``1 - alpha`` interval. It is the gain of the plan
            as it stands after any ``dropped`` steps; when the check dropped every step, it is the gain of the plan
            as the search assembled it (all its accepted steps), the measurement that made the check drop them.
            None when the search's check recorded no evidence.
        adds_shortfall: Futures that run short with the plan and not as written.
        removes_shortfall: Futures that run short as written and not with the plan.
        dropped: Steps the check removed from the end of the plan because the whole plan did not come out ahead
            with them (it only ever removes steps), and ``dropped_words``, the same in words.
    """

    evidence: Evidence | None
    adds_shortfall: int
    removes_shortfall: int
    dropped: tuple[str, ...] = ()
    dropped_words: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence": _dump(self.evidence),
            "adds_shortfall": self.adds_shortfall,
            "removes_shortfall": self.removes_shortfall,
            "dropped": list(self.dropped),
            "dropped_words": list(self.dropped_words),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlanCheckAdvice:
        evidence = data.get("evidence")
        return cls(
            evidence=None if evidence is None else Evidence.from_dict(evidence),
            adds_shortfall=int(data["adds_shortfall"]),
            removes_shortfall=int(data["removes_shortfall"]),
            dropped=tuple(data.get("dropped", ())),
            dropped_words=tuple(data.get("dropped_words", ())),
        )


@dataclass(frozen=True)
class RemedyChoice:
    """One remedy level: the change, in tokens and in words, the status with it and the profile's full-utility
    gain of it over the plan (None when not measured)."""

    lever: str
    target: str
    unit: str
    value: float
    steps: tuple[str, ...]
    description: str
    status: Status | None
    gain: Evidence | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lever": self.lever,
            "target": self.target,
            "unit": self.unit,
            "value": self.value,
            "steps": list(self.steps),
            "description": self.description,
            "status": _dump(self.status),
            "gain": _dump(self.gain),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RemedyChoice:
        gain = data.get("gain")
        return cls(
            lever=str(data["lever"]),
            target=str(data["target"]),
            unit=str(data["unit"]),
            value=float(data["value"]),
            steps=tuple(data["steps"]),
            description=str(data["description"]),
            status=_status(data.get("status")),
            gain=None if gain is None else Evidence.from_dict(gain),
        )


@dataclass(frozen=True)
class RemedyAdvice:
    """What it would take to bring a household that is not on track within its tolerance.

    ``basis``: ``sufficient`` (``chosen`` is the smallest sufficient change; ``alternatives`` the other levers'
    answers), ``none_sufficient`` (nothing on the grid suffices; ``best`` is the closest) or ``none_applies``.
    ``not_worth_it``: the chosen change's full-utility gain has an interval entirely below zero.
    """

    basis: str
    chosen: RemedyChoice | None
    alternatives: tuple[RemedyChoice, ...]
    best: RemedyChoice | None
    not_worth_it: bool
    complete: bool
    status: Status | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "basis": self.basis,
            "chosen": None if self.chosen is None else self.chosen.to_dict(),
            "alternatives": [a.to_dict() for a in self.alternatives],
            "best": None if self.best is None else self.best.to_dict(),
            "not_worth_it": self.not_worth_it,
            "complete": self.complete,
            "status": _dump(self.status),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RemedyAdvice:
        chosen, best = data.get("chosen"), data.get("best")
        return cls(
            basis=str(data["basis"]),
            chosen=None if chosen is None else RemedyChoice.from_dict(chosen),
            alternatives=tuple(RemedyChoice.from_dict(a) for a in data["alternatives"]),
            best=None if best is None else RemedyChoice.from_dict(best),
            not_worth_it=bool(data["not_worth_it"]),
            complete=bool(data["complete"]),
            status=_status(data.get("status")),
        )


@dataclass(frozen=True)
class HeadroomLadder:
    """One headroom measurement: the largest change within the tolerance (``value``; 0 when even the smallest is
    outside it, None when the budget stopped it first), its status, and the next level up and its status."""

    lever: str
    target: str
    name: str
    unit: str
    value: float | None
    words: str
    status: Status | None
    next_value: float | None
    next_words: str
    next_status: Status | None
    complete: bool
    top_of_grid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "lever": self.lever,
            "target": self.target,
            "name": self.name,
            "unit": self.unit,
            "value": self.value,
            "words": self.words,
            "status": _dump(self.status),
            "next_value": self.next_value,
            "next_words": self.next_words,
            "next_status": _dump(self.next_status),
            "complete": self.complete,
            "top_of_grid": self.top_of_grid,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HeadroomLadder:
        value, nxt = data.get("value"), data.get("next_value")
        return cls(
            lever=str(data["lever"]),
            target=str(data["target"]),
            name=str(data["name"]),
            unit=str(data["unit"]),
            value=None if value is None else float(value),
            words=str(data["words"]),
            status=_status(data.get("status")),
            next_value=None if nxt is None else float(nxt),
            next_words=str(data["next_words"]),
            next_status=_status(data.get("next_status")),
            complete=bool(data["complete"]),
            top_of_grid=bool(data["top_of_grid"]),
        )


@dataclass(frozen=True)
class HeadroomAdvice:
    """How far a household on track could go: one ladder for spending and one per working adult's retirement;
    ``not_evaluated`` names the ladders the budget left out (not measured, which is not the same as no room)."""

    trials: int
    resolution: float
    ladders: tuple[HeadroomLadder, ...]
    not_evaluated: tuple[str, ...]
    names: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "resolution": self.resolution,
            "ladders": [ladder.to_dict() for ladder in self.ladders],
            "not_evaluated": list(self.not_evaluated),
            "names": dict(self.names),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HeadroomAdvice:
        return cls(
            trials=int(data["trials"]),
            resolution=float(data["resolution"]),
            ladders=tuple(HeadroomLadder.from_dict(x) for x in data["ladders"]),
            not_evaluated=tuple(data["not_evaluated"]),
            names={str(k): str(v) for k, v in (data.get("names") or {}).items()},
        )


@dataclass(frozen=True)
class Rejection:
    """A step asked for that was not scored: ``reason`` is ``not_a_step`` (does not parse), ``not_applicable``
    (does not compile on this household), ``preference`` (a ``spend`` or ``retire`` step) or ``no_effect``
    (compiles to the household as written)."""

    step: str
    reason: str
    detail: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Rejection:
        return cls(str(data["step"]), str(data["reason"]), str(data.get("detail", "")))


@dataclass(frozen=True)
class Considered:
    """Which steps were considered.

    Attributes:
        every_step: Whether every applicable step was considered (no list was given).
        asked: The steps asked for (tokens), when a list was given.
        rejected: Steps asked for that were not scored, with the reason.
        candidates: Candidates the search was given.
        scored: Candidates the search simulated.
        not_scored: Candidates the trial budget stopped before they were simulated.
    """

    every_step: bool
    asked: tuple[str, ...]
    rejected: tuple[Rejection, ...]
    candidates: int
    scored: int
    not_scored: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "every_step": self.every_step,
            "asked": list(self.asked),
            "rejected": [asdict(r) for r in self.rejected],
            "candidates": self.candidates,
            "scored": self.scored,
            "not_scored": self.not_scored,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Considered:
        return cls(
            every_step=bool(data["every_step"]),
            asked=tuple(data["asked"]),
            rejected=tuple(Rejection.from_dict(r) for r in data["rejected"]),
            candidates=int(data["candidates"]),
            scored=int(data["scored"]),
            not_scored=int(data["not_scored"]),
        )


@dataclass(frozen=True)
class Advice:
    """Everything the adviser found for one household and profile (see the module docstring).

    Attributes:
        household_name: The spec's ``meta.name``.
        spec_digest: The search's digest of the spec (identifies the household without holding it).
        profile, profile_description: The profile.
        evaluation: Where the household as written stands.
        reference_consumption: The household's yearly living spending the scores are measured in.
        basis: One of :data:`BASES`.
        search_basis: The search's own basis (``clear``, ``equivalent`` or ``no_viable``).
        next_step: The supported step taking effect now with the largest gain, or None.
        future_steps: The other supported steps, in the order they take effect.
        proven_steps: Every step with evidence (with ``no_viable`` these are not offered).
        status_with_plan: The status with the supported steps.
        plan_check: The search's check of the whole plan on the evaluation futures (None from an older search).
        remedies: When the household is not on track with the steps, else None.
        headroom: When it is on track with the steps, else None.
        considered: Which steps were considered.
        trials: Futures the search simulated (the reactive-rules stage counts its own in ``reactive``).
        budget_name, budget: The search budget (its name and fields); ``budget_exhausted``: it ran out somewhere.
        trial_seed: Root seed of the trials.
        wall_seconds, workers: Timing (left out of :meth:`to_dict` unless asked for).
        reactive: The reactive-rules stage after the search (:class:`life_model_gym.baselines.adviser.reactive.ReactiveResult`): a spending
            guardrail and, when someone still works, a retirement delay for a household not on track, or a rule to
            spend more when savings are ample for one on track; None when the stage was skipped (and in advice of
            version 2). It carries its own layout version; advice of this version holds either (a stage result of
            version 1 has no retirement delays).
        final: The plan and every offer measured once on futures nothing was chosen on
            (:class:`life_model_gym.baselines.adviser.final_check.FinalCheck`); None when that check was skipped.
        limits: What the household ruled out (:class:`life_model_gym.oracle.limits.HouseholdLimits`).
    """

    household_name: str
    spec_digest: str
    profile: str
    profile_description: str
    evaluation: Evaluation
    reference_consumption: float
    basis: str
    search_basis: str
    next_step: StepAdvice | None
    future_steps: tuple[StepAdvice, ...]
    proven_steps: tuple[StepAdvice, ...]
    status_with_plan: Status | None
    plan_check: PlanCheckAdvice | None
    remedies: RemedyAdvice | None
    headroom: HeadroomAdvice | None
    considered: Considered
    trials: int
    budget_name: str
    budget: dict[str, Any]
    budget_exhausted: bool
    trial_seed: int
    wall_seconds: float = 0.0
    workers: int = 1
    reactive: ReactiveResult | None = None
    final: FinalCheck | None = None
    limits: HouseholdLimits = NO_LIMITS
    version: int = field(default=ADVICE_VERSION)

    def to_dict(self, *, timing: bool = False) -> dict[str, Any]:
        """Plain JSON-safe data. The same household, profile, steps, budget and seed give the same dict for any
        number of workers; ``timing=True`` adds the wall time and the worker count."""
        out = {
            "version": self.version,
            "household_name": self.household_name,
            "spec_digest": self.spec_digest,
            "profile": self.profile,
            "profile_description": self.profile_description,
            "evaluation": self.evaluation.to_dict(),
            "reference_consumption": self.reference_consumption,
            "basis": self.basis,
            "search_basis": self.search_basis,
            "next_step": None if self.next_step is None else self.next_step.to_dict(),
            "future_steps": [s.to_dict() for s in self.future_steps],
            "proven_steps": [s.to_dict() for s in self.proven_steps],
            "status_with_plan": _dump(self.status_with_plan),
            "plan_check": None if self.plan_check is None else self.plan_check.to_dict(),
            "remedies": None if self.remedies is None else self.remedies.to_dict(),
            "headroom": None if self.headroom is None else self.headroom.to_dict(),
            "considered": self.considered.to_dict(),
            "trials": self.trials,
            "budget_name": self.budget_name,
            "budget": json.loads(json.dumps(self.budget)),
            "budget_exhausted": self.budget_exhausted,
            "trial_seed": self.trial_seed,
            "reactive": None if self.reactive is None else self.reactive.to_dict(timing=False),
            "final": None if self.final is None else self.final.to_dict(),
            "limits": self.limits.to_dict() if self.limits else None,
        }
        if timing:
            out["wall_seconds"] = self.wall_seconds
            out["workers"] = self.workers
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Advice:
        version = int(data.get("version", ADVICE_VERSION))
        if version != ADVICE_VERSION:
            raise ValueError(f"advice version {version} is not {ADVICE_VERSION}; run the adviser again")
        nxt, remedies, headroom = data.get("next_step"), data.get("remedies"), data.get("headroom")
        reactive = data.get("reactive")
        return cls(
            household_name=str(data["household_name"]),
            spec_digest=str(data["spec_digest"]),
            profile=str(data["profile"]),
            profile_description=str(data["profile_description"]),
            evaluation=Evaluation.from_dict(data["evaluation"]),
            reference_consumption=float(data["reference_consumption"]),
            basis=str(data["basis"]),
            search_basis=str(data["search_basis"]),
            next_step=None if nxt is None else StepAdvice.from_dict(nxt),
            future_steps=tuple(StepAdvice.from_dict(s) for s in data["future_steps"]),
            proven_steps=tuple(StepAdvice.from_dict(s) for s in data["proven_steps"]),
            status_with_plan=_status(data.get("status_with_plan")),
            plan_check=None if data.get("plan_check") is None else PlanCheckAdvice.from_dict(data["plan_check"]),
            remedies=None if remedies is None else RemedyAdvice.from_dict(remedies),
            headroom=None if headroom is None else HeadroomAdvice.from_dict(headroom),
            considered=Considered.from_dict(data["considered"]),
            trials=int(data["trials"]),
            budget_name=str(data["budget_name"]),
            budget=json.loads(json.dumps(data["budget"])),
            budget_exhausted=bool(data["budget_exhausted"]),
            trial_seed=int(data["trial_seed"]),
            wall_seconds=float(data.get("wall_seconds", 0.0)),
            workers=int(data.get("workers", 1)),
            reactive=None if reactive is None else ReactiveResult.from_dict(reactive),
            final=None if data.get("final") is None else FinalCheck.from_dict(data["final"]),
            limits=HouseholdLimits.from_dict(data.get("limits")),
            version=version,
        )

    def to_json(self, *, timing: bool = False, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(timing=timing), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> Advice:
        return cls.from_dict(json.loads(text))

    def to_text(self) -> str:
        """A plain-language report a non-expert can read: where the household stands, the next step and the
        future steps in words with their evidence, and the remedies or headroom."""
        return render_text(self)
