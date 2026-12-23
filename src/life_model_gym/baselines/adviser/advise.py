# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The adviser: where a household stands, its next step and its future steps, from simulation on this machine.

:func:`advise` takes any household spec (a path, YAML or JSON text, a dict or a ``Spec``) and a preference profile,
runs one search (:func:`life_model_gym.oracle.search.search_household`) and returns an :class:`Advice` that answers three
questions:

* **Where does the household stand?** (:class:`Evaluation`) The status of the household as written (``on_track``,
  ``at_risk`` or ``failing``) with its interval, the share of simulated futures with a shortfall year, the 10th,
  50th and 90th percentiles of wealth left at the end, and, when some futures run short, *when*: the first short
  year and each person's age then, the busiest five-year stretch, how many short years come while someone still
  works, and how often a death came first. Each of these is a count over the trial records; none is a diagnosis.
* **What is the next step?** The supported efficiency step that takes effect now with the largest gain, with its
  evidence (gain, interval, trials).
* **What are the future steps?** The other supported steps, in the order they take effect.

After the search, :func:`advise` runs the reactive-rules stage (:mod:`life_model_gym.baselines.adviser.reactive`, skipped with
``reactive=False`` or ``--no-reactive``): for a household not on track with its steps, the spending guardrail (a
cut only in years that start with savings running low or the stock market well below its peak) that brings it
within its tolerance, against the always-on remedy, and, with ``retire_rules=True`` or ``--retire-rules`` when
someone still works, a retirement delay (working up to three years longer only while savings are low when the
retirement comes) against the always-on later retirement and the guardrail; for one on track, a rule to spend more in years that start with ample savings, offered only if it
adds a shortfall to no evaluation future. With ``tradeoffs=True`` or ``--tradeoffs``, a household not on track also
gets the trade-off remedies of a rule tuned on generated households (more years of work while savings are short,
or spending by savings bands), each offered only when confirmed for this household and worded as a choice, not as a
step. It never changes the search's answer.

It also carries the search's **remedies** (the smallest change of spending or working years that brings a household
that is not on track within the profile's tolerance, flagged ``not_worth_it`` when the profile values the change
below the risk it removes) and **headroom** (how much more a household on track could spend, or how much earlier
each worker could retire). :attr:`Advice.basis` says which kind of answer it is:

* ``supported``: at least one step has evidence;
* ``no_evidence``: nothing was shown to help, but something was not ruled out (the search's ``equivalent``): keep
  the household as written;
* ``nothing_helps``: every step tried was shown not to help (the search's ``clear`` with an empty plan);
* ``nothing_verified``: no step was simulated (none of the steps asked for was usable, or the household has
  no applicable step);
* ``no_viable``: the household is failing even with the largest remedy tried, so no step is offered.

:func:`evaluate`, :func:`next_step` and :func:`future_steps` answer one question each; :func:`advise` answers all of
them from one search, so call it when more than one answer is wanted.

Asking about certain steps
--------------------------

``advise(..., steps=[...])`` considers only those steps (tokens or :class:`~life_model_gym.actions.steps.Step` objects) instead of
every one that applies. The simulator still decides: a step left out is missed, and one asked for is never recommended
without evidence. A step that does not parse, does not apply to the household, changes spending or working years (a
preference, not a step) or changes nothing is listed in :attr:`Considered.rejected` with its reason; it never stops the
run.

Local only, and private
-----------------------

Every call runs under :func:`life_model_gym.guards.network_disabled`: opening a network socket or resolving a name
raises, and an attempt a library swallowed still fails the call. With ``workers`` above 1 every worker process the
adviser starts runs :func:`disable_network_in_worker` first, so a worker cannot open a socket either (an attempt
there raises; one a library swallows inside a worker is not reported back). The adviser reads the spec it is given and writes
nothing: no cache, no temporary file, no dataset. The command line writes the report to stdout or to an explicit
``--out FILE``, and :func:`check_output_path` refuses a destination inside this repository unless git ignores it
(``my-models/`` is ignored) and refuses the input file itself. The tuning and dataset code still
refuse private paths (:func:`life_model_gym.guards.require_synthetic_source`).

Shortfall timing
----------------

The timing is counted from the search's own records of the household as written on the evaluation seeds
(:attr:`life_model_gym.oracle.search.SearchResult.evaluation_records`), the futures its status counts, so nothing is simulated
again. The records stay in memory: :meth:`Advice.to_dict` holds the counts, never a trial record. A result without
records (made by an older search) gets no timing, and the report says it was not measured.

The plan check
--------------

The search checks the whole plan against the household as written on the evaluation futures
(:class:`life_model_gym.oracle.search.PlanCheck`): its paired gain, the futures in which it removes a shortfall and those in which
it adds one, and the steps it dropped from the end because the whole plan did not come out ahead.
:attr:`Advice.plan_check` carries it and the report says it in one sentence, naming any dropped step.

Add-ons
-------

Once a plan is finished, paying a credit card in full is tried on top of it (:data:`life_model_gym.oracle.search.ADD_ONS`), confirmed
like any other step. Among the plan's own candidates it had pushed out steps worth more; afterwards it can only add.
On 121 generated households with a card not paid in full it gained clearly in 98 and lost clearly in 2 before any
confirmation.

The last check
--------------

The numbers above come from the futures that decided what is said. Before the report, the finished plan and every offer
are measured once on futures kept aside (:mod:`life_model_gym.baselines.adviser.final_check`, :attr:`Advice.final`); an offer that does not
hold there is withdrawn, and nothing takes its place.

Limits
------

``limits`` (:class:`life_model_gym.oracle.limits.HouseholdLimits`) holds what the household rules out: a deeper spending cut, less
than a minimum of living spending, working past an age, or a kind of change altogether. It binds before anything is
simulated, so a large gain elsewhere cannot buy it back.

Budgets
-------

**What a run costs.** The simulator runs about 4 lifetimes a second on one core, and the advice needs thousands: about
2,000 for the search, up to 600 for the rules, up to 1,000 more with ``tradeoffs``, and 128 per plan and offer for the
last check. On one core that is 10 to 20 minutes for ``default`` and about 8 for ``quick``; ``workers`` divides it. The
one-minute target of the first plan is not met on one core and is no longer claimed.

``default`` is :meth:`SearchBudget.for_profiles(1) <life_model_gym.oracle.search.SearchBudget.for_profiles>`. ``quick``
(:func:`budget_named`) keeps every statistical level of the default (``alpha``, ``status_level``, the evaluation
and confirmation trials and looks, ``max_steps`` and ``max_attempts``) and gives up: the earlier-retirement headroom
ladders (listed as not measured, never as zero), more than one promising candidate per family and target doubling
its screening trials, and screening past 16 trials per candidate (the default goes to 32, so a step whose gain is
small next to its noise is less likely to be carried to confirmation, and the reference consumption is the median
of 16 futures instead of 32); its per-profile allowance is 600 trials instead of 1000, so a long plan may stop
for budget sooner (the report says when). The evaluation seeds follow the screening seeds, so the two budgets
measure the household on different futures and their numbers differ by sampling.

Command line::

    python -m life_model_gym.baselines.adviser PATH [--profile NAME] [--workers K] [--trial-seed N] [--budget default|quick]
                                   [--json] [--out FILE] [--no-reactive] [--retire-rules] [--tradeoffs]
                                   [--final-trials N] [--max-spending-cut PCT] [--min-spending AMOUNT]
                                   [--latest-retirement-age AGE] [--refuse FAMILY ...]
"""

from __future__ import annotations

import argparse
import contextlib
import os
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.steps import Plan, Step, StepError, spec_data
from life_model_gym.guards import REPO_PRIVATE_DIR, NetworkDisabledError, network_disabled
from life_model_gym.oracle.limits import HouseholdLimits, add_limit_arguments, limits_from_arguments
from life_model_gym.oracle.search import (
    LeverResult,
    RemedyOption,
    SearchBudget,
    SearchResult,
    search_household,
    shortfall_status,
)
from life_model_gym.oracle.search import evaluation_seeds as search_evaluation_seeds
from life_model_gym.reward.objective import DEFAULT_PROFILE, PROFILES, PreferenceProfile, get_profile
from life_model_gym.reward.trials import HEIR_TAX_RATE, TrialRecord, run_trials

from .advise_result import (
    ADVICE_VERSION,
    Advice,
    Considered,
    Evaluation,
    HeadroomAdvice,
    HeadroomLadder,
    PersonAges,
    PlanCheckAdvice,
    Rejection,
    RemedyAdvice,
    RemedyChoice,
    ShortfallTiming,
    Spread,
    StepAdvice,
)
from .advise_text import describe_step, step_words
from .final_check import FINAL_TRIALS, FinalCheck, final_check, offers_of
from .reactive import ReactiveBudget, ReactiveResult, reactive_budget_named, reactive_rules

__all__ = [
    "ADVICE_VERSION",
    "BASES",
    "BUDGET_NAMES",
    "Advice",
    "Considered",
    "Evaluation",
    "HeadroomAdvice",
    "HeadroomLadder",
    "OutputPathError",
    "PersonAges",
    "PlanCheckAdvice",
    "Rejection",
    "RemedyAdvice",
    "RemedyChoice",
    "ShortfallTiming",
    "Spread",
    "StepAdvice",
    "advice_from_search",
    "advise",
    "budget_named",
    "check_output_path",
    "describe_step",
    "disable_network_in_worker",
    "evaluate",
    "evaluation_seeds",
    "future_steps",
    "main",
    "next_step",
    "shortfall_timing",
]

#: The values of :attr:`Advice.basis` (see the module docstring).
BASES = ("supported", "no_evidence", "nothing_helps", "nothing_verified", "no_viable")
#: The budgets the command line offers (:func:`budget_named`).
BUDGET_NAMES = ("default", "quick")
#: The economy scenario every trial runs under (random economy draws around the spec's own economy block).
SCENARIO = "stochastic"
#: Screening trials per candidate in the ``quick`` budget (the default screens up to 32).
QUICK_SCREEN_MAX = 16
#: Trials per profile in the ``quick`` budget (the default reserves 1000).
QUICK_ALLOWANCE = 600


# --------------------------------------------------------------------------------------------------
# Budgets
# --------------------------------------------------------------------------------------------------


def budget_named(name: str) -> SearchBudget:
    """The search budget of a name in :data:`BUDGET_NAMES` for one profile (see the module docstring, "Budgets")."""
    if name == "default":
        return SearchBudget.for_profiles(1)
    if name == "quick":
        return SearchBudget.for_profiles(
            1,
            headroom="spending",
            promising_per_target=1,
            screen_max=QUICK_SCREEN_MAX,
            profile_allowance=QUICK_ALLOWANCE,
        )
    raise ValueError(f"unknown budget {name!r}; expected one of {', '.join(BUDGET_NAMES)}")


def _budget(budget: SearchBudget | str | None) -> tuple[str, SearchBudget]:
    if budget is None:
        return "default", budget_named("default")
    if isinstance(budget, str):
        return budget, budget_named(budget)
    if isinstance(budget, SearchBudget):
        for name in BUDGET_NAMES:
            if budget_named(name) == budget:
                return name, budget
        return "custom", budget
    raise TypeError(f"budget must be a SearchBudget, a name in {BUDGET_NAMES} or None, got {type(budget).__name__}")


# --------------------------------------------------------------------------------------------------
# Shortfall timing
# --------------------------------------------------------------------------------------------------


def _alive_in(record: TrialRecord, person_id: str, year: int) -> bool:
    death = record.death_of(person_id)
    return death is None or year <= death[0]


def _working_in(record: TrialRecord, person_id: str, year: int) -> bool:
    if not _alive_in(record, person_id, year):
        return False
    stop = record.work_stop_of(person_id)
    return stop is None or year < stop[0]


def shortfall_timing(records: Sequence[TrialRecord], names: Mapping[str, str] | None = None) -> ShortfallTiming | None:
    """When the futures in ``records`` run short (None when none does); ``names`` maps person ids to names.

    Counts only: the first short year, each person's age then, the busiest five-year stretch, short years while
    someone still works, and futures in which a death came before the first short year. Someone whose record
    has no work data counts as not working.
    """
    names = dict(names or {})
    short = [r for r in records if r.shortfall_years]
    if not short:
        return None
    firsts = [min(r.shortfall_years) for r in short]
    person_ids = [pid for pid, _, _ in short[0].births] or [pid for pid, _, _ in short[0].deaths]
    ages = []
    for pid in person_ids:
        values = []
        for record, first in zip(short, firsts):
            birth = record.birth_of(pid)
            if birth is not None and _alive_in(record, pid, first):
                values.append(first - birth[0])
        if values:
            spread = Spread.of(values)
            ages.append(PersonAges(pid, names.get(pid, pid), spread.low, spread.median, spread.high))
    all_years = [y for r in short for y in r.shortfall_years]
    start = min(r.start_year for r in records)
    windows: dict[int, int] = {}
    for year in all_years:
        windows[(year - start) // 5] = windows.get((year - start) // 5, 0) + 1
    window, count = max(sorted(windows.items()), key=lambda item: item[1])
    working = sum(
        1 for r in short for y in r.shortfall_years if any(_working_in(r, pid, y) for pid, _, _ in r.work_stops)
    )
    after_death = None
    if len(short[0].deaths) > 1:
        after_death = sum(
            1 for r, first in zip(short, firsts) if any(year is not None and year < first for _, year, _ in r.deaths)
        )
    return ShortfallTiming(
        trials=len(records),
        trials_short=len(short),
        first_year=Spread.of(firsts),
        first_age=tuple(ages),
        short_years=len(all_years),
        busiest=(start + 5 * window, start + 5 * window + 4, count),
        years_short=Spread.of([len(r.shortfall_years) for r in short]),
        amount_short=Spread.of([r.shortfall_total for r in short]),
        years_while_working=working,
        after_a_death=after_death,
    )


# --------------------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------------------


def evaluation_seeds(trial_seed: int, budget: SearchBudget) -> list[int]:
    """The evaluation seeds the search uses for ``trial_seed`` and ``budget``
    (:func:`life_model_gym.oracle.search.evaluation_seeds`)."""
    return list(search_evaluation_seeds(trial_seed, budget))


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _names(data: Mapping[str, Any]) -> dict[str, str]:
    out = {}
    for person in data.get("people") or []:
        pid = str(person.get("id"))
        out[pid] = str(person.get("name") or pid)
    return out


def _evaluation_from(
    records: Sequence[TrialRecord], profile: PreferenceProfile, budget: SearchBudget, names: Mapping[str, str]
) -> Evaluation:
    wealth = [float(r.terminal_net_worth_after_tax) for r in records]
    k = sum(1 for r in records if r.shortfall_years)
    status = shortfall_status(k, len(records), profile, budget.status_level)
    return Evaluation(
        profile=profile.name,
        status=status,
        trials=len(records),
        shortfall_share=status.shortfall_share,
        terminal_p10=round(_percentile(wealth, 10), 2),
        terminal_p50=round(_percentile(wealth, 50), 2),
        terminal_p90=round(_percentile(wealth, 90), 2),
        timing=shortfall_timing(records, names),
    )


def _run_written(data: dict, seeds: Sequence[int], workers: int) -> list[TrialRecord]:
    """The household as written (compiled exactly as the search compiles it) on ``seeds``, in a pool whose workers
    run with the network disabled."""
    spec = compile_plan(data, Plan.EMPTY)
    if workers <= 1:
        return run_trials(spec, seeds, scenario=SCENARIO, heir_tax_rate=HEIR_TAX_RATE)
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_initializer()) as pool:
        return run_trials(spec, seeds, scenario=SCENARIO, workers=workers, heir_tax_rate=HEIR_TAX_RATE, executor=pool)


#: The network guard a worker process keeps for its whole life (set by :func:`disable_network_in_worker`); held here
#: so the guard is never collected, which would undo it.
_WORKER_GUARD: list[Any] = []


def disable_network_in_worker() -> None:
    """Process-pool initializer: keep :func:`life_model_gym.guards.network_disabled` active for the rest of this worker
    process, so opening a network socket or resolving a name there raises. A top-level function, so a pool that
    spawns its workers can pickle it; calling it twice in one process changes nothing."""
    if _WORKER_GUARD:
        return
    context = network_disabled()
    _WORKER_GUARD.append((context, context.__enter__()))


def _worker_initializer() -> Any:
    """The initializer the adviser gives every pool it starts (one place, so a test can wrap it)."""
    return disable_network_in_worker


@contextlib.contextmanager
def _offline() -> Iterator[Any]:
    """Run a block under :func:`network_disabled`, and fail it when any network attempt was made, even one a
    library caught and swallowed."""
    with network_disabled() as guard:
        yield guard
    if guard.attempts:
        raise NetworkDisabledError(f"the adviser attempted network access: {'; '.join(guard.attempts)}")


def evaluate(
    spec: Any,
    profile: str | PreferenceProfile = DEFAULT_PROFILE,
    *,
    budget: SearchBudget | str | None = None,
    workers: int = 1,
    trial_seed: int = 0,
) -> Evaluation:
    """Where the household as written stands: its futures on the search's evaluation seeds (``evaluation_trials``
    of them), with no search. The same as :attr:`Advice.evaluation` for the same budget and seed."""
    chosen = get_profile(profile)
    _, search_budget = _budget(budget)
    with _offline():
        data = spec_data(spec)
        records = _run_written(data, evaluation_seeds(trial_seed, search_budget), workers)
        return _evaluation_from(records, chosen, search_budget, _names(data))


# --------------------------------------------------------------------------------------------------
# Advice from a search
# --------------------------------------------------------------------------------------------------


def _asked(asked: Iterable[Step | str] | None) -> tuple[list[Step] | None, list, list]:
    """``(candidates for the search or None, the steps as tokens, rejections of what does not parse)``."""
    if asked is None:
        return None, [], []
    if isinstance(asked, (str, bytes, Step)) or not isinstance(asked, Iterable):
        raise TypeError(f"steps takes a sequence of steps, got {type(asked).__name__}")
    steps, tokens, rejected = [], [], []
    for item in asked:
        if isinstance(item, Step):
            steps.append(item)
            tokens.append(item.token())
            continue
        text = str(item)
        tokens.append(text)
        try:
            steps.append(Step.parse(text))
        except StepError as error:
            rejected.append(Rejection(text, "not_a_step", str(error)))
    return steps, tokens, rejected


def _step_advice(plan_step: Any, data: Mapping[str, Any]) -> StepAdvice:
    return StepAdvice(
        step=plan_step.step,
        family=plan_step.step.split(":", 1)[0],
        description=describe_step(plan_step.step, data),
        year=int(plan_step.year),
        month=int(plan_step.month),
        evidence=plan_step.evidence,
    )


def _choice(option: RemedyOption | None, data: Mapping[str, Any]) -> RemedyChoice | None:
    if option is None:
        return None
    return RemedyChoice(
        lever=option.lever,
        target=option.target,
        unit=option.unit,
        value=float(option.value),
        steps=tuple(option.steps),
        description=step_words(option.steps, data) if option.steps else "No change",
        status=option.status,
        gain=option.gain,
    )


def _remedy_advice(remedies: Any, data: Mapping[str, Any]) -> RemedyAdvice | None:
    if remedies is None:
        return None
    chosen = _choice(remedies.chosen, data)
    if remedies.sufficient and chosen is not None:
        basis = "sufficient"
    elif remedies.best is not None or remedies.levers:
        basis = "none_sufficient"
    else:
        basis = "none_applies"
    alternatives = tuple(_choice(o, data) for o in remedies.options[1:]) if chosen is not None else ()
    return RemedyAdvice(
        basis=basis,
        chosen=chosen,
        alternatives=alternatives,
        best=None if chosen is not None else _choice(remedies.best, data),
        not_worth_it=bool(getattr(remedies, "not_worth_it", False)),
        complete=bool(getattr(remedies, "complete", True)),
        status=remedies.status,
    )


def _level_words(lever: LeverResult, value: float | None) -> str:
    if value is None:
        return ""
    if lever.unit == "pct":
        return f"spend {abs(value):g}% {'more' if value > 0 else 'less'}"
    years = abs(value)
    at = "" if lever.planned_age is None else f" (at {lever.planned_age + value:g})"
    word = "earlier" if value < 0 else "later"
    return f"retire {years:g} year{'s' if years != 1 else ''} {word}{at}"


def _ladder(lever: LeverResult, names: Mapping[str, str]) -> HeadroomLadder:
    at, beyond = lever.at, lever.beyond
    return HeadroomLadder(
        lever=lever.lever,
        target=lever.target,
        name="household" if lever.lever == "spending" else names.get(lever.target, lever.target),
        unit=lever.unit,
        value=lever.value,
        words=_level_words(lever, lever.value) if lever.value else "",
        status=None if at is None else at.status,
        next_value=None if beyond is None else float(beyond.value),
        next_words="" if beyond is None else _level_words(lever, beyond.value),
        next_status=None if beyond is None else beyond.status,
        complete=bool(lever.complete),
        top_of_grid=beyond is None and bool(lever.tried) and bool(lever.complete),
    )


def _headroom_advice(headroom: Any, names: Mapping[str, str]) -> HeadroomAdvice | None:
    if headroom is None:
        return None
    levers = ([headroom.spending] if headroom.spending is not None else []) + list(headroom.retirement)
    return HeadroomAdvice(
        trials=int(headroom.trials),
        resolution=float(headroom.resolution),
        ladders=tuple(_ladder(lever, names) for lever in levers),
        not_evaluated=tuple(getattr(headroom, "not_evaluated", ())),
        names=dict(names),
    )


def _considered(result: SearchResult, profile: str, given: list | None, tokens, rejected) -> Considered:
    statuses = [(c.step, c.gains[profile].status, c.error) for c in result.candidates if profile in c.gains]
    scored = sum(1 for _, s, _ in statuses if s not in ("preference", "invalid", "no_effect", "not_scored"))
    not_scored = sum(1 for _, s, _ in statuses if s == "not_scored")
    out = list(rejected)
    if given is not None:
        reasons = {"preference": "preference", "invalid": "not_applicable", "no_effect": "no_effect"}
        for step, status, error in statuses:
            if status in reasons:
                out.append(Rejection(step, reasons[status], error or ""))
    return Considered(
        every_step=given is None,
        asked=tuple(tokens),
        rejected=tuple(out),
        candidates=len(statuses),
        scored=scored,
        not_scored=not_scored,
    )


def _basis(result: SearchResult, profile: str) -> str:
    p = result.profiles[profile]
    tried = [c for c in result.candidates if c.gains[profile].status not in ("preference", "invalid", "not_scored")]
    if p.basis == "no_viable":
        return "no_viable"
    if p.plan:
        return "supported"
    if not tried:
        return "nothing_verified"
    if p.basis == "clear":
        return "nothing_helps"
    return "no_evidence"


def _search_evaluation(result: SearchResult, profile: PreferenceProfile, data: dict) -> Evaluation:
    """The evaluation from the search's status and outcomes of the household as written, timed from its records on
    the same evaluation futures (no timing when the result has no records, or not one per evaluation future)."""
    status, baseline = result.profiles[profile.name].status_before, result.baseline
    records = tuple(getattr(result, "evaluation_records", ()) or ())
    if status is None:  # a result without the status as written: count it from the records
        status = shortfall_status(sum(1 for r in records if r.shortfall_years), len(records), profile)
    timing = shortfall_timing(records, _names(data)) if len(records) == status.trials else None
    return Evaluation(
        profile=profile.name,
        status=status,
        trials=int(status.trials),
        shortfall_share=float(status.shortfall_share),
        terminal_p10=float(baseline.terminal_p10),
        terminal_p50=float(baseline.terminal_p50),
        terminal_p90=float(baseline.terminal_p90),
        timing=timing,
    )


def _plan_check(p: Any, data: Mapping[str, Any]) -> PlanCheckAdvice | None:
    check = getattr(p, "plan_check", None)
    if check is None:
        return None
    dropped = tuple(getattr(check, "dropped", ()) or ())
    return PlanCheckAdvice(
        evidence=getattr(check, "evidence", None),
        adds_shortfall=int(check.adds_shortfall),
        removes_shortfall=int(check.removes_shortfall),
        dropped=dropped,
        dropped_words=tuple(describe_step(t, data) for t in dropped),
    )


def advice_from_search(
    result: SearchResult,
    data: Mapping[str, Any],
    evaluation: Evaluation,
    *,
    profile: str,
    considered: Considered,
    budget_name: str,
    trial_seed: int,
    wall_seconds: float = 0.0,
    workers: int = 1,
    reactive: ReactiveResult | None = None,
    final: FinalCheck | None = None,
) -> Advice:
    """An :class:`Advice` from a finished search for one of its profiles (no simulation); ``reactive`` is the
    reactive-rules stage's result and ``final`` the last check's, when they ran."""
    p = result.profiles[profile]
    basis = _basis(result, profile)
    proven = tuple(_step_advice(s, data) for s in p.plan)
    by_token = {s.step: s for s in proven}
    offered = basis != "no_viable"
    nxt = by_token.get(p.next_step) if (offered and p.next_step) else None
    future = tuple(by_token[t] for t in p.future_steps if t in by_token) if offered else ()
    return Advice(
        household_name=str(result.household.get("name") or ""),
        spec_digest=str(result.household.get("spec_digest") or ""),
        profile=profile,
        profile_description=str(getattr(p.profile, "description", "") or ""),
        evaluation=evaluation,
        reference_consumption=float(result.reference.consumption),
        basis=basis,
        search_basis=p.basis,
        next_step=nxt,
        future_steps=future,
        proven_steps=proven,
        status_with_plan=p.status_after,
        plan_check=_plan_check(p, data),
        remedies=_remedy_advice(p.remedies, data),
        headroom=_headroom_advice(p.headroom, _names(data)),
        considered=considered,
        trials=int(result.trials),
        budget_name=budget_name,
        budget=result.budget.to_dict(),
        budget_exhausted=bool(result.budget_exhausted),
        trial_seed=int(trial_seed),
        wall_seconds=round(float(wall_seconds), 2),
        workers=int(workers),
        reactive=reactive,
        final=final,
        limits=result.limits,
    )


def _reactive_budget(
    reactive: bool | ReactiveBudget | str, budget_name: str, retire_rules: bool = False
) -> ReactiveBudget:
    """The stage's budget: ``quick`` with the quick search budget, else ``default``; a budget or a name given
    instead; ``off`` when ``reactive`` is False. ``retire_rules`` turns the retirement delays on (their allowance,
    unless the budget given sets one)."""
    if reactive is False:
        return ReactiveBudget.off()
    if isinstance(reactive, ReactiveBudget):
        stage = reactive
    elif isinstance(reactive, str):
        stage = reactive_budget_named(reactive)
    elif reactive is True:
        stage = reactive_budget_named("quick" if budget_name == "quick" else "default")
    else:
        raise TypeError(f"reactive must be a bool, a ReactiveBudget or a budget name, got {type(reactive).__name__}")
    return stage.with_retire_rules() if retire_rules else stage


def advise(
    spec: Any,
    profile: str | PreferenceProfile = DEFAULT_PROFILE,
    *,
    steps: Iterable[Step | str] | None = None,
    budget: SearchBudget | str | None = None,
    workers: int = 1,
    trial_seed: int = 0,
    reactive: bool | ReactiveBudget | str = True,
    retire_rules: bool = False,
    tradeoffs: bool = False,
    limits: HouseholdLimits | None = None,
    final_trials: int | None = None,
) -> Advice:
    """Where the household stands, its next step, its future steps, and its remedies or headroom, from one search;
    then, by default, the reactive-rules stage (:func:`life_model_gym.baselines.adviser.reactive.reactive_rules`).

    Args:
        spec: The household (a path, YAML or JSON text, a dict or a ``Spec``); read, never written.
        profile: A profile name (:data:`life_model_gym.reward.objective.PROFILES`) or a
            :class:`~life_model_gym.reward.objective.PreferenceProfile`.
        steps: Consider only these (tokens or :class:`~life_model_gym.actions.steps.Step` objects); None: every applicable step.
        budget: A :class:`~life_model_gym.oracle.search.SearchBudget`, a name in :data:`BUDGET_NAMES`, or None (``default``).
        workers: Processes to simulate in; the advice does not depend on it.
        trial_seed: Root seed of the trials; the same input and seed give the same :meth:`Advice.to_dict`.
        reactive: Run the reactive-rules stage after the search (True: its ``default`` budget, ``quick`` with the
            quick search budget; a :class:`~life_model_gym.baselines.adviser.reactive.ReactiveBudget` or a budget name), or skip it (False:
            :attr:`Advice.reactive` is None and the report is the search's alone).
        retire_rules: Also try retirement delays in the stage (off by default: on generated households they were
            rarely sufficient and usually worth less to the profile than the always-on later retirement; see
            :mod:`life_model_gym.baselines.adviser.reactive`).
        tradeoffs: Also try the trade-off remedies in the stage for a household not on track (off by default): the
            spending bands and the retirement delay of a rule tuned on generated households, each offered only when
            confirmed for this household, as a choice of more work or changed spending (see
            :mod:`life_model_gym.baselines.adviser.reactive`, "Trade-off remedies"). With it off the advice is exactly what it is without
            the option.
        limits: Changes the household rules out (:class:`~life_model_gym.oracle.limits.HouseholdLimits`): never tried, never
            offered.
        final_trials: Futures kept aside to measure the finished plan and every offer once
            (:mod:`life_model_gym.baselines.adviser.final_check`; default :data:`~life_model_gym.baselines.adviser.final_check.FINAL_TRIALS` of the budget's name, or
            as many as a custom budget's evaluation futures; 0 skips the check).
    """
    started = time.perf_counter()
    chosen = get_profile(profile)
    budget_name, search_budget = _budget(budget)
    stage_budget = _reactive_budget(reactive, budget_name, retire_rules)
    if final_trials is None:
        final_trials = FINAL_TRIALS.get(budget_name, search_budget.evaluation_trials)
    if final_trials < 0:
        raise ValueError("final_trials must be at least 0")
    with _offline():
        data = spec_data(spec)
        given, tokens, rejected = _asked(steps)
        result = search_household(
            data,
            profiles=[chosen],
            root_seed=trial_seed,
            budget=search_budget,
            workers=workers,
            candidates=given,
            scenario=SCENARIO,
            initializer=_worker_initializer() if workers > 1 else None,
            limits=limits,
            add_ons=True,
        )
        evaluation = _search_evaluation(result, chosen, data)
        rules = None
        if stage_budget.enabled:
            rules = reactive_rules(
                data,
                result,
                profile=chosen.name,
                budget=stage_budget,
                workers=workers,
                initializer=_worker_initializer() if workers > 1 else None,
                tradeoffs=tradeoffs,
            )
        final = _final_check(data, result, rules, chosen.name, final_trials, workers) if final_trials else None
    return advice_from_search(
        result,
        data,
        evaluation,
        profile=chosen.name,
        considered=_considered(result, chosen.name, given, tokens, rejected),
        budget_name=budget_name,
        trial_seed=trial_seed,
        wall_seconds=time.perf_counter() - started,
        workers=workers,
        reactive=rules,
        final=final,
    )


def _final_check(
    data: dict, result: SearchResult, rules: ReactiveResult | None, profile: str, trials: int, workers: int
) -> FinalCheck:
    def run(pool: ProcessPoolExecutor | None) -> FinalCheck:
        return final_check(data, result, rules, profile=profile, trials=trials, workers=workers, executor=pool)

    if workers <= 1 or not offers_of(result, rules, profile):
        return run(None)
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_initializer()) as pool:
        return run(pool)


def next_step(spec: Any, profile: str | PreferenceProfile = DEFAULT_PROFILE, **kwargs: Any) -> StepAdvice | None:
    """The next step (None when no step taking effect now has evidence); runs :func:`advise` (same keywords)."""
    return advise(spec, profile, **kwargs).next_step


def future_steps(
    spec: Any, profile: str | PreferenceProfile = DEFAULT_PROFILE, **kwargs: Any
) -> tuple[StepAdvice, ...]:
    """The future steps, in the order they take effect; runs :func:`advise` (same keywords)."""
    return advise(spec, profile, **kwargs).future_steps


# --------------------------------------------------------------------------------------------------
# Where a report may be written
# --------------------------------------------------------------------------------------------------


class OutputPathError(ValueError):
    """A report destination that could leak the household (inside the repository and not git-ignored, the input
    file itself, or a directory)."""


#: This repository's root (where :data:`life_model_gym.guards.REPO_PRIVATE_DIR` lives).
REPO_ROOT = REPO_PRIVATE_DIR.parent


def _inside(path: Path, root: Path) -> Path | None:
    try:
        return path.relative_to(root)
    except ValueError:
        return None


def _git_ignored(root: Path, relative: Path) -> bool:
    """Whether git ignores ``relative`` in the work tree at ``root`` (False when git cannot say)."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    try:
        done = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "-q", "--", relative.as_posix()],
            env=env,
            capture_output=True,
            check=False,
        )
    except OSError:
        return False
    return done.returncode == 0


def check_output_path(
    path: str | os.PathLike, *, source: str | os.PathLike | None = None, repo_root: str | os.PathLike | None = None
) -> Path:
    """Return ``path`` when the adviser may write a report there, else raise :class:`OutputPathError`.

    Refused: a destination inside the repository (``repo_root``, default this one; judged both as written and
    after resolving symlinks) that git does not ignore (a tracked file is not ignored), the ``source`` file itself,
    a directory, and a file in a directory that does not exist. Anywhere else is allowed. The file is not opened.
    """
    given = Path(os.fsdecode(path))
    lexical = Path(os.path.abspath(given))
    resolved = Path(os.path.realpath(given))
    if resolved.is_dir():
        raise OutputPathError(f"{given} is a directory; --out takes a file")
    if source is not None and Path(os.path.realpath(os.fsdecode(source))) == resolved:
        raise OutputPathError(f"{given} is the household file itself; the adviser never writes the household")
    root = Path(os.fsdecode(repo_root)) if repo_root is not None else REPO_ROOT
    for candidate, base in ((lexical, Path(os.path.abspath(root))), (resolved, Path(os.path.realpath(root)))):
        relative = _inside(candidate, base)
        if relative is not None and not _git_ignored(base, relative):
            raise OutputPathError(
                f"{given} is inside the repository and not git-ignored; a report describes a household, so write it "
                f"outside the repository or under an ignored directory such as my-models/"
            )
    if not resolved.parent.is_dir():
        raise OutputPathError(f"{given.parent} does not exist; the adviser creates no directories")
    return given


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m life_model_gym.baselines.adviser PATH``: advise one household from its spec file, on this machine."""
    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.baselines.adviser",
        description="Where a household stands, its next step and its future steps, simulated locally.",
    )
    parser.add_argument("path", help="household spec file (YAML or JSON); read, never written")
    parser.add_argument("--profile", default=DEFAULT_PROFILE, choices=sorted(PROFILES), help="preference profile")
    parser.add_argument("--workers", type=int, default=1, help="processes to simulate in (default 1)")
    parser.add_argument("--trial-seed", type=int, default=0, help="root seed of the trials (default 0)")
    parser.add_argument("--budget", default="default", choices=BUDGET_NAMES, help="search budget (default: default)")
    parser.add_argument("--json", action="store_true", help="write the advice as JSON instead of text")
    parser.add_argument("--out", help="write the report to this file (refused inside the repo unless git-ignored)")
    parser.add_argument("--no-reactive", action="store_true", help="skip the reactive rules after the search")
    parser.add_argument(
        "--retire-rules",
        action="store_true",
        help="also try retirement delays (work up to 3 years longer only while savings are low); off by default",
    )
    parser.add_argument(
        "--tradeoffs",
        action="store_true",
        help="also try the trade-off remedies of a tuned rule (work longer, or spend by savings bands); off by default",
    )
    parser.add_argument(
        "--final-trials",
        type=int,
        default=None,
        help="futures kept aside to check the finished advice once (default 128, 64 with --budget quick; 0 to skip)",
    )
    add_limit_arguments(parser)
    args = parser.parse_args(argv)
    try:
        limits = limits_from_arguments(args)
    except ValueError as error:
        parser.error(str(error))

    if args.final_trials is not None and args.final_trials < 0:
        parser.error("--final-trials must be at least 0")
    if not os.path.isfile(args.path):
        parser.error(f"{args.path} is not a file")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    out = None
    if args.out is not None:
        try:
            out = check_output_path(args.out, source=args.path)
        except OutputPathError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    started = time.perf_counter()
    advice = advise(
        args.path,
        args.profile,
        budget=args.budget,
        workers=args.workers,
        trial_seed=args.trial_seed,
        reactive=not args.no_reactive,
        retire_rules=args.retire_rules,
        tradeoffs=args.tradeoffs,
        limits=limits,
        final_trials=args.final_trials,
    )
    wall = time.perf_counter() - started
    report = advice.to_json(indent=2) + "\n" if args.json else advice.to_text()
    rules = advice.reactive
    what = "reactive rules" if rules is not None and rules.retirement is not None else "spending rules"
    extra = f" + {rules.trials} for the {what} (at most {rules.max_trials})" if rules is not None else ""
    if advice.final is not None and advice.final.simulated:
        extra += f" + {advice.final.simulated} for the final check"
    summary = (
        f"Wall time {wall:.1f}s on {args.workers} worker(s); trials simulated: {advice.trials}{extra} "
        f"(budget '{advice.budget_name}', at most {advice.budget.get('max_trials')} for the search)."
    )
    if out is not None:
        out.write_text(report, encoding="utf-8")
        print(f"Wrote the advice to {out}.")
        print(summary)
    elif args.json:
        sys.stdout.write(report)
        print(summary, file=sys.stderr)
    else:
        sys.stdout.write(report)
        print(summary)
    return 0
