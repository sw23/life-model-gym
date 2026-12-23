# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Whether timing a lever is worth anything: a few edit schedules only a live lever can express, against the
household as written and against the family's best static step at ``now``.

``python -m life_model_gym.eval.lever_measure --households 40 --futures 8 --workers 2 --out <dir>`` draws training-split
households (:func:`life_model_gym.households.splits.split_household_seeds`), gives each its own futures
(:func:`life_model_gym.envs.episodes.household_trial_seeds`) and runs, on every future of every household:

* the household as written (it also gives the household's :class:`~life_model_gym.reward.objective.Reference`: the as-written
  trials of these futures);
* every static step of each family at ``now`` (:func:`life_model_gym.actions.steps.applicable_steps`; for ``save`` each rate from
  the first month, for ``lump`` one contribution in the first month), played as a live edit before the first month,
  which the tests hold to the compiled step's record exactly;
* each family's live schedules (:data:`SCHEDULES`): rules over the state between months, such as "the maximum
  deferral while bank cash covers six months of spending" or "switch the withdrawal order when the last earner stops
  working".

A household's gain for a schedule is its mean, over its futures, of the paired difference in full utility
(:func:`life_model_gym.reward.objective.utility`, profile ``balanced`` by default); intervals are household bootstraps. The best
static step is chosen per household on the same futures it is scored on, which flatters it: a live schedule that
does not beat it here does not beat it. Results go to ``<out>/households.jsonl`` (one line per household, so a rerun
resumes) and ``<out>/summary.json`` / ``summary.md``.
"""

import argparse
import json
import math
import os
import random
import statistics
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

__all__ = ["SCHEDULES", "household_result", "main", "summarize"]

#: Months of written living spending the cash-gated schedules call "enough cash".
CASH_MONTHS = 6


# --------------------------------------------------------------------------------------------------
# What a schedule reads
# --------------------------------------------------------------------------------------------------


def _cash(run: Any) -> float:
    """The household's spendable bank cash now (every living member's own non-reserve banks)."""
    registries = run.model.registries
    total = 0.0
    for person in run.model.household.people.values():
        if person.is_deceased:
            continue
        for account in registries.bank_accounts.get_items(person):
            if not getattr(account, "reserve", False):
                total += float(account.balance)
    return total


def _enough_cash(run: Any, extra: float = 0.0) -> bool:
    return _cash(run) >= run.levers.ctx.months_of_spending(CASH_MONTHS) + extra


def _nobody_works(run: Any) -> bool:
    people = [p for p in run.model.household.people.values() if not p.is_deceased]
    return bool(people) and not any(not job.retired for p in people for job in p.jobs)


def _legal(run: Any, family: str) -> list[str]:
    return [t for t in run.levers.targets(family) if run.levers.lever(family).legal_values(t)]


def _set(run: Any, family: str, target: str, value: str) -> list[str]:
    token = f"{family}:{target}:{value}"
    return [token] if run.levers.legal(token) else []


# --------------------------------------------------------------------------------------------------
# The schedules (each a fresh object per trial: a callable from the trial to the month's edits)
# --------------------------------------------------------------------------------------------------


class _Gated:
    """Every target of ``family`` at ``high`` while bank cash covers :data:`CASH_MONTHS` months, else ``low``."""

    def __init__(self, family: str, high: str, low: str):
        self.family, self.high, self.low = family, high, low

    def __call__(self, run: Any) -> list[str]:
        value = self.high if _enough_cash(run) else self.low
        out: list[str] = []
        for target in _legal(run, self.family):
            out += _set(run, self.family, target, value)
        return out


class _Yearly:
    """Each ``month`` of every year, ``value`` on every legal target of ``family`` (``kinds`` limits ``lump``
    targets to those account kinds)."""

    def __init__(self, family: str, value: str, month: int, kinds: tuple[str, ...] = ()):
        self.family, self.value, self.month, self.kinds = family, value, month, kinds

    def __call__(self, run: Any) -> list[str]:
        if run.model.month != self.month:
            return []
        out: list[str] = []
        lever = run.levers.lever(self.family)
        for target in _legal(run, self.family):
            if self.kinds and lever._targets[target][1] not in self.kinds:
                continue
            out += _set(run, self.family, target, self.value)
        return out[:1] if self.family == "lump" else out


class _Payoff:
    """Pay a loan off (``extra`` ``all``) in the first month bank cash covers its balance on top of the floor."""

    def __call__(self, run: Any) -> list[str]:
        out: list[str] = []
        for ref, _, holder, loan in run.levers.ctx.loans():
            if ref in _legal(run, "extra") and _enough_cash(run, float(loan.principal)):
                out += _set(run, "extra", ref, "all")
        return out


class _AtRetirement:
    """The withdrawal order ``value`` from the first month nobody in the household works."""

    def __init__(self, value: str):
        self.value = value

    def __call__(self, run: Any) -> list[str]:
        return _set(run, "order", "hh", self.value) if _nobody_works(run) else []


def _nobody_works_now(run: Any, target: str) -> bool:
    return _nobody_works(run)


def _cash_ok(months: int) -> Callable[[Any, str], bool]:
    def holds(run: Any, target: str) -> bool:
        return _cash(run) >= run.levers.ctx.months_of_spending(months)

    return holds


def _cash_short(months: int) -> Callable[[Any, str], bool]:
    ok = _cash_ok(months)
    return lambda run, target: not ok(run, target)


def _owner(run: Any, family: str, target: str) -> Any:
    """The person a target of ``family`` belongs to."""
    lever = run.levers.lever(family)
    held = getattr(lever, "_targets", None)
    if isinstance(held, dict) and target in held:
        entry = held[target]
        pid = entry[0] if isinstance(entry, tuple) else target
        return run.model.household.people.get(pid)
    return run.model.household.people.get(target)


def _retirement_ahead(run: Any, target: str) -> bool:
    """The person's retirement is due within twelve months and bank cash is under six months of spending."""
    lever = run.levers.lever("retire")
    return "d6" in lever.legal_values(target) and not _enough_cash(run)


def _funded_from_55(run: Any, target: str) -> bool:
    """Investable balances cover 25 years of written living spending and the person is at least 55."""
    from life_model_gym.actions.rules import investable_balance

    person = run.model.household.people[target]
    spending = run.levers.ctx.written_spending()
    return person.age >= 55 and spending > 0 and investable_balance(run.model) >= 25 * spending


def _before_rmds(run: Any, target: str) -> bool:
    return _nobody_works(run) and run.model.household.people[target].age < 73


def _purchase_due_short(months: int) -> Callable[[Any, str], bool]:
    def holds(run: Any, target: str) -> bool:
        lever = run.levers.lever("purchase")
        ahead = lever._ahead(target)
        schedule = run.model.household.life_events
        now = (int(run.model.year), int(run.model.month))
        due = any((e.year, schedule.due_month(e)) == now for e in ahead)
        return due and _cash(run) < run.levers.ctx.months_of_spending(months)

    return holds


def _pension_starts_next_month(run: Any, target: str) -> bool:
    _, pension = run.levers.lever("pension")._targets[target]
    person = pension.person
    start = pension.start_age if pension.start_age is not None else person.retirement_age
    return person.age_years_fractional + 1 / 12 >= float(start)


def _funded(years: int) -> Callable[[Any, str], bool]:
    def holds(run: Any, target: str) -> bool:
        from life_model_gym.actions.rules import investable_balance

        return investable_balance(run.model) >= years * run.levers.ctx.written_spending()

    return holds


def _married(run: Any, target: str) -> bool:
    person = _owner(run, "pension", target)
    return person is not None and person.spouse is not None and not person.spouse.is_deceased


class _Rule:
    """Each month (or only in ``month``), on every legal target of ``family`` (of ``kinds`` for ``lump``, of the
    ``location`` accounts in ``registries``): ``value`` where ``when(run, target)`` holds, else ``otherwise`` (None:
    nothing). ``first`` keeps a one-time family to the first legal target."""

    def __init__(
        self,
        family: str,
        value: str,
        when: Callable[[Any, str], bool] | None = None,
        *,
        otherwise: str | None = None,
        month: int | None = None,
        kinds: tuple[str, ...] = (),
        values: dict[str, str] | None = None,
        first: bool = False,
    ):
        self.family, self.value, self.when, self.otherwise = family, value, when, otherwise
        self.month, self.kinds, self.values, self.first = month, kinds, values, first

    def _value(self, run: Any, target: str) -> str:
        if self.values is None:
            return self.value
        account = run.levers.lever("location")._targets[target][1]
        return self.values.get(type(account).__name__, self.value)

    def __call__(self, run: Any) -> list[str]:
        if self.month is not None and run.model.month != self.month:
            return []
        out: list[str] = []
        for target in _legal(run, self.family):
            if self.kinds and run.levers.lever(self.family).kind(target) not in self.kinds:
                continue
            if self.when is None or self.when(run, target):
                out += _set(run, self.family, target, self._value(run, target))
            elif self.otherwise is not None:
                out += _set(run, self.family, target, self.otherwise)
        return out[:1] if self.first else out


class _Each:
    """Every one of ``schedules`` each month, in order (a start rule and a stop rule)."""

    def __init__(self, *schedules: Any):
        self.schedules = schedules

    def __call__(self, run: Any) -> list[str]:
        out: list[str] = []
        for schedule in self.schedules:
            out += [token for token in schedule(run) if token not in out]
        return out


def _person_of(run: Any, family: str, target: str) -> Any:
    """The person a work, housing or home-equity target belongs to (a job's owner, a home's or line's owner, or the
    person itself)."""
    if family in ("bridge", "rework"):
        return run.model.household.people.get(target)
    if family == "state":
        return next((p for p in run.model.household.people.values() if not p.is_deceased), None)
    agent = run.model.household.items.get(target)
    return getattr(agent, "owner", None) or getattr(agent, "person", None)


def _aged(family: str, low: float, high: float = 200.0) -> Callable[[Any, str], bool]:
    """The target's person is ``low`` or older and under ``high``."""

    def holds(run: Any, target: str) -> bool:
        person = _person_of(run, family, target)
        return person is not None and low <= person.age_years_fractional < high

    return holds


def _first_month(run: Any, target: str) -> bool:
    return run.month_index == 0


def _rate_gap_at_least(points: float) -> Callable[[Any, str], bool]:
    """The mortgage's rate is at least ``points`` above last month's market mortgage rate."""

    def holds(run: Any, target: str) -> bool:
        return run.levers.lever("refi").rate_gap(target) >= points

    return holds


#: Asset location by account type: bonds in the pre-tax accounts, stocks in the Roth and taxable ones.
_LOCATION = {"Job401kAccount": "40", "TraditionalIRA": "40", "RothIRA": "100", "BrokerageAccount": "100"}

#: family -> {schedule name: factory}. Every schedule here needs a live lever: it reads the household's cash or work
#: between months, or repeats a one-time move, which no spec field or dated event of the household as written can.
SCHEDULES: dict[str, dict[str, Callable[[], Any]]] = {
    "k401": {
        "max pre-tax while cash >= 6 mo, else 10%": lambda: _Gated("k401", "max,pre", "10,pre"),
        "max Roth while cash >= 6 mo, else 10%": lambda: _Gated("k401", "max,roth", "10,roth"),
    },
    "ira": {
        "Roth IRA while cash >= 6 mo, else off": lambda: _Gated("ira", "roth", "off"),
        "traditional IRA while cash >= 6 mo, else off": lambda: _Gated("ira", "trad", "off"),
    },
    "hsa": {"max while cash >= 6 mo, else stop": lambda: _Gated("hsa", "max", "0")},
    "sweep": {
        "6-month floor, refreshed each January": lambda: _Yearly("sweep", "6", 1),
        "3-month floor, refreshed each January": lambda: _Yearly("sweep", "3", 1),
    },
    "extra": {
        "500/mo extra while cash >= 6 mo, else 0": lambda: _Gated("extra", "500", "0"),
        "pay off when cash covers balance + 6 mo": _Payoff,
    },
    "prepay": {
        "prepay 100% of surplus every December": lambda: _Yearly("prepay", "100", 12),
        "prepay 50% of surplus every January": lambda: _Yearly("prepay", "50", 1),
    },
    "order": {
        "pre-tax first once nobody works": lambda: _AtRetirement("pretax"),
        "Roth first once nobody works": lambda: _AtRetirement("roth"),
        "taxable first once nobody works": lambda: _AtRetirement("taxable"),
    },
    "save": {
        "10% of pay while cash >= 6 mo, else 0": lambda: _Gated("save", "10", "0"),
        "15% of pay while cash >= 6 mo, else 0": lambda: _Gated("save", "15", "0"),
    },
    "lump": {
        "surplus into a Roth IRA each January": lambda: _Yearly("lump", "100", 1, ("roth_ira",)),
        "surplus into the brokerage each December": lambda: _Yearly("lump", "100", 12, ("brokerage",)),
    },
    "card": {
        "pay in full while cash >= 6 mo, else fixed": lambda: _Gated("card", "full", "fixed"),
        "pay in full while cash >= 6 mo, else minimum": lambda: _Gated("card", "full", "min"),
    },
    "spend": {
        "cut 10% while cash < 6 mo, else as written": lambda: _Rule(
            "spend", "-10", _cash_short(6), otherwise="written"
        ),
        "cut 10% once nobody works": lambda: _Rule("spend", "-10", _nobody_works_now),
    },
    "alloc": {
        "glide path 110 - age from the start": lambda: _Rule("alloc", "g110", lambda run, t: run.month_index == 0),
        "100% equity while anyone works, 60% once nobody works": lambda: _Rule(
            "alloc", "60", _nobody_works_now, otherwise="100"
        ),
    },
    "location": {
        "pre-tax 40% equity, Roth and taxable 100%, from the start": lambda: _Rule(
            "location", "100", lambda run, t: run.month_index == 0, values=_LOCATION
        ),
        "the same once nobody works": lambda: _Rule("location", "100", _nobody_works_now, values=_LOCATION),
    },
    "claim": {
        "claim the first month nobody works (62-70)": lambda: _Rule("claim", "now", _nobody_works_now),
        "claim while cash < 6 mo (62-70)": lambda: _Rule("claim", "now", _cash_short(6)),
    },
    "retire": {
        "delay 6 months when due within a year and cash < 6 mo": lambda: _Rule("retire", "d6", _retirement_ahead),
        "retire now once savings cover 25 years of spending (55+)": lambda: _Rule("retire", "now", _funded_from_55),
    },
    "roth": {
        "fill the 12% bracket each year once nobody works, before 73": lambda: _Rule(
            "roth", "b12", _before_rmds, month=1
        ),
        "fill the 22% bracket each year once nobody works, before 73": lambda: _Rule(
            "roth", "b22", _before_rmds, month=1
        ),
    },
    "lump_cash": {
        "surplus into the savings account each January": lambda: _Rule(
            "lump", "100", month=1, kinds=("bank",), first=True
        ),
        "surplus into a fixed-income holding each December": lambda: _Rule(
            "lump", "100", month=12, kinds=("fixed_income",), first=True
        ),
    },
    "college": {"250/mo while cash >= 6 mo, else 0": lambda: _Rule("college", "250", _cash_ok(6), otherwise="0")},
    "purchase": {
        "put off a year when due and cash < 6 mo": lambda: _Rule("purchase", "d1", _purchase_due_short(6)),
        "cancel when due and cash < 3 mo": lambda: _Rule("purchase", "cancel", _purchase_due_short(3)),
    },
    "floor": {
        "keep 1 year of spending in Roth once nobody works": lambda: _Rule(
            "floor", "1", lambda run, t: t == "roth" and _nobody_works(run)
        ),
        "keep 2 years of spending taxable once nobody works": lambda: _Rule(
            "floor", "2", lambda run, t: t == "taxable" and _nobody_works(run)
        ),
    },
    "sep": {"25% while cash >= 6 mo, else 0": lambda: _Rule("sep", "25", _cash_ok(6), otherwise="0")},
    "pension": {
        "lump sum if savings cover 15 years of spending a month before it starts, else life": lambda: _Rule(
            "pension",
            "lump",
            lambda run, t: _pension_starts_next_month(run, t) and _funded(15)(run, t),
        ),
        "joint 100% if married a month before it starts": lambda: _Rule(
            "pension", "j100", lambda run, t: _pension_starts_next_month(run, t) and _married(run, t)
        ),
    },
    "parttime": {
        "50% from 60": lambda: _Rule("parttime", "50", _aged("parttime", 60)),
        "75% from 62": lambda: _Rule("parttime", "75", _aged("parttime", 62)),
    },
    "bridge": {
        "30% bridge job from retiring to 67": lambda: _Each(
            _Rule("bridge", "30", _aged("bridge", 0, 67)), _Rule("bridge", "end", _aged("bridge", 67))
        ),
        "50% bridge job from retiring to 65": lambda: _Each(
            _Rule("bridge", "50", _aged("bridge", 0, 65)), _Rule("bridge", "end", _aged("bridge", 65))
        ),
    },
    "rework": {
        "back at 100% while cash < 6 mo, stop once cash >= 12 mo": lambda: _Each(
            _Rule("rework", "100", _cash_short(6)), _Rule("rework", "end", _cash_ok(12))
        ),
    },
    "sell": {
        "sell and rent the first month nobody works": lambda: _Rule("sell", "rent", _nobody_works_now),
        "sell and rent at 75": lambda: _Rule("sell", "rent", _aged("sell", 75)),
    },
    "downsize": {
        "downsize to 50% at 70": lambda: _Rule("downsize", "50", _aged("downsize", 70)),
        "downsize to 75% the first month nobody works": lambda: _Rule("downsize", "75", _nobody_works_now),
    },
    "state": {"move to Florida the first month it is legal": lambda: _Rule("state", "FL")},
    "buy": {
        "buy the planned home now": lambda: _Rule("buy", "now", _first_month),
        "buy it a year later": lambda: _Rule("buy", "d1", _first_month),
        "cancel the planned purchase": lambda: _Rule("buy", "cancel", _first_month),
    },
    "heloc": {"draw 25% of the line when cash < 3 mo": lambda: _Rule("heloc", "25", _cash_short(3))},
    "refi": {
        "refinance in the first month, keeping the term": lambda: _Rule("refi", "keep", _first_month),
        "refinance to 30 years in the first month": lambda: _Rule("refi", "30", _first_month),
        "refinance, keeping the term, when the market rate is >= 1 point below the loan's": lambda: _Rule(
            "refi", "keep", _rate_gap_at_least(1.0)
        ),
    },
}
#: Measured group -> the lever family its schedules edit (a group not named here is its own family).
GROUP_FAMILY: dict[str, str] = {"lump_cash": "lump"}
#: ``lump`` groups -> the account kinds of their month-0 contributions.
LUMP_KINDS: dict[str, tuple[str, ...]] = {
    "lump": ("traditional_ira", "roth_ira", "hsa", "brokerage"),
    "lump_cash": ("bank", "fixed_income", "529", "daf"),
}
#: Groups whose best static step is the static vocabulary's own (every applicable step, any timing, compiled).
COMPILED_STATIC = ("spend", "alloc", "claim", "retire", "roth")


# --------------------------------------------------------------------------------------------------
# One household
# --------------------------------------------------------------------------------------------------


def _static_edits(data: dict, family: str) -> list[str]:
    """The family's static steps at ``now`` as month-0 edits (the families the rule executor does not run)."""
    from life_model_gym.actions.steps import FAMILIES, applicable_steps

    if family in FAMILIES and family not in COMPILED_STATIC:
        return [step.token().split("@")[0] for step in applicable_steps(data, families=(family,))]
    return []


def _compiled_static(data: dict, group: str) -> list[str]:
    """The static vocabulary's applicable steps of a rule-executor family (every timing), as step tokens."""
    from life_model_gym.actions.steps import applicable_steps

    if group not in COMPILED_STATIC:
        return []
    return [step.token() for step in applicable_steps(data, families=(group,))]


def _month0_edits(run: Any, group: str) -> list[str]:
    """Month-0 edits standing for a static step where the family has none: a rate, strategy or setting from the
    start (``save``, ``card``, ``college``, ``floor``, ``sep``, ``pension``), one contribution in the first month
    (``lump`` groups, into their kinds), an account's allocation from the start (``location``, accounts with money:
    ``40`` and ``100``), a planned purchase moved, put off or cancelled from the start (``purchase``)."""
    levers = run.levers
    if group in ("save", "card", "college", "sep"):
        return [e.token() for e in levers.edits(group) if e.value != "0"]
    if group in ("floor", "pension", "purchase"):
        return [e.token() for e in levers.edits(group) if e.value not in ("0", "written")]
    if group in LUMP_KINDS:
        lever = levers.lever("lump")
        return [
            e.token() for e in levers.edits("lump") if e.value == "100" and lever.kind(e.target) in LUMP_KINDS[group]
        ]
    if group == "location":
        lever = levers.lever("location")
        return [
            e.token()
            for e in levers.edits("location")
            if e.value in ("40", "100") and float(lever._targets[e.target][1].balance) > 0
        ]
    return []


def household_result(
    household_seed: int, futures: int, trial_root_seed: int, profile: str, families: tuple[str, ...]
) -> dict:
    """Every run of one household (see the module docstring): utilities by future for the household as written,
    each static step and each live schedule, and how many edits each schedule made."""
    from life_model_gym.envs.episodes import household_trial_seeds
    from life_model_gym.envs.levers.driver import LiveTrial, lever_ready_spec
    from life_model_gym.households.splits import draw_household
    from life_model_gym.reward.objective import efficiency_utility, reference_from_records, utility
    from life_model_gym.reward.trials import prepare_trial_spec

    started = time.time()
    warnings.simplefilter("ignore")
    data = lever_ready_spec(draw_household("train", household_seed).spec)
    spec = prepare_trial_spec(data)
    seeds = household_trial_seeds(trial_root_seed, household_seed, futures)

    def play(seed: int, schedule: Any) -> tuple[Any, int]:
        run = LiveTrial(spec, seed)
        record = run.run(schedule)
        return record, len(run.levers.history)

    base = [play(seed, None)[0] for seed in seeds]
    reference = reference_from_records(base)

    def scores(records: list[Any]) -> dict:
        return {
            "full": [utility(r, profile, reference) for r in records],
            "efficiency": [efficiency_utility(r, profile, reference) for r in records],
        }

    def compiled(token: str) -> list[Any]:
        from life_model_gym.actions.compile import compile_plan

        prepared = prepare_trial_spec(compile_plan(data, token))
        return [LiveTrial(prepared, seed).run(None) for seed in seeds]

    probe = LiveTrial(spec, seeds[0])
    out: dict[str, Any] = {"household": int(household_seed), "base": scores(base), "families": {}}
    for family in families:
        lever_family = GROUP_FAMILY.get(family, family)
        statics = _static_edits(data, family) or _month0_edits(probe, family)
        has_targets = bool(probe.levers.targets(lever_family))
        if family in LUMP_KINDS:
            lump = probe.levers.lever("lump")
            has_targets = any(lump.kind(t) in LUMP_KINDS[family] for t in probe.levers.targets("lump"))
        entry: dict[str, Any] = {"static": {}, "live": {}}
        for token in statics:
            entry["static"][token] = scores([play(seed, {0: [token]})[0] for seed in seeds])
        for token in _compiled_static(data, family):
            entry["static"][token] = scores(compiled(token))
        if has_targets:
            for name, factory in SCHEDULES[family].items():
                played = [play(seed, factory()) for seed in seeds]
                entry["live"][name] = scores([r for r, _ in played]) | {"edits": [n for _, n in played]}
        out["families"][family] = entry
    out["seconds"] = round(time.time() - started, 1)
    return out


# --------------------------------------------------------------------------------------------------
# The summary
# --------------------------------------------------------------------------------------------------


def _bootstrap(values: list[float], reps: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and a 90% household-bootstrap interval."""
    if not values:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(reps))
    return statistics.fmean(values), means[int(0.05 * reps)], means[int(0.95 * reps) - 1]


def summarize(results: list[dict], measure: str = "full") -> dict:
    """Per family and schedule: households, the share whose schedule acted, and the mean paired gain with a 90%
    household-bootstrap interval against the household as written and against the family's best static step."""
    summary: dict[str, Any] = {}
    for family, schedules in SCHEDULES.items():
        rows: dict[str, Any] = {}
        best_static: list[float] = []
        static_by_household: dict[int, float] = {}
        for result in results:
            entry = result["families"].get(family)
            if not entry:
                continue
            base = result["base"][measure]
            if entry["static"]:
                gains = [statistics.fmean(a - b for a, b in zip(v[measure], base)) for v in entry["static"].values()]
                static_by_household[result["household"]] = max(gains)
                best_static.append(max(gains))
        for name in schedules:
            vs_base, vs_static, acted = [], [], 0
            for result in results:
                entry = result["families"].get(family)
                if not entry or name not in entry["live"]:
                    continue
                live = entry["live"][name]
                gain = statistics.fmean(a - b for a, b in zip(live[measure], result["base"][measure]))
                vs_base.append(gain)
                acted += any(live["edits"])
                if result["household"] in static_by_household:
                    vs_static.append(gain - static_by_household[result["household"]])
            rows[name] = {
                "households": len(vs_base),
                "acted": acted,
                "vs_as_written": _bootstrap(vs_base),
                "vs_best_static": _bootstrap(vs_static),
                "households_vs_static": len(vs_static),
                "beats_best_static": sum(1 for g in vs_static if g > 0),
            }
        summary[family] = {"best_static_vs_as_written": _bootstrap(best_static), "static_households": len(best_static)}
        summary[family]["schedules"] = rows
    return summary


def _fmt(triple: tuple[float, float, float]) -> str:
    mean, low, high = triple
    if math.isnan(mean):
        return "n/a"
    return f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]"


def summary_markdown(summary: dict, households: int, futures: int, profile: str, measure: str) -> str:
    lines = [
        (
            f"{households} households x {futures} futures, profile `{profile}`, {measure} utility; mean paired gain "
            "per household with a 90% household-bootstrap interval."
        ),
        "",
        (
            "| Family | Schedule | Households (acted) | Live - as written | Best static - as written | Live - best "
            "static (beats it) |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for family, entry in summary.items():
        for name, row in entry["schedules"].items():
            lines.append(
                f"| `{family}` | {name} | {row['households']} ({row['acted']}) | {_fmt(row['vs_as_written'])} | "
                f"{_fmt(entry['best_static_vs_as_written'])} (n={entry['static_households']}) | "
                f"{_fmt(row['vs_best_static'])} ({row['beats_best_static']}/{row['households_vs_static']}) |"
            )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------
# The command
# --------------------------------------------------------------------------------------------------


def main(argv: "list[str] | None" = None) -> int:
    from life_model_gym.guards import network_disabled
    from life_model_gym.households.splits import split_household_seeds

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--households", type=int, default=40)
    parser.add_argument("--futures", type=int, default=8)
    parser.add_argument("--root-seed", type=int, default=0)
    parser.add_argument("--trial-root-seed", type=int, default=1)
    parser.add_argument("--profile", default="balanced")
    parser.add_argument("--families", default=",".join(SCHEDULES))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    families = tuple(f for f in args.families.split(",") if f)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "households.jsonl")
    done: dict[int, dict] = {}
    if os.path.exists(path):
        with open(path) as handle:
            for line in handle:
                result = json.loads(line)
                done[int(result["household"])] = result
    seeds = split_household_seeds("train", args.root_seed, args.households)
    todo = [s for s in seeds if s not in done]
    with network_disabled(), open(path, "a") as handle:

        def keep(result: dict) -> None:
            done[int(result["household"])] = result
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            print(f"household {result['household']}: {result['seconds']}s ({len(done)}/{len(seeds)})", flush=True)

        jobs = [(s, args.futures, args.trial_root_seed, args.profile, families) for s in todo]
        if args.workers <= 1:
            for job in jobs:
                keep(household_result(*job))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(household_result, *job) for job in jobs]):
                    keep(future.result())
    results = [done[s] for s in seeds]
    report = {"households": len(results), "futures": args.futures, "profile": args.profile}
    for measure in ("full", "efficiency"):
        report[measure] = summarize(results, measure)
    with open(os.path.join(args.out, "summary.json"), "w") as handle:
        json.dump(report, handle, indent=1)
    with open(os.path.join(args.out, "summary.md"), "w") as handle:
        for measure in ("full", "efficiency"):
            handle.write(f"## {measure}\n\n")
            handle.write(summary_markdown(report[measure], len(results), args.futures, args.profile, measure) + "\n")
    print(summary_markdown(report["full"], len(results), args.futures, args.profile, "full"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
