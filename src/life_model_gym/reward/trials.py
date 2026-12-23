# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Paired Monte Carlo trials of a household, recorded as per-trial outcomes.

:func:`run_trials` runs a household spec once per seed and returns one :class:`TrialRecord` per trial;
:func:`run_paired` compiles several plans (:mod:`life_model_gym.actions.compile`) and runs each on the same seeds, so the
plans meet the same economy and the same mortality draws and their per-trial differences are attributable to
the plan. A record holds outcomes in start-year money (each trial deflated by its own realized inflation), so
any utility can be computed afterwards without re-running.

**What a record measures.**

* *Consumption* (per year): the household's outflows of the ledger kinds ``spending`` and ``housing``
  (``docs/outputs.md``, "Cash-flow ledger"): living spending, one-time expenses, child and dependent costs,
  out-of-pocket medical and long-term-care costs and end-of-life costs (all ``spending``), and rent, property
  tax, home insurance, upkeep, HOA dues, purchase costs and mortgage interest (``housing``). Mortgage principal
  is a transfer to the loan, not an outflow, so prepaying a mortgage is not consumption. Taxes, insurance
  premiums, other debt service and gifts are not consumption. A bill the household could not pay still counts
  (it was consumed on credit); the year is then a shortfall year.
* *Living spending and debt interest* (per year): ``consumption`` split in two. ``debt_interest`` is the part
  that is a cost of borrowing: the ``housing`` outflows to an interest sink (a mortgage's monthly interest, the
  interest of a payoff at maturity, interest capitalized) and private mortgage insurance. ``living`` is the
  rest (``consumption - debt_interest``): what the household lives on. Paying a loan down lowers
  ``debt_interest`` and leaves ``living`` alone, so the objective (:mod:`life_model_gym.reward.objective`) measures
  consumption by ``living``. A record made before the split has both empty (:attr:`TrialRecord.living_or_total`
  then falls back to ``consumption``).
* *Owner costs and home value* (per year): ``owner_costs`` is the part of ``living`` that is the cost of owning a
  home rather than of living in it: the ``housing`` outflows to property tax, home insurance, maintenance,
  improvements and HOA dues (the cost of producing the housing a home gives) and to the closing and selling costs of
  a purchase or a sale (the cost of trading it). ``home_value`` is the real value of the homes the living household
  owns, a twelfth for each month a home is owned at the month's end, at its value before the year-end appreciation.
  The objective counts an owner's housing as the home's rental value in place of these costs
  (:func:`life_model_gym.reward.objective.consumption_of`). Both are empty in a record made before they existed.
* *Shortfall years*: the years with a ``shortfall_debt`` event (bills carried as new debt), the engine's own
  test that :func:`life_model.api.shortfall_years` uses; ``shortfall_total`` is their real amount.
* *Net worth and cash* (per year): year-end ``Net Worth`` and ``Bank Balance`` (the model frame's columns),
  for each year that closes with a living household member.
* *Terminal net worth*: the year-end net worth of the last simulated year when someone survives the run;
  otherwise the household's net worth at the start of the month the last member died (the estate, before it
  is distributed). ``terminal_tax_deferred`` is the part of it in tax-deferred accounts at that moment (the
  waterfall's ``tax_deferred`` class: pre-tax 401(k) and IRA money), and ``terminal_net_worth_after_tax``
  counts that part after an heir's income tax at ``heir_tax_rate`` (default :data:`HEIR_TAX_RATE`, the
  rate the existing adviser scoring uses).
* *Deaths*: ``(person id, year, month)`` for each person (year and month None for a survivor);
  ``last_year`` is the last year with a living member (the run's ``end_year`` when someone survives). A trial
  stops simulating once nobody is alive.
* *Taxes*: the ledger's ``tax`` and ``penalty`` outflows (net of refunds) per year; ``lifetime_taxes`` their
  real sum. *Lowest cash*: the lowest real year-end cash.
* *Work*: ``work_stops`` holds ``(person id, year, month)`` for each person: the first month of the final stretch
  in which the person no longer works (no job or business paying that month) and stays alive, so the month
  after their last working month, or the run's first month for someone not working at the start. Year and
  month are None for someone still working when they died or when the run ended. A spell without work
  followed by a new job (a layoff, a gap between jobs) is not a stop. ``time_off`` holds what ``work_stops`` cannot
  say, for the months before that stop: a person who retired and later went back to work was off in between, and a
  person whose hours a lever cut (:func:`set_hours_share`) is off for the share cut. A layoff is not time off, and the
  engine knows pay but not hours, so a lower-paid job is not either unless the lever says so. It is empty, and left out
  of the serialized record, for everyone else. ``births`` holds each person's
  ``(person id, birth year, birth month)`` and ``start_month`` is the run's first month.
* *Rules*: for a plan with conditional steps (:mod:`life_model_gym.actions.rules`), ``rules_active`` holds the years each rule
  acted in; it is empty, and left out of the serialized record, for every other plan.
* ``economy_digest``: a hash of the trial's realized economy (every rate the economy draws, by year), so
  pairing can be checked on any stored records (:func:`unpaired_plans`).

**Pairing.** Every plan meets the same seeds, and on the shipped examples every one-step candidate meets the
same realized economy and the same death timings as the household as written: only the economy and mortality
draw from the model's main random stream, and every other draw (a job's ranged bonus, long-term care) from its
own (:func:`pairing_hazards`). :func:`run_paired` still checks every trial and warns (:class:`PairingWarning`)
naming the plans that were not paired.

Money is rounded to cents and rates to 4 places when a record is made, so records are deterministic and
round-trip exactly through :meth:`TrialRecord.to_dict` / :meth:`TrialRecord.from_dict` and JSON.

**Cost.** A trial builds the model with data collection off (the record is computed from the ledger, the
balance sheet and the stats the model keeps anyway) and from a copy of a financial config loaded once per
process, instead of re-reading the packaged YAML for every model; neither changes a number (a test compares
both ways). With ``workers > 1`` the trials run in a process pool through a picklable top-level worker, with
results identical to ``workers=1``. ``executor=`` runs them in a pool the caller owns instead (a search that
runs many batches reuses one pool rather than paying a pool's start-up for each); :func:`run_jobs` runs
several prepared specs on seed lists of their own.
"""

import copy
import hashlib
import json
import math
import os
import warnings
from collections.abc import Iterable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import numpy as np

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.steps import Plan

if TYPE_CHECKING:
    from life_model_gym.actions.rules import Rule

__all__ = [
    "CONSUMPTION_KINDS",
    "DEBT_INTEREST_SINKS",
    "HEIR_TAX_RATE",
    "OWNER_COST_SINKS",
    "TAX_KINDS",
    "PairingWarning",
    "ScenarioConflict",
    "TrialRecord",
    "economy_path",
    "is_debt_interest",
    "is_owner_cost",
    "pairing_hazards",
    "prepare_trial_spec",
    "run_jobs",
    "run_paired",
    "run_trials",
    "set_hours_share",
    "simulate_trial",
    "split_seeds",
    "time_off_now",
    "time_off_runs",
    "trial_scenario",
    "trial_seeds",
    "unpaired_plans",
]

#: Tax rate an heir is assumed to pay on inherited tax-deferred money (the rate the existing adviser scoring
#: uses for the pre-tax part of a bequest).
HEIR_TAX_RATE = 0.22
#: Ledger kinds whose household outflows count as consumption.
CONSUMPTION_KINDS = frozenset({"spending", "housing"})
#: Ledger kinds whose household outflows are taxes.
TAX_KINDS = frozenset({"tax", "penalty"})
#: Event kind of a year the household could not pay its bills.
SHORTFALL_KIND = "shortfall_debt"
#: Starts of the sinks of ``housing`` outflows that are a cost of borrowing rather than of living (interest of
#: every kind, and private mortgage insurance); compared in lower case.
DEBT_INTEREST_SINKS = ("interest", "mortgage interest", "pmi")
#: Starts of the sinks of ``housing`` outflows that are an owner's cost of producing or trading the housing of a home
#: (see the module docstring, "Owner costs and home value"); compared in lower case.
OWNER_COST_SINKS = (
    "property tax",
    "home insurance",
    "maintenance",
    "improvements",
    "hoa",
    "closing costs",
    "selling costs",
)


def is_debt_interest(kind: str, sink: str | None) -> bool:
    """Whether a household outflow of ledger ``kind`` to ``sink`` is debt interest (see the module docstring)."""
    return kind == "housing" and sink is not None and str(sink).lower().startswith(DEBT_INTEREST_SINKS)


def is_owner_cost(kind: str, sink: str | None) -> bool:
    """Whether a household outflow of ledger ``kind`` to ``sink`` is an owner cost (see the module docstring)."""
    return kind == "housing" and sink is not None and str(sink).lower().startswith(OWNER_COST_SINKS)


def owned_homes(persons: Iterable[tuple[str, Any]]) -> list[Any]:
    """The homes the living people own and have not sold."""
    return [home for _, person in persons if not person.is_deceased for home in person.homes if not home.sold]


def home_value_month(model: Any, persons: Iterable[tuple[str, Any]], before: dict[int, float], year: int) -> float:
    """A twelfth of the value of the homes owned at the end of the month just simulated (of ``year``), in the
    reporting currency: each at its value before the month (``before``, by ``id``: the year end appreciates homes in
    December) or, for a home bought this month, its value now."""
    reporting = model.reporting_currency
    total = 0.0
    for home in owned_homes(persons):
        value = before.get(id(home), float(home.home_value))
        currency = getattr(home, "currency", reporting) or reporting
        if model.multi_currency and currency != reporting:
            value *= model.fx.annual_average(currency, reporting, year)
        total += value
    return total / 12


_MONEY_DP = 2
_RATE_DP = 4


def _money(value: float) -> float:
    value = round(float(value), _MONEY_DP)
    return 0.0 if value == 0 else value  # no negative zero


# --------------------------------------------------------------------------------------------------
# The record
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrialRecord:
    """One trial's outcomes, in start-year money (see the module docstring for each field's meaning)."""

    seed: int
    start_year: int
    end_year: int
    last_year: int
    #: Real consumption for each year ``start_year .. last_year``.
    consumption: tuple[float, ...]
    #: Real taxes for each year ``start_year .. last_year``.
    taxes: tuple[float, ...]
    #: Real year-end net worth and cash, for each year from ``start_year`` that closes with a living member.
    net_worth: tuple[float, ...]
    cash: tuple[float, ...]
    shortfall_years: tuple[int, ...]
    shortfall_total: float
    #: ``(person id, year, month)`` per person, in spec order; year and month None for a survivor.
    deaths: tuple[tuple[str, int | None, int | None], ...]
    terminal_net_worth: float
    terminal_tax_deferred: float
    heir_tax_rate: float
    terminal_net_worth_after_tax: float
    lifetime_taxes: float
    lowest_cash: float
    economy_digest: str
    #: The run's first month (1 to 12) in ``start_year``.
    start_month: int = 1
    #: ``(person id, year, month)`` per person, in spec order: the first month of the person's final stretch
    #: without work; year and month None for someone still working at their death or the run's end.
    work_stops: tuple[tuple[str, int | None, int | None], ...] = ()
    #: ``(person id, birth year, birth month)`` per person, in spec order.
    births: tuple[tuple[str, int, int], ...] = ()
    #: Real living spending for each year ``start_year .. last_year`` (``consumption`` less ``debt_interest``, each
    #: summed and rounded on its own, so the two can differ from ``consumption`` by a cent);
    #: empty in a record made before the split.
    living: tuple[float, ...] = ()
    #: Real debt interest (and mortgage insurance) counted in ``consumption``, for each year; empty in a record
    #: made before the split.
    debt_interest: tuple[float, ...] = ()
    #: ``(rule token, years it acted in)`` per conditional step of the plan, in plan order
    #: (:meth:`life_model_gym.actions.rules.RuleExecutor.active_years`); empty for a plan without one, and then left out of
    #: :meth:`to_dict`, so such a record serializes exactly as before rules existed.
    rules_active: tuple[tuple[str, tuple[int, ...]], ...] = ()
    #: Real owner costs counted in ``living``, for each year; empty in a record made before they were recorded.
    owner_costs: tuple[float, ...] = ()
    #: Real value of the homes owned, a twelfth per month owned, for each year; empty in a record made before.
    home_value: tuple[float, ...] = ()
    #: ``(person id, first year, first month, months, share)`` per stretch before a person's final stop in which they
    #: were off for ``share`` of full time (see the module docstring, "Work"); empty for almost every household.
    time_off: tuple[tuple[str, int, int, int, float], ...] = ()

    @property
    def living_or_total(self) -> tuple[float, ...]:
        """``living`` when the record has it, else ``consumption`` (a record made before the split)."""
        return self.living if self.living else self.consumption

    @property
    def years(self) -> range:
        """The years the record's consumption and taxes cover."""
        return range(self.start_year, self.last_year + 1)

    @property
    def survived(self) -> bool:
        """Whether someone was alive at the end of the run."""
        return any(year is None for _, year, _ in self.deaths) or not self.deaths

    def death_of(self, person_id: str) -> tuple[int, int] | None:
        """``(year, month)`` the person died, or None."""
        for pid, year, month in self.deaths:
            if pid == person_id:
                return None if year is None else (year, int(month))
        raise KeyError(person_id)

    def work_stop_of(self, person_id: str) -> tuple[int, int] | None:
        """``(year, month)`` the person stopped working for good in this trial, or None (still working at the
        end, or a record made without work data)."""
        for pid, year, month in self.work_stops:
            if pid == person_id:
                return None if year is None else (year, int(month))
        return None

    def birth_of(self, person_id: str) -> tuple[int, int] | None:
        """``(year, month)`` the person was born, or None (a record made without birth data)."""
        for pid, year, month in self.births:
            if pid == person_id:
                return int(year), int(month)
        return None

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-ready data (tuples become lists)."""
        out: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "rules_active":
                if value:
                    out[f.name] = [[token, list(years)] for token, years in value]
                continue
            if f.name == "time_off":
                if value:
                    out[f.name] = [list(run) for run in value]
                continue
            if f.name in ("deaths", "work_stops", "births"):
                value = [list(d) for d in value]
            elif isinstance(value, tuple):
                value = list(value)
            out[f.name] = value
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrialRecord":
        values = dict(data)
        for name in ("consumption", "taxes", "net_worth", "cash", "shortfall_years"):
            values[name] = tuple(values[name])
        for name in ("living", "debt_interest", "owner_costs", "home_value"):
            values[name] = tuple(values.get(name, ()))
        values["deaths"] = tuple(tuple(d) for d in values["deaths"])
        values["work_stops"] = tuple(tuple(w) for w in values.get("work_stops", ()))
        values["births"] = tuple(tuple(b) for b in values.get("births", ()))
        values["rules_active"] = tuple(
            (str(token), tuple(int(y) for y in years)) for token, years in values.get("rules_active", ())
        )
        values["time_off"] = tuple(tuple(run) for run in values.get("time_off", ()))
        return cls(**values)

    def rule_years(self, token: str) -> tuple[int, ...]:
        """The years the rule of conditional step ``token`` acted in (``KeyError`` for a step not in the plan)."""
        for rule, years in self.rules_active:
            if rule == token:
                return years
        raise KeyError(token)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "TrialRecord":
        return cls.from_dict(json.loads(text))


# --------------------------------------------------------------------------------------------------
# Seeds
# --------------------------------------------------------------------------------------------------


def trial_seeds(root_seed: int, n: int) -> list[int]:
    """``n`` independent, reproducible trial seeds from ``root_seed`` (the derivation ``life_model``'s
    ``MonteCarlo`` uses: children of a :class:`numpy.random.SeedSequence`)."""
    if n < 0:
        raise ValueError("n must be non-negative")
    sequence = np.random.SeedSequence(int(root_seed))
    return [int(child.generate_state(1)[0]) for child in sequence.spawn(n)]


# --------------------------------------------------------------------------------------------------
# One trial
# --------------------------------------------------------------------------------------------------

_CONFIG_TEMPLATE: Any = None


def _fresh_config() -> Any:
    """A fresh financial config: a copy of the packaged defaults this process loaded once."""
    global _CONFIG_TEMPLATE
    if _CONFIG_TEMPLATE is None:
        from life_model.config.financial_config import FinancialConfig

        template = FinancialConfig()
        template.model  # noqa: B018 - load the packaged tree before copying it
        _CONFIG_TEMPLATE = template
    return copy.deepcopy(_CONFIG_TEMPLATE)


def _stat(model: Any, title: str) -> float:
    for stat in (*model.STATS, *model.EXTRA_STATS):
        if stat.title == title:
            return float(stat.model_reporter(model) or 0.0)
    return 0.0


def _tax_deferred(model: Any, year: int, month: int) -> float:
    """The household's tax-deferred balance now, in the reporting currency (as the neutral
    ``Tax-Deferred Balance`` column figures it at a year end), classified as of ``year``."""
    from life_model.frame_columns import class_balances

    reporting = model.reporting_currency
    total = 0.0
    for account in model.registries.accounts_by_kind.get_all_items():
        amount = class_balances(account, year).get("tax_deferred", 0.0)
        if not amount:
            continue
        currency = getattr(account, "currency", reporting) or reporting
        if model.multi_currency and currency != reporting:
            amount *= model.fx.rate(currency, reporting, year, month)
        total += amount
    return total


def _entry_amount(model: Any, entry: Any) -> float:
    reporting = model.reporting_currency
    if model.multi_currency and entry.currency != reporting:
        return entry.amount * model.fx.annual_average(entry.currency, reporting, entry.year)
    return entry.amount


def economy_path(model: Any, years: Iterable[int]) -> list[list[float]]:
    """``[year, inflation, wage growth, equity, bond, cash yield, home appreciation]`` (percent) per year: the
    reporting currency's realized economy: the series it draws or reads (the mortgage rate, derived from the bond
    series, adds nothing a trial's digest needs)."""
    from life_model.economy import DRAWN_RATE_NAMES

    return [[int(y), *(float(model.economy.rate(name, y)) for name in DRAWN_RATE_NAMES)] for y in years]


def simulate_trial(
    spec: Any,
    seed: int,
    *,
    heir_tax_rate: float = HEIR_TAX_RATE,
    checks: str = "off",
    reuse_config: bool = True,
    collect_data: bool = False,
    rules: "Sequence[Rule]" = (),
) -> tuple[TrialRecord, Any]:
    """Run one trial of a validated :class:`~life_model.spec.HouseholdSpec`: ``(record, model)``.

    ``checks="strict"`` runs the invariant checker every simulated year. ``reuse_config`` and
    ``collect_data`` only change the cost (see the module docstring). ``rules`` are a plan's conditional steps
    (:func:`life_model_gym.actions.rules.compile_with_rules`): a :class:`~life_model_gym.actions.rules.RuleExecutor` evaluates them before the
    first simulated month of every year and the record's ``rules_active`` says when each acted. Without rules the
    month loop is exactly the one a plan without conditional steps always ran.
    """
    from life_model.ledger import household_balance_sheet
    from life_model.model import EventKind
    from life_model.spec import build_model

    if checks not in ("off", "strict"):
        raise ValueError(f"checks must be 'off' or 'strict', got {checks!r}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = build_model(
            spec,
            config=_fresh_config() if reuse_config else None,
            seed=seed,
            check=False,
            collect_data=collect_data,
        )
    if checks == "strict":
        model.checks = "strict"
    persons = list(model.household.people.items())
    deaths: dict[str, tuple[int, int] | None] = {pid: None for pid, _ in persons}
    last_work: dict[str, tuple[int, int] | None] = {pid: None for pid, _ in persons}
    off: list[tuple[str, int, int, float]] = []
    births = tuple((pid, *_birth(person)) for pid, person in persons)
    flows: dict[int, list[float]] = {}  # year -> [consumption, taxes, debt interest, living, owner costs]
    homes: dict[int, float] = {}  # year -> home value owned, a twelfth per month
    closes: dict[int, tuple[float, float, float]] = {}  # year -> (net worth, cash, tax-deferred)
    shortfalls: dict[int, float] = {}
    terminal: tuple[float, float, int] | None = None  # (net worth, tax-deferred, year)
    ledger, log = model.ledger, model.event_log
    position, events_seen = len(ledger), len(log.list)
    first_year = last_year = model.year
    first_month = model.month
    shortfall_kind = EventKind(SHORTFALL_KIND)
    final_month = (first_year, first_month)
    executor = None
    if rules:
        from life_model_gym.actions.rules import RuleExecutor

        executor = RuleExecutor(rules)

    while not model.is_finished and terminal is None:
        if executor is not None and model.is_year_start:
            # Before the year's first month: last December's year end is done, nothing of the new year has run.
            executor.at_year_start(model)
        year, month = model.year, model.month
        last_year = year
        final_month = (year, month)
        for pid, person in persons:
            if not person.is_deceased and _works_this_month(person):
                last_work[pid] = (year, month)
        off.extend(time_off_now(persons, year, month))
        # The household as it stands before the month: its estate if the last member dies this month.
        opening = (household_balance_sheet(model).net_worth, _tax_deferred(model, year, month), year)
        held = {id(home): float(home.home_value) for home in owned_homes(persons)}
        model.step()
        homes[year] = homes.get(year, 0.0) + home_value_month(model, persons, held, year)
        for entry in ledger.between(position):
            if entry.to_account is None and entry.from_account is not None:
                if entry.kind in CONSUMPTION_KINDS:
                    amount = _entry_amount(model, entry)
                    row = flows.setdefault(entry.year, [0.0, 0.0, 0.0, 0.0, 0.0])
                    row[0] += amount
                    row[2 if is_debt_interest(entry.kind, entry.sink) else 3] += amount
                    if is_owner_cost(entry.kind, entry.sink):
                        row[4] += amount
                elif entry.kind in TAX_KINDS:
                    flows.setdefault(entry.year, [0.0, 0.0, 0.0, 0.0, 0.0])[1] += _entry_amount(model, entry)
        position = len(ledger)
        for event in log.list[events_seen:]:
            if event.kind == shortfall_kind:
                at = int(event.year if event.year is not None else year)
                shortfalls[at] = shortfalls.get(at, 0.0) + float(event.amount or 0.0)
        events_seen = len(log.list)
        for pid, person in persons:
            if deaths[pid] is None and person.is_deceased:
                deaths[pid] = (year, month)
        if persons and all(p.is_deceased for _, p in persons):
            terminal = opening
        elif month == 12:
            closes[year] = (_stat(model, "Net Worth"), _stat(model, "Bank Balance"), _tax_deferred(model, year, 12))

    work_stops = []
    for pid, _ in persons:
        worked, died = last_work[pid], deaths[pid]
        if worked is None:
            stop: tuple[int, int] | None = (first_year, first_month)
        elif worked == (died or final_month):
            stop = None  # working in the month they died, or in the run's last month
        else:
            stop = _next_month(*worked)
        work_stops.append((pid, *(stop or (None, None))))
    if terminal is None:
        nw, _, deferred = closes.get(last_year, (0.0, 0.0, 0.0))
        terminal = (nw, deferred, last_year)
    reporting = model.reporting_currency

    def deflator(year: int) -> float:
        return float(model.economy.cumulative_inflation(year, currency=reporting)) or 1.0

    years = range(first_year, last_year + 1)
    empty = [0.0, 0.0, 0.0, 0.0, 0.0]
    consumption = tuple(_money(flows.get(y, empty)[0] / deflator(y)) for y in years)
    taxes = tuple(_money(flows.get(y, empty)[1] / deflator(y)) for y in years)
    debt_interest = tuple(_money(flows.get(y, empty)[2] / deflator(y)) for y in years)
    living = tuple(_money(flows.get(y, empty)[3] / deflator(y)) for y in years)
    owner_costs = tuple(_money(flows.get(y, empty)[4] / deflator(y)) for y in years)
    home_value = tuple(_money(homes.get(y, 0.0) / deflator(y)) for y in years)
    closed = [y for y in years if y in closes]
    net_worth = tuple(_money(closes[y][0] / deflator(y)) for y in closed)
    cash = tuple(_money(closes[y][1] / deflator(y)) for y in closed)
    terminal_nw = _money(terminal[0] / deflator(terminal[2]))
    terminal_deferred = _money(terminal[1] / deflator(terminal[2]))
    rate = round(float(heir_tax_rate), _RATE_DP)
    path = economy_path(model, years)
    digest = hashlib.sha256(json.dumps(path).encode()).hexdigest()[:16]
    record = TrialRecord(
        seed=int(seed),
        start_year=int(first_year),
        end_year=int(model.end_year),
        last_year=int(last_year),
        consumption=consumption,
        taxes=taxes,
        net_worth=net_worth,
        cash=cash,
        shortfall_years=tuple(sorted(shortfalls)),
        shortfall_total=_money(sum(amount / deflator(y) for y, amount in shortfalls.items())),
        deaths=tuple((pid, *(deaths[pid] or (None, None))) for pid, _ in persons),
        terminal_net_worth=terminal_nw,
        terminal_tax_deferred=terminal_deferred,
        heir_tax_rate=rate,
        terminal_net_worth_after_tax=_money(terminal_nw - rate * terminal_deferred),
        lifetime_taxes=_money(sum(taxes)),
        lowest_cash=min(cash) if cash else 0.0,
        economy_digest=digest,
        start_month=int(first_month),
        work_stops=tuple(work_stops),
        births=births,
        living=living,
        debt_interest=debt_interest,
        rules_active=executor.active_years() if executor is not None else (),
        owner_costs=owner_costs,
        home_value=home_value,
        time_off=time_off_runs(off, work_stops),
    )
    return record, model


#: By model, each job's (spec id) hours as a share of full time, set by the levers that cut hours: the engine has pay,
#: not hours, and a job an event starts does not exist until the event fires.
_HOURS_SHARE: "WeakKeyDictionary[Any, dict[str, float]]" = WeakKeyDictionary()


def set_hours_share(model: Any, job_id: str, share: float) -> None:
    """Say that the job ``job_id`` takes ``share`` (0 to 1) of full-time hours from now on; money is not affected."""
    if not 0 <= share <= 1:
        raise ValueError(f"share must be from 0 to 1, got {share!r}")
    _HOURS_SHARE.setdefault(model, {})[str(job_id)] = float(share)


def time_off_now(persons: Iterable[tuple[str, Any]], year: int, month: int) -> list[tuple[str, int, int, float]]:
    """``(person id, year, month, share off)`` of each living person who is off this month for part of full time:
    all of it once retired with no job paying, else what the hours of their paying jobs leave."""
    out = []
    for pid, person in persons:
        if person.is_deceased:
            continue
        paying = [job for job in person.jobs if not job.retired and job.pays_this_month]
        if paying:
            hours = _HOURS_SHARE.get(person.model, {})
            share = 1.0 - min(1.0, sum(hours.get(str(job.spec_id), 1.0) for job in paying)) if hours else 0.0
        else:
            share = 1.0 if person.retirement_triggered else 0.0
        if share > 0:
            out.append((pid, year, month, share))
    return out


def time_off_runs(
    off: Iterable[tuple[str, int, int, float]], work_stops: Iterable[tuple[str, int | None, int | None]]
) -> tuple[tuple[str, int, int, int, float], ...]:
    """The record's ``time_off``: the months of :func:`time_off_now` before each person's final stop (which already
    counts from there), as stretches of one share, by person and date."""
    stops = {pid: None if year is None else (int(year), int(month)) for pid, year, month in work_stops}
    runs: list[list[Any]] = []
    for pid, year, month, share in sorted(off, key=lambda m: (list(stops).index(m[0]), m[1], m[2])):
        stop = stops[pid]
        if stop is not None and (year, month) >= stop:
            continue
        if runs:
            last = runs[-1]
            after = (last[1] * 12 + last[2] - 1 + last[3]) == year * 12 + month - 1
            if last[0] == pid and last[4] == round(share, 4) and after:
                last[3] += 1
                continue
        runs.append([pid, int(year), int(month), 1, round(share, 4)])
    return tuple(tuple(run) for run in runs)  # type: ignore[misc]


def _works_this_month(person: Any) -> bool:
    """Whether a job or business of the person pays in the current month (not retired, within its dates)."""
    return any(not job.retired and job.pays_this_month for job in person.jobs)


def _birth(person: Any) -> tuple[int, int]:
    """The person's birth ``(year, month)``."""
    return int(person.birth_year), int(person.birth_month)


def _next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


# --------------------------------------------------------------------------------------------------
# Many trials
# --------------------------------------------------------------------------------------------------


class ScenarioConflict(ValueError):
    """The spec names an economy scenario (``meta.scenario``) and the caller asked for another."""


def trial_scenario(spec: Any, scenario: str | None) -> str | None:
    """The scenario trials of ``spec`` run under when the caller asks for ``scenario``.

    ``None`` keeps the spec's own ``meta.scenario`` (or none). A named scenario is used when the spec names none
    or the same one. A spec that names a *different* scenario raises :class:`ScenarioConflict` rather than having
    it silently replaced: a named scenario replaces the economy with a fixed or scripted one (no random economy
    draws), so swapping it for ``"stochastic"`` or the other way round changes what the trials mean. Pass
    ``scenario=None`` to run such a spec under its own scenario.
    """
    from life_model.api import load_spec

    named = load_spec(spec).meta.scenario
    if scenario is None or named is None or named == scenario:
        return scenario
    raise ScenarioConflict(
        f"the spec names the economy scenario {named!r} (meta.scenario) but the trials were asked to run under "
        f"{scenario!r}; pass scenario=None to run it under its own, or remove meta.scenario"
    )


def _prepared(spec: Any, scenario: str | None, checks: str) -> Any:
    """The validated, run-ready spec: scenario applied (:func:`trial_scenario`), validated once, default country
    pinned (a worker process starts from the registry's own default)."""
    from life_model.api import build, prepare_spec
    from life_model.spec.residence import household_default

    prepared = prepare_spec(spec, scenario=trial_scenario(spec, scenario))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        build(prepared, checks="strict" if checks == "strict" else "warn", collect_data=False)
    code = household_default(prepared.meta)
    if prepared.meta.default_country != code:
        prepared = prepared.model_copy(update={"meta": prepared.meta.model_copy(update={"default_country": code})})
    return prepared


def _run_chunk(args: tuple) -> tuple[str, int, list[dict]]:
    """Process-pool worker: ``(key, offset, records as dicts)`` for one chunk of seeds."""
    key, offset, spec, seeds, heir_tax_rate, checks, rules = args
    records = [simulate_trial(spec, seed, heir_tax_rate=heir_tax_rate, checks=checks, rules=rules)[0] for seed in seeds]
    return key, offset, [r.to_dict() for r in records]


def _execute(
    jobs: dict[str, tuple[Any, tuple]],
    seeds: Sequence[int],
    workers: int,
    heir_tax_rate: float,
    checks: str,
    executor: Executor | None = None,
):
    """Run every job's ``(spec, rules)`` on every seed: ``{key: [TrialRecord, ...]}`` in seed order."""
    seeds = [int(s) for s in seeds]
    return _execute_each(
        {key: (spec, seeds, rules) for key, (spec, rules) in jobs.items()}, workers, heir_tax_rate, checks, executor
    )


def _execute_each(
    jobs: dict[str, tuple[Any, Sequence[int], tuple]],
    workers: int,
    heir_tax_rate: float,
    checks: str,
    executor: Executor | None = None,
) -> dict[str, list[TrialRecord]]:
    """Run each job's spec and rules on its own seeds: ``{key: [TrialRecord, ...]}`` in each job's seed order."""
    jobs = {key: (spec, [int(s) for s in seeds], tuple(rules)) for key, (spec, seeds, rules) in jobs.items()}
    results: dict[str, list[TrialRecord | None]] = {key: [None] * len(seeds) for key, (_, seeds, _) in jobs.items()}
    total = sum(len(seeds) for _, seeds, _ in jobs.values())
    if executor is None and (workers <= 1 or total == 0):
        for key, (spec, seeds, rules) in jobs.items():
            results[key] = [
                simulate_trial(spec, s, heir_tax_rate=heir_tax_rate, checks=checks, rules=rules)[0] for s in seeds
            ]
        return results  # type: ignore[return-value]
    slots = workers if executor is None else max(1, getattr(executor, "_max_workers", workers))
    size = max(1, math.ceil(total / (slots * 4)))
    tasks = [
        (key, start, spec, seeds[start : start + size], heir_tax_rate, checks, rules)
        for key, (spec, seeds, rules) in jobs.items()
        for start in range(0, len(seeds), size)
    ]

    def collect(pool: Executor) -> None:
        for key, offset, records in pool.map(_run_chunk, tasks):
            for i, record in enumerate(records):
                results[key][offset + i] = TrialRecord.from_dict(record)

    if executor is not None:
        collect(executor)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool)
    return results  # type: ignore[return-value]


def prepare_trial_spec(spec: Any, *, scenario: str | None = "stochastic", checks: str = "off") -> Any:
    """The run-ready spec :func:`run_trials` simulates: ``scenario`` applied (see :func:`run_trials`), validated
    once (an invalid spec raises ``SpecValidationError``) and the default country pinned for worker processes.
    Pass it to :func:`run_jobs`."""
    return _prepared(spec, scenario, checks)


def run_jobs(
    jobs: "dict[str, tuple[Any, Iterable[int]] | tuple[Any, Iterable[int], Sequence[Rule]]]",
    *,
    workers: int = 1,
    executor: Executor | None = None,
    heir_tax_rate: float = HEIR_TAX_RATE,
    checks: str = "off",
) -> dict[str, list[TrialRecord]]:
    """Run several prepared specs (:func:`prepare_trial_spec`), each on its own seeds: ``{key: (spec, seeds)}``
    (or ``(spec, seeds, rules)``, with a plan's rules from :func:`life_model_gym.actions.rules.compile_with_rules`) to ``{key:
    [TrialRecord, ...]}`` in each job's seed order. Every trial is a function of its spec, rules and seed alone, so
    the records do not depend on ``workers`` or on how the jobs are grouped. ``executor`` runs the trials in a pool
    the caller owns (and keeps open); else ``workers > 1`` opens one for this call."""
    return _execute_each(
        {key: (job[0], list(job[1]), tuple(job[2]) if len(job) > 2 else ()) for key, job in jobs.items()},
        _workers(workers),
        heir_tax_rate,
        checks,
        executor,
    )


def _workers(workers: int | None) -> int:
    if workers is None:
        return os.cpu_count() or 1
    if workers < 1:
        raise ValueError("workers must be at least 1")
    return int(workers)


def run_trials(
    spec: Any,
    seeds: Iterable[int],
    *,
    scenario: str | None = "stochastic",
    workers: int = 1,
    heir_tax_rate: float = HEIR_TAX_RATE,
    checks: str = "off",
    executor: Executor | None = None,
    rules: "Sequence[Rule]" = (),
) -> list[TrialRecord]:
    """One :class:`TrialRecord` per seed, in seed order.

    ``spec`` is anything ``life_model.api.load_spec`` accepts. ``scenario`` is the economy scenario
    (``"stochastic"``: random economy draws; None keeps the spec's own ``meta.scenario``). A spec that names
    another scenario than the one asked for raises :class:`ScenarioConflict` (:func:`trial_scenario`). The spec is validated once (an invalid
    one raises ``SpecValidationError``); ``checks="strict"`` also refuses validator warnings and runs the
    invariant checker in every trial. ``workers > 1`` runs the trials in a process pool; ``executor`` in a pool
    the caller owns. ``rules`` are the conditional steps of a plan whose other steps ``spec`` already holds
    (:func:`life_model_gym.actions.rules.compile_with_rules` gives both); every trial carries them out (:func:`simulate_trial`).
    """
    prepared = _prepared(spec, scenario, checks)
    jobs = {"spec": (prepared, tuple(rules))}
    return _execute(jobs, list(seeds), _workers(workers), heir_tax_rate, checks, executor)["spec"]


def run_paired(spec: Any, plans: Iterable["Plan | str"], seeds: Iterable[int], **kwargs: Any) -> dict:
    """Run every plan on the same seeds: ``{plan token: [TrialRecord, ...]}`` (in the order the plans are
    given; a repeated plan is run once). Each plan is compiled with :func:`~life_model_gym.actions.compile.compile_plan`, or,
    when it holds a conditional step, split by :func:`life_model_gym.actions.rules.compile_with_rules` into a compiled spec and
    the rules every trial carries out; ``kwargs`` are :func:`run_trials`'s (``scenario``, ``workers``,
    ``heir_tax_rate``, ``checks``, ``executor``)."""
    scenario = kwargs.pop("scenario", "stochastic")
    executor = kwargs.pop("executor", None)
    workers = _workers(kwargs.pop("workers", 1))
    heir_tax_rate = kwargs.pop("heir_tax_rate", HEIR_TAX_RATE)
    checks = kwargs.pop("checks", "off")
    if kwargs:
        raise TypeError(f"unexpected arguments: {', '.join(kwargs)}")
    jobs: dict[str, tuple[Any, tuple]] = {}
    for plan in plans:
        plan = Plan.parse(plan) if isinstance(plan, str) else plan
        token = plan.token()
        if token in jobs:
            continue
        if any(step.timing.kind == "condition" for step in plan.steps):
            from life_model_gym.actions.rules import compile_with_rules

            split = compile_with_rules(spec, plan)
            jobs[token] = (_prepared(split.spec, scenario, checks), split.rules)
        else:
            jobs[token] = (_prepared(compile_plan(spec, plan), scenario, checks), ())
    results = _execute(jobs, list(seeds), workers, heir_tax_rate, checks, executor)
    unpaired = unpaired_plans(results)
    if unpaired:
        hazards = pairing_hazards(spec)
        why = f" Likely cause: {'; '.join(hazards)}." if hazards else ""
        warnings.warn(
            "plans did not meet the same random draws as the first plan (a different realized economy or death "
            f"timing on the same seed): {', '.join(f'{t} ({n} trials)' for t, n in unpaired.items())}.{why}",
            PairingWarning,
            stacklevel=2,
        )
    return results


class PairingWarning(UserWarning):
    """Plans run on the same seeds met different random draws, so their per-trial differences are not paired."""


def unpaired_plans(results: dict[str, list[TrialRecord]]) -> dict[str, int]:
    """``{token: trials}`` for each plan whose trials met another realized economy or other death timings than
    the first plan's on the same seeds (empty when every plan is paired)."""
    if not results:
        return {}
    first = next(iter(results.values()))
    out = {}
    for token, records in results.items():
        n = sum(1 for a, b in zip(first, records) if a.economy_digest != b.economy_digest or a.deaths != b.deaths)
        if n:
            out[token] = n
    return out


def pairing_hazards(spec: Any) -> list[str]:
    """What in the household can make plans meet different random draws on the same seed: nothing in any spec.

    Only the stochastic economy and mortality draw from the model's main random stream, a fixed number of draws
    each month whatever the plan. Every other draw has its own stream, keyed by the seed and what it draws for (a
    job's ranged bonus by the job and the year, long-term care by the person, exchange rates and another
    currency's economy by the series), so no plan moves them. :func:`run_paired` adds what this returns to its
    warning as the likely cause.
    """
    return []


def split_seeds(root_seed: int, *sizes: int) -> list[list[int]]:
    """Disjoint lists of distinct seeds of the given sizes from ``root_seed`` (in order)."""
    total = sum(sizes)
    n = total
    while True:
        unique = list(dict.fromkeys(trial_seeds(root_seed, n)))
        if len(unique) >= total:
            break
        n += 1
    out, start = [], 0
    for size in sizes:
        out.append(unique[start : start + size])
        start += size
    return out
