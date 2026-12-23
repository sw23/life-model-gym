# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""A live trial: :func:`life_model_gym.reward.trials.simulate_trial`'s month loop with edits applied between months.

:func:`run_schedule` runs one trial of a household with a schedule of edits, ``{month index: [edits]}`` (month 0 is
the first simulated month; an edit at month ``m`` is applied before month ``m`` is simulated), or with a callable
that is asked for the month's edits before each month. It returns the trial's :class:`~life_model_gym.reward.trials.TrialRecord`,
the model and the bound :class:`~life_model_gym.envs.levers.LeverSet` (whose ``history`` lists what was applied).

:func:`life_model_gym.reward.trials.simulate_trial` has no per-month hook, so the loop is written here, the way
``src/life_model_gym/envs/spec_env.py``'s ``_TrialRun`` writes it: the same construction, the same bookkeeping and the same record
(``tests/envs/test_levers_driver.py`` holds a run with no edit to ``simulate_trial``'s record, field for field).

:func:`lever_ready_spec` gives the household the empty accounts the levers route money into when it has none (a
traditional and a Roth IRA for each U.S. person with a job or business, a brokerage account for each person with a
bank account), as :func:`life_model_gym.actions.compile.compile_plan` opens one for an ``ira`` or ``sweep`` step. An empty account
changes no number (the tests hold the as-written record equal with and without them).
"""

import copy
import hashlib
import json
import warnings
from collections.abc import Iterable
from typing import Any

from life_model_gym.actions.steps import is_us_person, items, people, spec_data
from life_model_gym.reward.trials import (
    CONSUMPTION_KINDS,
    HEIR_TAX_RATE,
    TAX_KINDS,
    TrialRecord,
    economy_path,
    home_value_month,
    is_debt_interest,
    is_owner_cost,
    owned_homes,
    prepare_trial_spec,
    time_off_now,
    time_off_runs,
)

from .base import Edit, LeverSet, bind

__all__ = ["LiveTrial", "lever_ready_spec", "run_schedule"]

#: Event kind of a year the household could not pay its bills (as :mod:`life_model_gym.reward.trials` reads it).
SHORTFALL_KIND = "shortfall_debt"


def lever_ready_spec(spec: Any, families: "Iterable[str] | None" = None) -> dict:
    """The household's spec data with the empty accounts the ``ira``, ``lump``, ``sweep`` and ``save`` levers need
    (see the module docstring); ``families`` limits it to those families' accounts."""
    from life_model_gym.actions.compile import _add_account

    wanted = set(("ira", "sweep", "save", "lump") if families is None else families)
    data = spec_data(spec)
    for person in list(people(data)):
        pid = str(person["id"])
        earns = bool(person.get("jobs")) or person.get("self_employment") is not None
        if wanted & {"ira", "lump"} and earns and is_us_person(data, person):
            for kind in ("traditional_ira", "roth_ira"):
                current = next(p for p in people(data) if p["id"] == pid)
                if not items(current, "accounts", (kind,)):
                    data, _ = _add_account(data, pid, {"kind": kind, "balance": 0.0})
        current = next(p for p in people(data) if p["id"] == pid)
        banks = [a for _, a in items(current, "accounts", ("bank",)) if not a.get("reserve")]
        if wanted & {"sweep", "save", "lump"} and banks and not items(current, "accounts", ("brokerage",)):
            data, _ = _add_account(data, pid, {"kind": "brokerage", "balance": 0.0})
    return data


_CONFIG_TEMPLATE: Any = None


def _fresh_config() -> Any:
    """A copy of the packaged financial config, loaded once per process (as :mod:`life_model_gym.reward.trials` does)."""
    global _CONFIG_TEMPLATE
    if _CONFIG_TEMPLATE is None:
        from life_model.config.financial_config import FinancialConfig

        template = FinancialConfig()
        template.model  # noqa: B018 - load the packaged tree before copying it
        _CONFIG_TEMPLATE = template
    return copy.deepcopy(_CONFIG_TEMPLATE)


def _money(value: float) -> float:
    value = round(float(value), 2)
    return 0.0 if value == 0 else value


def _stat(model: Any, title: str) -> float:
    for stat in (*model.STATS, *model.EXTRA_STATS):
        if stat.title == title:
            return float(stat.model_reporter(model) or 0.0)
    return 0.0


def _tax_deferred(model: Any, year: int, month: int) -> float:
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


def _works_this_month(person: Any) -> bool:
    return any(not job.retired and job.pays_this_month for job in person.jobs)


def _next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


class LiveTrial:
    """One trial of a prepared household spec (:func:`life_model_gym.reward.trials.prepare_trial_spec`) and seed, with its live
    levers bound before the first month. :meth:`run` simulates it to the end."""

    def __init__(
        self,
        spec: Any,
        seed: int,
        *,
        families: "Iterable[str] | None" = None,
        heir_tax_rate: float = HEIR_TAX_RATE,
    ):
        from life_model.ledger import household_balance_sheet
        from life_model.model import EventKind
        from life_model.spec import build_model

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = build_model(spec, config=_fresh_config(), seed=seed, check=False, collect_data=False)
        self.model = model
        self.seed = int(seed)
        self.heir_tax_rate = heir_tax_rate
        self.levers: LeverSet = bind(model, spec_data(spec), families)
        self._balance_sheet = household_balance_sheet
        self.persons = list(model.household.people.items())
        self.deaths: dict[str, tuple[int, int] | None] = {pid: None for pid, _ in self.persons}
        self.last_work: dict[str, tuple[int, int] | None] = {pid: None for pid, _ in self.persons}
        self._off: list[tuple[str, int, int, float]] = []
        self.births = tuple((pid, int(p.birth_year), int(p.birth_month)) for pid, p in self.persons)
        self.flows: dict[int, list[float]] = {}
        self.homes: dict[int, float] = {}
        self.closes: dict[int, tuple[float, float, float]] = {}
        self.shortfalls: dict[int, float] = {}
        self.terminal: tuple[float, float, int] | None = None
        self._ledger, self._log = model.ledger, model.event_log
        self._position, self._events_seen = len(self._ledger), len(self._log.list)
        self.first_year = self.last_year = model.year
        self.first_month = model.month
        self._shortfall_kind = EventKind(SHORTFALL_KIND)
        self.final_month = (self.first_year, self.first_month)

    @property
    def finished(self) -> bool:
        return self.model.is_finished or self.terminal is not None

    @property
    def month_index(self) -> int:
        """The month about to be simulated (0: the first)."""
        return int(self.model.period)

    def step_month(self) -> None:
        """Simulate one month and book it (``simulate_trial``'s loop body)."""
        model, persons = self.model, self.persons
        year, month = model.year, model.month
        self.last_year = year
        self.final_month = (year, month)
        for pid, person in persons:
            if not person.is_deceased and _works_this_month(person):
                self.last_work[pid] = (year, month)
        self._off.extend(time_off_now(persons, year, month))
        opening = (self._balance_sheet(model).net_worth, _tax_deferred(model, year, month), year)
        held = {id(home): float(home.home_value) for home in owned_homes(persons)}
        model.step()
        self.homes[year] = self.homes.get(year, 0.0) + home_value_month(model, persons, held, year)
        flows = self.flows
        for entry in self._ledger.between(self._position):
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
        self._position = len(self._ledger)
        for event in self._log.list[self._events_seen :]:
            if event.kind == self._shortfall_kind:
                at = int(event.year if event.year is not None else year)
                self.shortfalls[at] = self.shortfalls.get(at, 0.0) + float(event.amount or 0.0)
        self._events_seen = len(self._log.list)
        for pid, person in persons:
            if self.deaths[pid] is None and person.is_deceased:
                self.deaths[pid] = (year, month)
        if persons and all(p.is_deceased for _, p in persons):
            self.terminal = opening
        elif month == 12:
            self.closes[year] = (
                _stat(model, "Net Worth"),
                _stat(model, "Bank Balance"),
                _tax_deferred(model, year, 12),
            )

    def run(self, schedule: Any = None) -> TrialRecord:
        """Simulate to the end, applying the schedule's edits before each month (see :func:`run_schedule`)."""
        while not self.finished:
            for edit in _edits_for(schedule, self):
                self.levers.apply(edit)
            self.step_month()
        return self.record()

    def deflator(self, year: int) -> float:
        reporting = self.model.reporting_currency
        return float(self.model.economy.cumulative_inflation(year, currency=reporting)) or 1.0

    def record(self) -> TrialRecord:
        """The finished trial's record (``simulate_trial``'s, field for field; ``rules_active`` empty)."""
        model = self.model
        first_year, first_month, last_year = self.first_year, self.first_month, self.last_year
        work_stops = []
        for pid, _ in self.persons:
            worked, died = self.last_work[pid], self.deaths[pid]
            if worked is None:
                stop: tuple[int, int] | None = (first_year, first_month)
            elif worked == (died or self.final_month):
                stop = None
            else:
                stop = _next_month(*worked)
            work_stops.append((pid, *(stop or (None, None))))
        terminal = self.terminal
        if terminal is None:
            nw, _, deferred = self.closes.get(last_year, (0.0, 0.0, 0.0))
            terminal = (nw, deferred, last_year)
        deflator = self.deflator
        years = range(first_year, last_year + 1)
        empty = [0.0, 0.0, 0.0, 0.0, 0.0]
        flows, closes, shortfalls = self.flows, self.closes, self.shortfalls
        closed = [y for y in years if y in closes]
        terminal_nw = _money(terminal[0] / deflator(terminal[2]))
        terminal_deferred = _money(terminal[1] / deflator(terminal[2]))
        taxes = tuple(_money(flows.get(y, empty)[1] / deflator(y)) for y in years)
        cash = tuple(_money(closes[y][1] / deflator(y)) for y in closed)
        rate = round(float(self.heir_tax_rate), 4)
        path = economy_path(model, years)
        return TrialRecord(
            seed=self.seed,
            start_year=int(first_year),
            end_year=int(model.end_year),
            last_year=int(last_year),
            consumption=tuple(_money(flows.get(y, empty)[0] / deflator(y)) for y in years),
            taxes=taxes,
            net_worth=tuple(_money(closes[y][0] / deflator(y)) for y in closed),
            cash=cash,
            shortfall_years=tuple(sorted(shortfalls)),
            shortfall_total=_money(sum(amount / deflator(y) for y, amount in shortfalls.items())),
            deaths=tuple((pid, *(self.deaths[pid] or (None, None))) for pid, _ in self.persons),
            terminal_net_worth=terminal_nw,
            terminal_tax_deferred=terminal_deferred,
            heir_tax_rate=rate,
            terminal_net_worth_after_tax=_money(terminal_nw - rate * terminal_deferred),
            lifetime_taxes=_money(sum(taxes)),
            lowest_cash=min(cash) if cash else 0.0,
            economy_digest=hashlib.sha256(json.dumps(path).encode()).hexdigest()[:16],
            start_month=int(first_month),
            work_stops=tuple(work_stops),
            births=self.births,
            living=tuple(_money(flows.get(y, empty)[3] / deflator(y)) for y in years),
            debt_interest=tuple(_money(flows.get(y, empty)[2] / deflator(y)) for y in years),
            owner_costs=tuple(_money(flows.get(y, empty)[4] / deflator(y)) for y in years),
            home_value=tuple(_money(self.homes.get(y, 0.0) / deflator(y)) for y in years),
            time_off=time_off_runs(self._off, work_stops),
        )


def _edits_for(schedule: Any, trial: LiveTrial) -> Iterable["Edit | str"]:
    if schedule is None:
        return ()
    if callable(schedule):
        return list(schedule(trial) or ())
    return schedule.get(trial.month_index, ())


def run_schedule(
    spec: Any,
    seed: int,
    schedule: Any = None,
    *,
    families: "Iterable[str] | None" = None,
    scenario: str | None = "stochastic",
    prepared: bool = False,
    lever_ready: bool = True,
    heir_tax_rate: float = HEIR_TAX_RATE,
) -> tuple[TrialRecord, Any, LeverSet]:
    """Run one live trial of a generated household: ``(record, model, levers)``.

    ``schedule`` is ``{month index: [edits]}`` (an edit or its token; month 0 is the first simulated month), or a
    callable given the :class:`LiveTrial` before each month and returning that month's edits, or None (no edit).
    The spec is made lever-ready (:func:`lever_ready_spec`, unless ``lever_ready=False``) and prepared for trials
    under ``scenario`` (:func:`life_model_gym.reward.trials.prepare_trial_spec`) unless ``prepared`` says it already is.
    """
    if not prepared:
        data = lever_ready_spec(spec, families) if lever_ready else spec_data(spec)
        spec = prepare_trial_spec(data, scenario=scenario)
    trial = LiveTrial(spec, seed, families=families, heir_tax_rate=heir_tax_rate)
    record = trial.run(schedule)
    return record, trial.model, trial.levers
