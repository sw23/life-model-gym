# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""State-contingent rules: conditional (``if-<cond>``) steps carried out inside the paired trials.

A household spec has no conditional rules, so :func:`~life_model_gym.actions.compile.compile_plan` refuses a conditional step.
:func:`compile_with_rules` splits a plan instead: its unconditional steps compile into the spec as always, and each
conditional step becomes a :class:`Rule`. :func:`life_model_gym.reward.trials.simulate_trial` owns the month loop, so it runs a
:class:`RuleExecutor` over the rules once a year; nothing in the engine changes, and a trial without rules runs the
loop exactly as before (the same :class:`~life_model_gym.reward.trials.TrialRecord`, bit for bit).

**When.** A rule is evaluated once a simulated year, before the year's first month is simulated: before
``model.step()`` of January (of the run's first month, in the first year), so after the previous December's year
end (its taxes, escalators and rebalancing) and before the new year's economy draw, income, events and bills.

**What a condition sees.** Only that moment's state and the history of earlier evaluations:

* *investable balances*: the nominal balances of every bank account (reserves included), fixed-income holding,
  brokerage account and kinded account (401(k), IRAs, Roth IRAs, HSAs, inherited pre-tax and registered
  accounts) held by a living household member, education accounts (529 plans) left out. Homes, vehicles,
  donor-advised funds, annuities, pensions and insurance cash values are not investable, and debts are not
  netted. Before any tax: a pre-tax dollar counts as a dollar.
* *real* balances: investable balances divided by the price level at the start of the year (the economy's
  cumulative inflation of the years already simulated; 1.0 in the first year), the deflator the trial records use.
* *drawdown*: how far real investable balances are below their high-water mark, in percent:
  ``100 * (1 - real / mark)``, where the mark is the highest real balance seen at any evaluation so far, this one
  included (so 0 at the first evaluation, and 0 for a household with nothing invested).
* *funding*: investable balances over the household's written living spending for the coming year, in years;
  infinite when nothing is spent. Written living spending is every living member's base spending plus the annual
  amount of each categorized spending line active in the year, with a conditional ``spend`` step's own change
  taken out, so a guardrail never switches its own funding condition by cutting.
* *market drawdown*: how far the stock market's real total-return level is below its high-water mark, in percent.
  The level is the product, over every calendar year of the run already simulated (through last December), of
  ``(1 + equity return) / (1 + inflation)`` as the economy realized them; it is 1.0 at the first evaluation (so the
  drawdown is 0 in the first year), and the run's first calendar year counts whole, as the deflator counts it. The
  mark is the highest level at any evaluation so far, this one included. It reads the economy only, nothing of the
  household, so it does not move when a retiree spends savings down as planned.

Nothing is read from the economy of the year being entered or later, nothing from a person's future, and no
random draw is made: an evaluation reads balances, spending budgets and earlier years' inflation and equity
returns only, so the economy and mortality paths of a trial are the same with and without rules (see
:func:`trials.unpaired_plans <life_model_gym.reward.trials.unpaired_plans>`).

**No latching, no band.** Every condition is evaluated afresh each year from that year's state; none stays on
once triggered, and none has a hysteresis band. The reversible levers (``spend``, ``alloc``, ``roth``) follow
their condition year by year. None needs a band: the funding condition is measured against written spending, so
a cut cannot turn its own condition off, drawdown moves only with balances, market drawdown only with the economy,
and switching a lever costs nothing in
the engine (no trading costs; an allocation is a target the account rebalances to every year end). The one-way
levers act at most once (``claim``) or a bounded number of times (``retire``, :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS`).

**The conditional families** (each, in a year its condition holds, has the effect of its unconditional twin):

========  ==========================================================================================
Family    While the condition holds
========  ==========================================================================================
spend     Every living person's base living spending is the written base times ``1 + pct/100`` (rounded
          to cents when the change starts, as ``spend:hh:<pct>@now`` rounds the spec amount); when it
          stops holding the written base is restored (the base as cut, scaled back by the written-to-cut
          ratio, so the growth, schedule steps, ``change_spending`` events and survivor shares that applied
          during the cut carry over). Categorized lines are not changed, as with the unconditional step.
alloc     Every account of the person that follows the economy at the start (the accounts
          ``alloc:<person>:<e>@now`` sets) gets the target allocation ``e``% equity, the rest bonds
          (100: the account follows the equity return); when it stops holding each gets back the allocation
          it had before the switch.
claim     In the first year from age 62 (``year - birth_year``) in which the condition holds and that
          would claim earlier than planned, Social Security is claimed at that age, as
          ``claim:<person>@y<year>`` would (in the person's birth month of that year); otherwise the claim
          stays where the plan or spec put it. Checked up to 70.
retire    In the January of the year the person's retirement is due (``retirement_age`` or an earlier
          ``retire`` event), when the condition holds, the retirement moves one year later, as
          ``retire:<person>@age<planned + k>`` does: the person's ``retire`` events are dropped,
          ``retirement_age`` becomes the new age and the planned change of living spending at retirement
          (the ``retirement_spending_<person>`` events) is re-dated to it. Checked again the next year,
          at most :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS` times. The Social Security claim does not move.
roth      The step's conversion window and bracket compile into the spec as for ``roth:...@now``; in each
          January of the window in which the condition holds, that year's conversion (which runs in
          December) is skipped.
========  ==========================================================================================

**Bands.** Several ``spend`` steps, or several ``alloc`` steps of one person, can share the lever when no two of their
conditions can hold together (:meth:`Condition.excludes <life_model_gym.actions.steps.Condition.excludes>`), as in
``spend:hh:-20@if-fundlt8+spend:hh:20@if-fund8to15+spend:hh:50@if-fundge15``. When a year moves the household to another
band, the written state comes back before the new band's change applies, so the steps' order does not matter.

**Conflicts.** Otherwise one rule per family and target: two conditional steps of the same family and target, or a
conditional and an unconditional one, raise :class:`~life_model_gym.actions.steps.ConflictingSteps`. Rules of different
families apply in plan order, each to the same evaluation.

**Not supported** (:class:`~life_model_gym.actions.steps.ConditionalStepUnsupported`): a condition not in
:data:`~life_model_gym.actions.steps.CONDITIONS`; the families ``k401``, ``ira``, ``hsa``, ``sweep``, ``extra``, ``prepay`` and
``order``; and a model with more than one currency (the measures are read in one currency).
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .compile import RETIREMENT_SPENDING_ID, compile_plan
from .steps import (
    BANDED_FAMILIES,
    CLAIM_MAX_AGE,
    CLAIM_MIN_AGE,
    CONDITIONAL_FAMILIES,
    HOUSEHOLD,
    RETIRE_DELAY_CAP_YEARS,
    Condition,
    ConditionalStepUnsupported,
    ConflictingSteps,
    Plan,
    Step,
    StepNotApplicable,
    Timing,
    allocation_accounts,
    effective_claim_age,
    end_year,
    has_earned_income,
    is_working,
    parse_condition,
    people,
    person_by_id,
    planned_retirement_age,
    pretax_sources,
    roth_window,
    us_block,
    year_at_age,
)

__all__ = [
    "CompiledPlan",
    "Observation",
    "Rule",
    "RuleExecutor",
    "check_shared_levers",
    "compile_with_rules",
    "has_conditional_steps",
]


# --------------------------------------------------------------------------------------------------
# Rules and the split
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """One conditional step, resolved against the compiled household (picklable, so it travels to worker
    processes with the spec).

    Attributes:
        step: The conditional step as written in the plan.
        condition: Its parsed condition.
        planned_age: ``retire``: the person's planned retirement age in the compiled spec.
        years: ``roth``: the calendar years of the conversion window compiled into the spec.
        bracket: ``roth``: the bracket the conversions fill.
    """

    step: Step
    condition: Condition
    planned_age: float | None = None
    years: tuple[int, ...] = ()
    bracket: float | None = None

    @property
    def token(self) -> str:
        return self.step.token()


@dataclass(frozen=True)
class CompiledPlan:
    """A plan split for the trials: ``spec`` (plain spec data with the unconditional steps applied) and
    ``rules`` (the conditional steps, in plan order)."""

    spec: dict
    rules: tuple[Rule, ...] = ()


def has_conditional_steps(plan: "Plan | str") -> bool:
    """Whether the plan holds a conditional (``if-<cond>``) step."""
    plan = Plan.parse(plan) if isinstance(plan, str) else plan
    return any(step.timing.kind == "condition" for step in plan.steps)


def compile_with_rules(spec: Any, plan: "Plan | str") -> CompiledPlan:
    """Split ``plan`` into the compiled spec and its rules (see the module docstring).

    A plan without a conditional step gives ``compile_plan(spec, plan)`` and no rules. A conditional ``roth`` step
    compiles its window as ``roth:...@now`` would, in its place among the plan's steps; the other conditional
    families compile nothing into the spec.

    Raises:
        ConditionalStepUnsupported: A conditional step of a family or condition the executor does not run.
        ConflictingSteps: Two conditional steps of one family and target (but bands, see the module docstring), a
            conditional and an unconditional one, or any conflict
            :func:`~life_model_gym.actions.compile.compile_plan` finds.
        StepNotApplicable: A step's target is not in the household or the step cannot apply to it.
    """
    plan = Plan.parse(plan) if isinstance(plan, str) else plan
    conditional = [step for step in plan.steps if step.timing.kind == "condition"]
    if not conditional:
        return CompiledPlan(compile_plan(spec, plan), ())
    conditions = {}
    for step in conditional:
        if step.family not in CONDITIONAL_FAMILIES:
            raise ConditionalStepUnsupported(
                f"{step.token()}: no rule runs a conditional {step.family} step "
                f"(conditional families: {', '.join(CONDITIONAL_FAMILIES)})"
            )
        conditions[step] = parse_condition(str(step.timing.value))
    check_shared_levers([(step, conditions[step]) for step in conditional])
    seen = {(step.family, step.target): step for step in conditional}
    for step in plan.steps:
        other = seen.get((step.family, step.target))
        if other is not None and step.timing.kind != "condition":
            raise ConflictingSteps(
                f"{other.token()} and {step.token()} both set {step.family} for {step.target} (a conditional step "
                "takes the whole lever)"
            )
    compiled = [
        Step(step.family, step.target, step.params, Timing.now()) if step.family == "roth" else step
        for step in plan.steps
        if step.timing.kind != "condition" or step.family == "roth"
    ]
    data = compile_plan(spec, Plan(tuple(compiled)))
    rules = tuple(_RESOLVERS[step.family](data, step, conditions[step]) for step in conditional)
    return CompiledPlan(data, rules)


def check_shared_levers(rules: Sequence[tuple[Step, Condition]]) -> None:
    """Raise :class:`~life_model_gym.actions.steps.ConflictingSteps` when two conditional steps set one lever and are not
    bands of it (see the module docstring)."""
    for i, (step, condition) in enumerate(rules):
        for earlier, other in rules[:i]:
            if (earlier.family, earlier.target) != (step.family, step.target):
                continue
            both = f"{earlier.token()} and {step.token()} both set {step.family} for {step.target}"
            if step.family not in BANDED_FAMILIES:
                raise ConflictingSteps(both)
            if not other.excludes(condition):
                raise ConflictingSteps(f"{both} in a year both conditions hold")


def _person(data: dict, person_id: str) -> dict:
    person = person_by_id(data, person_id)
    if person is None:
        raise StepNotApplicable(f"no person {person_id!r} in the household")
    return person


def _resolve_spend(data: dict, step: Step, condition: Condition) -> Rule:
    if step.target != HOUSEHOLD:
        raise StepNotApplicable(f"{step.token()}: spend targets the household")
    if not any(float((p.get("spending") or {}).get("amount_annual") or 0) > 0 for p in people(data)):
        raise StepNotApplicable(f"{step.token()}: nobody in the household has living spending")
    return Rule(step, condition)


def _resolve_alloc(data: dict, step: Step, condition: Condition) -> Rule:
    person = _person(data, step.target)
    if not allocation_accounts(person):
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no account that follows the economy")
    return Rule(step, condition)


def _resolve_claim(data: dict, step: Step, condition: Condition) -> Rule:
    person = _person(data, step.target)
    if us_block(person, "social_security")[0] is None:
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no Social Security record")
    claimed = effective_claim_age(data, person)
    if claimed is not None and claimed <= float(person["age"]):
        raise StepNotApplicable(f"{step.token()}: {person['id']} already claims (from {claimed:g})")
    if year_at_age(data, person, CLAIM_MIN_AGE) > end_year(data) or float(person["age"]) > CLAIM_MAX_AGE:
        raise StepNotApplicable(f"{step.token()}: no year of the run is at a claiming age for {person['id']}")
    return Rule(step, condition)


def _resolve_retire(data: dict, step: Step, condition: Condition) -> Rule:
    person = _person(data, step.target)
    if not has_earned_income(person) or not is_working(person):
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no job or business to retire from")
    planned = planned_retirement_age(data, person)
    if planned <= float(person["age"]) or year_at_age(data, person, math.floor(planned)) > end_year(data):
        raise StepNotApplicable(f"{step.token()}: {person['id']} does not retire within the run")
    return Rule(step, condition, planned_age=float(planned))


def _resolve_roth(data: dict, step: Step, condition: Condition) -> Rule:
    person = _person(data, step.target)
    if not pretax_sources(person, data):
        raise StepNotApplicable(f"{step.token()}: {person['id']} holds no pre-tax money to convert")
    twin = Step(step.family, step.target, step.params, Timing.now())
    years = tuple(roth_window(data, person, twin))
    return Rule(step, condition, years=years, bracket=float(step.params[0]))


_RESOLVERS: dict[str, Callable[[dict, Step, Condition], Rule]] = {
    "spend": _resolve_spend,
    "alloc": _resolve_alloc,
    "claim": _resolve_claim,
    "retire": _resolve_retire,
    "roth": _resolve_roth,
}


# --------------------------------------------------------------------------------------------------
# What a condition sees
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """The state the conditions read at one evaluation (see the module docstring).

    Attributes:
        year: The calendar year about to be simulated.
        investable: Nominal investable balances.
        real: ``investable`` in start-year money.
        mark: The high-water mark of ``real`` over every evaluation so far, this one included.
        drawdown: Percent below the mark.
        spending: Written living spending for the year (nominal).
        funding: ``investable / spending`` in years (infinite without spending).
        market: The stock market's real total-return level through last December (1.0 at the first evaluation).
        market_mark: The high-water mark of ``market`` over every evaluation so far, this one included.
        market_drawdown: Percent of ``market`` below ``market_mark``.
    """

    year: int
    investable: float
    real: float
    mark: float
    drawdown: float
    spending: float
    funding: float
    market: float = 1.0
    market_mark: float = 1.0
    market_drawdown: float = 0.0

    def measure(self, condition: Condition) -> float:
        if condition.metric == "market":
            return self.market_drawdown
        return self.drawdown if condition.metric == "drawdown" else self.funding


#: Person registries whose holdings are investable besides the kinded accounts.
_UNKINDED_REGISTRIES = ("bank_accounts", "brokerage_accounts", "fixed_income")


def investable_balance(model: Any) -> float:
    """The household's nominal investable balances (see the module docstring); reads balances only."""
    registries = model.registries
    total = 0.0
    for person in model.household.people.values():
        if person.is_deceased:
            continue
        for name in _UNKINDED_REGISTRIES:
            for account in getattr(registries, name).get_items(person):
                total += float(account.balance)
        for account in registries.accounts_by_kind.get_all_items(person):
            if getattr(account.kind, "account_class", None) == "education":
                continue
            total += float(account.balance)
    return total


def _living_spendings(model: Any) -> list[Any]:
    """Each living member's spending budget, once (a couple may share one)."""
    out: dict[int, Any] = {}
    for person in model.household.people.values():
        if not person.is_deceased and person.spending is not None:
            out.setdefault(id(person.spending), person.spending)
    return list(out.values())


# --------------------------------------------------------------------------------------------------
# The executor
# --------------------------------------------------------------------------------------------------


@dataclass
class _State:
    """One rule's state across a trial."""

    active_years: list[int] = field(default_factory=list)
    done: bool = False
    #: spend: (budget, written base when the change started, base as changed) while in force.
    changed: list[tuple[Any, float, float]] = field(default_factory=list)
    on: bool = False
    #: alloc: the person's accounts and each one's allocation before the switch.
    accounts: list[tuple[Any, dict | None]] = field(default_factory=list)
    #: retire: years delayed so far.
    delays: int = 0


class RuleExecutor:
    """Carries out a trial's rules on its live model. Call :meth:`at_year_start` before the first simulated month
    of every year; :meth:`active_years` gives, per rule, the years it acted in."""

    def __init__(self, rules: Sequence[Rule]):
        self.rules = tuple(rules)
        self._states = [_State() for _ in self.rules]
        self._bound = False
        self._mark = -math.inf
        #: The market's real level through the December before ``_market_next`` (the first year not yet in it).
        self._market = 1.0
        self._market_next: int | None = None
        self._market_mark = 1.0
        self._schedule: Any = None
        self.observations: list[Observation] = []

    # --- binding ---------------------------------------------------------------------------------

    def _bind(self, model: Any) -> None:
        if model.multi_currency:
            raise ConditionalStepUnsupported("conditional steps read balances in one currency; this model has more")
        from life_model.lifeevents import LifeEvents

        self._schedule = next((agent for agent in model.agents if isinstance(agent, LifeEvents)), None)
        for rule, state in zip(self.rules, self._states):
            if rule.step.family == "alloc":
                person = self._person(model, rule.step.target)
                state.accounts = [(account, _allocation(account)) for account in _economy_accounts(model, person)]
        self._bound = True

    @staticmethod
    def _person(model: Any, person_id: str) -> Any:
        person = model.household.people.get(person_id)
        if person is None:
            raise StepNotApplicable(f"no person {person_id!r} in the model")
        return person

    # --- observing -------------------------------------------------------------------------------

    def _written_base(self, spending: Any) -> float:
        """A budget's base with a conditional ``spend`` change taken out."""
        for rule, state in zip(self.rules, self._states):
            if rule.step.family == "spend" and state.on:
                for budget, written, changed in state.changed:
                    if budget is spending:
                        return _restored(budget.base, written, changed)
        return float(spending.base)

    def observe(self, model: Any) -> Observation:
        """This evaluation's :class:`Observation` (updates the high-water mark)."""
        year = int(model.year)
        investable = investable_balance(model)
        # Earlier years' inflation only (the start year's price level is 1.0): already drawn, so this draws nothing.
        real = investable / (float(model.economy.cumulative_inflation(year)) or 1.0)
        self._mark = max(self._mark, real)
        drawdown = 0.0 if self._mark <= 0 else max(0.0, 100.0 * (1.0 - real / self._mark))
        spending = 0.0
        for budget in _living_spendings(model):
            spending += self._written_base(budget)
            spending += sum(
                line.annual_amount for line in budget.categories.values() if line.active(year) and line.amount
            )
        funding = investable / spending if spending > 0 else math.inf
        market = self._market_level(model, year)
        self._market_mark = max(self._market_mark, market)
        market_drawdown = 0.0 if self._market_mark <= 0 else max(0.0, 100.0 * (1.0 - market / self._market_mark))
        return Observation(
            year, investable, real, self._mark, drawdown, spending, funding, market, self._market_mark, market_drawdown
        )

    def _market_level(self, model: Any, year: int) -> float:
        """The stock market's real total-return level through the December before ``year``: the product, over every
        calendar year of the run before ``year``, of ``(1 + equity return) / (1 + inflation)`` as the economy realized
        them (1.0 in the first year). Only years already simulated are read, so nothing is drawn."""
        if self._market_next is None:
            self._market_next = int(model.start_year)
        economy = model.economy
        while self._market_next < year:
            past = self._market_next
            growth = 1.0 + float(economy.rate("equity_return", past)) / 100.0
            prices = 1.0 + float(economy.rate("inflation", past)) / 100.0
            self._market = max(0.0, self._market * growth / (prices or 1.0))
            self._market_next += 1
        return self._market

    # --- the yearly hook -------------------------------------------------------------------------

    def at_year_start(self, model: Any) -> None:
        """Evaluate every rule for the year about to be simulated and carry out its lever."""
        if not self._bound:
            self._bind(model)
        observation = self.observe(model)
        self.observations.append(observation)
        # A band left this year gives the lever back before the band entered takes it.
        for rule, state in zip(self.rules, self._states):
            if state.on and not rule.condition.holds(observation.measure(rule.condition)):
                _ACTIONS[rule.step.family](self, model, rule, state, False, observation.year)
        for rule, state in zip(self.rules, self._states):
            if state.done:
                continue
            holds = rule.condition.holds(observation.measure(rule.condition))
            if _ACTIONS[rule.step.family](self, model, rule, state, holds, observation.year):
                state.active_years.append(observation.year)

    def active_years(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """``(rule token, years it acted in)`` per rule, in plan order (see :data:`_ACTIONS`)."""
        return tuple((rule.token, tuple(state.active_years)) for rule, state in zip(self.rules, self._states))

    # --- levers (each returns whether the rule acted this year) -----------------------------------

    def _spend(self, model: Any, rule: Rule, state: _State, holds: bool, year: int) -> bool:
        if holds and not state.on:
            factor = 1.0 + float(rule.step.params[0]) / 100.0
            state.changed = []
            for budget in _living_spendings(model):
                written = float(budget.base)
                if written <= 0:
                    continue
                changed = round(written * factor, 2)
                budget.base = changed
                state.changed.append((budget, written, changed))
            state.on = True
        elif not holds and state.on:
            for budget, written, changed in state.changed:
                budget.base = _restored(budget.base, written, changed)
            state.changed = []
            state.on = False
        return state.on and bool(state.changed)

    def _alloc(self, model: Any, rule: Rule, state: _State, holds: bool, year: int) -> bool:
        if holds and not state.on:
            equity = int(rule.step.params[0])
            target = None if equity == 100 else {"equity": float(equity), "bond": float(100 - equity)}
            for account, _ in state.accounts:
                account.set_allocation(target)
            state.on = True
        elif not holds and state.on:
            for account, before in state.accounts:
                _set_raw_allocation(account, before)
            state.on = False
        return state.on and bool(state.accounts)

    def _claim(self, model: Any, rule: Rule, state: _State, holds: bool, year: int) -> bool:
        person = self._person(model, rule.step.target)
        ss = getattr(person, "social_security", None)
        if person.is_deceased or ss is None:
            state.done = True
            return False
        age = year - int(person.birth_year)
        if age > CLAIM_MAX_AGE or ss.claim_period[0] < year:
            state.done = True  # past the last claiming age, or benefits already started in an earlier year
            return False
        if age < CLAIM_MIN_AGE or not holds or age >= ss.withdrawal_start_age:
            return False
        ss.claim(age)
        state.done = True
        return True

    def _retire(self, model: Any, rule: Rule, state: _State, holds: bool, year: int) -> bool:
        person = self._person(model, rule.step.target)
        if person.is_deceased or person.retirement_triggered:
            state.done = True
            return False
        assert rule.planned_age is not None
        planned = rule.planned_age + state.delays
        due = person.get_period_at_age(planned)[0]
        if due < year:
            state.done = True
            return False
        if due > year:
            return False
        if not holds:
            state.done = True
            return False
        state.delays += 1
        self._move_retirement(person, rule.step.target, rule.planned_age + state.delays)
        if state.delays >= RETIRE_DELAY_CAP_YEARS:
            state.done = True
        return True

    def _move_retirement(self, person: Any, pid: str, age: float) -> None:
        """Retire ``person`` (spec id ``pid``) at ``age`` instead: what ``retire:<pid>@age<age>`` compiles to, on the
        live model."""
        schedule = self._schedule
        if schedule is not None:
            schedule.life_events = [
                event
                for event in schedule.life_events
                if not (_source(event, "action") == "retire" and _source(event, "person") == pid)
            ]
        person.retirement_age = float(age)
        if schedule is None:
            return
        own = f"{RETIREMENT_SPENDING_ID}{pid}"
        if float(age).is_integer():  # an event at {age: A}: the year the person turns A, in the birth month
            year = person.get_year_at_age(int(age))
            month = None if getattr(person, "birth_month_assumed", True) else person.birth_month
        else:
            year, month = person.get_period_at_age(age)
        for event in schedule.life_events:
            event_id = _source(event, "id")
            if isinstance(event_id, str) and (event_id == own or event_id.startswith(own + "__")):
                event.year = year
                event.set_date(month, None)

    def _roth(self, model: Any, rule: Rule, state: _State, holds: bool, year: int) -> bool:
        if year > max(rule.years, default=year - 1):
            state.done = True
            return False
        if not holds or year not in rule.years or self._schedule is None:
            return False
        pid = rule.step.target
        before = len(self._schedule.life_events)
        self._schedule.life_events = [
            event
            for event in self._schedule.life_events
            if not (
                event.year == year
                and _source(event, "action") == "convert_to_roth"
                and _source(event, "person") == pid
                and _source(event, "fill_bracket_pct") == rule.bracket
            )
        ]
        return len(self._schedule.life_events) < before


#: Family -> lever. A lever acts on the live model and returns whether the rule acted this year: ``spend`` and
#: ``alloc`` in every year the change is in force, ``claim`` in the year it claims, ``retire`` in each year it
#: delays, ``roth`` in each year it skips a conversion.
_ACTIONS: dict[str, Callable[..., bool]] = {
    "spend": RuleExecutor._spend,
    "alloc": RuleExecutor._alloc,
    "claim": RuleExecutor._claim,
    "retire": RuleExecutor._retire,
    "roth": RuleExecutor._roth,
}


def _restored(current: float, written: float, changed: float) -> float:
    """The written base now: ``written`` scaled by what has happened to the changed base since (exactly
    ``written`` when nothing has)."""
    if current == changed:
        return written
    return written * (current / changed) if changed else written


def _source(event: Any, name: str) -> Any:
    return getattr(getattr(event, "spec_source", None), name, None)


#: Person registries an ``alloc`` step's accounts live in (the kinds :data:`life_model_gym.actions.steps.INVESTMENT_KINDS`).
_ALLOCATION_REGISTRIES = ("brokerage_accounts", "job_401k_accounts", "traditional_iras", "roth_iras", "hsa_accounts")


def _economy_accounts(model: Any, person: Any) -> list[Any]:
    """The person's investment accounts that follow the economy (no fixed growth rate), as ``alloc`` sets them."""
    out = []
    for name in _ALLOCATION_REGISTRIES:
        for account in getattr(model.registries, name).get_items(person):
            if hasattr(account, "set_allocation") and getattr(account, "_growth_rate_override", None) is None:
                out.append(account)
    return out


def _allocation(account: Any) -> dict | None:
    allocation = getattr(account, "allocation", None)
    return None if allocation is None else dict(allocation)


def _set_raw_allocation(account: Any, allocation: dict | None) -> None:
    """Give ``account`` back a target allocation saved as fractions, rebalanced to it."""
    if allocation is None:
        account.set_allocation(None)
        return
    account.allocation = dict(allocation)
    account.rebalance()
