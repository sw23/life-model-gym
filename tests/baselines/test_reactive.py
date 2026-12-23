# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the reactive-rules stage: spending guardrails and prosperity rules after the search."""

import json
from dataclasses import replace

import pytest

from life_model_gym.actions.steps import RETIRE_DELAY_CAP_YEARS, Plan, Step
from life_model_gym.baselines.adviser.reactive import (
    GUARDRAIL_CONDITIONS,
    PROSPERITY_CONDITIONS,
    PROSPERITY_RAISES,
    RETIRE_CONDITIONS,
    ReactiveBudget,
    ReactiveResult,
    guardrail_cuts,
    reactive_budget_named,
    reactive_rules,
    retire_rule_candidates,
)
from life_model_gym.households import sample_household
from life_model_gym.oracle.search import (
    LevelCheck,
    LeverResult,
    Outcomes,
    ProfileResult,
    Remedies,
    RemedyOption,
    SearchBudget,
    SearchResult,
    search_household,
    search_seeds,
    shortfall_status,
)
from life_model_gym.reward.objective import Reference, get_profile
from life_model_gym.reward.trials import TrialRecord

#: A retiree with only cash and no income (the rules tests' household): fast trials, living spending to change.
RETIREE = {
    "spec_version": 1,
    "meta": {
        "name": "Synthetic",
        "start_year": 2026,
        "end_year": 2040,
        "default_state": "TX",
        "accepted_warnings": ["cash_not_invested", "no_health_coverage", "no_end_of_life_costs"],
    },
    "people": [
        {
            "id": "alex",
            "name": "Alex",
            "age": 70,
            "birth": "1956-01",
            "retirement_age": 65,
            "mortality": "fixed_age",
            "death_age": 95,
            "spending": {"amount_annual": 40000, "growth_pct": 0},
            "accounts": [{"kind": "bank", "balance": 500000}],
        }
    ],
}


def _worker(pid: str, name: str, age: int, retire_at: int) -> dict:
    return {
        "id": pid,
        "name": name,
        "age": age,
        "birth": f"{2026 - age}-01",
        "retirement_age": retire_at,
        "mortality": "fixed_age",
        "death_age": 95,
        "spending": {"amount_annual": 20000, "growth_pct": 0},
        "jobs": [{"id": f"{pid}_job", "company": "Example Co", "salary_annual": 50000, "raise_pct": 0}],
        "accounts": [{"kind": "bank", "balance": 150000}],
    }


#: Two working adults whose retirements fall in the run: Alex (58, retiring at 63 in 2031) and Sam (60, retiring at
#: 64 in 2030).
COUPLE = {**RETIREE, "people": [_worker("alex", "Alex", 58, 63), _worker("sam", "Sam", 60, 64)]}
#: Each worker's planned retirement: (age, year).
PLANNED = {"alex": (63, 2031), "sam": (64, 2030)}
#: The search's retirement ladders in :func:`_result` (``retire=True``): target, years later, steps, sufficient.
RETIRE_REMEDIES = (
    ("alex", 2.0, ("retire:alex@age65",), True),
    ("sam", 5.0, ("retire:sam@age69",), False),
    ("alex+sam", 1.0, ("retire:alex@age64", "retire:sam@age65"), True),
)
#: Years a stub retirement delay moves each of its people when it fires, by condition.
DELAYS = {"fundlt10": 1, "fundlt15": 2, "fundlt20": 3}

#: Few screening (12) and evaluation (32) seeds; the stage may use 30% of 800 trials.
BUDGET = SearchBudget(
    max_trials=800,
    profile_allowance=400,
    screen_start=6,
    screen_max=12,
    confirm_trials=12,
    evaluation_trials=32,
    max_steps=2,
    max_attempts=3,
    headroom="spending",
)
SEEDS = search_seeds(0, BUDGET)
START, END = 2026, 2040
YEARS = END - START + 1
REMEDY = "spend:hh:-10@now"
#: Years a stub rule is in force, by condition (the last years of the run).
ACTIVE = {"fundlt10": 3, "fundlt15": 6, "fundlt20": 9, "bearge20": 2, "bearge30": 1, "fundge15": 10, "fundge20": 5}


# --------------------------------------------------------------------------------------------------
# A stub world: which futures run short is a function of the plan and the seed
# --------------------------------------------------------------------------------------------------


def _hard(seed: int) -> float:
    """How hard a future is, in [0, 1), from its seed alone."""
    return (int(seed) * 2654435761 % 1000) / 1000


def _record(seed, *, living, short, rule=None, years=(), rules=None, people=(("alex", 1956),), stops=None):
    """A stub record; ``rules`` (``((token, years), ...)``) replaces ``rule`` and ``years`` when given, ``people``
    are ``(id, birth year)`` and ``stops`` each one's year of stopping work (default: the start year)."""
    stops = stops or {}
    return TrialRecord(
        seed=int(seed),
        start_year=START,
        end_year=END,
        last_year=END,
        consumption=living,
        taxes=(0.0,) * YEARS,
        net_worth=(100000.0,) * YEARS,
        cash=(10000.0,) * YEARS,
        shortfall_years=(2038,) if short else (),
        shortfall_total=5000.0 if short else 0.0,
        deaths=tuple((pid, None, None) for pid, _ in people),
        terminal_net_worth=100000.0,
        terminal_tax_deferred=0.0,
        heir_tax_rate=0.22,
        terminal_net_worth_after_tax=100000.0,
        lifetime_taxes=0.0,
        lowest_cash=0.0,
        economy_digest=f"e{seed}",
        work_stops=tuple((pid, stops.get(pid, START), 1) for pid, _ in people),
        births=tuple((pid, born, 1) for pid, born in people),
        living=living,
        debt_interest=(0.0,) * YEARS,
        rules_active=tuple(rules) if rules is not None else (((rule, tuple(years)),) if rule else ()),
    )


class World:
    """A stub runner. With the plan alone a future runs short when it is harder than ``1 - base_short``; a cut of
    ``c``% in force ``k`` years makes the futures within ``c * k / 400`` of that line safe; a raise adds a shortfall
    to the futures in ``harmed`` (by seed). Records every call."""

    def __init__(self, base_short=0.25, harmed=(), helps=True):
        self.base_short = base_short
        self.harmed = {int(s) for s in harmed}
        self.helps = helps
        self.calls: list[tuple[tuple[str, ...], tuple[int, ...]]] = []

    def __call__(self, plans, seeds):
        self.calls.append((tuple(plans), tuple(int(s) for s in seeds)))
        return {p: [self.record(p, s) for s in seeds] for p in plans}

    def record(self, plan, seed):
        h = _hard(seed)
        line = self.base_short
        factor = [1.0] * YEARS
        rule, years = None, ()
        for step in Plan.parse(plan).steps:
            if step.family != "spend":
                continue
            pct = int(step.params[0])
            if step.timing.kind == "condition":
                k = ACTIVE[str(step.timing.value)]
                rule, years = step.token(), tuple(range(END - k + 1, END + 1))
                for i in range(YEARS - k, YEARS):
                    factor[i] = 1 + pct / 100
                if pct < 0 and self.helps:
                    line -= -pct * k / 400
            else:
                factor = [1 + pct / 100] * YEARS
                line -= -pct / 50
        short = h < line or (rule is not None and int(seed) in self.harmed and int(Step.parse(rule).params[0]) > 0)
        living = tuple(round(40000.0 * f, 2) for f in factor)
        return _record(seed, living=living, short=short, rule=rule, years=years)


class WorkWorld(World):
    """World with :data:`COUPLE`'s retirements. A conditional delay fires only in the futures with ``_hard`` below
    ``base_short + 0.1`` (those short with the plan alone and those close to it); there it moves each of its people's
    retirement by its condition's :data:`DELAYS` years. An always-on retirement ``y`` years later moves it by ``y`` in
    every future. Each person-year of work moves that future's shortfall line down by ``work``, and is a year less
    of retirement in the record."""

    def __init__(self, base_short=0.25, work=0.05, fires=tuple(DELAYS), **kwargs):
        super().__init__(base_short, **kwargs)
        self.work = work
        self.fires = set(fires)

    def record(self, plan, seed):
        h = _hard(seed)
        line = self.base_short
        factor = [1.0] * YEARS
        rules = []
        stops = {pid: year for pid, (_, year) in PLANNED.items()}
        for step in Plan.parse(plan).steps:
            if step.family == "spend":
                pct = int(step.params[0])
                if step.timing.kind == "condition":
                    k = ACTIVE[str(step.timing.value)]
                    rules.append((step.token(), tuple(range(END - k + 1, END + 1))))
                    for i in range(YEARS - k, YEARS):
                        factor[i] = 1 + pct / 100
                    line -= max(-pct, 0) * k / 400
                else:
                    factor = [1 + pct / 100] * YEARS
                    line -= -pct / 50
            elif step.family == "retire":
                age, year = PLANNED[step.target]
                if step.timing.kind == "condition":
                    cond = str(step.timing.value)
                    k = DELAYS[cond] if h < self.base_short + 0.1 and cond in self.fires else 0
                    rules.append((step.token(), tuple(range(year, year + k))))
                else:
                    k = int(step.timing.value) - age
                stops[step.target] = year + k
                line -= self.work * k
        living = tuple(round(40000.0 * f, 2) for f in factor)
        people = (("alex", 1968), ("sam", 1966))
        return _record(seed, living=living, short=h < line, rules=rules, people=people, stops=stops)


def _result(status: str, profile: str = "balanced", *, cut: float | None = -10.0, retire: bool = False) -> SearchResult:
    """A search result by hand: the household as written is the plan, with ``status`` (its shortfall share made to
    match), and the search's spending remedy at ``cut`` (None: no cut sufficed). With ``retire``, also the
    retirement ladders of :data:`COUPLE`: Alex 2 years later and both 1 year later suffice, Sam's closest level
    does not."""
    chosen = get_profile(profile)
    k = {"on_track": 0, "at_risk": 3, "failing": 20}[status]
    after = shortfall_status(k, BUDGET.evaluation_trials, chosen, BUDGET.status_level)
    remedies = None
    if not after.within:
        on = shortfall_status(0, BUDGET.evaluation_trials, chosen, BUDGET.status_level)
        option = RemedyOption("spending", "hh", "pct", -10.0, (REMEDY,), REMEDY, on, None)
        levers = [LeverResult("spending", "hh", "pct", None, (), cut)]
        options = [option]
        if retire:
            for target, years, steps, enough in RETIRE_REMEDIES:
                plan = "+".join(steps)
                check = LevelCheck(years, steps, plan, on if enough else after)
                levers.append(LeverResult("retirement", target, "years", None, (check,), years if enough else None))
                if enough:
                    options.append(RemedyOption("retirement", target, "years", years, steps, plan, on, None))
        remedies = Remedies(tuple(levers), tuple(options), True, option, option, on)
    outcomes = Outcomes(BUDGET.evaluation_trials, after.shortfall_share, 0.0, 0.0, 0.0, 1.0)
    p = ProfileResult(
        profile=chosen,
        basis="clear",
        plan=(),
        next_step=None,
        future_steps=(),
        outcomes=outcomes,
        shortfall_share=after.shortfall_share,
        attempts=(),
        status_before=after,
        status_after=after,
        remedies=remedies,
    )
    return SearchResult(
        household={"name": "Synthetic"},
        root_seed=0,
        scenario="stochastic",
        budget=BUDGET,
        reference=Reference(40000.0, START, 12, START, (), 100000.0),
        baseline=outcomes,
        candidates=(),
        profiles={profile: p},
        trials=0,
        budget_exhausted=False,
    )


# --------------------------------------------------------------------------------------------------
# The stage
# --------------------------------------------------------------------------------------------------


def test_selection_uses_the_screening_seeds_and_confirmation_the_evaluation_seeds():
    world = World()
    result = _result("at_risk")
    r = reactive_rules(RETIREE, result, runner=world)
    screening, evaluation = set(SEEDS.screening), set(SEEDS.evaluation)
    assert not screening & evaluation
    assert r.measured and r.screening_trials == len(screening) and r.evaluation_trials == len(evaluation)
    measured = {m.plan for m in r.measured}
    for plans, seeds in world.calls:
        assert set(seeds) <= screening or set(seeds) <= evaluation, seeds
        if set(seeds) <= evaluation:
            assert set(plans) <= {"base", REMEDY} | measured, plans
        else:
            assert REMEDY not in plans
    on_evaluation = {p for plans, seeds in world.calls if set(seeds) <= evaluation for p in plans}
    assert on_evaluation == {"base", REMEDY} | measured
    for c in r.candidates:
        assert c.trials in (r.pilot_trials, r.screening_trials)
    # The first one measured is the first in the screening order.
    assert r.measured[0].step == next(c.step for c in r.candidates if c.rank == 0)
    assert r.trials == sum(len(seeds) * len(plans) for plans, seeds in world.calls) <= r.max_trials == 240
    assert r.trials == sum(r.trials_by_part.values())


def test_a_guardrail_is_measured_against_the_plan_and_the_always_on_remedy():
    # The two best on the screening seeds fall short on the evaluation seeds; the third suffices.
    two = reactive_rules(RETIREE, _result("at_risk"), runner=World())
    assert two.chosen is None and len(two.measured) == 2 and not any(m.qualifies for m in two.measured)
    r = reactive_rules(
        RETIREE, _result("at_risk"), runner=World(), budget=ReactiveBudget(confirm_most=3, max_trials=300)
    )
    assert [m.step for m in r.measured[:2]] == [m.step for m in two.measured] and len(r.measured) == 3
    assert r.kind == "guardrail" and r.stopped == "finished"
    assert r.sizes == (-10, -15) and r.conditions == GUARDRAIL_CONDITIONS
    assert len(r.candidates) == 10 and all(int(Step.parse(c.step).params[0]) < 0 for c in r.candidates)
    assert r.chosen is not None and r.chosen.qualifies and r.chosen.status.within and r.best == r.chosen
    m = r.chosen
    assert m.years_low == m.years_high == ACTIVE[m.condition] and m.years_mean == ACTIVE[m.condition]
    assert m.years_simulated == YEARS and m.trials == len(SEEDS.evaluation)
    assert m.versus_remedy is not None and m.versus_remedy.paired and m.gain.paired
    # The cut in force a few years costs less consumption than the always-on cut.
    assert m.versus_remedy.mean > 0
    assert r.remedy is not None and r.remedy.plan == REMEDY and r.remedy.sufficient
    assert r.plan_status == shortfall_status(
        sum(1 for s in SEEDS.evaluation if _hard(s) < 0.25), len(SEEDS.evaluation), get_profile("balanced")
    )


def test_when_no_guardrail_suffices_the_closest_is_reported():
    r = reactive_rules(RETIREE, _result("failing", cut=None), runner=World(base_short=0.9, helps=False))
    assert r.kind == "guardrail" and r.sizes == (-20, -25)
    assert r.chosen is None and r.best is not None and not r.best.qualifies
    assert len(r.measured) == 2 and r.best in r.measured
    assert r.best.removes_shortfall == max(m.removes_shortfall for m in r.measured)


def test_households_on_track_get_no_guardrail_and_the_others_no_prosperity_rule():
    on = reactive_rules(RETIREE, _result("on_track"), runner=World(base_short=0.0))
    assert on.kind == "prosperity" and on.remedy is None
    assert on.sizes == PROSPERITY_RAISES and on.conditions == PROSPERITY_CONDITIONS
    assert {int(Step.parse(c.step).params[0]) for c in on.candidates} == set(PROSPERITY_RAISES)
    assert on.chosen is not None and on.chosen.pct > 0 and on.chosen.adds_shortfall == 0 and on.chosen.gain.mean > 0
    assert on.chosen.versus_remedy is None
    for status in ("at_risk", "failing"):
        off = reactive_rules(RETIREE, _result(status), runner=World())
        assert off.kind == "guardrail"
        assert all(int(Step.parse(c.step).params[0]) < 0 for c in off.candidates)
        assert all(m.pct < 0 for m in off.measured)


def test_a_prosperity_rule_that_adds_a_shortfall_is_not_offered():
    # One evaluation future (never a screening one) runs short only with a raise: screening cannot see it, the
    # status stays on track for this profile, and the guard on the evaluation futures blocks the rule.
    harmed = SEEDS.evaluation[5]
    r = reactive_rules(RETIREE, _result("on_track", "spend_more"), runner=World(base_short=0.0, harmed=[harmed]))
    assert r.kind == "prosperity" and all(c.eligible for c in r.candidates)
    assert len(r.measured) == 2 and r.chosen is None and r.best is None
    for m in r.measured:
        assert m.status.within and m.adds_shortfall == 1 and m.gain.mean > 0 and not m.qualifies
    clean = reactive_rules(RETIREE, _result("on_track", "spend_more"), runner=World(base_short=0.0))
    assert clean.chosen is not None and clean.chosen.step == r.measured[0].step


def test_the_same_inputs_give_the_same_result():
    result = _result("at_risk")
    one = reactive_rules(RETIREE, result, runner=World())
    two = reactive_rules(RETIREE, result, runner=World())
    assert one.to_dict(timing=False) == two.to_dict(timing=False)


def test_the_stage_leaves_the_search_result_untouched():
    result = _result("at_risk")
    before = json.dumps(result.to_dict(timing=False), sort_keys=True)
    reactive_rules(RETIREE, result, runner=World())
    assert json.dumps(result.to_dict(timing=False), sort_keys=True) == before


def test_the_result_round_trips():
    for status in ("at_risk", "on_track"):
        r = reactive_rules(RETIREE, _result(status), runner=World(base_short=0.25 if status == "at_risk" else 0.0))
        text = r.to_json()
        assert ReactiveResult.from_json(text) == r
        assert ReactiveResult.from_dict(json.loads(text)).to_dict() == r.to_dict()
        assert "cpu_seconds" in r.to_dict() and "cpu_seconds" not in r.to_dict(timing=False)
    with pytest.raises(ValueError, match="version"):
        ReactiveResult.from_dict({**r.to_dict(), "version": 99})


def test_the_budget_is_a_cap_and_the_stage_can_be_switched_off():
    world = World()
    r = reactive_rules(RETIREE, _result("at_risk"), runner=world, budget=ReactiveBudget(max_trials=100))
    assert r.stopped == "budget" and r.trials <= 100 and r.max_trials == 100
    assert r.trials == sum(len(seeds) * len(plans) for plans, seeds in world.calls)
    silent = World()
    off = reactive_rules(RETIREE, _result("at_risk"), runner=silent, budget="off")
    assert off.stopped == "off" and off.kind is None and off.trials == 0 and silent.calls == []
    quick = reactive_rules(RETIREE, _result("at_risk"), runner=World(), budget="quick")
    assert quick.max_trials == 160 and quick.screening_trials == quick.pilot_trials == 6 and len(quick.measured) <= 1
    assert reactive_budget_named("default") == ReactiveBudget() and ReactiveBudget().cap(2000) == 600
    # The retirement delays are off unless turned on; turned on, their allowance is 20% of the search's trials.
    assert ReactiveBudget().retire_cap(2000) == 0 and not ReactiveBudget().retire_rules
    assert ReactiveBudget().with_retire_rules().retire_cap(2000) == 400 and ReactiveBudget.quick().retire_cap(2000) == 0
    assert ReactiveBudget(retire_max_trials=7).retire_cap(2000) == 7
    assert ReactiveBudget(retire_max_trials=7).with_retire_rules() == ReactiveBudget(retire_max_trials=7)
    with pytest.raises(ValueError, match="unknown reactive budget"):
        reactive_budget_named("fast")
    with pytest.raises(ValueError, match="retire_share"):
        ReactiveBudget(retire_share=1.5)


def test_no_living_spending_means_no_candidate():
    spec = json.loads(json.dumps(RETIREE))
    spec["people"][0]["spending"] = {"amount_annual": 0, "growth_pct": 0}
    world = World()
    r = reactive_rules(spec, _result("at_risk"), runner=world)
    assert r.stopped == "no_candidates" and world.calls == [] and all(c.error for c in r.candidates)


def test_the_cut_sizes_follow_the_search_remedy():
    def remedies(value):
        return Remedies((LeverResult("spending", "hh", "pct", None, (), value),), (), False, None, None, None)

    assert guardrail_cuts(remedies(-10.0)) == (10, 15)
    assert guardrail_cuts(remedies(-5.0)) == (5, 10)
    assert guardrail_cuts(remedies(-25.0)) == (25,)
    assert guardrail_cuts(remedies(None)) == (20, 25)
    assert guardrail_cuts(None) == (20, 25)


# --------------------------------------------------------------------------------------------------
# Retirement delays
# --------------------------------------------------------------------------------------------------


def _tokens(candidates) -> list[tuple[str, ...]]:
    return [tuple(s.token() for s in steps) for steps in candidates]


def test_a_retirement_delay_is_proposed_per_working_adult_with_a_retirement_ahead():
    assert retire_rule_candidates(RETIREE) == []
    single = {**RETIREE, "people": [_worker("alex", "Alex", 58, 63)]}
    assert _tokens(retire_rule_candidates(single)) == [(f"retire:alex@if-{c}",) for c in RETIRE_CONDITIONS]
    # Each adult alone, then both together under the same condition.
    assert _tokens(retire_rule_candidates(COUPLE)) == [
        *((f"retire:alex@if-{c}",) for c in RETIRE_CONDITIONS),
        *((f"retire:sam@if-{c}",) for c in RETIRE_CONDITIONS),
        *((f"retire:alex@if-{c}", f"retire:sam@if-{c}") for c in RETIRE_CONDITIONS),
    ]
    # Someone at or past the retirement age, or without a job, has no retirement ahead to delay.
    retired = {**RETIREE, "people": [_worker("alex", "Alex", 58, 63), _worker("sam", "Sam", 66, 64)]}
    jobless = {**_worker("sam", "Sam", 60, 64), "jobs": []}
    for spec in (retired, {**RETIREE, "people": [_worker("alex", "Alex", 58, 63), jobless]}):
        assert _tokens(retire_rule_candidates(spec)) == [(f"retire:alex@if-{c}",) for c in RETIRE_CONDITIONS]


def test_no_retirement_delay_without_a_worker_or_for_a_household_on_track():
    world = World()
    alone = reactive_rules(RETIREE, _result("at_risk"), runner=world)
    assert alone.kind == "guardrail" and alone.retirement is None and alone.max_trials == 240
    on = WorkWorld(base_short=0.0)
    r = reactive_rules(COUPLE, _result("on_track", retire=True), runner=on, budget=ReactiveBudget().with_retire_rules())
    assert r.kind == "prosperity" and r.retirement is None and r.max_trials == 240
    assert not any(step.family == "retire" for plans, _ in on.calls for p in plans for step in Plan.parse(p).steps)
    # Switched off by its allowance.
    off = reactive_rules(
        COUPLE, _result("at_risk", retire=True), runner=WorkWorld(), budget=ReactiveBudget(retire_share=0)
    )
    assert off.retirement is None and off.max_trials == 240


def test_retirement_delays_are_off_by_default_and_change_nothing_then():
    result = _result("at_risk", retire=True)
    quiet = WorkWorld()
    off = reactive_rules(COUPLE, result, runner=quiet)
    assert off.retirement is None and off.max_trials == 240 and off.budget == ReactiveBudget()
    assert not any(k.startswith("retire_") for k in off.trials_by_part)
    assert not any(step.family == "retire" for plans, _ in quiet.calls for p in plans for step in Plan.parse(p).steps)
    # The same stage with the delays turned on: the spending rules' answer and trials are exactly the same.
    on = reactive_rules(COUPLE, result, runner=WorkWorld(), budget=ReactiveBudget().with_retire_rules())
    assert on.retirement is not None and on.max_trials == 240 + 160
    differ = ("retirement", "trials", "trials_by_part", "max_trials", "budget")
    spending = {k: v for k, v in on.to_dict(timing=False).items() if k not in differ}
    assert spending == {k: v for k, v in off.to_dict(timing=False).items() if k not in differ}
    assert {k: v for k, v in on.trials_by_part.items() if not k.startswith("retire_")} == off.trials_by_part
    assert (
        off.trials == sum(off.trials_by_part.values()) == sum(len(seeds) * len(plans) for plans, seeds in quiet.calls)
    )


def test_a_retirement_delay_that_never_fired_on_screening_is_not_measured():
    budget = ReactiveBudget(confirm_most=3).with_retire_rules()
    # Only the delays on fewer than 20 years of savings move a retirement.
    r = reactive_rules(COUPLE, _result("at_risk", retire=True), runner=WorkWorld(fires=["fundlt20"]), budget=budget)
    d = r.retirement
    assert d.measured and all(m.condition == "fundlt20" and m.fired for m in d.measured)
    assert any(not c.step.endswith("fundlt20") and c.rank is not None for c in d.candidates)
    # None moves a retirement: nothing is measured or compared, and the result says why.
    world = WorkWorld(fires=[])
    r = reactive_rules(COUPLE, _result("at_risk", retire=True), runner=world, budget=budget)
    d = r.retirement
    assert d.stopped == "never_fired" and d.measured == () and d.best is None and d.remedy is None
    assert all(c.rank is not None for c in d.candidates)
    assert "retire_confirmation" not in r.trials_by_part and "retire_remedy" not in r.trials_by_part
    evaluation = set(SEEDS.evaluation)
    delays = {c.plan for c in d.candidates}
    assert not any(p in delays for plans, seeds in world.calls if set(seeds) <= evaluation for p in plans)


def test_a_retirement_delay_past_the_run_is_listed_and_not_simulated():
    late = {**RETIREE, "people": [_worker("alex", "Alex", 30, 65)]}
    world = WorkWorld()
    r = reactive_rules(late, _result("at_risk"), runner=world, budget=ReactiveBudget().with_retire_rules())
    assert r.retirement is not None and r.retirement.stopped == "no_candidates"
    assert len(r.retirement.candidates) == 3 and all(
        "does not retire within the run" in c.error for c in r.retirement.candidates
    )
    assert not any("retire:" in p for plans, _ in world.calls for p in plans)


def _delays(**budget):
    world = WorkWorld()
    budget = ReactiveBudget(**{"confirm_most": 3, "max_trials": 300, "retire_max_trials": 300, **budget})
    return world, reactive_rules(COUPLE, _result("at_risk", retire=True), runner=world, budget=budget)


def test_a_retirement_delay_is_selected_on_screening_and_measured_on_evaluation_seeds():
    world, r = _delays()
    d = r.retirement
    assert d is not None and d.stopped == "finished" and d.conditions == RETIRE_CONDITIONS
    assert (
        d.cap_years == RETIRE_DELAY_CAP_YEARS and len(d.candidates) == 9 and all(c.error is None for c in d.candidates)
    )
    screening, evaluation = set(SEEDS.screening), set(SEEDS.evaluation)
    delays = {c.plan for c in d.candidates}
    measured = {m.plan for m in d.measured}
    remedies = {"+".join(steps) for _, _, steps, _ in RETIRE_REMEDIES}
    for plans, seeds in world.calls:
        assert set(seeds) <= screening or set(seeds) <= evaluation, seeds
        for p in plans:
            if p in delays and set(seeds) <= evaluation:
                assert p in measured
            if p in remedies:
                assert set(seeds) <= evaluation
    # The first measured is the first in the screening order, and the stage's trials are counted by part.
    assert d.measured[0].step == next(c.step for c in d.candidates if c.rank == 0)
    assert r.trials == sum(len(seeds) * len(plans) for plans, seeds in world.calls) == sum(r.trials_by_part.values())
    retire_trials = sum(v for k, v in r.trials_by_part.items() if k.startswith("retire_"))
    assert 0 < retire_trials <= d.max_trials == 300 and r.max_trials == 600
    assert d.names == {"alex": "Alex", "sam": "Sam"} and d.planned_ages == {"alex": 63.0, "sam": 64.0}


def test_a_retirement_delay_reports_when_it_fired_and_is_compared_on_the_same_futures():
    _, r = _delays()
    d = r.retirement
    m = d.best
    assert m is not None and m in d.measured and (d.chosen is None or d.chosen == m)
    evaluation = list(SEEDS.evaluation)
    k = DELAYS[m.condition]
    fires = [s for s in evaluation if _hard(s) < 0.35]
    assert m.trials == len(evaluation) and m.fired == len(fires)
    assert m.years_high == k * len(m.targets) and m.years_fired_mean == k * len(m.targets)
    assert m.years_mean == round(len(fires) * k * len(m.targets) / len(evaluation), 2)
    plan_short = sum(1 for s in evaluation if _hard(s) < 0.25)
    with_short = sum(1 for s in evaluation if _hard(s) < 0.25 - (0.05 * k * len(m.targets) if s in fires else 0))
    assert m.removes_shortfall == plan_short - with_short and m.adds_shortfall == 0
    assert m.qualifies == m.status.within and m.gain.paired
    # Against the always-on later retirement of the same people, and the guardrail the stage offers.
    target = "+".join(m.targets)
    remedy = next(steps for t, _, steps, _ in RETIRE_REMEDIES if t == target)
    assert d.remedy is not None and d.remedy.steps == remedy and d.remedy.lever == "retirement"
    assert d.remedy.sufficient == next(enough for t, _, _, enough in RETIRE_REMEDIES if t == target)
    assert m.versus_remedy is not None and m.versus_remedy.paired
    assert r.chosen is not None and d.guardrail == r.chosen.step
    assert m.versus_guardrail is not None and m.versus_guardrail.paired
    # No delay suffices here: every one tried was measured (up to confirm_most) and none is offered.
    assert d.chosen is None and len(d.measured) == 3 and not any(x.qualifies for x in d.measured)
    assert m.removes_shortfall == max(x.removes_shortfall for x in d.measured)


def test_the_first_retirement_delay_that_brings_the_household_on_track_is_offered():
    # Each year of work now moves a future well clear of a shortfall: the first delay measured suffices.
    world = WorkWorld(work=0.2)
    budget = ReactiveBudget(confirm_most=3).with_retire_rules()
    r = reactive_rules(COUPLE, _result("at_risk", retire=True), runner=world, budget=budget)
    d = r.retirement
    assert d.chosen is not None and d.best == d.chosen and d.measured == (d.chosen,) and d.chosen.qualifies
    assert d.chosen.status.within and d.chosen.removes_shortfall > 0 and d.chosen.fired > 0
    assert d.chosen.versus_remedy is not None
    # It works only in the futures that need it, so it gives up fewer years of retirement than always working longer
    # and runs short no more often: this profile prefers it.
    assert d.remedy.sufficient and d.remedy.steps == ("retire:alex@age65",) and d.chosen.targets == ("alex",)
    assert d.chosen.versus_remedy.mean > 0


def test_the_retirement_delays_have_their_own_allowance_and_leave_the_spending_rules_as_they_were():
    _, full = _delays()
    _, tight = _delays(retire_max_trials=60)
    _, none = _delays(retire_share=0, retire_max_trials=None)
    assert tight.retirement.stopped == "budget" and tight.retirement.max_trials == 60
    assert sum(v for k, v in tight.trials_by_part.items() if k.startswith("retire_")) <= 60
    assert none.retirement is None
    spending = ("kind", "stopped", "candidates", "measured", "chosen", "best", "plan_status", "remedy")
    for r in (full, tight):
        assert all(getattr(r, name) == getattr(none, name) for name in spending)
        assert {k: v for k, v in r.trials_by_part.items() if not k.startswith("retire_")} == none.trials_by_part


def test_a_result_with_retirement_delays_round_trips_and_an_older_one_loads():
    _, r = _delays()
    assert r.retirement is not None and r.retirement.measured
    text = r.to_json()
    assert ReactiveResult.from_json(text) == r
    assert ReactiveResult.from_dict(json.loads(text)).to_dict() == r.to_dict()
    old = {k: v for k, v in r.to_dict().items() if k != "retirement"}
    old["version"] = 1
    back = ReactiveResult.from_dict(old)
    assert back.retirement is None and back.version == 1 and back.chosen == r.chosen
    budget = {k: v for k, v in r.budget.to_dict().items() if not k.startswith("retire_")}
    assert ReactiveBudget.from_dict(budget) == replace(r.budget, retire_max_trials=None, retire_share=0.0)


def test_a_retirement_delay_on_a_generated_household():
    # A generated pre-retirement couple, one of them working, at risk under the smallest search.
    spec = sample_household(44).spec
    result = search_household(spec, root_seed=3, budget=TINY, candidates=[], workers=2)
    before = result.to_dict(timing=False)
    budget = ReactiveBudget(max_trials=40, retire_max_trials=40, keep=1, confirm_most=1)
    r = reactive_rules(spec, result, workers=2, budget=budget)
    assert result.to_dict(timing=False) == before
    assert r.kind == "guardrail" and r.retirement is not None
    d = r.retirement
    assert [c.step for c in d.candidates] == [f"retire:adult1@if-{c}" for c in RETIRE_CONDITIONS]
    assert len(d.measured) == 1 and d.best == d.measured[0] and d.max_trials == 40
    m = d.best
    assert m.trials == len(search_seeds(3, TINY).evaluation)
    assert 0 <= m.fired <= m.trials and 0 <= m.years_mean <= m.years_high <= RETIRE_DELAY_CAP_YEARS
    assert (m.fired == 0) == (m.years_high == 0)
    assert d.remedy is not None and d.remedy.lever == "retirement" and m.versus_remedy is not None
    assert sum(v for k, v in r.trials_by_part.items() if k.startswith("retire_")) <= 40


# --------------------------------------------------------------------------------------------------
# Real trials
# --------------------------------------------------------------------------------------------------

#: The smallest search the stage can follow: 4 screening and 8 evaluation seeds.
TINY = SearchBudget(
    max_trials=400,
    profile_allowance=200,
    screen_pilot=2,
    screen_start=4,
    screen_max=4,
    confirm_trials=8,
    evaluation_trials=8,
    confirm_max=8,
    max_steps=1,
    max_attempts=2,
    headroom="none",
)


def test_real_trials_give_the_same_result_for_one_and_two_workers():
    result = search_household(RETIREE, root_seed=3, budget=TINY, candidates=[])
    before = result.to_dict(timing=False)
    one = reactive_rules(RETIREE, result, workers=1, budget=ReactiveBudget(max_trials=80))
    two = reactive_rules(RETIREE, result, workers=2, budget=ReactiveBudget(max_trials=80))
    assert one.to_dict(timing=False) == two.to_dict(timing=False)
    assert result.to_dict(timing=False) == before
    assert one.kind == "guardrail" and one.measured
    # The plan's status as the stage measures it is the search's.
    assert one.plan_status == result.profiles["balanced"].status_after
    for m in one.measured:
        assert 0 <= m.years_low <= m.years_mean <= m.years_high
    assert replace(one, workers=2, wall_seconds=two.wall_seconds, cpu_seconds=two.cpu_seconds) == two
