# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for state-contingent rules: conditional steps carried out inside the paired trials."""

import dataclasses
import json
import pickle
import unittest
import warnings

import pytest

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.rules import CompiledPlan, RuleExecutor, compile_with_rules, has_conditional_steps
from life_model_gym.actions.steps import (
    CONDITION_GRID,
    CONDITIONAL_FAMILIES,
    CONDITIONS,
    FAMILIES,
    RETIRE_DELAY_CAP_YEARS,
    Condition,
    ConditionalStepUnsupported,
    ConflictingSteps,
    Plan,
    Step,
    StepNotApplicable,
    Timing,
    TokenError,
    applicable_steps,
    parse_condition,
    planned_retirement_age,
)
from life_model_gym.households import sample_households
from life_model_gym.reward.trials import (
    TrialRecord,
    _fresh_config,
    _prepared,
    economy_path,
    run_paired,
    run_trials,
    simulate_trial,
    trial_seeds,
    unpaired_plans,
)

#: A retiree with only cash and no income: hand-checkable spending and balances (no tax, no growth).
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

#: A worker of 58 with a 401(k), an IRA, a brokerage account and Social Security; every conditional family applies.
WORKER = {
    "spec_version": 1,
    "meta": {
        "name": "Synthetic",
        "start_year": 2026,
        "end_year": 2038,
        "default_state": "TX",
        "accepted_warnings": ["cash_not_invested", "no_health_coverage", "no_end_of_life_costs"],
    },
    "people": [
        {
            "id": "alex",
            "name": "Alex",
            "age": 58,
            "birth": "1968-01",
            "retirement_age": 65,
            "mortality": "fixed_age",
            "death_age": 90,
            "spending": {"amount_annual": 40000, "growth_pct": "economy"},
            "jobs": [{"id": "alex_job", "company": "Example Co", "salary_annual": 90000, "raise_pct": "economy"}],
            "accounts": [
                {"kind": "bank", "balance": 40000},
                {
                    "kind": "401k",
                    "id": "alex_401k",
                    "job": "alex_job",
                    "pretax_balance": 200000,
                    "pretax_contrib_pct": 6,
                },
                {"kind": "traditional_ira", "id": "alex_ira", "balance": 150000},
                {"kind": "brokerage", "id": "alex_brokerage", "balance": 300000},
            ],
            "social_security": {"claim_age": 67, "assumed_career_start_age": 22},
            "savings_policy": {"cash_floor": 20000, "sweep_to": "alex_brokerage"},
        }
    ],
    "events": [
        {
            "id": "retirement_spending_alex",
            "at": {"age": 65, "person": "alex"},
            "person": "alex",
            "action": "change_spending",
            "change_pct": -15.0,
        }
    ],
}


def _bare(record: TrialRecord) -> TrialRecord:
    """The record without its rule log (to compare with a plan that has no rules)."""
    return dataclasses.replace(record, rules_active=())


def _run(spec, plan, seed, scenario=None, **kwargs):
    split = compile_with_rules(spec, plan)
    return simulate_trial(_prepared(split.spec, scenario, "off"), seed, rules=split.rules, **kwargs)


def _yearly_outflows(model, kind):
    ledger = model.result().ledger
    out = ledger[ledger.to_account.isna() & ledger.from_account.notna() & (ledger.kind == kind)]
    return out.groupby("year").amount.sum()


# --------------------------------------------------------------------------------------------------
# Tokens and the condition grammar
# --------------------------------------------------------------------------------------------------


class TestTokens(unittest.TestCase):
    def test_every_condition_round_trips(self):
        self.assertEqual(len(CONDITIONS), 35)
        self.assertEqual(CONDITIONS[-3:], ("bearge20", "bearge30", "bearge40"))
        for name in CONDITIONS:
            condition = parse_condition(name)
            self.assertEqual(condition.token(), name)
            self.assertEqual(Condition.parse(name), condition)
            self.assertEqual(Timing.parse(f"if-{name}"), Timing.when(name))
            self.assertIn(condition.value, CONDITION_GRID[condition.metric])

    def test_every_conditional_step_round_trips(self):
        targets = {"household": "hh", "person": "alex"}
        count = 0
        for family in CONDITIONAL_FAMILIES:
            spec = FAMILIES[family]
            self.assertIn("condition", spec.timings)
            for params in spec.grid():
                for name in CONDITIONS:
                    step = Step(family, targets[spec.target_kind], params, Timing.when(name))
                    token = step.token()
                    self.assertEqual(Step.parse(token), step)
                    self.assertEqual(Step.parse(token).token(), token)
                    plan = Plan.of("k401:alex.401k:10,pre@now", token)
                    self.assertEqual(Plan.parse(plan.token()), plan)
                    count += 1
        self.assertGreater(count, 200)

    def test_condition_semantics(self):
        self.assertTrue(parse_condition("ddge25").holds(25.0))
        self.assertFalse(parse_condition("ddge25").holds(24.99))
        self.assertTrue(parse_condition("ddlt25").holds(24.99))
        self.assertTrue(parse_condition("fundlt15").holds(14.9))
        self.assertFalse(parse_condition("fundlt15").holds(15.0))
        self.assertTrue(parse_condition("fundge15").holds(15.0))
        self.assertTrue(parse_condition("fundge15").holds(float("inf")))
        self.assertEqual(parse_condition("bearge30"), Condition("market", "ge", 30))
        self.assertTrue(parse_condition("bearge30").holds(30.0))
        self.assertFalse(parse_condition("bearge30").holds(29.99))

    def test_funding_bands(self):
        band = parse_condition("fund8to15")
        self.assertEqual(band, Condition("funding", "in", 8, 15))
        self.assertEqual(band.token(), "fund8to15")
        self.assertEqual(Step.parse("spend:hh:20@if-fund8to15").token(), "spend:hh:20@if-fund8to15")
        self.assertEqual(
            [band.holds(v) for v in (7.99, 8.0, 14.99, 15.0, float("inf"))], [False, True, True] + [False] * 2
        )
        for name in ("fund15to8", "fund8to8", "fund8to13", "fund08to15", "fund8to", "dd15to25"):
            with self.assertRaises(ConditionalStepUnsupported, msg=name):
                parse_condition(name)
        for bad in (("funding", "in", 8), ("drawdown", "in", 15, 25), ("funding", "lt", 8, 15)):
            with self.assertRaises(TokenError, msg=bad):
                Condition(*bad)

    def test_conditions_that_exclude_each_other(self):
        def excludes(a, b):
            a, b = parse_condition(a), parse_condition(b)
            self.assertEqual(a.excludes(b), b.excludes(a))
            return a.excludes(b)

        self.assertTrue(excludes("fundlt8", "fundge8"))
        self.assertTrue(excludes("fundlt8", "fund8to15"))
        self.assertTrue(excludes("fund8to15", "fundge15"))
        self.assertTrue(excludes("ddlt15", "ddge25"))
        self.assertFalse(excludes("fundlt10", "fund8to15"))
        self.assertFalse(excludes("fundge15", "fundge20"))
        self.assertFalse(excludes("fundlt10", "ddge25"))  # another measure: both can hold

    def test_unknown_conditions_are_well_formed_but_not_executable(self):
        Timing.parse("if-market_down")  # any lower-case name stays a token
        for name in ("market_down", "dd25", "ddge20", "fundlt13", "ddge", "bearge25", "bearlt20"):
            with self.assertRaises(ConditionalStepUnsupported):
                parse_condition(name)
        with self.assertRaises(TokenError):
            Condition("drawdown", "ge", 20)
        with self.assertRaises(TokenError):
            Condition("funding", "le", 10)
        with self.assertRaises(TokenError):
            Condition("market", "lt", 20)


# --------------------------------------------------------------------------------------------------
# The split and its conflicts
# --------------------------------------------------------------------------------------------------


class TestSplit(unittest.TestCase):
    def test_a_plan_without_conditions_compiles_as_before(self):
        plan = "spend:hh:-10@now+alloc:alex:60@now"
        split = compile_with_rules(WORKER, plan)
        self.assertEqual(split, CompiledPlan(compile_plan(WORKER, plan), ()))
        self.assertFalse(has_conditional_steps(plan))
        self.assertTrue(has_conditional_steps("spend:hh:-10@if-ddge25"))

    def test_compile_plan_still_refuses_conditions(self):
        with self.assertRaises(ConditionalStepUnsupported):
            compile_plan(WORKER, "spend:hh:-10@if-ddge25")

    def test_unconditional_steps_compile_and_conditional_ones_become_rules(self):
        split = compile_with_rules(WORKER, "alloc:alex:60@now+spend:hh:-10@if-ddge25+claim:alex@if-fundlt15")
        self.assertEqual(split.spec, compile_plan(WORKER, "alloc:alex:60@now"))
        self.assertEqual([r.token for r in split.rules], ["spend:hh:-10@if-ddge25", "claim:alex@if-fundlt15"])
        self.assertEqual(split.rules[0].condition, Condition("drawdown", "ge", 25))
        self.assertEqual(pickle.loads(pickle.dumps(split.rules)), split.rules)  # they travel to worker processes

    def test_a_conditional_roth_step_compiles_its_window(self):
        split = compile_with_rules(WORKER, "roth:alex:22,5@if-ddge25")
        self.assertEqual(split.spec, compile_plan(WORKER, "roth:alex:22,5@now"))
        (rule,) = split.rules
        self.assertEqual(rule.years, (2026, 2027, 2028, 2029, 2030))
        self.assertEqual(rule.bracket, 22.0)

    def test_a_conditional_retire_step_knows_the_planned_age(self):
        (rule,) = compile_with_rules(WORKER, "retire:alex@if-ddge25").rules
        self.assertEqual(rule.planned_age, 65.0)

    def test_unsupported_families_and_conditions(self):
        for token in ("k401:alex_401k:10,pre@if-ddge25", "order:hh:roth@if-fundlt10", "sweep:alex:6@if-ddge15"):
            with self.assertRaises(ConditionalStepUnsupported, msg=token):
                compile_with_rules(WORKER, token)
        with self.assertRaises(ConditionalStepUnsupported):
            compile_with_rules(WORKER, "spend:hh:-10@if-market_down")

    def test_one_rule_per_lever(self):
        conflicts = (
            "spend:hh:-10@if-ddge25+spend:hh:-5@if-fundlt10",  # two rules on one lever
            "spend:hh:-10@if-fundlt10+spend:hh:10@if-fundge8",  # bands that overlap
            "spend:hh:-10@if-fundlt10+spend:hh:-10@if-fundlt10",
            "claim:alex@if-fundlt10+claim:alex@if-fundge10",  # a lever that acts once has no bands
            "roth:alex:22,5@if-fundlt10+roth:alex:12,5@if-fundge10",
            "spend:hh:-5@now+spend:hh:-10@if-ddge25",  # a step and a rule on one lever
            "alloc:alex:60@if-ddge25+alloc:alex:80@now",
            "claim:alex@age70+claim:alex@if-ddge25",
            "retire:alex@if-ddge25+retire:alex@age66",
            "roth:alex:22,5@if-ddge25+roth:alex:12,5@age66",
        )
        for token in conflicts:
            with self.assertRaises(ConflictingSteps, msg=token):
                compile_with_rules(WORKER, token)
        # Different levers combine.
        split = compile_with_rules(WORKER, "spend:hh:-10@if-ddge25+alloc:alex:40@if-ddge25+claim:alex@age70")
        self.assertEqual(len(split.rules), 2)

    def test_bands_share_a_lever(self):
        plan = "spend:hh:-20@if-fundlt8+spend:hh:20@if-fund8to15+spend:hh:50@if-fundge15+alloc:alex:60@if-fundlt8"
        self.assertEqual([r.token for r in compile_with_rules(WORKER, plan).rules], plan.split("+"))
        two = compile_with_rules(WORKER, "alloc:alex:60@if-ddge25+alloc:alex:100@if-ddlt15")
        self.assertEqual(len(two.rules), 2)

    def test_steps_that_cannot_apply(self):
        for token in ("claim:alex@if-ddge25", "retire:alex@if-ddge25", "roth:alex:22,5@if-ddge25"):
            with self.assertRaises(StepNotApplicable, msg=token):
                compile_with_rules(RETIREE, token)
        with self.assertRaises(StepNotApplicable):
            compile_with_rules(WORKER, "alloc:nobody:60@if-ddge25")


# --------------------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------------------


class TestRecordForm(unittest.TestCase):
    def test_a_record_without_rules_serializes_as_before(self):
        (record,) = run_trials(RETIREE, [1], scenario=None)
        data = record.to_dict()
        self.assertNotIn("rules_active", data)
        before = {f.name for f in dataclasses.fields(TrialRecord)} - {"rules_active", "time_off"}
        self.assertEqual(set(data), before)
        self.assertEqual(TrialRecord.from_dict(data), record)
        self.assertEqual(TrialRecord.from_json(record.to_json()).to_json(), record.to_json())

    def test_a_record_with_rules_round_trips(self):
        record, _ = _run(RETIREE, "spend:hh:-10@if-fundlt10", 1)
        self.assertEqual(record.rule_years("spend:hh:-10@if-fundlt10")[:2], (2029, 2030))
        data = json.loads(record.to_json())
        self.assertEqual(data["rules_active"][0][0], "spend:hh:-10@if-fundlt10")
        self.assertEqual(TrialRecord.from_json(record.to_json()), record)
        with self.assertRaises(KeyError):
            record.rule_years("spend:hh:-5@if-fundlt10")


# --------------------------------------------------------------------------------------------------
# The guardrail by hand
# --------------------------------------------------------------------------------------------------


class TestGuardrailByHand(unittest.TestCase):
    """500,000 in cash, 40,000 a year of spending, no income, no growth: each January's funding is the balance
    over 40,000 (the written spending, whatever the guardrail cut)."""

    def test_a_cut_in_the_years_the_condition_holds(self):
        # Januaries: 500,000 (12.5 years), 460k (11.5), 420k (10.5), 380k (9.5: below 10, the cut starts), ...
        record, model = _run(RETIREE, "spend:hh:-10@if-fundlt10", 1, collect_data=True)
        spending = _yearly_outflows(model, "spending")
        for year in (2026, 2027, 2028):
            self.assertAlmostEqual(spending[year], 40000.0, places=6)
        for year in range(2029, 2041):
            self.assertAlmostEqual(spending[year], 40000.0 * (1 - 0.10), places=6)
        self.assertEqual(record.rule_years("spend:hh:-10@if-fundlt10"), tuple(range(2029, 2041)))

    def test_written_spending_comes_back_when_the_condition_stops(self):
        # Januaries: 500,000 (12.5 years: cut to 36k), 464k (11.6), 428k (10.7), 392k (9.8: restored to 40k), ...
        record, model = _run(RETIREE, "spend:hh:-10@if-fundge10", 1, collect_data=True)
        spending = _yearly_outflows(model, "spending")
        for year in (2026, 2027, 2028):
            self.assertAlmostEqual(spending[year], 36000.0, places=6)
        for year in range(2029, 2041):
            self.assertAlmostEqual(spending[year], 40000.0, places=6)
        self.assertEqual(record.rule_years("spend:hh:-10@if-fundge10"), (2026, 2027, 2028))
        self.assertEqual(model.household.people["alex"].spending.base, 40000.0)

    def test_a_raise_in_the_years_the_condition_holds(self):
        # Januaries: 500,000 (12.5 years: raised to 48k), 452k (11.3), 404k (10.1), 356k (8.9: back to 40k), ...
        record, model = _run(RETIREE, "spend:hh:20@if-fundge10", 1, collect_data=True)
        spending = _yearly_outflows(model, "spending")
        for year in (2026, 2027, 2028):
            self.assertAlmostEqual(spending[year], 40000.0 * (1 + 0.20), places=6)
        for year in range(2029, 2041):
            self.assertAlmostEqual(spending[year], 40000.0, places=6)
        self.assertEqual(record.rule_years("spend:hh:20@if-fundge10"), (2026, 2027, 2028))
        self.assertEqual(model.household.people["alex"].spending.base, 40000.0)

    def test_spending_down_moves_the_household_drawdown_but_not_the_market(self):
        # Cash only and a fixed economy: balances fall by the spending each year with no market loss at all.
        own, _ = _run(RETIREE, "spend:hh:-10@if-ddge15", 1)
        market, _ = _run(RETIREE, "spend:hh:-10@if-bearge20", 1)
        self.assertTrue(own.rule_years("spend:hh:-10@if-ddge15"))
        self.assertEqual(market.rule_years("spend:hh:-10@if-bearge20"), ())
        self.assertEqual(_bare(market), _run(RETIREE, "base", 1)[0])

    def test_the_observations(self):
        from life_model.spec import build_model

        split = compile_with_rules(RETIREE, "spend:hh:-10@if-fundge10")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = build_model(_prepared(split.spec, None, "off"), config=_fresh_config(), seed=1, check=False)
        executor = RuleExecutor(split.rules)
        executor.at_year_start(model)
        (first,) = executor.observations
        self.assertEqual((first.year, first.investable, first.real, first.mark), (2026, 500000.0, 500000.0, 500000.0))
        self.assertEqual((first.drawdown, first.spending, first.funding), (0.0, 40000.0, 12.5))
        self.assertEqual((first.market, first.market_mark, first.market_drawdown), (1.0, 1.0, 0.0))
        self.assertEqual(model.household.people["alex"].spending.base, 36000.0)
        # The funding condition reads the written spending, not the cut one.
        again = executor.observe(model)
        self.assertEqual(again.spending, 40000.0)


class TestBandsByHand(unittest.TestCase):
    """The same retiree with three spending levels."""

    def test_each_band_in_turn_whatever_the_order(self):
        # Januaries: 500,000 (12.5 years: raised to 60k), 440k (11), 380k (9.5: 44k), 336k, 292k, 248k, 204k, 160k (4.0),
        # 116k (2.9: cut to 32k), ...
        bands = {
            "spend:hh:50@if-fundge10": (60000.0, tuple(range(2026, 2028))),
            "spend:hh:10@if-fund4to10": (44000.0, tuple(range(2028, 2034))),
            "spend:hh:-20@if-fundlt4": (32000.0, tuple(range(2034, 2041))),
        }
        records = []
        for order in (list(bands), list(bands)[::-1]):
            record, model = _run(RETIREE, "+".join(order), 1, collect_data=True)
            spending = _yearly_outflows(model, "spending")
            for step, (amount, years) in bands.items():
                self.assertEqual(record.rule_years(step), years)
                for year in years:
                    self.assertAlmostEqual(spending[year], amount, places=6)
            records.append(_bare(record))
        self.assertEqual(*records)


# --------------------------------------------------------------------------------------------------
# Equivalence with the unconditional twins (a fixed economy: every condition is decided in advance)
# --------------------------------------------------------------------------------------------------


class TestEquivalenceFixedEconomy(unittest.TestCase):
    """Under the fixed economy the worker's real balances only rise until retirement, so ``ddge15`` never holds and
    ``ddlt15`` always does: a rule on the first must give the plan without it, on the second its twin."""

    @classmethod
    def setUpClass(cls):
        cls.cache = {}

    def records(self, plan):
        if plan not in self.cache:
            self.cache[plan] = _run(WORKER, plan, 3)[0]
        return self.cache[plan]

    def check(self, conditional, never, always, acted):
        silent = self.records(conditional.format(cond="ddge15"))
        self.assertEqual(silent.rules_active[0][1], ())
        self.assertEqual(_bare(silent), self.records(never))
        loud = self.records(conditional.format(cond="ddlt15"))
        self.assertEqual(len(loud.rules_active[0][1]), acted)
        self.assertEqual(_bare(loud), self.records(always))
        self.assertNotEqual(self.records(never), self.records(always))

    def test_spend(self):
        self.check("spend:hh:-10@if-{cond}", "base", "spend:hh:-10@now", acted=13)

    def test_alloc(self):
        self.check("alloc:alex:40@if-{cond}", "base", "alloc:alex:40@now", acted=13)

    def test_claim(self):
        # The first eligible January is 2030 (62 in 2030): the twin claims at 62.
        self.check("claim:alex@if-{cond}", "base", "claim:alex@age62", acted=1)
        self.assertEqual(self.records("claim:alex@if-ddlt15").rules_active[0][1], (2030,))

    def test_retire(self):
        planned = planned_retirement_age(WORKER, WORKER["people"][0])
        twin = f"retire:alex@age{int(planned) + RETIRE_DELAY_CAP_YEARS}"
        self.check("retire:alex@if-{cond}", "base", twin, acted=RETIRE_DELAY_CAP_YEARS)
        self.assertEqual(self.records("retire:alex@if-ddlt15").rules_active[0][1], (2033, 2034, 2035))

    def test_roth(self):
        # The condition names the years to skip: never skipping is the unconditional window, always is no step.
        self.check("roth:alex:22,5@if-{cond}", "roth:alex:22,5@now", "base", acted=5)


# --------------------------------------------------------------------------------------------------
# Equivalence, pairing and look-ahead on generated households (a stochastic economy)
# --------------------------------------------------------------------------------------------------


def _generated(families, n=8, root_seed=11):
    """The first generated household with a candidate of each of ``families``."""
    for household in sample_households(n, root_seed=root_seed):
        steps = applicable_steps(household.spec, families=families)
        if {s.family for s in steps} >= set(families):
            return household
    raise AssertionError(f"no household with {families}")


def _equivalence(test, spec, conditional, never, always, full, seeds):
    """Per trial: a rule that never acted gives the ``never`` plan's record, one that acted in every year it could
    (``full(record, years)``) the ``always`` plan's. Returns how many trials fell in each group."""
    plans = [never, always, conditional]
    results = run_paired(spec, plans, seeds)
    test.assertEqual(unpaired_plans(results), {})
    counts = [0, 0]
    for base, twin, ruled in zip(results[never], results[always], results[conditional]):
        years = ruled.rule_years(conditional)
        if not years:
            counts[0] += 1
            test.assertEqual(_bare(ruled), base)
        elif full(ruled, years):
            counts[1] += 1
            test.assertEqual(_bare(ruled), twin)
    return counts


def _every_year(record, years):
    return len(years) == record.last_year - record.start_year + 1


def _acted(n):
    """A test that the rule acted in ``n`` years."""
    return lambda record, years: len(years) == n


class TestGeneratedHouseholds(unittest.TestCase):
    def test_spend_guardrail_equivalence_and_pairing(self):
        household = _generated(["spend"], n=4)
        seeds = trial_seeds(3, 3)
        silent = _equivalence(
            self, household.spec, "spend:hh:-10@if-ddge35", "base", "spend:hh:-10@now", _every_year, seeds
        )
        loud = _equivalence(
            self, household.spec, "spend:hh:-10@if-ddlt35", "base", "spend:hh:-10@now", _every_year, seeds
        )
        self.assertGreater(silent[0], 0)
        self.assertGreater(loud[1], 0)

    def test_pairing_and_the_economy_path(self):
        spec = _prepared(WORKER, "stochastic", "off")
        split = compile_with_rules(WORKER, "spend:hh:-10@if-ddge15+alloc:alex:40@if-ddge15")
        ruled = _prepared(split.spec, "stochastic", "off")
        for seed in trial_seeds(5, 3):
            base, base_model = simulate_trial(spec, seed)
            record, model = simulate_trial(ruled, seed, rules=split.rules)
            years = list(record.years)
            self.assertEqual(economy_path(model, years), economy_path(base_model, years))
            self.assertEqual((record.economy_digest, record.deaths), (base.economy_digest, base.deaths))

    def test_no_random_draws_and_nothing_from_the_coming_year(self):
        from life_model.spec import build_model

        split = compile_with_rules(
            WORKER, "spend:hh:-10@if-ddge15+claim:alex@if-fundlt20+retire:alex@if-ddlt35+alloc:alex:40@if-bearge20"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = build_model(_prepared(split.spec, "stochastic", "off"), config=_fresh_config(), seed=7, check=False)
        executor = RuleExecutor(split.rules)
        economy = model.economy
        series = economy.series(None)
        asked: list[tuple[int, int]] = []
        original = series.ensure_year

        def spy(year):
            asked.append((model.year, year))
            return original(year)

        while not model.is_finished:
            if model.is_year_start:
                state = model.random.getstate()
                asked.clear()
                series.ensure_year = spy
                executor.at_year_start(model)
                series.ensure_year = original
                self.assertEqual(model.random.getstate(), state)
                self.assertTrue(all(year < now for now, year in asked), asked)
            model.step()
        self.assertEqual(len(executor.observations), 13)

    def test_decisions_do_not_depend_on_later_years(self):
        """The same seed with every equity return after 2030 cut by 40 points: each year's decision up to 2031 (taken
        on 2030's year end at the latest) is the same, and the crash does change later decisions."""
        from life_model.spec import build_model

        split = compile_with_rules(WORKER, "spend:hh:-10@if-ddge15")
        prepared = _prepared(split.spec, "stochastic", "off")

        def decisions(crash):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = build_model(prepared, config=_fresh_config(), seed=11, check=False)
            if crash:

                def adjust(year, rates):
                    if year > 2030:
                        rates["equity_return"] -= 40.0
                    return rates

                model.economy.set_year_adjuster(adjust)
            executor = RuleExecutor(split.rules)
            while not model.is_finished:
                if model.is_year_start:
                    executor.at_year_start(model)
                model.step()
            return executor.active_years()[0][1], [o.drawdown for o in executor.observations]

        calm, calm_drawdown = decisions(False)
        crash, crash_drawdown = decisions(True)
        self.assertEqual([y for y in calm if y <= 2031], [y for y in crash if y <= 2031])
        self.assertEqual(calm_drawdown[:6], crash_drawdown[:6])  # 2026-2031
        self.assertIn(2032, crash)  # the crash is seen in the January after it
        self.assertNotEqual(calm, crash)

    def test_the_market_level_is_the_past_years_real_equity_return(self):
        """Each January's market level is the product of the past years' real equity returns (1.0 in the first
        year); a crash in 2030 alone changes nothing up to January 2030 and is seen in January 2031."""
        from life_model.spec import build_model

        token = "alloc:alex:40@if-bearge30"
        split = compile_with_rules(WORKER, token)
        prepared = _prepared(split.spec, "stochastic", "off")

        def run(crash):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = build_model(prepared, config=_fresh_config(), seed=11, check=False)
            if crash:

                def adjust(year, rates):
                    if year == 2030:
                        rates["equity_return"] -= 60.0
                    return rates

                model.economy.set_year_adjuster(adjust)
            executor = RuleExecutor(split.rules)
            while not model.is_finished:
                if model.is_year_start:
                    executor.at_year_start(model)
                model.step()
            return model, executor

        executors = {}
        for crash in (False, True):
            model, executor = executors[crash] = run(crash)
            path = {row[0]: row for row in economy_path(model, range(2026, 2039))}
            level, mark = 1.0, 1.0
            for observation in executor.observations:
                self.assertAlmostEqual(observation.market, level, places=12)
                mark = max(mark, level)
                self.assertAlmostEqual(observation.market_mark, mark, places=12)
                self.assertAlmostEqual(observation.market_drawdown, 100.0 * (1.0 - level / mark), places=9)
                _, inflation, _, equity, *_ = path[observation.year]
                level *= (1 + equity / 100) / (1 + inflation / 100)
            self.assertEqual(executor.observations[0].market_drawdown, 0.0)
        calm, crashed = executors[False][1], executors[True][1]
        self.assertEqual(
            [o.market_drawdown for o in calm.observations[:5]], [o.market_drawdown for o in crashed.observations[:5]]
        )
        self.assertGreaterEqual(crashed.observations[5].market_drawdown, 30.0)  # January 2031
        self.assertIn(2031, crashed.active_years()[0][1])
        self.assertTrue(all(y >= 2031 for y in set(crashed.active_years()[0][1]) - set(calm.active_years()[0][1])))


# --------------------------------------------------------------------------------------------------
# Process pools
# --------------------------------------------------------------------------------------------------


class TestDeterminism(unittest.TestCase):
    def test_workers_and_repeats_give_the_same_records(self):
        plans = ["base", "spend:hh:-10@if-ddge15", "alloc:alex:40@if-ddge15+retire:alex@if-fundlt20"]
        seeds = trial_seeds(9, 4)
        one = run_paired(WORKER, plans, seeds, workers=1)
        two = run_paired(WORKER, plans, seeds, workers=2)
        again = run_paired(WORKER, plans, seeds, workers=1)
        self.assertEqual(one, two)
        self.assertEqual(one, again)
        self.assertTrue(any(r.rule_years("spend:hh:-10@if-ddge15") for r in one["spend:hh:-10@if-ddge15"]))
        split = compile_with_rules(WORKER, plans[1])
        self.assertEqual(run_trials(split.spec, seeds, rules=split.rules, workers=2), one[plans[1]])


# --------------------------------------------------------------------------------------------------
# Slow: every family on several generated households
# --------------------------------------------------------------------------------------------------


@pytest.mark.slow
class TestGeneratedEquivalenceSlow(unittest.TestCase):
    """Every conditional family against its twins on generated households and stochastic seeds: in each family some
    trials have the rule never act and some have it act in every year it can."""

    seeds = trial_seeds(3, 4)

    def households(self, family, n=10, root_seed=11, timing=None):
        """Up to three households with a ``family`` candidate (of that ``timing`` kind when given)."""
        out = []
        for household in sample_households(n, root_seed=root_seed):
            steps = applicable_steps(household.spec, families=[family])
            steps = [s for s in steps if timing is None or s.timing.kind == timing]
            if steps:
                out.append((household, steps))
        return out[:3]

    def run_cases(self, cases):
        """``cases``: ``(spec, conditional, never, always, full)``; checks each and that both groups occur."""
        totals = [0, 0]
        for spec, conditional, never, always, full in cases:
            counts = _equivalence(self, spec, conditional, never, always, full, self.seeds)
            totals = [a + b for a, b in zip(totals, counts)]
        self.assertGreater(totals[0], 0)
        self.assertGreater(totals[1], 0)

    def test_spend(self):
        self.run_cases(
            (h.spec, f"spend:hh:-10@if-{cond}", "base", "spend:hh:-10@now", _every_year)
            for h, _ in self.households("spend")
            for cond in ("ddge35", "ddlt35", "fundlt15")
        )

    def test_alloc(self):
        self.run_cases(
            (h.spec, f"alloc:{steps[0].target}:40@if-{cond}", "base", f"alloc:{steps[0].target}:40@now", _every_year)
            for h, steps in self.households("alloc")
            for cond in ("ddge25", "ddlt35")
        )

    def test_claim(self):
        # Someone 62 or older who has not claimed: the first January is the first eligible one, so the twin is now.
        households = self.households("claim", n=40, root_seed=21, timing="now")
        self.assertTrue(households)
        self.run_cases(
            (h.spec, f"claim:{steps[0].target}@if-{cond}", "base", f"claim:{steps[0].target}@now", _acted(1))
            for h, steps in households
            for cond in ("ddge25", "ddlt35")
        )

    def test_retire(self):
        cases = []
        for household, steps in self.households("retire"):
            target = steps[0].target
            person = next(p for p in household.spec["people"] if p["id"] == target)
            later = int(planned_retirement_age(household.spec, person)) + RETIRE_DELAY_CAP_YEARS
            for cond in ("ddge25", "ddlt35"):
                twin = f"retire:{target}@age{later}"
                cases.append(
                    (household.spec, f"retire:{target}@if-{cond}", "base", twin, _acted(RETIRE_DELAY_CAP_YEARS))
                )
        self.run_cases(cases)

    def test_roth(self):
        # The condition names the years to skip: never skipping is the unconditional window, always is no step.
        cases = []
        for household, steps in self.households("roth"):
            step = steps[0]
            params = ",".join(step.params)
            for cond in ("ddge25", "ddlt35"):
                conditional = f"roth:{step.target}:{params}@if-{cond}"
                (rule,) = compile_with_rules(household.spec, conditional).rules
                now = f"roth:{step.target}:{params}@now"
                cases.append((household.spec, conditional, now, "base", _acted(len(rule.years))))
        self.run_cases(cases)
