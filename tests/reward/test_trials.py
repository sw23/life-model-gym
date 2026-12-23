# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for paired trials and their per-trial outcome records."""

import copy
import dataclasses
import json
import unittest
import warnings
from concurrent.futures import Executor

import pytest
from life_model import api
from life_model.api import example_spec
from life_model.montecarlo import MonteCarlo
from life_model.spec import EXAMPLES

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.steps import Plan, applicable_steps
from life_model_gym.reward.trials import (
    CONSUMPTION_KINDS,
    HEIR_TAX_RATE,
    PairingWarning,
    ScenarioConflict,
    TrialRecord,
    _prepared,
    economy_path,
    is_debt_interest,
    pairing_hazards,
    prepare_trial_spec,
    run_jobs,
    run_paired,
    run_trials,
    simulate_trial,
    trial_scenario,
    trial_seeds,
    unpaired_plans,
)


def synthetic(person: dict, *, end_year: int = 2075, **meta) -> dict:
    """A one-person synthetic household."""
    return {
        "spec_version": 1,
        "meta": {
            "name": "Synthetic",
            "start_year": 2026,
            "end_year": end_year,
            "default_state": "TX",
            "accepted_warnings": ["cash_not_invested", "no_health_coverage", "no_end_of_life_costs"],
            **meta,
        },
        "people": [
            {
                "id": "alex",
                "name": "Alex",
                "spending": {"amount_annual": 40000, "growth_pct": "economy"},
                "accounts": [{"kind": "bank", "balance": 30000}],
                **person,
            }
        ],
    }


#: Retired at 69, dies at 75 (March 2031), with savings in a traditional IRA and a brokerage account.
FIXED_DEATH = synthetic(
    {
        "age": 69,
        "birth": "1956-03",
        "retirement_age": 65,
        "mortality": "fixed_age",
        "death_age": 75,
        "accounts": [
            {"kind": "bank", "balance": 30000},
            {"kind": "brokerage", "balance": 200000},
            {"kind": "traditional_ira", "balance": 300000},
        ],
    }
)

#: A ranged bonus, stochastic mortality and a 401(k): retiring at another age changes how many bonuses are drawn.
RANGED_BONUS = synthetic(
    {
        "age": 50,
        "birth": "1975-03",
        "retirement_age": 65,
        "mortality": "stochastic",
        "jobs": [
            {
                "id": "alex_job",
                "company": "Example Co",
                "salary_annual": 90000,
                "raise_pct": "economy",
                "bonus_pct": 10,
                "bonus_range_pct": [50, 150],
            }
        ],
        "accounts": [
            {"kind": "bank", "balance": 30000},
            {"kind": "401k", "job": "alex_job", "pretax_balance": 50000, "pretax_contrib_pct": 6},
        ],
        "social_security": {"claim_age": 67, "assumed_career_start_age": 22},
    }
)


def _trial(spec, seed, scenario="stochastic", **kwargs):
    return simulate_trial(_prepared(spec, scenario, "off"), seed, **kwargs)


class TestSeeds(unittest.TestCase):
    def test_seeds_are_reproducible_and_match_montecarlo(self):
        seeds = trial_seeds(42, 5)
        self.assertEqual(seeds, trial_seeds(42, 5))
        self.assertEqual(len(set(seeds)), 5)
        self.assertEqual(seeds, MonteCarlo(lambda seed: None, n=5, seed=42)._trial_seeds())
        self.assertNotEqual(seeds, trial_seeds(43, 5))
        self.assertEqual(trial_seeds(42, 3), seeds[:3])
        self.assertEqual(trial_seeds(1, 0), [])


class TestRecord(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record, cls.model = _trial(example_spec("single_renter"), 5, collect_data=True)

    def test_json_round_trip_is_exact(self):
        record = self.record
        self.assertEqual(TrialRecord.from_dict(record.to_dict()), record)
        self.assertEqual(TrialRecord.from_json(record.to_json()), record)
        self.assertEqual(TrialRecord.from_dict(json.loads(json.dumps(record.to_dict()))), record)
        self.assertEqual(record.to_json(), TrialRecord.from_json(record.to_json()).to_json())

    def test_deterministic(self):
        again, _ = _trial(example_spec("single_renter"), 5)
        self.assertEqual(again, self.record)

    def test_money_is_rounded_to_cents(self):
        for value in (*self.record.consumption, *self.record.net_worth, self.record.terminal_net_worth):
            self.assertEqual(value, round(value, 2))

    def test_matches_the_model_frame_in_start_year_money(self):
        record, frame = self.record, self.model.result().real_terms().model_frame.set_index("Year")
        closed = list(record.years)[: len(record.net_worth)]
        for year, nw, cash, taxes in zip(closed, record.net_worth, record.cash, record.taxes):
            self.assertAlmostEqual(nw, frame.loc[year, "Net Worth"], delta=0.01)
            self.assertAlmostEqual(cash, frame.loc[year, "Bank Balance"], delta=0.01)
            self.assertAlmostEqual(taxes, frame.loc[year, "Taxes"], delta=0.01)
        self.assertEqual(record.lowest_cash, min(record.cash))
        self.assertAlmostEqual(record.lifetime_taxes, sum(record.taxes), delta=0.01 * len(record.taxes))

    def test_consumption_is_spending_and_housing_outflows(self):
        ledger = self.model.result().real_terms().ledger
        out = ledger[ledger.to_account.isna() & ledger.from_account.notna() & ledger.kind.isin(CONSUMPTION_KINDS)]
        by_year = out.groupby("year").amount.sum()
        for year, consumption in zip(self.record.years, self.record.consumption):
            self.assertAlmostEqual(consumption, by_year.get(year, 0.0), delta=0.01)
        # Mortgage principal (a transfer to the loan from 2031) is not consumption.
        principal = ledger[(ledger.kind == "housing") & ledger.to_account.notna()]
        self.assertGreater(principal.amount.sum(), 0)

    def test_living_spending_is_consumption_less_debt_interest(self):
        record = self.record
        self.assertEqual(len(record.living), len(record.consumption))
        self.assertEqual(len(record.debt_interest), len(record.consumption))
        for total, living, interest in zip(record.consumption, record.living, record.debt_interest):
            self.assertAlmostEqual(living, total - interest, delta=0.011)
        ledger = self.model.result().real_terms().ledger
        out = ledger[ledger.to_account.isna() & ledger.from_account.notna() & ledger.kind.isin(CONSUMPTION_KINDS)]
        interest = out[[is_debt_interest(k, s) for k, s in zip(out.kind, out.sink)]].groupby("year").amount.sum()
        self.assertGreater(interest.sum(), 0)  # the condo's mortgage interest (and its mortgage insurance)
        for year, value in zip(record.years, record.debt_interest):
            self.assertAlmostEqual(value, interest.get(year, 0.0), delta=0.01)
        self.assertEqual(record.living_or_total, record.living)

    def test_debt_interest_sinks(self):
        self.assertTrue(is_debt_interest("housing", "interest: mortgage on Condo"))
        self.assertTrue(is_debt_interest("housing", "mortgage interest"))
        self.assertTrue(is_debt_interest("housing", "pmi: Condo"))
        self.assertFalse(is_debt_interest("housing", "property tax: Condo"))
        self.assertFalse(is_debt_interest("spending", "interest: something"))
        self.assertFalse(is_debt_interest("housing", None))

    def test_paying_a_mortgage_down_leaves_living_spending_alone(self):
        spec = example_spec("married_homeowners")
        base, extra = run_paired(spec, ["base", "extra:john.home:1000@now"], [4]).values()
        self.assertEqual(base[0].living, extra[0].living)
        self.assertLess(sum(extra[0].debt_interest), sum(base[0].debt_interest))
        self.assertLess(sum(extra[0].consumption), sum(base[0].consumption))

    def test_cost_settings_do_not_change_the_record(self):
        spec = _prepared(example_spec("retiree_couple"), "stochastic", "off")
        fast, _ = simulate_trial(spec, 9)
        slow, _ = simulate_trial(spec, 9, reuse_config=False, collect_data=True)
        strict, _ = simulate_trial(spec, 9, checks="strict")
        self.assertEqual(fast, slow)
        self.assertEqual(fast, strict)


class TestDeathsAndTerminalWealth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record, cls.model = _trial(FIXED_DEATH, 3, collect_data=True)

    def test_death_and_last_year(self):
        record = self.record
        self.assertEqual(record.deaths, (("alex", 2031, 3),))
        self.assertEqual(record.death_of("alex"), (2031, 3))
        self.assertFalse(record.survived)
        self.assertEqual((record.start_year, record.last_year, record.end_year), (2026, 2031, 2075))
        self.assertEqual(len(record.consumption), 6)  # 2026-2031, the death year included
        self.assertEqual(len(record.net_worth), 5)  # year ends with a living member: 2026-2030
        self.assertLessEqual(self.model.year, 2031)  # nothing is simulated after the household ends

    def test_terminal_wealth_is_the_estate_at_the_death(self):
        record = self.record
        sheet = self.model.month_balance_sheets[(2031, 3)]
        deflator = self.model.economy.cumulative_inflation(2031)
        self.assertAlmostEqual(record.terminal_net_worth, sheet.opening.net_worth / deflator, delta=0.01)
        self.assertGreater(record.terminal_tax_deferred, 100000)
        self.assertLess(record.terminal_tax_deferred, record.terminal_net_worth)
        self.assertEqual(record.heir_tax_rate, HEIR_TAX_RATE)
        self.assertAlmostEqual(
            record.terminal_net_worth_after_tax,
            record.terminal_net_worth - HEIR_TAX_RATE * record.terminal_tax_deferred,
            delta=0.011,
        )

    def test_heir_tax_rate_is_a_parameter(self):
        (record,) = run_trials(FIXED_DEATH, [3], heir_tax_rate=0.4)
        self.assertEqual(record.heir_tax_rate, 0.4)
        self.assertEqual(record.terminal_net_worth, self.record.terminal_net_worth)
        self.assertLess(record.terminal_net_worth_after_tax, self.record.terminal_net_worth_after_tax)

    def test_survivors_end_at_the_last_year(self):
        (record,) = run_trials(example_spec("married_homeowners"), [1], scenario=None)
        self.assertTrue(record.survived)
        self.assertEqual(record.last_year, record.end_year)
        self.assertEqual(len(record.net_worth), len(record.consumption))
        self.assertEqual(record.terminal_net_worth, record.net_worth[-1])


class TestShortfalls(unittest.TestCase):
    def test_shortfall_years_are_the_engines(self):
        spec = synthetic(
            {"age": 70, "birth": "1955-03", "retirement_age": 65, "spending": {"amount_annual": 60000}},
            end_year=2032,
        )
        (record,) = run_trials(spec, [1], scenario=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = api.shortfall_years(api.run(spec, seed=1, checks="off"))
        self.assertTrue(expected)
        self.assertEqual(list(record.shortfall_years), expected)
        self.assertGreater(record.shortfall_total, 0)


class TestScenario(unittest.TestCase):
    def test_a_named_scenario_in_the_spec_is_never_replaced_silently(self):
        spec = copy.deepcopy(FIXED_DEATH)
        spec["meta"]["scenario"] = "recession"
        self.assertEqual(trial_scenario(spec, None), None)
        self.assertEqual(trial_scenario(spec, "recession"), "recession")
        self.assertEqual(trial_scenario(FIXED_DEATH, "stochastic"), "stochastic")
        with self.assertRaises(ScenarioConflict) as caught:
            run_trials(spec, [1])  # the default asks for the stochastic economy
        self.assertIn("recession", str(caught.exception))
        self.assertIn("scenario=None", str(caught.exception))
        with self.assertRaises(ScenarioConflict):
            run_paired(spec, ["base"], [1])
        with self.assertRaises(ScenarioConflict):
            prepare_trial_spec(spec, scenario="stochastic")
        own = run_trials(spec, [1, 2], scenario=None)
        self.assertEqual(own, run_trials(spec, [1, 2], scenario="recession"))
        self.assertEqual(len({r.economy_digest for r in own}), 1)  # a named scenario draws no random economy

    def test_fixed_economy_trials_share_one_economy(self):
        seeds = trial_seeds(0, 3)
        fixed = run_trials(example_spec("married_homeowners"), seeds, scenario=None)
        self.assertEqual(len({r.economy_digest for r in fixed}), 1)
        stochastic = run_trials(example_spec("married_homeowners"), seeds)
        self.assertEqual(len({r.economy_digest for r in stochastic}), 3)


PAIRED_PLANS = {
    "single_renter": [
        "k401:sam.401k:max,roth@now",
        "retire:sam@age55",
        "claim:sam@age70",
        "roth:sam:22,5@now",
        "sweep:sam:6@now",
        "alloc:sam:60@now",
        "order:hh:pretax@now",
        "spend:hh:-10@now+extra:sam.student:500@now",
    ],
    "retiree_couple": [
        "claim:lee@now",
        "roth:pat:24,rmd@now",
        "order:hh:roth@now",
        "sweep:pat:6@now",
        "spend:hh:10@now",
    ],
}


class TestPairing(unittest.TestCase):
    def test_plans_share_the_economy_and_death_timing(self):
        for example, plans in PAIRED_PLANS.items():
            spec, seed = example_spec(example), 11
            base_record, base_model = _trial(spec, seed)
            self.assertTrue(any(year is not None for _, year, _ in base_record.deaths), "pick a seed with a death")
            base_path = economy_path(base_model, base_record.years)
            for token in plans:
                with self.subTest(example=example, plan=token):
                    record, model = _trial(compile_plan(spec, token), seed)
                    self.assertNotEqual(record, base_record)  # the plan changes the outcome ...
                    self.assertEqual(record.deaths, base_record.deaths)  # ... but not the draws
                    self.assertEqual(economy_path(model, base_record.years), base_path)
                    self.assertEqual(record.economy_digest, base_record.economy_digest)

    def test_run_paired_is_keyed_by_token_and_runs_each_plan_once(self):
        spec = example_spec("retiree_couple")
        seeds = trial_seeds(3, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("error", PairingWarning)
            results = run_paired(spec, ["base", Plan.parse("claim:lee@now"), "base", "order:hh:roth@now"], seeds)
        self.assertEqual(list(results), ["base", "claim:lee@now", "order:hh:roth@now"])
        self.assertTrue(all(len(records) == 2 for records in results.values()))
        self.assertEqual([r.seed for r in results["base"]], seeds)
        self.assertEqual(unpaired_plans(results), {})

    def test_workers_give_identical_results(self):
        spec, seeds = example_spec("retiree_couple"), trial_seeds(5, 3)
        plans = ["base", "roth:pat:22,5@now"]
        self.assertEqual(run_paired(spec, plans, seeds, workers=2), run_paired(spec, plans, seeds, workers=1))
        self.assertEqual(run_trials(spec, seeds, workers=2), run_trials(spec, seeds))

    def test_a_ranged_bonus_household_is_paired(self):
        # A ranged bonus draws its multiplier from its job's own stream: retiring at 60 (fewer bonus years) and a
        # maximum deferral (which reads the bonus at the start of the year) leave the economy and mortality alone.
        self.assertEqual(pairing_hazards(RANGED_BONUS), [])
        self.assertEqual(pairing_hazards(example_spec("single_renter")), [])
        plans = ["base", "spend:hh:-5@now", "retire:alex@age60", "k401:alex.401k:max,pre@now"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", PairingWarning)
            results = run_paired(RANGED_BONUS, plans, [1, 2])
        self.assertEqual(unpaired_plans(results), {})
        self.assertNotEqual(results["retire:alex@age60"], results["base"])
        self.assertNotEqual(results["k401:alex.401k:max,pre@now"], results["base"])
        base_record, base_model = _trial(RANGED_BONUS, 1)
        _, early_model = _trial(compile_plan(RANGED_BONUS, "retire:alex@age60"), 1)
        self.assertEqual(economy_path(early_model, base_record.years), economy_path(base_model, base_record.years))

    def test_plans_meeting_other_draws_are_reported(self):
        base = run_trials(FIXED_DEATH, [3, 4])
        other_economy = dataclasses.replace(base[1], economy_digest="0" * 16)
        other_deaths = dataclasses.replace(base[0], deaths=(("alex", 2030, 1),))
        self.assertEqual(unpaired_plans({}), {})
        self.assertEqual(unpaired_plans({"base": base, "a": [base[0], other_economy]}), {"a": 1})
        self.assertEqual(unpaired_plans({"base": base, "b": [other_deaths, base[1]]}), {"b": 1})
        # Plans that meet other draws in every trial: an executor standing in for the pool reports them so.
        executor = _OtherDrawsExecutor(economy="spend:hh:-5@now", deaths="spend:hh:5@now")
        with self.assertWarns(PairingWarning) as caught:
            results = run_paired(FIXED_DEATH, ["base", "spend:hh:-5@now", "spend:hh:5@now"], [3, 4], executor=executor)
        self.assertEqual(unpaired_plans(results), {"spend:hh:-5@now": 2, "spend:hh:5@now": 2})
        message = str(caught.warning)
        self.assertIn("spend:hh:-5@now (2 trials)", message)
        self.assertIn("spend:hh:5@now (2 trials)", message)
        self.assertNotIn("Likely cause", message)  # nothing in the household explains it


class _OtherDrawsExecutor(Executor):
    """Runs the trials in this process, reporting another realized economy for one plan's trials and other death
    timings for another's."""

    def __init__(self, *, economy: str, deaths: str):
        self.economy, self.deaths = economy, deaths

    def map(self, fn, *iterables, **kwargs):
        for key, offset, records in map(fn, *iterables):
            for record in records:
                if key == self.economy:
                    record["economy_digest"] = "0" * 16
                if key == self.deaths:
                    record["deaths"] = [[pid, 2030, 1] for pid, *_ in record["deaths"]]
            yield key, offset, records


#: Works until 60 (retiring in March 2035), dies at 80 (March 2055).
WORKER = synthetic(
    {
        "age": 50,
        "birth": "1975-03",
        "retirement_age": 60,
        "mortality": "fixed_age",
        "death_age": 80,
        "jobs": [{"id": "alex_job", "company": "Example Co", "salary_annual": 70000}],
    }
)


class TestWorkStops(unittest.TestCase):
    def test_a_retirement_is_the_month_after_the_last_paycheck(self):
        (record,) = run_trials(WORKER, [1], scenario=None)
        self.assertEqual(record.start_month, 1)
        (stop,) = record.work_stops
        self.assertEqual(stop[0], "alex")
        self.assertEqual(record.work_stop_of("alex"), (2035, 4))  # retires in March 2035, after its paycheck
        self.assertEqual(record.death_of("alex"), (2055, 3))
        self.assertEqual(record.births, (("alex", 1975, 3),))
        self.assertEqual(record.birth_of("alex"), (1975, 3))

    def test_a_retiree_stopped_at_the_start_and_a_worker_at_death_never_stopped(self):
        (retiree,) = run_trials(FIXED_DEATH, [1], scenario=None)
        self.assertEqual(retiree.work_stop_of("alex"), (2026, 1))
        dies_working = synthetic({**WORKER["people"][0], "death_age": 55, "id": "alex"})
        (record,) = run_trials(dies_working, [1], scenario=None)
        self.assertEqual(record.death_of("alex"), (2030, 3))
        self.assertIsNone(record.work_stop_of("alex"))
        self.assertEqual(record.work_stops, (("alex", None, None),))

    def test_retiring_earlier_moves_the_stop(self):
        (base,) = run_trials(WORKER, [1], scenario=None)
        (early,) = run_trials(compile_plan(WORKER, "retire:alex@now"), [1], scenario=None)
        self.assertEqual(early.work_stop_of("alex"), (2026, 2))  # retired in the first month, after its paycheck
        self.assertLess(early.work_stop_of("alex"), base.work_stop_of("alex"))

    def test_records_without_work_data_still_load(self):
        (record,) = run_trials(WORKER, [1], scenario=None)
        data = record.to_dict()
        self.assertEqual(TrialRecord.from_dict(data), record)
        del data["work_stops"], data["start_month"], data["births"], data["living"], data["debt_interest"]
        old = TrialRecord.from_dict(data)
        self.assertEqual((old.work_stops, old.start_month, old.births), ((), 1, ()))
        self.assertEqual((old.living, old.debt_interest), ((), ()))
        self.assertEqual(old.living_or_total, record.consumption)
        self.assertIsNone(old.work_stop_of("alex"))
        self.assertIsNone(old.birth_of("alex"))


class TestJobsAndExecutor(unittest.TestCase):
    def test_run_jobs_takes_seeds_per_job_and_matches_run_trials(self):
        spec = example_spec("retiree_couple")
        seeds = trial_seeds(5, 3)
        prepared = prepare_trial_spec(spec)
        changed = prepare_trial_spec(compile_plan(spec, "order:hh:roth@now"))
        out = run_jobs({"a": (prepared, seeds), "b": (changed, seeds[:1])})
        self.assertEqual(out["a"], run_trials(spec, seeds))
        self.assertEqual(out["b"], run_paired(spec, ["order:hh:roth@now"], seeds[:1])["order:hh:roth@now"])

    def test_a_caller_owned_pool_gives_identical_results(self):
        from concurrent.futures import ProcessPoolExecutor

        spec, seeds = example_spec("retiree_couple"), trial_seeds(5, 3)
        prepared = prepare_trial_spec(spec)
        with ProcessPoolExecutor(max_workers=2) as pool:
            first = run_jobs({"a": (prepared, seeds)}, executor=pool)
            again = run_trials(spec, seeds, executor=pool)
        self.assertEqual(first["a"], run_trials(spec, seeds))
        self.assertEqual(again, first["a"])


@pytest.mark.slow
class TestPairingEveryCandidate(unittest.TestCase):
    def test_every_candidate_is_paired(self):
        seeds = trial_seeds(42, 3)
        for name in EXAMPLES:
            spec = example_spec(name)
            plans = [Plan.EMPTY] + [Plan((step,)) for step in applicable_steps(spec)]
            with warnings.catch_warnings():
                warnings.simplefilter("error", PairingWarning)
                results = run_paired(spec, plans, seeds, workers=4)
            with self.subTest(example=name):
                self.assertEqual(unpaired_plans(results), {})
                self.assertEqual(len(results), len(plans))


if __name__ == "__main__":
    unittest.main()
