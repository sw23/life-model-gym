# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The facet definitions, the impossibility rules, the reservations and the engine facts they rely on."""

import unittest

from life_model_gym.households import ranges
from life_model_gym.households.facets import (
    FACETS,
    HIGH_TAX_STATES,
    IMPOSSIBLE,
    IMPOSSIBLE_REASONS,
    NO_INCOME_TAX_STATES,
    feasible,
    impossible_reasons,
    is_possible,
    pair_possible,
)
from life_model_gym.households.holdout import (
    HELD_OUT,
    HELD_OUT_ECONOMY,
    HELD_OUT_ECONOMY_SOURCE,
    check_reservations,
    held_out_pairs,
    is_held_out,
)


def _example(**overrides):
    base = {
        "life_stage": "mid_career",
        "household": "single",
        "health": "employer",
        "income_type": "salary",
        "children": "none",
        "event": "none",
        "housing": "renter",
        "insurance": "none",
        "income_level": "moderate",
        "savings_level": "on_track",
        "account_mix": "pretax",
        "debts": "none",
        "state": "TX",
        "allocation": "balanced",
        "economy": "baseline",
        "spending_pressure": "balanced",
    }
    base.update(overrides)
    return base


class TestFacets(unittest.TestCase):
    def test_every_facet_has_distinct_values(self):
        for name, values in FACETS.items():
            self.assertGreaterEqual(len(values), 2, name)
            self.assertEqual(len(values), len(set(values)), name)

    def test_the_required_axes_are_present(self):
        self.assertTrue(
            {
                "household",
                "children",
                "life_stage",
                "income_level",
                "income_type",
                "savings_level",
                "account_mix",
                "housing",
                "debts",
                "state",
                "health",
                "insurance",
                "event",
                "allocation",
                "economy",
            }
            <= set(FACETS)
        )
        self.assertIn("plans_to_buy", FACETS["housing"])
        self.assertTrue({"salary", "bonus", "stock_comp", "self_employed"} <= set(FACETS["income_type"]))

    def test_the_example_is_possible(self):
        self.assertTrue(is_possible(_example()))
        self.assertEqual(impossible_reasons(_example()), [])

    def test_a_retiree_with_stock_compensation_is_impossible(self):
        facets = _example(life_stage="retired", income_type="stock_comp", health="medicare")
        self.assertFalse(is_possible(facets))
        self.assertTrue(impossible_reasons(facets))
        self.assertFalse(pair_possible("life_stage", "retired", "income_type", "stock_comp"))

    def test_unknown_values_are_rejected(self):
        with self.assertRaises(ValueError):
            is_possible(_example(state="ZZ"))
        with self.assertRaises(ValueError):
            is_possible({**_example(), "planet": "mars"})

    def test_every_value_is_possible(self):
        for name, values in FACETS.items():
            for value in values:
                self.assertTrue(feasible({name: value}), f"{name}={value}")

    def test_impossibility_is_implied_by_the_chain_of_rules(self):
        # A retiree cannot have employer coverage, and a working household cannot be on Medicare: every
        # life stage is then incompatible with one health value at least, but each pair below is possible.
        self.assertTrue(pair_possible("life_stage", "retired", "health", "marketplace"))
        self.assertFalse(pair_possible("life_stage", "mid_career", "health", "medicare"))
        self.assertTrue(pair_possible("income_type", "self_employed", "health", "employer"))

    def test_little_savings_limits_what_a_household_can_do(self):
        self.assertFalse(is_possible(_example(savings_level="none", event="early_retirement")))
        retired = _example(life_stage="retired", income_type="pension", health="medicare", savings_level="none")
        self.assertFalse(is_possible({**retired, "spending_pressure": "overextended"}))
        self.assertTrue(is_possible({**retired, "spending_pressure": "stretched"}))
        self.assertTrue(pair_possible("spending_pressure", "overextended", "savings_level", "none"))

    def test_rules_name_known_values(self):
        for rule, reason in IMPOSSIBLE_REASONS:
            self.assertTrue(reason)
            for name, values in rule.items():
                self.assertTrue(values <= set(FACETS[name]), (name, values))
        self.assertEqual(len(IMPOSSIBLE), len(IMPOSSIBLE_REASONS))


class TestHoldout(unittest.TestCase):
    def test_reservations_are_sound(self):
        self.assertEqual(check_reservations(), [])

    def test_is_held_out(self):
        self.assertTrue(is_held_out(_example(life_stage="pre_retirement", event="job_loss")))
        self.assertTrue(is_held_out(_example(income_type="self_employed", housing="plans_to_buy")))
        self.assertFalse(is_held_out(_example()))

    def test_held_out_pairs_are_the_two_facet_reservations(self):
        pairs = held_out_pairs()
        self.assertIn(("life_stage", "pre_retirement", "event", "job_loss"), pairs)
        self.assertEqual(len(pairs), sum(1 for rule in HELD_OUT if len(rule) == 2))

    def test_the_held_out_economy_takes_the_levels_of_an_engine_scenario(self):
        from life_model.config.scenarios import get_scenario

        scenario = get_scenario(HELD_OUT_ECONOMY_SOURCE)["economy"]
        for name, value in HELD_OUT_ECONOMY.items():
            self.assertEqual(scenario[name.removesuffix("_pct")], value, name)

    def test_no_training_economy_equals_the_held_out_one(self):
        from life_model_gym.households.ranges import ECONOMIES

        self.assertEqual(set(ECONOMIES), set(FACETS["economy"]))
        for name, overrides in ECONOMIES.items():
            self.assertNotEqual(dict(overrides), dict(HELD_OUT_ECONOMY), name)
            # Every training economy keeps inflation within two points of the packaged mean; the held-out one does not.
            self.assertLess(overrides.get("inflation_pct", 3.0), 5.0, name)
        self.assertGreaterEqual(HELD_OUT_ECONOMY["inflation_pct"], 6.0)


class TestEngineFacts(unittest.TestCase):
    """The few engine facts the generator restates are checked against the engine."""

    def setUp(self):
        from life_model.config.financial_config import default_financial_config

        self.config = default_financial_config()

    def test_every_state_has_a_tax_pack(self):
        packs = self.config.tax.state.packs
        for code in FACETS["state"]:
            self.assertIn(code, packs, code)
        for code in NO_INCOME_TAX_STATES:
            self.assertEqual(packs[code].flat_rate, 0.0, code)
        for code in HIGH_TAX_STATES:
            self.assertIsNotNone(packs[code].years, code)

    def test_medicare_and_claiming_ages(self):
        self.assertEqual(ranges.MEDICARE_AGE, self.config.healthcare.medicare.eligibility_age)
        self.assertEqual(ranges.EARLIEST_CLAIM_AGE, self.config.social_security.min_early_retirement_age)

    def test_first_earnings_year(self):
        from life_model.countries.us.spec_builders import FIRST_EARNINGS_YEAR

        self.assertEqual(ranges.FIRST_EARNINGS_YEAR, FIRST_EARNINGS_YEAR)


if __name__ == "__main__":
    unittest.main()
