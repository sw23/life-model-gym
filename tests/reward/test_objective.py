# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the objective: preference profiles, the reference and trial utilities."""

import dataclasses
import itertools
import json
import math
import unittest

from life_model_gym.reward.objective import (
    DEFAULT_PROFILE,
    PROFILES,
    WEALTH_FLOOR,
    PreferenceProfile,
    Reference,
    efficiency_utility,
    get_profile,
    reference_from_records,
    utilities,
    utility,
    utility_parts,
    wealth_term,
)
from life_model_gym.reward.trials import TrialRecord

REF = 50_000.0
MONEY_FIELDS = (
    "shortfall_total",
    "terminal_net_worth",
    "terminal_tax_deferred",
    "terminal_net_worth_after_tax",
    "lifetime_taxes",
    "lowest_cash",
)
MONEY_SERIES = ("consumption", "taxes", "net_worth", "cash")


def record(**overrides) -> TrialRecord:
    """A hand-written record: one person born March 1971, retiring in April 2031, living through 2045."""
    years = overrides.pop("n_years", 20)
    values = {
        "seed": 1,
        "start_year": 2026,
        "end_year": 2026 + years - 1,
        "last_year": 2026 + years - 1,
        "consumption": tuple([REF] * years),
        "taxes": tuple([8_000.0] * years),
        "net_worth": tuple([300_000.0] * years),
        "cash": tuple([20_000.0] * years),
        "shortfall_years": (),
        "shortfall_total": 0.0,
        "deaths": (("pat", None, None),),
        "terminal_net_worth": 400_000.0,
        "terminal_tax_deferred": 100_000.0,
        "heir_tax_rate": 0.22,
        "terminal_net_worth_after_tax": 378_000.0,
        "lifetime_taxes": 160_000.0,
        "lowest_cash": 20_000.0,
        "economy_digest": "0" * 16,
        "start_month": 1,
        "work_stops": (("pat", 2031, 4),),
        "births": (("pat", 1971, 3),),
    }
    values.update(overrides)
    return TrialRecord(**values)


def scaled(rec: TrialRecord, factor: float) -> TrialRecord:
    changes = {name: getattr(rec, name) * factor for name in MONEY_FIELDS}
    changes.update({name: tuple(v * factor for v in getattr(rec, name)) for name in MONEY_SERIES})
    return dataclasses.replace(rec, **changes)


def with_year(rec: TrialRecord, index: int, consumption: float) -> TrialRecord:
    values = list(rec.consumption)
    values[index] = consumption
    return dataclasses.replace(rec, consumption=tuple(values))


def with_wealth(rec: TrialRecord, wealth: float) -> TrialRecord:
    return dataclasses.replace(
        rec, terminal_net_worth=wealth, terminal_tax_deferred=0.0, terminal_net_worth_after_tax=wealth
    )


class TestProfiles(unittest.TestCase):
    def test_presets_are_named_and_documented(self):
        self.assertGreaterEqual(set(PROFILES), {"security_first", "balanced", "spend_more", "legacy"})
        self.assertIn(DEFAULT_PROFILE, PROFILES)
        for name, profile in PROFILES.items():
            self.assertEqual(profile.name, name)
            self.assertGreater(len(profile.description.split()), 8)
            self.assertEqual(PreferenceProfile.from_dict(json.loads(json.dumps(profile.to_dict()))), profile)

    def test_presets_differ_where_they_say_they_do(self):
        self.assertGreater(PROFILES["legacy"].bequest_weight, PROFILES["balanced"].bequest_weight)
        self.assertLess(PROFILES["spend_more"].bequest_weight, PROFILES["balanced"].bequest_weight)
        self.assertGreater(
            PROFILES["security_first"].shortfall_year_penalty, PROFILES["balanced"].shortfall_year_penalty
        )
        self.assertGreater(PROFILES["spend_more"].leisure_value, PROFILES["security_first"].leisure_value)

    def test_get_profile(self):
        self.assertIs(get_profile("balanced"), PROFILES["balanced"])
        custom = PreferenceProfile("mine", "A test profile.", leisure_value=0.0)
        self.assertIs(get_profile(custom), custom)
        with self.assertRaises(KeyError) as caught:
            get_profile("nope")
        self.assertIn("balanced", str(caught.exception))

    def test_every_profile_states_its_shortfall_tolerance(self):
        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                self.assertLess(0, profile.shortfall_tolerance)
                self.assertLess(profile.shortfall_tolerance, profile.failing_share)
        self.assertLess(PROFILES["security_first"].shortfall_tolerance, PROFILES["balanced"].shortfall_tolerance)
        self.assertGreater(PROFILES["spend_more"].shortfall_tolerance, PROFILES["balanced"].shortfall_tolerance)
        old = PROFILES["balanced"].to_dict()
        del old["shortfall_tolerance"], old["failing_share"]
        self.assertEqual(PreferenceProfile.from_dict(old).shortfall_tolerance, 0.10)  # a profile saved before

    def test_bad_parameters_are_refused(self):
        for bad in (
            {"shortfall_tolerance": 0},
            {"shortfall_tolerance": 0.5, "failing_share": 0.4},
            {"failing_share": 1.5},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PreferenceProfile("x", "y", **bad)
        for bad in ({"risk_aversion": -1}, {"leisure_value": float("nan")}, {"consumption_floor": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PreferenceProfile("x", "y", **bad)
        with self.assertRaises(ValueError):
            PreferenceProfile("", "no name")


class TestReference(unittest.TestCase):
    def test_median_of_the_first_full_year(self):
        records = [record(consumption=tuple([c] + [REF] * 19)) for c in (40_000.0, 60_000.0, 45_000.0)]
        ref = reference_from_records(records)
        self.assertEqual((ref.consumption, ref.year, ref.trials, ref.start_year), (45_000.0, 2026, 3, 2026))
        self.assertEqual(ref.path[0], 45_000.0)
        self.assertEqual(ref.path[1:], tuple([REF] * 19))
        self.assertEqual(ref.at(2027), REF)
        self.assertEqual(ref.at(2100), ref.path[-1])  # past the path: its last value

    def test_a_run_starting_mid_year_uses_the_next_year_and_full_year_rates(self):
        first = record(start_month=7, consumption=tuple([REF / 2] + [REF] * 19))
        ref = reference_from_records([first])
        self.assertEqual(ref.year, 2027)
        self.assertEqual(ref.consumption, REF)
        self.assertEqual(ref.path[0], REF)  # half a year at REF/2 is a full-year rate of REF

    def test_round_trip_and_validation(self):
        ref = reference_from_records([record(), record(consumption=tuple([REF * 1.1] * 20))])
        self.assertEqual(Reference.from_dict(json.loads(json.dumps(ref.to_dict()))), ref)
        with self.assertRaises(ValueError):
            reference_from_records([])
        with self.assertRaises(ValueError):
            reference_from_records([record(consumption=tuple([0.0] * 20))])
        with self.assertRaises(ValueError):
            Reference(consumption=-1.0, year=2026, trials=1)
        with self.assertRaises(ValueError):
            utility(record(), "balanced", 0.0)


class TestUtility(unittest.TestCase):
    def setUp(self):
        self.base = record()
        self.ref = reference_from_records([self.base])

    def test_a_year_at_the_reference_contributes_nothing(self):
        parts = utility_parts(self.base, "balanced", self.ref)
        self.assertEqual(parts["consumption"], 0.0)
        self.assertEqual(parts["shortfall"], 0.0)
        no_leisure = PreferenceProfile("x", "y", leisure_value=0.0, bequest_weight=0.0)
        self.assertEqual(utility(self.base, no_leisure, self.ref), 0.0)
        # So twenty more years at the reference change nothing.
        longer = record(n_years=40, work_stops=(("pat", None, None),))
        self.assertEqual(utility_parts(longer, no_leisure, reference_from_records([longer]))["consumption"], 0.0)

    def test_returns_python_floats_and_is_deterministic(self):
        for name in PROFILES:
            value = utility(self.base, name, self.ref)
            self.assertIs(type(value), float)
            self.assertEqual(value, utility(self.base, name, self.ref))
            self.assertTrue(all(type(v) is float for v in utility_parts(self.base, name, self.ref).values()))
        self.assertEqual(
            utilities([self.base, self.base], "balanced", self.ref), [utility(self.base, "balanced", self.ref)] * 2
        )

    def test_scale_free(self):
        rich = record(
            consumption=tuple(REF * (0.7 + 0.03 * i) for i in range(20)),
            shortfall_years=(2040, 2041),
            shortfall_total=12_345.67,
        )
        for factor in (0.01, 3.0, 1000.0):
            for name in PROFILES:
                with self.subTest(factor=factor, profile=name):
                    self.assertAlmostEqual(
                        utility(scaled(rich, factor), name, self.ref.scaled(factor)),
                        utility(rich, name, self.ref),
                        places=9,
                    )
                    self.assertAlmostEqual(
                        utility(scaled(rich, factor), name, REF * factor), utility(rich, name, REF), places=9
                    )

    def test_more_consumption_is_better_and_concave(self):
        for name in PROFILES:
            values = [utility(with_year(self.base, 5, REF * x), name, self.ref) for x in (0.5, 0.8, 1.1, 1.4, 1.7)]
            with self.subTest(profile=name):
                self.assertEqual(values, sorted(values))
                self.assertEqual(len(set(values)), len(values))
                steps = [b - a for a, b in itertools.pairwise(values[1:])]
                self.assertGreater(steps[0], steps[1])  # equal steps of consumption, smaller gains

    def test_more_shortfall_is_worse(self):
        for name in PROFILES:
            by_years = [
                utility(
                    record(shortfall_years=tuple(range(2030, 2030 + n)), shortfall_total=1000.0 * n), name, self.ref
                )
                for n in (0, 1, 3, 10)
            ]
            by_size = [
                utility(record(shortfall_years=(2030,), shortfall_total=size), name, self.ref)
                for size in (100.0, 10_000.0, 1e6, 1e9)
            ]
            with self.subTest(profile=name):
                self.assertEqual(by_years, sorted(by_years, reverse=True))
                self.assertEqual(len(set(by_years)), 4)
                self.assertEqual(by_size, sorted(by_size, reverse=True))
                self.assertEqual(len(set(by_size)), 4)
                self.assertTrue(all(math.isfinite(v) for v in by_size))

    def test_more_terminal_wealth_is_better_and_concave(self):
        for name in PROFILES:
            values = [utility(with_wealth(self.base, REF * w), name, self.ref) for w in (0, 5, 10, 15)]
            with self.subTest(profile=name):
                self.assertEqual(values, sorted(values))
                self.assertEqual(len(set(values)), 4)
                self.assertGreater(values[2] - values[1], values[3] - values[2])

    def test_heir_tax_lowers_the_value_of_the_same_estate(self):
        taxed = dataclasses.replace(self.base, terminal_net_worth_after_tax=self.base.terminal_net_worth - 50_000)
        untaxed = dataclasses.replace(self.base, terminal_net_worth_after_tax=self.base.terminal_net_worth)
        self.assertLess(utility(taxed, "legacy", self.ref), utility(untaxed, "legacy", self.ref))

    def test_negative_net_worth_is_not_rewarded_and_not_nan(self):
        zero = utility(with_wealth(self.base, 0.0), "legacy", self.ref)
        for wealth in (-1.0, -REF, -1e12):
            value = utility(with_wealth(self.base, wealth), "legacy", self.ref)
            self.assertFalse(math.isnan(value))
            self.assertLessEqual(value, zero)
            self.assertEqual(utility_parts(with_wealth(self.base, wealth), "legacy", self.ref)["bequest"], 0.0)

    def test_zero_consumption_is_finite_and_worst(self):
        for name in PROFILES:
            nothing = utility(record(consumption=tuple([0.0] * 20)), name, self.ref)
            little = utility(record(consumption=tuple([REF * 0.5] * 20)), name, self.ref)
            with self.subTest(profile=name):
                self.assertTrue(math.isfinite(nothing))
                self.assertLessEqual(nothing, little)

    def test_everyone_dies_in_the_first_year(self):
        early = record(
            n_years=1,
            end_year=2075,
            consumption=(REF * 0.25,),  # three months at the reference rate
            deaths=(("pat", 2026, 3),),
            work_stops=(("pat", None, None),),
        )
        self.assertFalse(early.survived)
        for name in PROFILES:
            parts = utility_parts(early, name, self.ref)
            with self.subTest(profile=name):
                self.assertTrue(all(math.isfinite(v) for v in parts.values()))
                self.assertAlmostEqual(parts["consumption"], 0.0, places=12)  # a partial year at the reference rate
                self.assertEqual(parts["leisure"], 0.0)

    def test_partial_first_year_counts_at_its_full_year_rate(self):
        half = record(start_month=7, consumption=tuple([REF / 2] + [REF] * 19), work_stops=(("pat", None, None),))
        self.assertAlmostEqual(utility_parts(half, "balanced", REF)["consumption"], 0.0, places=12)

    def test_leisure_values_years_not_working_until_the_age_limit(self):
        profile = PreferenceProfile("x", "y", leisure_value=0.5, bequest_weight=0.0, leisure_until_age=75)
        later = record(work_stops=(("pat", 2036, 4),))
        never = record(work_stops=(("pat", None, None),))
        self.assertEqual(utility(never, profile, self.ref), 0.0)
        # Retiring in April 2031 at 60 and living through 2045 (age 74): 14 years and 9 months not working.
        self.assertAlmostEqual(utility(self.base, profile, self.ref), 0.5 * (14 + 9 / 12), places=9)
        self.assertAlmostEqual(utility(self.base, profile, self.ref) - utility(later, profile, self.ref), 0.5 * 5)
        # Past the age limit a year not working adds nothing, so a longer life adds nothing.
        long_life = record(n_years=40)
        capped = 0.5 * 179 / 12  # April 2031 to February 2046 (the month before 75), inclusive
        self.assertAlmostEqual(utility(long_life, profile, REF), capped, places=9)
        no_value = dataclasses.replace(profile, leisure_value=0.0)
        self.assertEqual(utility(self.base, no_value, self.ref), utility(later, no_value, self.ref))

    def test_leisure_stops_at_death(self):
        profile = PreferenceProfile("x", "y", leisure_value=1.0, bequest_weight=0.0)
        dies = record(n_years=10, end_year=2060, deaths=(("pat", 2035, 4),))  # retired April 2031, died April 2035
        self.assertAlmostEqual(utility_parts(dies, profile, REF)["leisure"], 4 + 1 / 12, places=9)

    def test_discounting_weighs_later_years_less(self):
        profile = PreferenceProfile("x", "y", discount_pct=3.0, bequest_weight=0.0, leisure_value=0.0)
        early = with_year(self.base, 1, REF * 1.5)
        late = with_year(self.base, 15, REF * 1.5)
        self.assertGreater(utility(early, profile, self.ref), utility(late, profile, self.ref))
        flat = dataclasses.replace(profile, discount_pct=0.0)
        self.assertAlmostEqual(utility(early, flat, self.ref), utility(late, flat, self.ref), places=12)


class TestLivingSpending(unittest.TestCase):
    """Consumption is living spending: debt interest in a record's consumption counts for nothing."""

    def test_interest_is_not_consumption(self):
        interest = tuple(6_000.0 if i < 10 else 0.0 for i in range(20))
        with_interest = record(
            consumption=tuple(REF + i for i in interest), living=tuple([REF] * 20), debt_interest=interest
        )
        paid_off = record(consumption=tuple([REF] * 20), living=tuple([REF] * 20), debt_interest=tuple([0.0] * 20))
        ref = reference_from_records([with_interest])
        self.assertEqual(ref.consumption, REF)
        for name in PROFILES:
            with self.subTest(profile=name):
                self.assertEqual(utility(with_interest, name, ref), utility(paid_off, name, ref))

    def test_a_record_without_the_split_uses_its_consumption(self):
        old = record()
        self.assertEqual(old.living, ())
        self.assertEqual(reference_from_records([old]).consumption, REF)
        split = record(living=tuple([REF] * 20), debt_interest=tuple([0.0] * 20))
        self.assertEqual(utility(old, "balanced", REF), utility(split, "balanced", REF))


class TestEfficiencyUtility(unittest.TestCase):
    def setUp(self):
        self.ref = reference_from_records([record()])

    def test_is_the_shortfall_and_wealth_terms(self):
        rec = record(shortfall_years=(2040,), shortfall_total=9_000.0, consumption=tuple(REF * 1.1 for _ in range(20)))
        for name in PROFILES:
            parts = utility_parts(rec, name, self.ref)
            with self.subTest(profile=name):
                self.assertAlmostEqual(
                    efficiency_utility(rec, name, self.ref), parts["shortfall"] + wealth_term(rec, name, self.ref)
                )
                self.assertEqual(
                    utilities([rec], name, self.ref, efficiency=True), [efficiency_utility(rec, name, self.ref)]
                )

    def test_the_reference_records_the_households_wealth(self):
        records = [with_wealth(record(), w) for w in (REF * 10, REF * 30, -REF)]
        ref = reference_from_records(records)
        self.assertEqual(ref.wealth, REF * 10)  # the median
        self.assertEqual(ref.wealth_scale(), REF * 10)
        poor = reference_from_records([with_wealth(record(), w) for w in (0.0, -REF, REF * 0.2)])
        self.assertEqual(poor.wealth_scale(), poor.consumption)  # at least one year of reference consumption
        self.assertEqual(Reference.from_dict(json.loads(json.dumps(ref.to_dict()))), ref)
        old = ref.to_dict()
        del old["wealth"]
        self.assertEqual(Reference.from_dict(old).wealth, 0.0)  # a reference recorded before
        self.assertEqual(ref.scaled(3.0).wealth, ref.wealth * 3.0)

    def test_wealth_is_valued_with_the_risk_aversion_of_spending(self):
        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                self.assertEqual(profile.wealth_risk_aversion, profile.risk_aversion)
        old = PROFILES["legacy"].to_dict()
        del old["wealth_risk_aversion"]
        self.assertEqual(PreferenceProfile.from_dict(old), PROFILES["legacy"])  # a profile saved before loads
        custom = PreferenceProfile("x", "y", risk_aversion=3.0, wealth_risk_aversion=1.0)
        self.assertEqual(custom.wealth_risk_aversion, 1.0)
        with self.assertRaises(ValueError):
            PreferenceProfile("x", "y", wealth_risk_aversion=-1.0)

    def test_the_wealth_term_is_relative_to_the_households_own_wealth(self):
        base = record()
        for g in (1.0, 2.0, 3.0):
            profile = PreferenceProfile("x", "y", wealth_risk_aversion=g, bequest_weight=1.5)
            for size in (5.0, 50.0):  # a modest and a wealthy household, wealth in years of R
                ref = dataclasses.replace(self.ref, wealth=REF * size)
                with self.subTest(g=g, size=size):
                    at_median = wealth_term(with_wealth(base, REF * size), profile, ref)
                    self.assertAlmostEqual(at_median, 0.0, places=12)
                    # 10% more than the median is worth about 0.1 times the weight, whatever the household's wealth.
                    more = wealth_term(with_wealth(base, REF * size * 1.1), profile, ref)
                    self.assertAlmostEqual(more, 0.15, delta=0.02)
                    # Zero, debt and anything below a quarter of the median count as a quarter of it.
                    floor = wealth_term(with_wealth(base, REF * size * WEALTH_FLOOR), profile, ref)
                    for wealth in (0.0, -REF, -1e12, REF * size * 0.1):
                        self.assertEqual(wealth_term(with_wealth(base, wealth), profile, ref), floor)
                    self.assertTrue(math.isfinite(floor))
                    if g > 1:
                        huge = wealth_term(with_wealth(base, REF * 1e9), profile, ref)
                        self.assertLessEqual(huge, 1.5 / (g - 1))

    def test_a_ranking_of_wealth_lotteries_does_not_depend_on_the_households_wealth(self):
        base = record()
        lotteries = [(1.0, 1.0), (0.6, 1.5), (0.8, 1.3), (0.5, 2.2)]  # 50/50 outcomes, in multiples of the median

        def ranking(size, g):
            profile = PreferenceProfile("x", "y", wealth_risk_aversion=g)
            ref = dataclasses.replace(self.ref, wealth=REF * size)
            values = [
                sum(wealth_term(with_wealth(base, REF * size * m), profile, ref) for m in lottery) / 2
                for lottery in lotteries
            ]
            return sorted(range(len(lotteries)), key=lambda i: values[i])

        for g in (1.0, 2.0, 3.0):
            self.assertEqual(ranking(5.0, g), ranking(80.0, g))
        self.assertNotEqual(ranking(5.0, 1.0), ranking(5.0, 3.0))  # the curvature, not the scale, ranks risk

    def test_consumption_and_leisure_cannot_move_it(self):
        base = record()
        more = with_year(base, 3, REF * 1.5)
        later = record(work_stops=(("pat", 2036, 4),))
        for name in PROFILES:
            with self.subTest(profile=name):
                self.assertEqual(efficiency_utility(more, name, self.ref), efficiency_utility(base, name, self.ref))
                self.assertEqual(efficiency_utility(later, name, self.ref), efficiency_utility(base, name, self.ref))
                self.assertGreater(utility(more, name, self.ref), utility(base, name, self.ref))

    def test_wealth_and_shortfalls_move_it_and_it_is_scale_free(self):
        base = record()
        richer = with_wealth(base, base.terminal_net_worth_after_tax + REF)
        short = record(shortfall_years=(2030,), shortfall_total=5_000.0)
        for name in PROFILES:
            with self.subTest(profile=name):
                self.assertGreater(efficiency_utility(richer, name, self.ref), efficiency_utility(base, name, self.ref))
                self.assertLess(efficiency_utility(short, name, self.ref), efficiency_utility(base, name, self.ref))
                self.assertAlmostEqual(
                    efficiency_utility(scaled(short, 7.0), name, self.ref.scaled(7.0)),
                    efficiency_utility(short, name, self.ref),
                    places=9,
                )


if __name__ == "__main__":
    unittest.main()
