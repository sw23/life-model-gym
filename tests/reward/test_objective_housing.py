# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The objective's housing: an owner consumes the rental value of the home, in place of its carrying costs.

A record keeps, per year, the owner costs counted in living spending (property tax, home insurance, upkeep, HOA
dues, the costs of buying or selling a home) and the value of the homes owned; the objective's consumption is the
living spending less those costs plus ``RENT_YIELD_PCT`` of the value. A renter's consumption is its living spending,
so owning and renting the same home at that rent consume the same.
"""

import dataclasses
import unittest
import warnings

from life_model_gym.reward.objective import RENT_YIELD_PCT, consumption_of, reference_from_records, utility_parts
from life_model_gym.reward.trials import TrialRecord, simulate_trial

YEARS = 10
OTHER = 40_000.0  # living spending other than housing
VALUE = 400_000.0
CARRYING = 9_000.0  # property tax, insurance, upkeep, HOA a year
RENT = VALUE * RENT_YIELD_PCT / 100


def record(**overrides) -> TrialRecord:
    values = {
        "seed": 1,
        "start_year": 2026,
        "end_year": 2026 + YEARS - 1,
        "last_year": 2026 + YEARS - 1,
        "consumption": tuple([OTHER + CARRYING] * YEARS),
        "taxes": tuple([5_000.0] * YEARS),
        "net_worth": tuple([600_000.0] * YEARS),
        "cash": tuple([20_000.0] * YEARS),
        "shortfall_years": (),
        "shortfall_total": 0.0,
        "deaths": (("pat", None, None),),
        "terminal_net_worth": 600_000.0,
        "terminal_tax_deferred": 0.0,
        "heir_tax_rate": 0.22,
        "terminal_net_worth_after_tax": 600_000.0,
        "lifetime_taxes": 50_000.0,
        "lowest_cash": 20_000.0,
        "economy_digest": "0" * 16,
        "start_month": 1,
        "work_stops": (("pat", 2026, 1),),
        "births": (("pat", 1960, 3),),
        "living": tuple([OTHER + CARRYING] * YEARS),
        "debt_interest": tuple([0.0] * YEARS),
        "owner_costs": tuple([CARRYING] * YEARS),
        "home_value": tuple([VALUE] * YEARS),
    }
    values.update(overrides)
    return TrialRecord(**values)


def renter(**overrides) -> TrialRecord:
    """The same household renting the same home at the rent convention."""
    spent = tuple([OTHER + RENT] * YEARS)
    base = {
        "consumption": spent,
        "living": spent,
        "owner_costs": tuple([0.0] * YEARS),
        "home_value": tuple([0.0] * YEARS),
    }
    base.update(overrides)
    return record(**base)


class TestConsumptionMeasure(unittest.TestCase):
    def test_an_owner_consumes_the_rental_value_not_the_carrying_costs(self):
        self.assertEqual(consumption_of(record()), tuple([OTHER + RENT] * YEARS))

    def test_a_renter_is_unchanged(self):
        self.assertEqual(consumption_of(renter()), renter().living)

    def test_owning_and_renting_at_the_convention_consume_the_same(self):
        owner, tenant = record(), renter()
        reference = reference_from_records([owner])
        self.assertAlmostEqual(
            utility_parts(owner, "balanced", reference)["consumption"],
            utility_parts(tenant, "balanced", reference)["consumption"],
        )

    def test_a_smaller_home_is_less_housing_consumption(self):
        owner = record()
        smaller = record(home_value=tuple([VALUE / 2] * YEARS), owner_costs=tuple([CARRYING / 2] * YEARS))
        smaller = dataclasses.replace(
            smaller, living=tuple([OTHER + CARRYING / 2] * YEARS), consumption=tuple([OTHER + CARRYING / 2] * YEARS)
        )
        self.assertEqual(consumption_of(smaller), tuple([OTHER + RENT / 2] * YEARS))
        reference = reference_from_records([owner])
        self.assertLess(
            utility_parts(smaller, "balanced", reference)["consumption"],
            utility_parts(owner, "balanced", reference)["consumption"],
        )

    def test_mortgage_interest_stays_out(self):
        # Interest is in consumption and debt_interest, not in living: the measure is the owner's either way.
        with_interest = record(
            consumption=tuple([OTHER + CARRYING + 12_000.0] * YEARS), debt_interest=tuple([12_000.0] * YEARS)
        )
        self.assertEqual(consumption_of(with_interest), consumption_of(record()))

    def test_a_record_made_before_the_fields_reads_its_living_spending(self):
        old = record(owner_costs=(), home_value=())
        self.assertEqual(consumption_of(old), old.living)

    def test_the_reference_uses_the_same_measure(self):
        reference = reference_from_records([record(), record(seed=2)])
        self.assertAlmostEqual(reference.consumption, OTHER + RENT)
        self.assertEqual(reference.path, tuple([OTHER + RENT] * YEARS))

    def test_round_trip(self):
        rec = record()
        self.assertEqual(TrialRecord.from_json(rec.to_json()), rec)
        self.assertEqual(TrialRecord.from_dict(rec.to_dict()).owner_costs, rec.owner_costs)

    def test_one_rent_convention(self):
        from life_model_gym.envs.levers import builder_families

        self.assertIs(builder_families.RENT_YIELD_PCT, RENT_YIELD_PCT)
        self.assertEqual(RENT_YIELD_PCT, 5.0)


class TestRecordedHousing(unittest.TestCase):
    """The record's owner costs and home value on a simulated homeowner household."""

    def test_owner_costs_and_value_match_the_ledger_and_the_home(self):
        from life_model.spec import load_example, to_data

        from life_model_gym.reward.trials import prepare_trial_spec

        data = to_data(load_example("married_homeowners"))
        data["meta"]["end_year"] = data["meta"]["start_year"] + 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec = prepare_trial_spec(data, scenario=None)
            rec, model = simulate_trial(spec, 3)
        first = rec.start_year
        prefixes = ("property tax", "home insurance", "maintenance", "improvements", "hoa", "closing costs")
        prefixes += ("selling costs",)
        costs = sum(
            e.amount
            for e in model.ledger.entries
            if e.year == first
            and e.kind == "housing"
            and e.to_account is None
            and e.from_account is not None
            and str(e.sink).lower().startswith(prefixes)
        )
        self.assertGreater(costs, 0)
        self.assertAlmostEqual(rec.owner_costs[0], round(costs, 2), places=2)  # the start year is not deflated
        homes = [h for p in model.household.people.values() for h in p.homes]
        self.assertTrue(homes)
        self.assertGreater(rec.home_value[0], 0)
        # Owned all of the first year: twelve months at the value before the year-end appreciation.
        self.assertLessEqual(rec.home_value[0], sum(h.home_value for h in homes) + 0.01)
        self.assertLessEqual(rec.owner_costs[0], rec.living[0])


if __name__ == "__main__":
    unittest.main()
