# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Each step family moves the simulated outcome the way its meaning says.

``married_homeowners`` and ``self_employed`` run on the packaged fixed economy; ``retiree_couple`` (a stochastic
economy and mortality of its own) and ``single_renter`` (stochastic mortality) run on one fixed seed, which every
plan shares.
"""

import functools
import unittest
import warnings

from life_model import api
from life_model.api import example_spec

from life_model_gym.actions.compile import compile_plan

SEED = 1


@functools.cache
def frame(example: str, token: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = api.run(compile_plan(example_spec(example), token), seed=SEED, checks="off")
    return result.model_frame.set_index("Year")


class FamilySemantics(unittest.TestCase):
    def compare(self, example: str, token: str, column: str, year: int) -> tuple[float, float]:
        """``(as written, with the step)`` of ``column`` in ``year``."""
        return float(frame(example, "base").loc[year, column]), float(frame(example, token).loc[year, column])

    def assert_higher(self, example, token, column, year):
        base, changed = self.compare(example, token, column, year)
        self.assertGreater(changed, base + 1.0, f"{token}: {column} {year} should rise ({base:.0f} -> {changed:.0f})")

    def assert_lower(self, example, token, column, year):
        base, changed = self.compare(example, token, column, year)
        self.assertLess(changed, base - 1.0, f"{token}: {column} {year} should fall ({base:.0f} -> {changed:.0f})")

    def assert_same(self, example, token, column, year):
        base, changed = self.compare(example, token, column, year)
        self.assertAlmostEqual(changed, base, places=2, msg=f"{token}: {column} {year} should not move yet")

    def test_k401(self):
        # A higher deferral raises the 401(k) and lowers take-home cash.
        self.assert_higher("married_homeowners", "k401:jane.401k:max,pre@now", "401k Contrib", 2026)
        self.assert_higher("married_homeowners", "k401:jane.401k:max,pre@now", "401k Balance", 2030)
        self.assert_lower("married_homeowners", "k401:jane.401k:max,pre@now", "Bank Balance", 2030)
        # Routing the same deferral to Roth gives up the deduction: same deferral, more tax now.
        self.assert_same("married_homeowners", "k401:jane.401k:15,roth@now", "401k Contrib", 2026)
        self.assert_higher("married_homeowners", "k401:jane.401k:15,roth@now", "Taxes", 2026)
        # Stopping at 50 (Jane turns 50 in November 2030) lowers the deferrals from then on.
        self.assert_lower("married_homeowners", "k401:jane.401k:0,pre@age50", "401k Contrib", 2031)
        self.assert_same("married_homeowners", "k401:jane.401k:0,pre@age50", "401k Contrib", 2029)

    def test_ira(self):
        self.assert_higher("married_homeowners", "ira:john:roth@now", "Roth IRA Balance", 2030)
        self.assert_lower("married_homeowners", "ira:john:roth@now", "Bank Balance", 2030)
        # A traditional IRA from 2028: nothing before, then a balance and a deduction.
        self.assert_same("married_homeowners", "ira:john:trad@y2028", "Traditional IRA Balance", 2027)
        self.assert_higher("married_homeowners", "ira:john:trad@y2028", "Traditional IRA Balance", 2028)
        self.assert_lower("married_homeowners", "ira:john:trad@y2028", "Taxes", 2028)

    def test_hsa(self):
        self.assert_higher("self_employed", "hsa:morgan.hsa:max@now", "HSA Balance", 2030)
        self.assert_lower("self_employed", "hsa:morgan.hsa:max@now", "Bank Balance", 2030)

    def test_sweep(self):
        self.assert_higher("married_homeowners", "sweep:john:6@now", "Brokerage Balance", 2030)
        self.assert_lower("married_homeowners", "sweep:john:6@now", "Bank Balance", 2030)
        # John turns 50 in 2031: no sweep before.
        self.assert_same("married_homeowners", "sweep:john:6@age50", "Brokerage Balance", 2030)
        self.assert_higher("married_homeowners", "sweep:john:6@age50", "Brokerage Balance", 2031)

    def test_alloc(self):
        # On the fixed economy bonds return less than stocks: a 40/60 mix grows the brokerage less.
        self.assert_lower("married_homeowners", "alloc:jane:40@now", "Brokerage Balance", 2035)

    def test_extra(self):
        self.assert_lower("married_homeowners", "extra:john.home:500@now", "Mortgage Principal", 2030)
        self.assert_lower("married_homeowners", "extra:john.home:500@now", "Interest Paid", 2030)
        self.assert_lower("single_renter", "extra:sam.student:250@now", "Debt", 2028)

    def test_prepay(self):
        self.assert_lower("married_homeowners", "prepay:john.home:100@now", "Mortgage Principal", 2026)
        self.assert_lower("married_homeowners", "prepay:john.home:100@now", "Bank Balance", 2026)
        self.assert_same("married_homeowners", "prepay:john.home:100@y2030", "Mortgage Principal", 2029)
        self.assert_lower("married_homeowners", "prepay:john.home:100@y2030", "Mortgage Principal", 2030)

    def test_retire(self):
        # John turns 55 in June 2036 and was to retire at 60 (2041).
        self.assert_same("married_homeowners", "retire:john@age55", "Income", 2035)
        self.assert_lower("married_homeowners", "retire:john@age55", "Income", 2037)
        self.assert_higher("married_homeowners", "retire:john@age65", "Income", 2042)

    def test_claim(self):
        # A later claim delays the benefit (John turns 67 in 2048) and then pays more (from 70, in 2051).
        self.assert_lower("married_homeowners", "claim:john@age70", "SS Income", 2049)
        self.assert_higher("married_homeowners", "claim:john@age70", "SS Income", 2052)
        self.assert_higher("married_homeowners", "claim:john@y2046", "SS Income", 2046)
        # Lee was to delay to 70; claiming now pays from now, and less later.
        self.assert_higher("retiree_couple", "claim:lee@now", "SS Income", 2026)
        self.assert_lower("retiree_couple", "claim:lee@now", "SS Income", 2030)

    def test_roth(self):
        self.assert_higher("retiree_couple", "roth:pat:22,5@now", "Roth IRA Balance", 2030)
        self.assert_lower("retiree_couple", "roth:pat:22,5@now", "Traditional IRA Balance", 2030)
        self.assert_higher("retiree_couple", "roth:pat:22,5@now", "Taxes", 2026)
        # In-plan conversions from John's 401(k) from 60 (2041): taxed then, the 401(k) total unchanged.
        self.assert_same("married_homeowners", "roth:john:12,5@age60", "Taxes", 2040)
        self.assert_higher("married_homeowners", "roth:john:12,5@age60", "Taxes", 2041)

    def test_order(self):
        self.assert_higher("retiree_couple", "order:hh:pretax@now", "Pre-tax Withdrawals", 2027)
        self.assert_higher("retiree_couple", "order:hh:pretax@now", "Brokerage Balance", 2030)
        self.assert_lower("retiree_couple", "order:hh:roth@now", "Roth IRA Balance", 2030)

    def test_spend(self):
        self.assert_lower("married_homeowners", "spend:hh:-10@now", "Spending", 2026)
        self.assert_same("married_homeowners", "spend:hh:5@age50", "Spending", 2030)
        self.assert_higher("married_homeowners", "spend:hh:5@age50", "Spending", 2031)


if __name__ == "__main__":
    unittest.main()
