# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The search's protection against chance findings, on candidates known to do nothing.

Every candidate here compiles to the household as written (a test hook), and its trials run on other seeds than
the plan it is compared with, so its true gain is exactly zero while its measured gain has the full trial-to-trial
noise of the household. A step proven among them is a false positive. The same hook makes every remedy do nothing,
so a remedy reported sufficient is a false positive too; headroom is checked against fresh trials.
"""

import copy
import unittest

import pytest

from life_model_gym.actions.steps import Step, Timing
from life_model_gym.oracle.search import SearchBudget, search_household
from life_model_gym.reward.trials import run_paired, trial_seeds
from tests.oracle.test_search import ACCEPTED, null_hooks

#: A retiree with investments, a stochastic economy and stochastic mortality: outcomes vary with the economy and
#: the death timing.
NOISY = {
    "spec_version": 1,
    "meta": {
        "name": "Synthetic",
        "start_year": 2026,
        "end_year": 2050,
        "default_state": "TX",
        "accepted_warnings": ACCEPTED,
    },
    "people": [
        {
            "id": "alex",
            "name": "Alex",
            "age": 68,
            "birth": "1958-01",
            "retirement_age": 65,
            "mortality": "stochastic",
            "spending": {"amount_annual": 45000},
            "accounts": [
                {"kind": "bank", "balance": 30000},
                {"kind": "brokerage", "balance": 500000},
                {"kind": "traditional_ira", "balance": 600000},
            ],
        }
    ],
}

#: Thirty distinct efficiency step tokens; the hook makes each one the household as written.
NULL_STEPS = [
    Step("extra", f"alex.car.{n}", (monthly,), Timing.now()).token()
    for n in range(8)
    for monthly in ("100", "250", "500", "1000")
][:30]


def with_spending(amount: float) -> dict:
    spec = copy.deepcopy(NOISY)
    spec["people"][0]["spending"]["amount_annual"] = amount
    return spec


#: Short in about 11% of trials: just outside the balanced profile's 10% tolerance.
NEAR_TOLERANCE = with_spending(65000)


@pytest.mark.slow
class TestFalsePositives(unittest.TestCase):
    def run_searches(self, root_seeds, *, assume_paired):
        hooks = null_hooks(NOISY)
        hooks = type(hooks)(compiler=hooks.compiler, seed_for=hooks.seed_for, assume_paired=assume_paired)
        budget = SearchBudget(max_trials=2000)
        counts = {"candidates": 0, "uncorrected": 0, "screened_in": 0, "proven": 0, "households_with_a_proof": 0}
        means: set[float] = set()
        spread = True
        for root in root_seeds:
            result = search_household(
                NOISY, candidates=NULL_STEPS, root_seed=root, budget=budget, workers=6, hooks=hooks
            )
            self.assertFalse(result.budget_exhausted)
            gains = [c.gains["balanced"] for c in result.candidates]
            counts["candidates"] += len(gains)
            means.update(g.evidence.mean for g in gains)
            spread = spread and all(g.evidence.high > g.evidence.low for g in gains)
            counts["uncorrected"] += sum(1 for g in gains if g.evidence.low > 0)
            counts["screened_in"] += sum(1 for g in gains if g.status == "screened_in")
            proven = len(result.profiles["balanced"].plan)
            counts["proven"] += proven
            counts["households_with_a_proof"] += bool(proven)
        counts["distinct_means"] = len(means)
        counts["all_spread"] = spread
        print(f"\nnull candidates (assume_paired={assume_paired}): {counts}")
        return counts

    def test_paired_null_candidates_are_not_proven(self):
        counts = self.run_searches(range(6), assume_paired=True)
        alpha = SearchBudget().alpha
        self.assertEqual(counts["candidates"], 6 * len(NULL_STEPS))
        self.assertLessEqual(counts["proven"] / counts["candidates"], alpha)
        self.assertLessEqual(counts["households_with_a_proof"] / 6, alpha + 0.2)  # a family-wise rate on 6 searches
        # The noise is real: every candidate's gain was measured with a spread, and the gains differ.
        self.assertTrue(counts["all_spread"])
        self.assertGreater(counts["distinct_means"], counts["candidates"] // 2)
        self.assertLessEqual(counts["uncorrected"] / counts["candidates"], 4 * alpha)

    def test_unpaired_null_candidates_are_not_proven(self):
        counts = self.run_searches(range(3), assume_paired=False)
        self.assertLessEqual(counts["proven"] / counts["candidates"], SearchBudget().alpha)


@pytest.mark.slow
class TestRemediesAndHeadroomUnderTheNull(unittest.TestCase):
    def test_a_do_nothing_remedy_is_not_reported_sufficient(self):
        hooks = null_hooks(NEAR_TOLERANCE)
        searched = sufficient = 0
        for root in range(12):
            result = search_household(
                NEAR_TOLERANCE, candidates=[], root_seed=root, workers=6, hooks=hooks, budget=SearchBudget()
            )
            remedies = result.profiles["balanced"].remedies
            if remedies is None:  # shown on track as written: nothing to remedy
                continue
            searched += 1
            sufficient += remedies.sufficient
        print(f"\ndo-nothing remedies: {sufficient} sufficient in {searched} searches that needed one")
        self.assertGreaterEqual(searched, 8)
        self.assertLessEqual(sufficient, 1)

    def test_headroom_holds_on_fresh_trials(self):
        spec = with_spending(45000)  # short in about 2.5% of trials as written, 14.5% with 50% more spending
        reports = []
        for root in range(6):
            result = search_household(spec, candidates=[], root_seed=root, workers=6, budget=SearchBudget())
            headroom = result.profiles["balanced"].headroom
            if headroom is None or not headroom.spending.value:
                reports.append((root, 0.0, None))
                continue
            value = int(headroom.spending.value)
            fresh = run_paired(spec, [f"spend:hh:{value}@now"], trial_seeds(1000 + root, 400), workers=6)
            records = next(iter(fresh.values()))
            reports.append((root, value, sum(1 for r in records if r.shortfall_years) / len(records)))
        print(f"\nheadroom (root, spending +%, fresh shortfall share on 400 trials): {reports}")
        tolerance = 0.10
        beyond = [r for r in reports if r[2] is not None and r[2] > tolerance + 0.025]
        self.assertLessEqual(len(beyond), 1)


if __name__ == "__main__":
    unittest.main()
