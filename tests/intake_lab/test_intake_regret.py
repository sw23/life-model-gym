# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Intake mistakes scored by what they cost on the true household."""

import copy
import unittest

from life_model_gym.guards import network_disabled
from life_model_gym.intake_lab.harness import evaluation_cases
from life_model_gym.intake_lab.regret import plan_regret, rebuilt_specs, regret_summary
from life_model_gym.reward.objective import get_profile
from tests.oracle.test_search import MATCH_UNUSED

SHORT = copy.deepcopy(MATCH_UNUSED)
SHORT["meta"]["end_year"] = 2032
MATCH = "k401:alex_401k:6,pre@now"


class Regret(unittest.TestCase):
    def test_a_missed_match_costs_and_the_same_plan_does_not(self):
        plans = {"true": MATCH, "form": MATCH, "stated": "base", "draft": "k401:not_there:6,pre@now"}
        out = plan_regret(SHORT, plans, get_profile("balanced"), range(8))
        self.assertEqual(out["form"]["regret"], 0)
        self.assertGreater(out["true"]["gain"], 0)
        self.assertAlmostEqual(out["stated"]["regret"], out["true"]["gain"])
        self.assertGreater(out["stated"]["low"], 0)
        self.assertFalse(out["draft"]["applies"])
        self.assertIn("not_there", out["draft"]["why"])
        with self.assertRaises(ValueError):
            plan_regret(SHORT, {"form": MATCH}, get_profile("balanced"), range(2))

    def test_the_summary_tells_a_free_mismatch_from_a_dear_one(self):
        def arm(step, regret, low, status="on_track"):
            return {"status": status, "next_step": step, "applies": True, "regret": regret, "low": low, "high": 1.0}

        true = arm("a", 0.0, 0.0)
        rows = [
            {"arms": {"true": true, "form": arm("a", 0.0, 0.0), "draft": arm("b", 0.01, -0.02)}},
            {"arms": {"true": true, "form": arm("a", 0.0, 0.0), "draft": arm("b", 0.9, 0.4, "at_risk")}},
            {"arms": {"true": true, "form": {**true, "applies": False}, "draft": None}},
        ]
        s = regret_summary(rows)
        self.assertEqual((s["draft"]["households"], s["draft"]["same_next_step"], s["draft"]["same_status"]), (2, 0, 1))
        self.assertEqual((s["draft"]["clearly_worse"], s["draft"]["other_step_no_cost"]), (1, 1))
        self.assertEqual((s["form"]["same_next_step"], s["form"]["does_not_apply"]), (3, 1))
        self.assertAlmostEqual(s["draft"]["worst_regret"], 0.9)

    def test_the_arms_differ_only_by_what_each_adds(self):
        case = evaluation_cases("validation", 0, 3)[2]
        with network_disabled():
            specs = rebuilt_specs(case, None)
        self.assertEqual(set(specs), {"true", "form", "stated"})
        for spec in specs.values():
            self.assertEqual(len(spec["people"]), len(specs["true"]["people"]))
        self.assertNotEqual(specs["stated"], specs["form"])


if __name__ == "__main__":
    unittest.main()
