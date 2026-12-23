# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the rules on the monthly environment: the cadence a saved rule records and the refusal of another, a
one-generation monthly tuning run and the monthly policy evaluation."""

import tempfile
import unittest
from pathlib import Path

from life_model_gym.baselines.policies import ThresholdPolicy
from life_model_gym.eval.policy_eval import evaluate_policies, load_policy
from life_model_gym.households.splits import split_of_seed
from life_model_gym.train.tune_rules import RulePolicyError, TuneConfig, load_rule_policy, save_rule_policy, tune


class TestCadenceOfSavedRules(unittest.TestCase):
    def test_rule_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            monthly = save_rule_policy(Path(tmp) / "m.json", ThresholdPolicy.default_params(), {"cadence": "month"})
            load_rule_policy(monthly, cadence="month")
            with self.assertRaises(RulePolicyError):
                load_rule_policy(monthly)
            yearly = save_rule_policy(Path(tmp) / "y.json", ThresholdPolicy.default_params(), {"name": "y"})
            load_rule_policy(yearly)
            with self.assertRaises(RulePolicyError):
                load_rule_policy(yearly, cadence="month")

    def test_a_yearly_run_resumes_as_before(self):
        identity = TuneConfig(allow_small=True).identity()
        self.assertNotIn("cadence", identity)
        self.assertEqual(TuneConfig(cadence="month", allow_small=True).identity()["cadence"], "month")
        with self.assertRaises(ValueError):
            TuneConfig(cadence="week", allow_small=True)


class TestTinyMonthlyRun(unittest.TestCase):
    def test_tune_writes_a_monthly_rule(self):
        config = TuneConfig(seed=1, generations=1, candidates=2, households=1, futures=1, train_pool=3,
                            val_households=1, val_futures=1, workers=1, reference_trials=2, cadence="month",
                            allow_small=True)  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            result = tune(config, name="tiny", checkpoints=Path(tmp) / "c", reports=Path(tmp) / "r")
            _, data = load_rule_policy(result["policy_path"], cadence="month")
            self.assertEqual(data["cadence"], "month")
            self.assertTrue(all(split_of_seed(h) == "train" for h in data["train_households"]))
            self.assertIn("monthly decisions", result["report"])
            with self.assertRaises(RulePolicyError):
                load_rule_policy(result["policy_path"])


class TestTools(unittest.TestCase):
    def test_policy_eval_monthly(self):
        report = evaluate_policies(
            ["threshold_default", "yearly:threshold_default", "as_written"],
            split="validation",
            households=2,
            trials_per_household=1,
            reference_trials=2,
            cadence="month",
        )
        self.assertEqual(report["cadence"], "month")
        self.assertEqual(report["policies"]["as_written"]["mean"], 0.0)
        yearly = evaluate_policies(
            ["threshold_default"], split="validation", households=2, trials_per_household=1, reference_trials=2
        )
        self.assertNotIn("cadence", yearly)
        self.assertEqual(
            report["policies"]["yearly:threshold_default"]["mean"], yearly["policies"]["threshold_default"]["mean"]
        )
        with self.assertRaises(ValueError):
            load_policy("yearly:threshold_default")


if __name__ == "__main__":
    unittest.main()
