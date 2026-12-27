# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the environment's policies and their paired evaluation."""

import math
import unittest

import numpy as np

from life_model_gym.actions.rules import Observation
from life_model_gym.actions.steps import ConditionalStepUnsupported, ConflictingSteps
from life_model_gym.baselines.policies import (
    AsWritten,
    Constant,
    Episode,
    FixedRule,
    RandomPolicy,
    ThresholdPolicy,
    play_episode,
)
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
from life_model_gym.envs.spec_env import ALLOC_LEVELS, SLOT_NAMES, SPEND_LEVELS, SimulationCache
from life_model_gym.eval.evaluate import PolicyEvaluation, evaluate_policy
from life_model_gym.eval.policy_eval import fixed_policies
from life_model_gym.households.splits import split_household_seeds
from life_model_gym.reward.bootstrap import household_interval
from life_model_gym.reward.trials import trial_seeds
from tests.actions.test_rules import WORKER

FAST = {"reference_trials": 2}


def _info(funding=12.0, ages=(60.0,), drawdown=0.0, masks=None):
    """A hand-made ``info`` with every value legal unless ``masks`` says otherwise."""
    sizes = [5 if n.split(":")[0] in ("spend", "alloc") else 2 for n in SLOT_NAMES]
    flat = np.ones(sum(sizes), dtype=bool)
    if masks:
        start = 0
        for name, size in zip(SLOT_NAMES, sizes):
            if name in masks:
                flat[start : start + size] = masks[name]
            start += size
    return {
        "observation": Observation(2030, 1.0, 1.0, 1.0, drawdown, 1.0, funding),
        "slots": SLOT_NAMES,
        "action_mask": flat,
        "adults": tuple(f"p{k}" for k in range(len(ages))),
        "ages": tuple(ages),
    }


def _slot(action, name):
    return int(action[SLOT_NAMES.index(name)])


class TestThresholdPolicy(unittest.TestCase):
    def test_parameters_round_trip_within_bounds(self):
        low, high = ThresholdPolicy.bounds()
        default = ThresholdPolicy.default_params()
        self.assertEqual(len(low), len(ThresholdPolicy.PARAM_NAMES))
        self.assertTrue(np.all(low <= default) and np.all(default <= high))
        np.testing.assert_array_equal(ThresholdPolicy().to_params(), default)
        params = low + (high - low) * np.linspace(0.1, 0.9, len(low))
        np.testing.assert_allclose(ThresholdPolicy.from_params(params).to_params(), params)
        clipped = ThresholdPolicy.from_params(high + 10).to_params()
        np.testing.assert_array_equal(clipped, high)
        with self.assertRaises(ValueError):
            ThresholdPolicy.from_params(default[:-1])
        with self.assertRaises(ValueError):
            ThresholdPolicy.from_params(np.full(len(default), np.nan))

    def test_spending_bands(self):
        policy = ThresholdPolicy(
            t1=25, t2=10, t3=15, spend_below_t1=-20, spend_t1_t2=-6, spend_t2_t3=4, spend_above_t3=17
        )
        # Thresholds are sorted: 10, 15, 25. Levels round to the grid (-6 to -10, 4 to 0, 17 to 20).
        self.assertEqual(
            [policy.spend_pct(f) for f in (0, 9.99, 10, 14.9, 15, 24.9, 25, 1e9)], [-20, -20, -10, -10, 0, 0, 20, 20]
        )
        self.assertEqual(policy.spend_pct(math.inf), 20)

    def test_equity_by_age_and_funding(self):
        policy = ThresholdPolicy(equity_base=80, equity_age_slope=-10, equity_funding_slope=10)
        self.assertEqual(policy.equity_pct(60, 20), 80)
        self.assertEqual(policy.equity_pct(80, 20), 60)
        self.assertEqual(policy.equity_pct(100, 20), 40)  # 40 is the floor of the grid
        self.assertEqual(policy.equity_pct(40, 20 * math.e), 100)
        self.assertEqual(policy.equity_pct(60, 0.0), 40)  # funding floored at half a year: 80 + 10 ln(1/40) = 43

    def test_actions(self):
        policy = ThresholdPolicy()
        action = policy.act(None, _info(funding=5.0, ages=(70.0, 50.0)))
        self.assertEqual(SPEND_LEVELS[_slot(action, "spend")], -10)
        self.assertEqual(ALLOC_LEVELS[_slot(action, "alloc:0")], policy.equity_pct(70.0, 5.0))
        self.assertEqual(ALLOC_LEVELS[_slot(action, "alloc:1")], policy.equity_pct(50.0, 5.0))
        off = ThresholdPolicy(alloc_on=0.0).act(None, _info(funding=30.0))
        self.assertEqual(SPEND_LEVELS[_slot(off, "spend")], 10)
        self.assertEqual(_slot(off, "alloc:0"), 0)
        masked = policy.act(None, _info(funding=5.0, masks={"spend": [True, False, False, False, False]}))
        self.assertEqual(_slot(masked, "spend"), 0)
        dead = policy.act(None, _info(ages=(None, 50.0)))
        self.assertEqual(_slot(dead, "alloc:0"), 0)


class TestFixedRule(unittest.TestCase):
    def test_tokens(self):
        rule = FixedRule("spend:hh:-10@if-fundlt15")
        self.assertEqual(SPEND_LEVELS[_slot(rule.act(None, _info(funding=12)), "spend")], -10)
        self.assertEqual(_slot(rule.act(None, _info(funding=15)), "spend"), 0)
        both = FixedRule(["alloc:p1:60@if-ddge15", "claim:p0@if-ddge15"])
        action = both.act(None, _info(ages=(63.0, 61.0), drawdown=20))
        self.assertEqual(ALLOC_LEVELS[_slot(action, "alloc:1")], 60)
        self.assertEqual(_slot(action, "claim:0"), 1)
        masked = both.act(None, _info(ages=(63.0, 61.0), drawdown=20, masks={"claim:0": [True, False]}))
        self.assertEqual(_slot(masked, "claim:0"), 0)
        self.assertEqual(both.name, "alloc:p1:60@if-ddge15+claim:p0@if-ddge15")

    def test_bands(self):
        rule = FixedRule("spend:hh:-20@if-fundlt8+spend:hh:10@if-fund8to15+spend:hh:20@if-fundge15")
        levels = [SPEND_LEVELS[_slot(rule.act(None, _info(funding=f)), "spend")] for f in (5, 8, 14.9, 15)]
        self.assertEqual(levels, [-20, 10, 10, 20])

    def test_refusals(self):
        with self.assertRaises(ConditionalStepUnsupported):
            FixedRule("spend:hh:-10@now")
        with self.assertRaises(ConditionalStepUnsupported):
            FixedRule("k401:alex_401k:6,pre@if-ddge15")
        with self.assertRaises(ValueError):
            FixedRule("spend:hh:-5@if-fundlt15")  # not on the environment's grid
        with self.assertRaises(ConflictingSteps):
            FixedRule(["spend:hh:-10@if-fundlt15", "spend:hh:10@if-fundge10"])
        with self.assertRaises(ValueError):
            FixedRule("claim:nobody@if-ddge15").act(None, _info())
        spend_only = dict(_info(), slots=("spend",), action_mask=np.ones(5, dtype=bool))
        with self.assertRaises(ValueError):
            FixedRule("alloc:p0:40@if-ddge15").act(None, spend_only)


class TestOtherPolicies(unittest.TestCase):
    def test_constant_and_as_written(self):
        action = Constant(spend=-10, equity=60).act(None, _info(ages=(60.0, 55.0)))
        self.assertEqual(SPEND_LEVELS[_slot(action, "spend")], -10)
        self.assertEqual({ALLOC_LEVELS[_slot(action, f"alloc:{k}")] for k in range(2)}, {60})
        self.assertEqual(Constant(spend=10).name, "constant_spend+10")
        self.assertFalse(AsWritten().act(None, _info()).any())
        with self.assertRaises(ValueError):
            Constant(equity=50)

    def test_random_policy_is_legal_and_reproducible(self):
        masks = {"claim:0": [True, False], "alloc:1": [True, False, False, False, False]}
        policy, again = RandomPolicy(seed=3), RandomPolicy(seed=3)
        draws = [policy.act(None, _info(masks=masks)) for _ in range(50)]
        self.assertTrue(all(np.array_equal(x, again.act(None, _info(masks=masks))) for x in draws))
        self.assertTrue(all(_slot(x, "claim:0") == 0 and _slot(x, "alloc:1") == 0 for x in draws))
        self.assertEqual({_slot(x, "spend") for x in draws}, set(range(5)))

    def test_policies_play_legally_in_the_environment(self):
        env = SampledEnv(SampledConfig(**FAST))
        for policy in (*fixed_policies().values(), RandomPolicy(seed=2)):
            observation, info = env.reset(options={"spec": WORKER, "trial_seed": 21})
            while True:
                observation, _, terminated, _, info = env.step(policy.act(observation, info))
                self.assertEqual(info["illegal_slots"], [], policy.name)
                if terminated:
                    break
        constant = play_episode(env, Constant(spend=-10), {"spec": WORKER, "trial_seed": 21})[1]
        self.assertEqual(len(constant["lever_years"]["spend:hh:-10"]), constant["years"])


class TestEvaluation(unittest.TestCase):
    def test_household_interval(self):
        values = [("a", 1.0), ("a", 3.0), ("b", 5.0), ("c", 0.0), ("c", 2.0), ("c", 4.0)]
        out = household_interval(values, bootstrap=500, seed=1)
        self.assertEqual(out["mean"], round(15.0 / 6, 4))
        self.assertEqual((out["n"], out["households"]), (6, 3))
        self.assertLessEqual(out["lo"], out["mean"])
        self.assertGreaterEqual(out["hi"], out["mean"])
        self.assertEqual(household_interval(values, bootstrap=500, seed=1), out)

    def test_summary_arithmetic(self):
        def episode(household, paired):
            return Episode(household, None, 0, "balanced", paired, 0.0, paired, 10, 0, 0.0, paired, 0.0)

        evaluation = PolicyEvaluation(
            "x", (episode("a", 1.0), episode("a", 3.0), episode("b", -1.0), episode("b", 1.0))
        )
        summary = evaluation.summary(bootstrap=200)
        self.assertEqual(summary["mean"], 1.0)
        self.assertAlmostEqual(summary["se_episode"], np.std([1, 3, -1, 1], ddof=1) / 2, places=12)
        self.assertAlmostEqual(summary["se_household"], np.std([2.0, 0.0], ddof=1) / math.sqrt(2), places=12)
        self.assertAlmostEqual(summary["z_household"], 1.0 / summary["se_household"], places=12)
        self.assertEqual((summary["episodes"], summary["households"]), (4, 2))

    def test_evaluate_policy_on_common_random_numbers(self):
        cache = SimulationCache(**FAST)
        env = SampledEnv(SampledConfig(**FAST), cache=cache)
        household = split_household_seeds("train", 4, 1)[0]
        seeds = trial_seeds(13, 2)
        base = evaluate_policy(AsWritten(), [household, WORKER], seeds, env=env)
        self.assertEqual([e.paired for e in base.episodes], [0.0] * 4)
        self.assertEqual(base.summary(bootstrap=100)["mean"], 0.0)
        cut = evaluate_policy(Constant(spend=-10), [household, WORKER], seeds, env=env)
        self.assertEqual(
            [(e.household, e.trial_seed) for e in cut.episodes], [(e.household, e.trial_seed) for e in base.episodes]
        )
        self.assertEqual([e.reference_utility for e in cut.episodes], [e.utility for e in base.episodes])
        for e in cut.episodes:
            self.assertEqual(e.paired, e.utility - e.reference_utility)
        self.assertEqual(cut.episodes[0].household_seed, household)
        self.assertIsNone(cut.episodes[2].household_seed)


if __name__ == "__main__":
    unittest.main()
