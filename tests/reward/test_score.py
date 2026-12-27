# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""One plan, one score: the same number the environment pays, and a reason instead of an exception for a bad plan."""

import unittest

import gymnasium
import numpy as np

import life_model_gym.envs  # noqa: F401 - registers the environment
from life_model_gym.actions.steps import is_working, people
from life_model_gym.baselines.policies import FixedRule, play_episode
from life_model_gym.envs.spec_env import EnvConfig, SimulationCache, SpecEnv
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.oracle.search import search_seeds
from life_model_gym.reward.score import REFERENCE_ROOT_SEED, PlanScorer, reference_seeds, score_plan
from life_model_gym.reward.trials import run_paired
from life_model_gym.train.wide_rule import default_params, make_rule, space

SPEC = draw_household("train", split_household_seeds("train", 0, 1)[0]).spec
RULE = "spend:hh:-10@if-fundlt15"
#: A wide rule's parameters: every lever but spending left alone, and one with three spending bands and a delay.
OFF = dict(zip(space().names, default_params()), alloc_on=0.0)
BANDS = {
    "t1": 8.0,
    "t2": 15.0,
    "t3": 15.0,
    "spend_below_t1": -20.0,
    "spend_t1_t2": 10.0,
    "spend_t2_t3": 20.0,
    "spend_above_t3": 20.0,
    "retire_below": 50.0,
}


class TestScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scorer = PlanScorer(SPEC, futures=2)

    def test_changing_nothing_scores_exactly_zero(self):
        score = self.scorer.score("base")
        self.assertEqual((score.gain, score.gains, score.shortfall_added, score.error), (0.0, (0.0, 0.0), 0.0, None))

    def test_a_plan_scores_what_the_environment_pays_for_it(self):
        score = self.scorer.score(RULE)
        env = SpecEnv(EnvConfig(), cache=SimulationCache())
        paid = [
            play_episode(env, FixedRule(RULE), {"spec": SPEC, "trial_seed": seed})[0].paired
            for seed in self.scorer.seeds
        ]
        self.assertNotEqual(score.gain, 0.0)
        np.testing.assert_allclose(score.gains, paid, rtol=0, atol=1e-12)

    def test_a_banded_plan_scores_what_the_environment_pays_the_tuned_kind_of_rule(self):
        spec = draw_household("train", split_household_seeds("train", 0, 3)[2]).spec
        (worker,) = (p["id"] for p in people(spec) if is_working(p))
        bands = ("spend:hh:-20@if-fundlt8", "spend:hh:10@if-fund8to15", "spend:hh:20@if-fundge15")
        plan = "+".join((*bands, f"retire:{worker}@if-fundlt50"))
        rule = make_rule([{**OFF, **BANDS}[name] for name in space().names])
        scorer = PlanScorer(spec, futures=2)
        score = scorer.score(plan)
        env = SpecEnv(EnvConfig(), cache=SimulationCache())
        paid = [play_episode(env, rule, {"spec": spec, "trial_seed": seed})[0].paired for seed in scorer.seeds]
        self.assertIsNone(score.error)
        np.testing.assert_allclose(score.gains, paid, rtol=0, atol=1e-12)
        records = run_paired(spec, [plan], scorer.seeds)[plan]
        for token in plan.split("+"):  # every band, and the delay, was in use
            self.assertTrue(any(record.rule_years(token) for record in records), token)

    def test_a_bad_plan_comes_back_with_the_reason(self):
        for plan in ("", "raise my pay", "sweep:adult1:3", "ira:nobody:roth@now", "spend:hh:-10@now+spend:hh:-20@now"):
            with self.subTest(plan=plan):
                score = self.scorer.score(plan)
                self.assertIsNone(score.gain)
                self.assertTrue(score.error)

    def test_a_bad_household_is_an_error(self):
        with self.assertRaises(ValueError):
            score_plan({"people": []}, "base")

    def test_no_future_is_one_the_reference_is_measured_on(self):
        self.assertFalse(
            set(PlanScorer(SPEC, futures=16, root_seed=REFERENCE_ROOT_SEED).seeds) & set(reference_seeds())
        )

    def test_the_reference_is_the_one_the_search_would_measure(self):
        self.assertEqual(reference_seeds(), search_seeds(REFERENCE_ROOT_SEED).screening[:16])


class TestRegistration(unittest.TestCase):
    def test_the_environment_is_made_by_name(self):
        env = gymnasium.make("LifeModelGym/Household-v0", households=1, reference_trials=1)
        observation, _ = env.reset(seed=0)
        self.assertTrue(env.observation_space.contains(observation))
        _, reward, *_ = env.step(np.zeros(env.action_space.shape, dtype=np.int64))
        self.assertEqual(reward, 0.0)


if __name__ == "__main__":
    unittest.main()
