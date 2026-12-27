# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the learners and tools on the monthly environment: the masked PPO policy and its normaliser, a tiny
monthly PPO run, the cadence a saved policy records and the refusal of another, a one-generation monthly tuning run,
and the monthly policy evaluation."""

import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from life_model_gym.baselines.policies import ThresholdPolicy
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
from life_model_gym.envs.spec_env import SimulationCache, edit_tokens
from life_model_gym.eval.policy_eval import evaluate_policies, load_policy
from life_model_gym.households.splits import split_of_seed
from life_model_gym.train.train_policy import (
    NeuralPolicyError,
    ObsNormalizer,
    TrainConfig,
    _validate_on,
    load_neural_policy,
    train,
)
from life_model_gym.train.tune_rules import RulePolicyError, TuneConfig, load_rule_policy, save_rule_policy, tune
from tests.train.test_train_policy import TINY

CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"


class TestMaskedPolicy(unittest.TestCase):
    def test_masked_actions_are_never_chosen(self):
        import gymnasium as gym
        import torch as th

        from life_model_gym.train.masked_ppo import MaskedEditPolicy

        n, features = 5, 3
        space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(features + n,), dtype=np.float32)
        policy = MaskedEditPolicy(space, gym.spaces.Discrete(n), lambda _: 1e-3, mask_size=n)
        rng = np.random.default_rng(0)
        masks = rng.random((64, n)) < 0.4
        masks[:, 0] = True
        obs = th.as_tensor(np.concatenate([rng.normal(size=(64, features)), masks], axis=1), dtype=th.float32)
        for _ in range(20):
            actions, _, log_prob = policy(obs)
            self.assertTrue(masks[np.arange(64), actions.numpy()].all())
            self.assertTrue(th.isfinite(log_prob).all())
        chosen = policy.get_distribution(obs).get_actions(deterministic=True).numpy()
        self.assertTrue(masks[np.arange(64), chosen].all())
        _, log_prob, entropy = policy.evaluate_actions(obs, th.zeros(64, dtype=th.long))
        self.assertTrue(th.isfinite(entropy).all() and th.isfinite(log_prob).all())
        illegal = np.argmin(masks, axis=1)
        rows = ~masks[np.arange(64), illegal]
        _, log_prob, _ = policy.evaluate_actions(obs, th.as_tensor(illegal))
        self.assertTrue((log_prob.detach().numpy()[rows] < -1e6).all())

    def test_the_mask_is_not_normalised(self):
        from stable_baselines3.common.vec_env import DummyVecEnv

        from life_model_gym.train.masked_ppo import MaskedObservation, tail_normalize

        def make():
            return MaskedObservation(
                SampledEnv(SampledConfig(cadence="month", levers="spend", households=3, reference_trials=2))
            )

        vec = tail_normalize(DummyVecEnv([make]), 6, norm_obs=True, norm_reward=False)
        observation = vec.reset()
        for _ in range(5):
            observation, *_ = vec.step(np.array([0]))
        self.assertTrue(set(np.unique(observation[0, -6:])) <= {0.0, 1.0})
        normalizer = ObsNormalizer.from_vec_normalize(vec)
        self.assertEqual(normalizer.raw_tail, 6)
        raw = vec.get_original_obs()
        np.testing.assert_allclose(normalizer(raw), vec.normalize_obs(raw), rtol=1e-6)
        self.assertEqual(ObsNormalizer.from_dict(normalizer.to_dict()).raw_tail, 6)
        self.assertNotIn("raw_tail", ObsNormalizer(np.zeros(2), np.ones(2), 1.0).to_dict())  # yearly files unchanged
        vec.close()


class TestCadenceOfSavedPolicies(unittest.TestCase):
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
        saved = CHECKPOINTS / "rules" / "cem_s0.json"
        if saved.is_file():  # a file written before the cadence existed is yearly
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # it was tuned with older code versions
                load_rule_policy(saved)
                with self.assertRaises(RulePolicyError):
                    load_rule_policy(saved, cadence="month")

    def test_a_yearly_run_resumes_as_before(self):
        identity = TuneConfig(allow_small=True).identity()
        self.assertNotIn("cadence", identity)
        self.assertEqual(TuneConfig(cadence="month", allow_small=True).identity()["cadence"], "month")
        with self.assertRaises(ValueError):
            TuneConfig(cadence="week", allow_small=True)
        with self.assertRaises(ValueError):
            TrainConfig(cadence="week", allow_small=True)

    def test_saved_neural_policies_are_yearly(self):
        saved = CHECKPOINTS / "ppo" / "ppo_s0"
        if not (saved / "manifest.json").is_file():
            self.skipTest("no saved PPO policy")
        policy, _ = load_neural_policy(saved)
        self.assertEqual(policy.cadence, "year")
        with self.assertRaises(NeuralPolicyError):
            load_neural_policy(saved, cadence="month")
        with self.assertRaises(NeuralPolicyError):
            load_policy(str(saved), "month")


class TestTinyMonthlyRuns(unittest.TestCase):
    def test_ppo_builds_steps_saves_reloads_and_reproduces(self):
        with tempfile.TemporaryDirectory() as tmp:
            rules = save_rule_policy(Path(tmp) / "rules.json", ThresholdPolicy.default_params(), {"cadence": "month"})
            config = TrainConfig(seed=4, levers="spend_alloc", cadence="month", warm_start=str(rules), bc_episodes=1,
                                 bc_epochs=2, **TINY)  # fmt: skip
            result = train(config, name="tiny", checkpoints=Path(tmp) / "ppo", reports=Path(tmp) / "reports")
            manifest = result["manifest"]
            self.assertEqual(manifest["config"]["cadence"], "month")
            self.assertEqual(manifest["edits"], list(edit_tokens("spend_alloc")))
            self.assertGreater(manifest["warm_start"]["samples"], 100)
            policy, _ = load_neural_policy(result["directory"], cadence="month")
            self.assertEqual(policy.normalizer.raw_tail, 1 + len(manifest["edits"]))
            env = SampledEnv(
                SampledConfig(levers="spend_alloc", split="validation", reference_trials=2, cadence="month"),
                cache=SimulationCache(reference_trials=2),
            )
            scored = _validate_on(env, result["validation"])(policy)
            self.assertEqual(scored["mean"], manifest["best"]["mean"])
            with self.assertRaises(NeuralPolicyError):
                load_neural_policy(result["directory"])
            self.assertEqual(load_policy(str(result["directory"]), "month").levers, "spend_alloc")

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
