# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the PPO trainer: the training environment's households, the observation normaliser, behaviour cloning,
and a tiny run on the decision environment that saves, reloads and reproduces its deterministic actions."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from life_model_gym.baselines.policies import ThresholdPolicy
from life_model_gym.envs.episodes import reserved_seeds
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
from life_model_gym.envs.spec_env import SimulationCache
from life_model_gym.eval.policy_eval import load_policy
from life_model_gym.households.splits import split_household_seeds, split_of_seed
from life_model_gym.train.known_optimum import ConsumeSaveEnv, ConsumeSaveProblem, solve
from life_model_gym.train.train_policy import (
    NeuralPolicyError,
    ObsNormalizer,
    TrainConfig,
    _make_spec_env,
    _validate_on,
    load_neural_policy,
    train,
    train_ppo,
)
from life_model_gym.train.tune_rules import save_rule_policy

TINY = {
    "total_steps": 64,
    "eval_every": 64,
    "n_steps": 32,
    "batch_size": 32,
    "n_epochs": 1,
    "train_households": 1,
    "futures_per_household": 1,
    "val_households": 1,
    "val_futures": 1,
    "reference_trials": 2,
    "allow_small": True,
}


class TestConfigAndEnvironment(unittest.TestCase):
    def test_minimum_validation_size(self):
        with self.assertRaises(ValueError):
            TrainConfig(val_households=49, val_futures=8)
        with self.assertRaises(ValueError):
            TrainConfig(val_households=50, val_futures=3)
        TrainConfig(val_households=50, val_futures=4)
        with self.assertRaises(ValueError):
            TrainConfig(reward="absolute")

    def test_training_environments_draw_their_own_training_households(self):
        config = TrainConfig(envs=3, train_households=9, allow_small=True)
        households = split_household_seeds("train", 77, 9)
        reserved = sorted(reserved_seeds())
        futures = {h: [1000 + i, 2000 + i] for i, h in enumerate(households)}
        seen = []
        for rank in range(3):
            env = _make_spec_env(config, households, futures, reserved, SimulationCache(), rank)
            self.assertEqual(env.households, households[rank::3])
            draws = [env.draw() for _ in range(40)]
            seen.append({d["household_seed"] for d in draws})
            for d in draws:
                self.assertEqual(split_of_seed(d["household_seed"]), "train")
                self.assertIn(d["trial_seed"], futures[d["household_seed"]])
                self.assertEqual(d["profile"], "balanced")
            self.assertEqual(env.env.config.split, "train")
        self.assertFalse(seen[0] & seen[1] or seen[1] & seen[2] or seen[0] & seen[2])
        fresh = _make_spec_env(config, households, None, reserved, SimulationCache(), 0)
        trials = {fresh.draw()["trial_seed"] for _ in range(20)}
        self.assertEqual(len(trials), 20)
        self.assertFalse(trials & set(reserved))


class TestNormalizerAndCloning(unittest.TestCase):
    def test_normalizer_matches_vec_normalize(self):
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

        vec = VecNormalize(DummyVecEnv([lambda: ConsumeSaveEnv()]), norm_reward=False)
        obs = np.random.default_rng(0).random((50, 4)).astype(np.float32)
        vec.obs_rms.update(obs)
        normalizer = ObsNormalizer.from_vec_normalize(vec)
        np.testing.assert_array_equal(normalizer(obs), vec.normalize_obs(obs))
        again = ObsNormalizer.from_dict(json.loads(json.dumps(normalizer.to_dict())))
        np.testing.assert_array_equal(again(obs), normalizer(obs))
        vec.close()

    def test_behaviour_cloning_fits_the_demonstrated_policy(self):
        problem = ConsumeSaveProblem()
        table = solve(problem).policy
        env = ConsumeSaveEnv(problem)
        observations, actions, returns = [], [], []
        for i in range(300):
            obs, _ = env.reset(seed=i)
            rewards, done = [], False
            while not done:
                action = [table[env.t, env.index]]
                observations.append(obs)
                actions.append(action)
                obs, reward, done, _, _ = env.step(action)
                rewards.append(reward)
            returns.extend(np.cumsum(rewards[::-1])[::-1])
        demonstrations = {
            "observations": np.array(observations),
            "actions": np.array(actions),
            "returns": np.array(returns, dtype=np.float32),
        }
        config = TrainConfig(total_steps=1, eval_every=1, n_steps=32, batch_size=32, n_epochs=1, bc_epochs=30,
                             allow_small=True)  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            result = train_ppo(
                lambda i: ConsumeSaveEnv(problem),
                lambda policy: {"mean": 0.0, "se": 0.0, "values": [0.0]},
                config,
                Path(tmp),
                demonstrations=demonstrations,
            )
            self.assertTrue((Path(tmp) / "model.zip").is_file())
        self.assertGreater(result["behaviour_cloning"]["agreement"], 0.9)
        self.assertEqual(result["curve"][0]["steps"], 0)


class TestTinyRun(unittest.TestCase):
    def test_builds_steps_saves_reloads_and_reproduces(self):
        with tempfile.TemporaryDirectory() as tmp:
            rules = save_rule_policy(Path(tmp) / "rules.json", ThresholdPolicy.default_params(), {"name": "rules"})
            config = TrainConfig(seed=3, levers="spend_alloc", warm_start=str(rules), bc_episodes=1, bc_epochs=2,
                                 **TINY)  # fmt: skip
            result = train(config, name="tiny", checkpoints=Path(tmp) / "ppo", reports=Path(tmp) / "reports")
            directory = result["directory"]
            manifest = result["manifest"]
            self.assertEqual(set(manifest["files"]), {"model.zip", "obs_norm.json"})
            self.assertGreaterEqual(manifest["steps"], 64)
            self.assertEqual(manifest["curve"][0]["steps"], 0)
            self.assertTrue(all(split_of_seed(h) == "train" for h in manifest["train_households"]))
            self.assertTrue(all(split_of_seed(h) == "validation" for h in manifest["validation_households"]))
            self.assertIsNotNone(manifest["warm_start"])
            self.assertTrue((Path(tmp) / "reports" / "tiny.txt").is_file())

            policy, loaded = load_neural_policy(directory)
            self.assertEqual(loaded["config"]["levers"], "spend_alloc")
            env = SampledEnv(
                SampledConfig(levers="spend_alloc", split="validation", reference_trials=2),
                cache=SimulationCache(reference_trials=2),
            )
            scored = _validate_on(env, result["validation"])(policy)
            self.assertEqual(scored["mean"], manifest["best"]["mean"])  # the same deterministic actions
            obs = np.random.default_rng(1).random((20, env.observation_space.shape[0])).astype(np.float32)
            np.testing.assert_array_equal(
                policy.act_batch(obs), load_neural_policy(directory / "model.zip")[0].act_batch(obs)
            )
            self.assertEqual(load_policy(str(directory)).levers, "spend_alloc")

            with self.assertRaises(FileExistsError):
                train(config, name="tiny", checkpoints=Path(tmp) / "ppo", reports=Path(tmp) / "reports")
            norm = directory / "obs_norm.json"
            norm.write_text(norm.read_text().replace("[", "[1.5, ", 1))
            with self.assertRaises(NeuralPolicyError):
                load_neural_policy(directory)


if __name__ == "__main__":
    unittest.main()
