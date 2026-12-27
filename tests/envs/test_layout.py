# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""One description of a policy's environment for every part of a run, and advantages measured in simulated time."""

import json
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th

from life_model_gym.envs.layout import LayoutMismatch, check_layout, layout, policy_env_config
from life_model_gym.eval.policy_eval import evaluate_policies, load_policy
from life_model_gym.train.known_optimum import (
    ConsumeSaveProblem,
    EditLoopEnv,
    _play_edit_loop,
    draw_episodes,
    simulate,
    solve,
)
from life_model_gym.train.masked_ppo import SimulatedTimeBuffer
from life_model_gym.train.train_policy import NeuralPolicyError, TrainConfig, load_neural_policy, train
from tests.train.test_train_policy import TINY


class Description(unittest.TestCase):
    def test_the_layout_is_the_environments(self):
        from life_model_gym.envs.sampled_env import SampledEnv

        for catalogue, actions in (("none", 33), ("builtin", None), ("registry", 232)):
            config = policy_env_config(cadence="month", catalogue=catalogue)
            env, named = SampledEnv(config), layout(config)
            self.assertEqual(len(named["feature_names"]), env.observation_space.shape[0])
            self.assertEqual(1 + len(named["edits"]), env.action_space.n)
            self.assertEqual(named["edits"], list(env.edits))
            if actions:
                self.assertEqual(env.action_space.n, actions)
        self.assertGreater(len(layout(policy_env_config(cadence="month", catalogue="registry"))["feature_names"]), 150)

    def test_a_refused_family_has_no_action(self):
        full = layout(policy_env_config(cadence="month", catalogue="registry"))["edits"]
        some = layout(policy_env_config(cadence="month", catalogue="registry", refuse=("sell", "retire")))["edits"]
        self.assertEqual({e.split(":")[0] for e in full} - {e.split(":")[0] for e in some}, {"sell", "retire"})

    def test_a_catalogue_is_monthly(self):
        with self.assertRaises(ValueError):
            policy_env_config(cadence="year", catalogue="registry")
        with self.assertRaises(ValueError):
            TrainConfig(catalogue="registry", allow_small=True)

    def test_a_layout_that_moved_is_named(self):
        config = policy_env_config(cadence="month", catalogue="registry")
        saved = layout(config)
        check_layout(saved, config, "x")
        saved["feature_names"][3] = "something_else"
        with self.assertRaisesRegex(LayoutMismatch, "observation features.*entry 3 was something_else"):
            check_layout(saved, config, "x")

    def test_a_yearly_policy_made_for_other_values_is_refused(self):
        # The slots' names say nothing of how many spending levels there were.
        config = policy_env_config()
        saved = layout(config)
        check_layout(saved, config, "x")
        fewer = dict(saved, values=[v for v in saved["values"] if v != "spend=+100"])
        for old in (fewer, {k: v for k, v in saved.items() if k != "values"}):
            with self.assertRaisesRegex(LayoutMismatch, "action values"):
                check_layout(old, config, "x")


class TinyRun(unittest.TestCase):
    def test_a_catalogue_model_trains_validates_and_plays_on_the_same_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = TrainConfig(seed=5, cadence="month", catalogue="registry", **TINY)
            result = train(config, name="tiny", checkpoints=Path(tmp) / "ppo", reports=Path(tmp) / "reports")
            directory, manifest = result["directory"], result["manifest"]
            self.assertEqual(len(manifest["edits"]), 231)
            self.assertIn("refi:0_rate_gap", manifest["feature_names"])
            loaded = load_policy(str(directory), "month")
            self.assertEqual(loaded.catalogue, "registry")
            report = evaluate_policies([str(directory)], split="validation", households=1, trials_per_household=1, cadence="month",
                                       reference_trials=2, workers=1)  # fmt: skip
            self.assertEqual(report["episodes"], 1)
            path = Path(directory) / "manifest.json"
            data = json.loads(path.read_text())
            data["config"]["catalogue"] = "none"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(NeuralPolicyError, "observation features"):
                load_neural_policy(directory, cadence="month")


def _buffer(actions, rewards, values, gae_lambda=0.95, gamma=1.0):
    n = len(actions)
    space = gym.spaces.Box(0, 1, (1,))
    buffer = SimulatedTimeBuffer(n, space, gym.spaces.Discrete(5), gae_lambda=gae_lambda, gamma=gamma, n_envs=1)
    buffer.reset()
    for i, (a, r, v) in enumerate(zip(actions, rewards, values)):
        buffer.add(np.zeros((1, 1)), np.array([[a]]), np.array([r]), np.array([float(i == 0)]), th.tensor([v]),
                   th.tensor([0.0]))  # fmt: skip
    buffer.compute_returns_and_advantage(th.tensor([0.0]), np.array([1.0]))
    return buffer.advantages[:, 0]


class SimulatedTime(unittest.TestCase):
    def test_edits_do_not_push_the_reward_away(self):
        # A reward one year on: the same credit for the first decision with no edit and with three.
        year = [0] * 12
        plain = _buffer(year, [0.0] * 11 + [1.0], [0.0] * 12)
        edited = _buffer([1, 2, 3, *year], [0.0] * 14 + [1.0], [0.0] * 15)
        self.assertAlmostEqual(float(plain[0]), 0.95 ** (11 / 12), places=5)
        self.assertAlmostEqual(float(edited[0]), float(plain[0]), places=5)

    def test_twelve_months_decay_as_one_year(self):
        advantage = _buffer([0] * 25, [0.0] * 24 + [1.0], [0.0] * 25, gamma=0.9)
        self.assertAlmostEqual(float(advantage[0]), (0.95 * 0.9) ** 2, places=5)

    def test_at_lambda_one_it_is_the_monte_carlo_advantage(self):
        rewards, values = [0.0, 1.0, 0.0, 2.0], [0.5, 0.1, 0.2, 0.3]
        advantage = _buffer([3, 0, 1, 0], rewards, values, gae_lambda=1.0)
        np.testing.assert_allclose(advantage, [3 - 0.5, 3 - 0.1, 2 - 0.2, 2 - 0.3], rtol=1e-5)


class EditLoop(unittest.TestCase):
    def test_the_optimal_table_earns_the_optimum_through_the_edit_loop(self):
        problem = ConsumeSaveProblem()
        table = solve(problem).policy
        episodes = draw_episodes(problem, 60, 3)
        grid = len(problem.grid) - 1

        def act(obs):
            # year from the elapsed share, wealth from the funding share; edit in the first month, then advance
            out = []
            for row in obs:
                funding = np.expm1(row[1] * np.log1p(1000.0))
                t, index = round(row[2] * problem.horizon), min(round(funding / problem.wealth_step), grid)
                wanted = 1 + int(table[min(t, problem.horizon - 1), index])
                out.append(wanted if row[-5:][wanted - 1] > 0.5 else 0)
            return np.array(out)

        np.testing.assert_allclose(
            _play_edit_loop(problem, 3, act, episodes), simulate(problem, table, episodes), rtol=1e-9
        )
        env = EditLoopEnv(problem, 3)
        self.assertEqual(env.observation_space.shape[0], env.reset(seed=0)[0].shape[0])


if __name__ == "__main__":
    unittest.main()
