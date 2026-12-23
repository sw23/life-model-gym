# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the known-optimum problem: the backward-induction solver against closed forms, exact policy evaluation
against Monte Carlo and the environment, the gap-share arithmetic, and (slow) the learners on it."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from life_model_gym.train.known_optimum import (
    LEVELS,
    ConsumeSaveEnv,
    ConsumeSaveProblem,
    Episodes,
    _mc_gap,
    cem_check,
    draw_episodes,
    expected_value,
    gap_share,
    observation,
    policy_values,
    ppo_check,
    simulate,
    solve,
    tabulate,
    threshold_table,
)

#: Linear utility, no bequest, no risk: every year at +20% (1.2 a year) is optimal while wealth lasts.
LINEAR = {
    "horizon": 5,
    "wealth_step": 0.25,
    "wealth_max": 20.0,
    "pension": 0.0,
    "returns": (0.0,),
    "probabilities": (1.0,),
    "risk_aversion": 0.0,
    "discount": 0.9,
    "bequest_weight": 0.0,
    "start_wealth": (10.0,),
}


class TestSolver(unittest.TestCase):
    def test_closed_form_without_mortality(self):
        problem = ConsumeSaveProblem(**LINEAR, mortality=0.0)
        solution = solve(problem)
        # u(c) = c - 1, so each year at 1.2 is worth 0.2: V = 0.2 * sum 0.9^t, t < 5; doing nothing is worth 0.
        self.assertAlmostEqual(solution.expected(problem), 0.2 * (1 - 0.9**5) / (1 - 0.9), places=12)
        self.assertEqual(expected_value(problem, np.zeros_like(solution.policy)), 0.0)
        start = problem.start_index[0]
        self.assertEqual(LEVELS[solution.policy[0, start]], 20)

    def test_closed_form_with_mortality(self):
        problem = ConsumeSaveProblem(**LINEAR, mortality=0.5)
        expected = 0.2 * sum((0.9 * 0.5) ** t for t in range(5))
        self.assertAlmostEqual(solve(problem).expected(problem), expected, places=12)

    def test_policy_values_of_the_optimum_are_its_values(self):
        problem = ConsumeSaveProblem()
        solution = solve(problem)
        np.testing.assert_allclose(policy_values(problem, solution.policy), solution.values, rtol=0, atol=1e-12)

    def test_no_policy_beats_the_optimum(self):
        problem = ConsumeSaveProblem()
        solution = solve(problem)
        rng = np.random.default_rng(0)
        for _ in range(20):
            table = rng.integers(len(LEVELS), size=solution.policy.shape)
            self.assertTrue(np.all(policy_values(problem, table) <= solution.values + 1e-12))


class TestMonteCarlo(unittest.TestCase):
    def test_monte_carlo_matches_the_exact_value(self):
        problem = ConsumeSaveProblem()
        episodes = draw_episodes(problem, 20000, 5)
        for table in (solve(problem).policy, np.zeros((problem.horizon, len(problem.grid)), dtype=np.int64)):
            values = simulate(problem, table, episodes)
            se = values.std(ddof=1) / math.sqrt(len(values))
            self.assertLess(abs(values.mean() - expected_value(problem, table)), 4 * se)

    def test_the_environment_replays_the_simulation(self):
        problem = ConsumeSaveProblem()
        table = solve(problem).policy
        episodes = draw_episodes(problem, 30, 7)
        env = ConsumeSaveEnv(problem)
        totals = []
        for i in range(len(episodes)):
            obs, _ = env.reset(options={"episode": (episodes.start[i], episodes.returns[i], episodes.deaths[i])})
            np.testing.assert_array_equal(obs, observation(problem, 0, episodes.start[i]))
            total, done = 0.0, False
            while not done:
                obs, reward, done, _, _ = env.step([table[env.t, env.index]])
                total += reward
            totals.append(total)
        np.testing.assert_allclose(totals, simulate(problem, table, episodes), rtol=0, atol=1e-12)

    def test_gap_share_arithmetic(self):
        self.assertEqual(gap_share(1.0, 1.0, 0.0), 0.0)
        self.assertEqual(gap_share(1.0, 0.0, 0.0), 1.0)
        self.assertAlmostEqual(gap_share(2.0, 1.5, 0.0), 0.25)
        problem = ConsumeSaveProblem()
        optimal = solve(problem).policy
        episodes = draw_episodes(problem, 2000, 1)
        self.assertEqual(_mc_gap(problem, optimal, optimal, episodes)["gap_share"], 0.0)
        self.assertAlmostEqual(_mc_gap(problem, np.zeros_like(optimal), optimal, episodes)["gap_share"], 1.0, 12)

    def test_tabulate_and_threshold_table(self):
        problem = ConsumeSaveProblem()
        table = tabulate(problem, lambda obs: (obs[:, :1] > 0.1).astype(np.int64) * 4)  # +20% above 5 years
        funding = problem.grid / problem.written_spending
        np.testing.assert_array_equal(table[0], np.where(funding / 50 > 0.1, 4, 0))
        rule = threshold_table(problem, [2.0, 4.0, 8.0, -20.0, -10.0, 0.0, 20.0])
        row = rule[0]
        self.assertEqual(LEVELS[row[int(1.0 / problem.wealth_step)]], -20)
        self.assertEqual(LEVELS[row[int(3.0 / problem.wealth_step)]], -10)
        self.assertEqual(LEVELS[row[int(5.0 / problem.wealth_step)]], 0)
        self.assertEqual(LEVELS[row[int(9.0 / problem.wealth_step)]], 20)
        self.assertTrue(np.all(rule == row))

    def test_episodes_are_common(self):
        problem = ConsumeSaveProblem()
        a, b = draw_episodes(problem, 50, [3, 1]), draw_episodes(problem, 50, [3, 1])
        for x, y in zip((a.start, a.returns, a.deaths), (b.start, b.returns, b.deaths)):
            np.testing.assert_array_equal(x, y)
        self.assertIsInstance(a, Episodes)


class TestLearners(unittest.TestCase):
    def test_cem_check(self):
        """The CEM tuner on the threshold rule, with the trainer's defaults (24 candidates x 30 generations, elites
        carried and band moves): within 2% of the gap on six seeds (the best threshold rule is about 0.4% away)."""
        for seed in range(6):
            result = cem_check(ConsumeSaveProblem(), seed=seed)
            self.assertGreaterEqual(result.monte_carlo["episodes"], 2000)
            self.assertLess(result.exact["gap_share"], 0.02, seed)
            params = result.detail["params"]
            self.assertLessEqual(params["t1"], params["t2"])
            self.assertLessEqual(params["t2"], params["t3"])


@pytest.mark.slow
class TestPPOKnownOptimum(unittest.TestCase):
    def test_ppo_check(self):
        """PPO with the trainer's defaults (entropy bonus 0.01 annealed to 0.001, learning rate decayed to 0) on 4M
        steps, about 4.5 minutes on one process: within 2% of the gap (verified on seeds 0 to 3; see the README)."""
        with tempfile.TemporaryDirectory() as tmp:
            result = ppo_check(ConsumeSaveProblem(), seed=0, total_steps=4_000_000, out_dir=Path(tmp) / "ppo")
        self.assertGreaterEqual(result.monte_carlo["episodes"], 2000)
        self.assertLess(result.exact["gap_share"], 0.02)
        self.assertLess(result.monte_carlo["gap_share"], 0.02)


if __name__ == "__main__":
    unittest.main()
