# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the dense paired reward and the evaluation protocol: the reward identity, the episode sets and their
splits, the verdict rule and the command line's refusal to give a verdict from too few episodes."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from life_model_gym.baselines.policies import AsWritten, Constant, RandomPolicy, ThresholdPolicy, play_episode
from life_model_gym.envs.episodes import (
    episode_profile,
    episode_trial_seeds,
    evaluation_episodes,
    household_trial_seeds,
    reserved_seeds,
)
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
from life_model_gym.envs.spec_env import SimulationCache
from life_model_gym.eval.evaluate import SharedFuturesWarning, evaluate_policy
from life_model_gym.eval.policy_eval import (
    BUILTIN_POLICIES,
    EVAL_SPLITS,
    MIN_VERDICT_EPISODES,
    MIN_VERDICT_HOUSEHOLDS,
    evaluate_policies,
    format_report,
    load_policy,
    main,
    verdict,
)
from life_model_gym.households import sample_households
from life_model_gym.households.splits import draw_household, split_of_seed
from life_model_gym.reward.trials import economy_path, prepare_trial_spec, simulate_trial, trial_seeds
from tests.envs.test_spec_env import _pick

FAST = {"reference_trials": 2}


def _rewards(env, policy, options):
    observation, info = env.reset(options=options)
    policy.reset(info)
    rewards = []
    while True:
        observation, reward, terminated, truncated, info = env.step(policy.act(observation, info))
        rewards.append(reward)
        if terminated or truncated:
            return rewards, info


class TestDenseReward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.households = sample_households(16, root_seed=5)
        cls.cache = SimulationCache(**FAST)

    def test_sums_to_the_paired_return_and_the_reference_earns_zero(self):
        dense = SampledEnv(SampledConfig(reward="paired_dense", **FAST), cache=self.cache)
        paired = SampledEnv(SampledConfig(reward="paired", **FAST), cache=self.cache)
        cases = [
            (AsWritten, "balanced"),
            (lambda: RandomPolicy(seed=2), "balanced"),
            (lambda: RandomPolicy(seed=2), "spend_more"),
            (ThresholdPolicy, "security_first"),
        ]
        for household in (_pick(self.households, "couple", True), _pick(self.households, "single", False)):
            seed = trial_seeds(11, 1)[0]
            for make, profile in cases:
                options = {"spec": household.spec, "trial_seed": seed, "profile": profile}
                rewards, info = _rewards(dense, make(), options)
                self.assertLessEqual(abs(sum(rewards) - info["paired"]), 1e-9 * max(1.0, abs(info["paired"])))
                if make is AsWritten:
                    self.assertEqual(rewards, [0.0] * len(rewards))
                    self.assertEqual(info["paired"], 0.0)
                elif profile == "spend_more":  # the same episode under the paired reward
                    reference, reference_info = _rewards(paired, make(), options)
                    self.assertEqual(info["record"], reference_info["record"])
                    self.assertEqual(info["paired"], reference_info["paired"])
                    self.assertEqual(reference[-1], reference_info["paired"])
                    self.assertEqual(reference[:-1], [0.0] * (len(reference) - 1))

    def test_a_year_pays_the_difference_of_the_absolute_increments(self):
        household = _pick(self.households, "couple", True)
        seed = trial_seeds(12, 1)[0]
        options = {"spec": household.spec, "trial_seed": seed}
        absolute = SampledEnv(SampledConfig(reward="absolute", **FAST), cache=self.cache)
        dense = SampledEnv(SampledConfig(reward="paired_dense", **FAST), cache=self.cache)
        mine, _ = _rewards(absolute, Constant(spend=10), options)
        written, _ = _rewards(absolute, AsWritten(), options)
        diffs, _ = _rewards(dense, Constant(spend=10), options)
        n = min(len(mine), len(written)) - 1
        np.testing.assert_array_equal(np.array(diffs[:n]), np.array(mine[:n]) - np.array(written[:n]))
        key = self.cache.household(household.spec)
        path = self.cache.as_written_path(key, seed)
        self.assertEqual(path.record, self.cache.as_written(key, seed))
        self.assertEqual(len(path.years), len(written) - 1)


class TestEpisodes(unittest.TestCase):
    def test_trial_seeds(self):
        reserved = sorted(reserved_seeds())
        a = episode_trial_seeds(1, 12345, 6, reserved)
        self.assertEqual(a, episode_trial_seeds(1, 12345, 6, reserved))
        self.assertEqual(a[:3], episode_trial_seeds(1, 12345, 3, reserved))
        self.assertEqual(len(set(a)), 6)
        self.assertFalse(set(a) & set(reserved))
        self.assertNotEqual(a, episode_trial_seeds(1, 12346, 6, reserved))
        self.assertNotEqual(a, episode_trial_seeds(2, 12345, 6, reserved))
        blocked = episode_trial_seeds(1, 12345, 2)
        self.assertNotIn(blocked[0], episode_trial_seeds(1, 12345, 2, reserved=[blocked[0]]))

    def test_each_split_draws_its_own_households(self):
        for split in EVAL_SPLITS:
            episodes = evaluation_episodes(split, 3, 2, "mixed", root_seed=0, trial_root_seed=1)
            self.assertEqual(len(episodes), 3)
            for household, eps in episodes:
                self.assertEqual(split_of_seed(household), split)
                self.assertEqual({p for _, p in eps}, {episode_profile("mixed", household)})
        household = evaluation_episodes("heldout_economy", 1, 1, "balanced", root_seed=0, trial_root_seed=1)[0][0]
        self.assertEqual(draw_household("heldout_economy", household).economy, "held_out")
        with self.assertRaises(ValueError):
            evaluate_policies(["as_written"], split="train", households=1, trials_per_household=1)

    def test_builtin_policies_load(self):
        for name in BUILTIN_POLICIES:
            loaded = load_policy(name)
            self.assertEqual((loaded.label, loaded.levers), (name, "all"))
        with self.assertRaises(ValueError):
            load_policy(str(Path(tempfile.gettempdir()) / "no-such-policy.txt"))


class TestPerHouseholdFutures(unittest.TestCase):
    #: Two training households of root 0 whose economy blocks are the same: one trial seed gives both one path.
    TWINS = (909640372166348816, 8155065953517735235)

    def test_households_get_their_own_economies_and_policies_share_them(self):
        cache = SimulationCache(**FAST)
        env = SampledEnv(SampledConfig(**FAST), cache=cache)
        specs = [prepare_trial_spec(draw_household("train", h).spec) for h in self.TWINS]

        def paths(seeds):
            models = [simulate_trial(spec, seed)[1] for spec, seed in zip(specs, seeds)]
            last = min(int(m.year) for m in models)
            years = range(int(models[0].start_year), last)
            return [economy_path(m, years) for m in models]

        shared = trial_seeds(21, 1)[0]
        same = paths([shared, shared])
        self.assertEqual(same[0], same[1])  # the problem a seed list shared by every household has
        evaluation = evaluate_policy(AsWritten(), list(self.TWINS), 1, env=env, trial_root_seed=21)
        mine, theirs = (e.trial_seed for e in evaluation.episodes)
        self.assertNotEqual(mine, theirs)
        self.assertEqual([mine], household_trial_seeds(21, self.TWINS[0], 1, cache.reference_seeds))
        own = paths([mine, theirs])
        self.assertNotEqual(own[0], own[1])
        # Another policy on the same household meets the same future: the same seed and the same economy path.
        cut = evaluate_policy(Constant(spend=-10), [self.TWINS[0]], 1, env=env, trial_root_seed=21)
        self.assertEqual(cut.episodes[0].trial_seed, mine)
        _, info = play_episode(env, Constant(spend=-10), {"household_seed": self.TWINS[0], "trial_seed": mine})
        written = cache.as_written(cache.household(draw_household("train", self.TWINS[0]).spec), mine)
        self.assertEqual(info["record"].economy_digest, written.economy_digest)
        with self.assertWarns(SharedFuturesWarning):
            evaluate_policy(AsWritten(), list(self.TWINS), [shared], env=env)

    def test_seeds_are_a_stable_hash(self):
        self.assertEqual(household_trial_seeds(1, 5, 3), household_trial_seeds(1, 5, 3))
        self.assertEqual(household_trial_seeds(1, 5, 3)[:2], household_trial_seeds(1, 5, 2))
        self.assertNotEqual(household_trial_seeds(1, 5, 3), household_trial_seeds(1, 6, 3))
        self.assertNotEqual(household_trial_seeds(1, 5, 3), household_trial_seeds(2, 5, 3))
        first = household_trial_seeds(1, 5, 1)[0]
        self.assertNotIn(first, household_trial_seeds(1, 5, 3, reserved=[first]))
        self.assertEqual(household_trial_seeds(1, 5, 4), episode_trial_seeds(1, 5, 4))


def _summary(episodes, households, lo, hi):
    return {"episodes": episodes, "households": households, "lo": lo, "hi": hi}


class TestVerdict(unittest.TestCase):
    def test_minimum_sizes(self):
        word, reason = verdict(_summary(MIN_VERDICT_EPISODES - 1, 100, 0.5, 1.0))
        self.assertIsNone(word)
        self.assertIn("no verdict", reason)
        self.assertIsNone(verdict(_summary(1000, MIN_VERDICT_HOUSEHOLDS - 1, 0.5, 1.0))[0])
        self.assertEqual(verdict(_summary(200, 40, 0.5, 1.0))[0], "better")
        self.assertEqual(verdict(_summary(200, 40, -1.0, -0.5))[0], "worse")
        self.assertEqual(verdict(_summary(200, 40, -1.0, 0.5))[0], "no clear difference")

    def test_the_command_refuses_a_verdict_at_small_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report.txt"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                main(["as_written", "spend-10_always", "--compare", "as_written", "--split", "validation",
                      "--households", "2", "--trials-per-household", "1", "--reference-trials", "2",
                      "--out", str(out)])  # fmt: skip
            text = out.read_text()
            numbers = json.loads(out.with_suffix(".json").read_text())
        self.assertEqual(text, buffer.getvalue().split("written to")[0])
        self.assertIn("Verdicts withheld", text)
        self.assertIn("no verdict: 2 paired episodes on 2 households", text)
        for word in ("better", "worse", "no clear difference"):
            self.assertNotIn(f" {word}\n", text)
        policies = numbers["policies"]
        self.assertEqual(policies["as_written"]["mean"], 0.0)
        self.assertIsNone(policies["spend-10_always"]["verdict"])
        self.assertEqual(numbers["episodes"], 2)
        self.assertEqual(policies["as_written"]["shortfall_share"], numbers["as_written"]["shortfall_share"])
        self.assertEqual(policies["as_written"]["spending_change"]["mean"], 0.0)
        comparison = numbers["comparisons"][0]
        self.assertEqual(comparison["mean"], policies["spend-10_always"]["mean"])  # minus as written: itself
        self.assertFalse(numbers["on_track_reachable"])
        self.assertIn("no household can be shown on_track", text)

    def test_the_report_prints_a_verdict_at_full_size(self):
        summary = {
            "episodes": 240, "households": 60, "mean": 1.0, "se_household": 0.2, "lo": 0.6, "hi": 1.4,
            "verdict": "better", "verdict_reason": "", "label": "p", "shortfall_share": 0.1,
            "shortfall_interval": [0.05, 0.15], "spending_change": {"mean": 0.01, "lo": 0.0, "hi": 0.02},
        }  # fmt: skip
        report = {
            "split": "test", "households": 60, "root_seed": 0, "trials_per_household": 4, "trial_root_seed": 1,
            "profile": "balanced", "episodes": 240, "policies": {"p": summary}, "comparisons": [],
            "as_written": {"shortfall_share": 0.1, "shortfall_interval": [0.05, 0.15]}, "status": {},
            "status_trials": 0, "status_trials_used": 4, "status_resolution": 0.53, "on_track_reachable": False,
        }  # fmt: skip
        text = format_report(report)
        self.assertIn(" better\n", text)
        self.assertNotIn("Verdicts withheld", text)


if __name__ == "__main__":
    unittest.main()
