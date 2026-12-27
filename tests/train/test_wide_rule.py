# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the wide rule: its parameter space, its defaults acting exactly as ThresholdPolicy's defaults, the one-way
slots' rules, its file and its loading through life_model_gym.eval.policy_eval, and one tiny tuning run on the environment."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

from life_model_gym.actions.rules import Observation
from life_model_gym.baselines.policies import ThresholdPolicy, WideRule
from life_model_gym.envs.spec_env import FEATURE_NAMES, SPEND_LEVELS, slot_names
from life_model_gym.eval.policy_eval import load_policy
from life_model_gym.train.tune_rules import load_rule_policy, save_rule_policy
from life_model_gym.train.wide_rule import (
    WideRuleError,
    default_params,
    is_wide_rule_file,
    load_wide_rule,
    make_rule,
    save_wide_rule,
    space,
)

SLOTS = slot_names("all")
INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _info(rng, *, ages=(58.0, 61.0), legal=None):
    """A yearly ``info`` as the environment gives it, with random measures and every slot legal unless ``legal``
    names the one-way slots that are."""
    funding = float(rng.choice([0.3, 2.0, 7.5, 12.0, 18.0, 30.0, 80.0]))
    observation = Observation(
        year=2030,
        investable=funding * 50_000.0,
        real=funding * 50_000.0,
        mark=funding * 60_000.0,
        drawdown=float(rng.uniform(0, 40)),
        spending=50_000.0,
        funding=funding,
        market_drawdown=float(rng.uniform(0, 50)),
    )
    masks = []
    for name in SLOTS:
        lever = name.split(":")[0]
        size = {"spend": len(SPEND_LEVELS), "alloc": 5}.get(lever, 2)
        mask = np.ones(size, dtype=bool)
        if legal is not None and lever in ("claim", "retire", "roth") and name not in legal:
            mask[1:] = False
        masks.append(mask)
    return {
        "observation": observation,
        "action_mask": np.concatenate(masks),
        "adults": ("a", "b"),
        "ages": tuple(ages),
        "slots": SLOTS,
        "year": 2030,
    }


def _vector(rng):
    obs = rng.uniform(0, 1, size=len(FEATURE_NAMES)).astype(np.float32)
    return obs


class SpaceTests(unittest.TestCase):
    def test_the_space_holds_the_defaults_and_makes_a_rule(self):
        sp, start = space(), default_params()
        self.assertEqual(sp.dim, len(start))
        low, high = sp.bounds()
        np.testing.assert_array_equal(sp.repair(start), start)
        rng = np.random.default_rng(0)
        rule = make_rule(sp.repair(rng.uniform(low, high)))
        rule.reset({})
        self.assertEqual(len(rule.act(_vector(rng), _info(rng))), len(SLOTS))
        with self.assertRaises(ValueError):
            make_rule([0.0] * 3)

    def test_defaults_act_as_threshold_defaults(self):
        rng = np.random.default_rng(1)
        base, wide = ThresholdPolicy(), make_rule(default_params())
        for _ in range(200):
            ages = (float(rng.uniform(40, 75)), None if rng.random() < 0.3 else float(rng.uniform(40, 75)))
            info, obs = _info(rng, ages=ages), _vector(rng)
            wide.reset(info)
            np.testing.assert_array_equal(wide.act(obs, info), base.act(obs, info))


class OneWaySlotTests(unittest.TestCase):
    def _wide(self, **changes):
        params = dict(zip(space().names, default_params()))
        params.update(changes)
        return WideRule(params)

    def test_retirement_delays_follow_funding_and_the_count(self):
        rng = np.random.default_rng(4)
        policy = self._wide(retire_below=10.0, retire_max=2.0)
        info = _info(rng, legal={"retire:0"})
        policy.reset(info)
        delayed = []
        for funding in (5.0, 5.0, 5.0):
            info["observation"] = Observation(2030, 1.0, 1.0, 1.0, 0.0, 1.0, funding)
            delayed.append(int(policy.act(_vector(rng), info)[SLOTS.index("retire:0")]))
        self.assertEqual(delayed, [1, 1, 0])  # at most two delays
        policy.reset(info)
        info["observation"] = Observation(2030, 1.0, 1.0, 1.0, 0.0, 1.0, 12.0)
        self.assertEqual(int(policy.act(_vector(rng), info)[SLOTS.index("retire:0")]), 0)  # funded: no delay

    def test_claim_by_age_and_by_funding_and_only_where_legal(self):
        rng = np.random.default_rng(5)
        policy = self._wide(claim_age=64.0, claim_below=3.0)
        info = _info(rng, ages=(65.0, 62.5), legal={"claim:0", "claim:1"})
        info["observation"] = Observation(2030, 1.0, 1.0, 1.0, 0.0, 1.0, 10.0)
        policy.reset(info)
        action = policy.act(_vector(rng), info)
        self.assertEqual((action[SLOTS.index("claim:0")], action[SLOTS.index("claim:1")]), (1, 0))
        info["observation"] = Observation(2030, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0)
        action = policy.act(_vector(rng), info)
        self.assertEqual((action[SLOTS.index("claim:0")], action[SLOTS.index("claim:1")]), (1, 1))
        info = _info(rng, ages=(65.0, 62.5), legal=set())
        self.assertEqual(int(policy.act(_vector(rng), info)[SLOTS.index("claim:0")]), 0)


class FileTests(unittest.TestCase):
    def test_round_trip_tamper_cadence_and_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(7)
            sp = space()
            low, high = sp.bounds()
            params = sp.repair(rng.uniform(low, high))
            path = save_wide_rule(Path(tmp) / "w.json", params, {"name": "w"})
            self.assertTrue(is_wide_rule_file(path))
            policy, data = load_wide_rule(path)
            self.assertIsInstance(policy, WideRule)
            np.testing.assert_allclose([data["params"][n] for n in sp.names], params)
            loaded = load_policy(str(path))
            self.assertIsInstance(loaded.policy, WideRule)
            self.assertEqual((loaded.levers, loaded.label), ("all", "w"))
            with self.assertRaises(WideRuleError):
                load_wide_rule(path, cadence="month")
            tampered = json.loads(path.read_text())
            tampered["params"]["t1"] = 1.0
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps(tampered))
            with self.assertRaises(WideRuleError):
                load_wide_rule(bad)
            # a rule file of life_model_gym.train.tune_rules is not a wide-rule file and still loads as ThresholdPolicy
            rule = save_rule_policy(Path(tmp) / "r.json", ThresholdPolicy.default_params(), {"name": "r"})
            self.assertFalse(is_wide_rule_file(rule))
            self.assertEqual(load_policy(str(rule)).policy, load_rule_policy(rule)[0])
            self.assertIsInstance(load_policy(str(rule)).policy, ThresholdPolicy)


if __name__ == "__main__":
    unittest.main()


@pytest.mark.slow
class EnvironmentTests(unittest.TestCase):
    """On the decision environment: the wide rule at its defaults scores exactly as ThresholdPolicy's defaults, and a
    one-generation tuning run writes a file that life_model_gym.eval.policy_eval loads and scores."""

    def test_defaults_equal_and_a_tiny_run(self):
        from life_model_gym.baselines.policies import play_episode
        from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
        from life_model_gym.envs.spec_env import SimulationCache
        from life_model_gym.eval.policy_eval import evaluate_policies
        from life_model_gym.train.tune_rules import TuneConfig
        from life_model_gym.train.wide_rule import tune_wide_rule

        cache = SimulationCache()
        env = SampledEnv(SampledConfig(split="validation", levers="all"), cache=cache)
        seed = env.household_seeds()[0]
        options = {"household_seed": seed, "trial_seed": 12345, "profile": "balanced"}
        wide, _ = play_episode(env, make_rule(default_params()), options)
        base, _ = play_episode(env, ThresholdPolicy(), options)
        self.assertEqual(wide.paired, base.paired)
        with tempfile.TemporaryDirectory() as tmp:
            config = TuneConfig(
                generations=1,
                candidates=2,
                households=1,
                futures=1,
                train_pool=4,
                val_households=1,
                val_futures=1,
                levers="all",
                workers=1,
                allow_small=True,
            )
            result = tune_wide_rule(config, name="tiny", checkpoints=tmp, reports=tmp)
            path = str(result["policy_path"])
            report = evaluate_policies([path], split="validation", households=1, trials_per_household=1)
            self.assertIn(path, report["policies"])
