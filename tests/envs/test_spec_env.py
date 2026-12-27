# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the decision environment: equivalence with the trials and the rules, rewards, look-ahead, masks,
determinism and the split rule."""

import dataclasses
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from life_model_gym.actions.rules import compile_with_rules
from life_model_gym.actions.steps import applicable_steps
from life_model_gym.baselines.policies import AsWritten, FixedRule, RandomPolicy, play_episode
from life_model_gym.envs import spec_env as env_module
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv, make_vec_env
from life_model_gym.envs.spec_env import (
    FEATURE_NAMES,
    SLOT_NAMES,
    SPEND_LEVELS,
    SimulationCache,
    feature_names,
    slot_names,
)
from life_model_gym.guards import PrivateSourceError
from life_model_gym.households import sample_households
from life_model_gym.households.splits import draw_household, split_household_seeds, split_of_seed
from life_model_gym.reward.objective import (
    _crra,
    _year_fractions,
    consumption_of,
    get_profile,
    reference_from_records,
    utility,
    utility_parts,
)
from life_model_gym.reward.trials import prepare_trial_spec, run_paired, simulate_trial, trial_seeds
from tests.actions.test_rules import WORKER

#: Few reference trials keep the fast tests fast; the reference's meaning does not depend on the count.
FAST = {"reference_trials": 2}


def _households(root_seed=5, n=16):
    return sample_households(n, root_seed=root_seed)


def _pick(households, household, working):
    """The first generated household of a kind: ``household`` single or couple, ``working`` or retired."""
    for h in households:
        couple = len(h.spec["people"]) == 2
        works = any(p.get("jobs") for p in h.spec["people"])
        if couple == (household == "couple") and works == working:
            return h
    raise AssertionError(f"no {household} household with working={working}")


def _play(env, actions_or_policy, options):
    """Play one episode: ``(observations, rewards, infos)``; the policy is a callable ``(obs, info) -> action``."""
    observation, info = env.reset(options=options)
    observations, rewards, infos = [observation], [], [info]
    while True:
        action = actions_or_policy(observation, info)
        observation, reward, terminated, truncated, info = env.step(action)
        observations.append(observation)
        rewards.append(reward)
        infos.append(info)
        if terminated or truncated:
            return observations, rewards, infos


def _as_written(observation, info):
    return np.zeros(len(info["slots"]), dtype=np.int64)


# --------------------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------------------


class TestLayout(unittest.TestCase):
    def test_slots_and_spaces(self):
        env = SampledEnv(SampledConfig(**FAST))
        self.assertEqual(env.slots, SLOT_NAMES)
        self.assertEqual(list(env.action_space.nvec), [len(SPEND_LEVELS), 5, 5, 2, 2, 2, 2, 2, 2])
        self.assertEqual(slot_names("spend"), ("spend",))
        self.assertEqual(slot_names("spend_alloc"), ("spend", "alloc:0", "alloc:1"))
        self.assertEqual(list(SampledEnv(SampledConfig(levers="spend", **FAST)).action_space.nvec), [len(SPEND_LEVELS)])
        self.assertEqual(env.observation_space.shape, (len(FEATURE_NAMES),))
        self.assertEqual(feature_names(), FEATURE_NAMES)
        self.assertEqual(len(set(FEATURE_NAMES)), len(FEATURE_NAMES))
        with self.assertRaises(ValueError):
            SampledConfig(levers="everything")
        with self.assertRaises(ValueError):
            SampledConfig(reward="lifetime")
        with self.assertRaises(ValueError):
            SampledConfig(split="training")

    def test_every_feature_is_documented(self):
        doc = env_module.__doc__
        for name in FEATURE_NAMES:
            generic = name.replace("a0_", "a<k>_").replace("a1_", "a<k>_")
            self.assertIn(f"``{generic}``", doc, name)


# --------------------------------------------------------------------------------------------------
# Equivalence with the trials and the rules
# --------------------------------------------------------------------------------------------------


def _check_as_written(test, env, households, seeds):
    for household in households:
        prepared = prepare_trial_spec(household.spec)
        for seed in seeds:
            _, rewards, infos = _play(env, _as_written, {"spec": household.spec, "trial_seed": seed})
            test.assertEqual(infos[-1]["record"], simulate_trial(prepared, seed)[0])
            test.assertEqual(infos[-1]["lever_years"], {})
            test.assertEqual(rewards[-1], 0.0)
            test.assertEqual(infos[-1]["paired"], 0.0)


class TestAsWrittenEquivalence(unittest.TestCase):
    def test_generated_households(self):
        households = _households()
        cases = [
            _pick(households, "single", False),
            _pick(households, "couple", False),
            _pick(households, "single", True),
            _pick(households, "couple", True),
        ]
        _check_as_written(self, SampledEnv(SampledConfig(**FAST)), cases, trial_seeds(3, 1))


def _bare(record):
    return dataclasses.replace(record, rules_active=())


def _check_rule(test, env, spec, token, seeds):
    """``FixedRule(token)`` through the environment gives ``run_paired``'s record of the conditional step, and the
    lever acts in the years the rule did. Returns how many trials the rule acted in."""
    family = token.split(":")[0]
    played = compile_with_rules(spec, token).spec if family == "roth" else spec
    records = run_paired(spec, [token], seeds)[token]
    acted = 0
    for seed, record in zip(seeds, records):
        _, _, infos = _play(env, FixedRule(token), {"spec": played, "trial_seed": seed})
        test.assertEqual(infos[-1]["record"], _bare(record), (token, seed))
        years = record.rule_years(token)
        lever = token.split("@")[0]
        if family == "roth":
            lever = ":".join(lever.split(":")[:2])
        test.assertEqual(infos[-1]["lever_years"].get(lever, ()), years, (token, seed))
        acted += bool(years)
    return acted


class TestRuleEquivalence(unittest.TestCase):
    """Every conditional family on a hand-written synthetic worker whose levers all apply."""

    @classmethod
    def setUpClass(cls):
        cls.env = SampledEnv(SampledConfig(**FAST))
        cls.seeds = trial_seeds(9, 3)

    def check(self, token):
        self.assertGreater(_check_rule(self, self.env, WORKER, token, self.seeds), 0)

    def test_spend(self):
        self.check("spend:hh:-10@if-ddge15")
        self.check("spend:hh:20@if-fundge20")

    def test_alloc(self):
        self.check("alloc:alex:40@if-ddlt15")

    def test_claim(self):
        self.check("claim:alex@if-ddlt25")

    def test_retire(self):
        self.check("retire:alex@if-ddlt35")

    def test_roth(self):
        self.check("roth:alex:22,5@if-ddlt15")


class TestEquivalenceGenerated(unittest.TestCase):
    """As written and every conditional family on several generated households and stochastic seeds."""

    seeds = trial_seeds(3, 3)

    def test_as_written(self):
        households = _households(root_seed=5, n=24)
        cases = []
        for kind in ("single", "couple"):
            for working in (False, True):
                cases.append(_pick(households, kind, working))
                cases.append(_pick([h for h in households if h is not cases[-1]], kind, working))
        _check_as_written(self, SampledEnv(SampledConfig(**FAST)), cases, self.seeds)

    def _cases(self, family, n=12, root_seed=11, timing=None):
        out = []
        for household in sample_households(n, root_seed=root_seed):
            steps = [s for s in applicable_steps(household.spec, families=[family])]
            steps = [s for s in steps if timing is None or s.timing.kind == timing]
            if steps:
                out.append((household, steps))
        return out[:3]

    def _run(self, cases):
        env = SampledEnv(SampledConfig(**FAST))
        acted = sum(_check_rule(self, env, h.spec, token, self.seeds) for h, token in cases)
        self.assertGreater(acted, 0)

    def test_spend(self):
        self._run(
            [
                (h, f"spend:hh:{pct}@if-{c}")
                for h, _ in self._cases("spend")
                for pct, c in ((-10, "fundlt15"), (10, "fundge15"))
            ]
        )

    def test_alloc(self):
        self._run([(h, f"alloc:{steps[0].target}:60@if-ddlt25") for h, steps in self._cases("alloc")])

    def test_claim(self):
        cases = self._cases("claim", n=40, root_seed=21)
        self._run([(h, f"claim:{steps[0].target}@if-ddlt35") for h, steps in cases])

    def test_retire(self):
        self._run([(h, f"retire:{steps[0].target}@if-ddlt35") for h, steps in self._cases("retire")])

    def test_roth(self):
        cases = []
        for h, steps in self._cases("roth"):
            step = steps[0]
            cases.append((h, f"roth:{step.target}:{','.join(step.params)}@if-ddlt35"))
        self._run(cases)


# --------------------------------------------------------------------------------------------------
# Rewards
# --------------------------------------------------------------------------------------------------


class TestRewards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.households = _households()
        cls.cache = SimulationCache(**FAST)

    def test_absolute_rewards_sum_to_the_utility(self):
        env = SampledEnv(SampledConfig(reward="absolute", **FAST), cache=self.cache)
        policy = RandomPolicy(seed=4)
        for household in (_pick(self.households, "couple", True), _pick(self.households, "single", False)):
            for seed in trial_seeds(5, 2):
                _, rewards, infos = _play(env, policy.act, {"spec": household.spec, "trial_seed": seed})
                final = infos[-1]
                total = sum(rewards)
                self.assertLessEqual(abs(total - final["utility"]), 1e-9 * max(1.0, abs(final["utility"])))
                record = final["record"]
                reference = self.cache.reference(self.cache.household(household.spec))
                self.assertEqual(final["utility"], utility(record, "balanced", reference))
                # A year without a shortfall pays exactly its consumption term.
                profile = get_profile("balanced")
                shares = _year_fractions(record)
                for offset, (year, reward) in enumerate(zip(record.years, rewards[:-1])):
                    if record.shortfall_years and year >= min(record.shortfall_years):
                        break
                    ratio = max(consumption_of(record)[offset] / (shares[offset] * reference.at(year)), 0.25)
                    self.assertEqual(reward, shares[offset] * _crra(ratio, profile.risk_aversion))

    def test_absolute_rewards_with_shortfalls_and_a_discount(self):
        env = SampledEnv(SampledConfig(reward="absolute", profile="spend_more", **FAST), cache=self.cache)
        found = False
        for household in self.households[:10]:
            for seed in trial_seeds(6, 2):
                _, rewards, infos = _play(env, _as_written, {"spec": household.spec, "trial_seed": seed})
                final = infos[-1]
                self.assertLessEqual(abs(sum(rewards) - final["utility"]), 1e-9 * max(1.0, abs(final["utility"])))
                found |= bool(final["record"].shortfall_years)
            if found:
                break
        self.assertTrue(found, "no trial with a shortfall among the households tried")

    def test_paired_reward(self):
        env = SampledEnv(SampledConfig(**FAST), cache=self.cache)
        household = _pick(self.households, "couple", True)
        seed = trial_seeds(5, 1)[0]
        _, rewards, infos = _play(env, RandomPolicy(seed=1).act, {"spec": household.spec, "trial_seed": seed})
        self.assertTrue(all(r == 0.0 for r in rewards[:-1]))
        final = infos[-1]
        self.assertEqual(rewards[-1], final["utility"] - final["reference_utility"])
        self.assertEqual(rewards[-1], final["paired"])
        # The reference: the household as written on the reference seeds; the reference utility: as written on the
        # episode's own seed.
        prepared = prepare_trial_spec(household.spec)
        reference = reference_from_records(simulate_trial(prepared, s)[0] for s in self.cache.reference_seeds)
        self.assertEqual(self.cache.reference(self.cache.household(household.spec)), reference)
        self.assertEqual(final["reference_utility"], utility(simulate_trial(prepared, seed)[0], "balanced", reference))
        self.assertEqual(final["utility"], utility_parts(final["record"], "balanced", reference)["total"])
        self.assertEqual(final["years"], len(rewards))

    def test_the_reference_policy_scores_zero(self):
        env = SampledEnv(SampledConfig(profile="sample", **FAST), cache=self.cache)
        for seed in trial_seeds(8, 3):
            episode, info = play_episode(env, AsWritten(), {"spec": WORKER, "trial_seed": seed})
            self.assertEqual(episode.paired, 0.0)
            self.assertEqual(info["utility"], info["reference_utility"])

    def test_the_reference_never_sees_the_episode(self):
        env = SampledEnv(SampledConfig(**FAST), cache=self.cache)
        reserved = self.cache.reference_seeds
        self.assertEqual(len(reserved), 2)
        with self.assertRaises(ValueError):
            env.reset(options={"spec": WORKER, "trial_seed": reserved[0]})
        default = SimulationCache()
        self.assertEqual(len(default.reference_seeds), 16)
        self.assertEqual(len(set(default.reference_seeds)), 16)
        env.reset(seed=0, options={"spec": WORKER})
        self.assertNotIn(env.trial_seed, reserved)


# --------------------------------------------------------------------------------------------------
# No look-ahead
# --------------------------------------------------------------------------------------------------


class TestNoLookAhead(unittest.TestCase):
    def test_observations_do_not_depend_on_later_years(self):
        """Every equity return after 2030 cut by 40 points: each observation up to January 2031 (taken on 2030's year
        end at the latest) is the same for the same actions, and later ones change."""
        env = SampledEnv(SampledConfig(**FAST))
        rng = np.random.default_rng(3)
        actions = [rng.integers(0, 5, size=9) for _ in range(20)]

        def run(crash):
            observation, info = env.reset(options={"spec": WORKER, "trial_seed": 11})
            if crash:

                def adjust(year, rates):
                    if year > 2030:
                        rates["equity_return"] -= 40.0
                    return rates

                env.model.economy.set_year_adjuster(adjust)
            seen = [(info["year"], observation, info["observation"])]
            for action in actions:
                masks = env.action_masks()
                action = np.array([a if a < len(m) and m[a] else 0 for a, m in zip(action, masks)])
                observation, _, terminated, _, info = env.step(action)
                if terminated:
                    break
                seen.append((info["year"], observation, info["observation"]))
            return seen

        calm, crashed = run(False), run(True)
        early = [i for i, (year, _, _) in enumerate(calm) if year <= 2031]
        self.assertEqual(len(early), 6)
        for i in early:
            self.assertEqual(calm[i][0], crashed[i][0])
            np.testing.assert_array_equal(calm[i][1], crashed[i][1])
            self.assertEqual(calm[i][2], crashed[i][2])
        self.assertTrue(any(not np.array_equal(a[1], b[1]) for a, b in zip(calm[6:], crashed[6:])))


# --------------------------------------------------------------------------------------------------
# Masks and illegal actions
# --------------------------------------------------------------------------------------------------


class TestMasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = SampledEnv(SampledConfig(**FAST))

    def test_a_single_household_masks_the_second_adult(self):
        _, info = self.env.reset(options={"spec": WORKER, "trial_seed": 5})
        masks = dict(zip(self.env.slots, self.env.action_masks()))
        for name in ("alloc:1", "claim:1", "retire:1", "roth:1"):
            self.assertEqual(masks[name].tolist(), [True] + [False] * (len(masks[name]) - 1), name)
        self.assertTrue(masks["spend"].all())
        self.assertTrue(masks["alloc:0"].all())
        self.assertEqual(info["action_mask"].tolist(), np.concatenate(self.env.action_masks()).tolist())
        self.assertEqual(info["adults"], ("alex",))

    def test_masks_follow_the_levers(self):
        """The worker turns 62 in 2030 (claiming opens), retirement is due in 2033, and nothing is converted as
        written; with a compiled conversion window the roth slot opens in its years."""
        _, info = self.env.reset(options={"spec": WORKER, "trial_seed": 5})
        claim, retire, roth = {}, {}, {}
        while True:
            masks = dict(zip(self.env.slots, self.env.action_masks()))
            claim[info["year"]], retire[info["year"]], roth[info["year"]] = (
                bool(masks["claim:0"][1]),
                bool(masks["retire:0"][1]),
                bool(masks["roth:0"][1]),
            )
            _, _, terminated, _, info = self.env.step(self.env.as_written_action)
            if terminated:
                break
        self.assertEqual([y for y, legal in claim.items() if legal], [2030, 2031, 2032, 2033, 2034])
        self.assertEqual([y for y, legal in retire.items() if legal], [2033])
        self.assertFalse(any(roth.values()))
        spec = compile_with_rules(WORKER, "roth:alex:22,5@now").spec
        _, info = self.env.reset(options={"spec": spec, "trial_seed": 5})
        years = []
        while True:
            if dict(zip(self.env.slots, self.env.action_masks()))["roth:0"][1]:
                years.append(info["year"])
            _, _, terminated, _, info = self.env.step(self.env.as_written_action)
            if terminated:
                break
        self.assertEqual(years, [2026, 2027, 2028, 2029, 2030])

    def test_an_illegal_value_is_played_as_written(self):
        record = None
        for strict in (False, True):
            env = SampledEnv(SampledConfig(strict_actions=strict, **FAST))
            env.reset(options={"spec": WORKER, "trial_seed": 5})
            action = env.as_written_action
            action[env.slots.index("claim:0")] = 1  # 2026: 58, too young to claim
            if strict:
                with self.assertRaises(ValueError):
                    env.step(action)
                continue
            _, _, _, _, info = env.step(action)
            self.assertEqual(info["illegal_slots"], ["claim:0"])
            while True:
                _, _, terminated, _, info = env.step(env.as_written_action)
                if terminated:
                    record = info["record"]
                    break
        self.assertEqual(record, simulate_trial(prepare_trial_spec(WORKER), 5)[0])

    def test_malformed_actions_and_steps_out_of_turn(self):
        env = SampledEnv(SampledConfig(**FAST))
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(9, dtype=np.int64))
        env.reset(options={"spec": WORKER, "trial_seed": 5})
        with self.assertRaises(ValueError):
            env.step(np.zeros(3, dtype=np.int64))
        _, _, _, _, info = env.step(np.array([len(SPEND_LEVELS), 0, 0, 0, 0, 0, 0, 0, 0]))
        self.assertEqual(info["illegal_slots"], ["spend"])


# --------------------------------------------------------------------------------------------------
# Determinism, isolation, households and the split rule
# --------------------------------------------------------------------------------------------------


class TestDeterminism(unittest.TestCase):
    def test_same_inputs_same_episode_whatever_ran_before(self):
        options = {"household_seed": split_household_seeds("train", 2, 1)[0], "trial_seed": 77, "profile": "legacy"}
        rng = np.random.default_rng(0)
        script = [rng.integers(0, 5, size=9) for _ in range(80)]

        def policy_from(script):
            it = iter(script)

            def act(observation, info):
                masks = _masks_of(info)
                return np.array([a if m[a] else 0 for a, m in zip(next(it) % [len(m) for m in masks], masks)])

            return act

        first = SampledEnv(SampledConfig(**FAST))
        a = _play(first, policy_from(script), options)
        # Something else in between, an episode abandoned mid-way, then the same again.
        _play(first, RandomPolicy(seed=9).act, {"spec": WORKER, "trial_seed": 3})
        first.reset(options={"spec": WORKER, "trial_seed": 4})
        first.step(first.as_written_action)
        b = _play(first, policy_from(script), options)
        c = _play(SampledEnv(SampledConfig(**FAST)), policy_from(script), options)
        for other in (b, c):
            self.assertEqual(len(a[0]), len(other[0]))
            for x, y in zip(a[0], other[0]):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(a[1], other[1])
            self.assertEqual(a[2][-1]["record"], other[2][-1]["record"])
            self.assertEqual(a[2][-1]["utility"], other[2][-1]["utility"])

    def test_reset_seed_draws_the_same_episode(self):
        env = SampledEnv(SampledConfig(households=8, profile="sample", **FAST))
        drawn = []
        for _ in range(2):
            observation, info = env.reset(seed=123)
            drawn.append((info["household_seed"], info["trial_seed"], info["profile"], observation))
        self.assertEqual(drawn[0][:3], drawn[1][:3])
        np.testing.assert_array_equal(drawn[0][3], drawn[1][3])


def _masks_of(info):
    sizes = [5 if name.split(":")[0] in ("spend", "alloc") else 2 for name in info["slots"]]
    flat, out, start = info["action_mask"], [], 0
    for size in sizes:
        out.append(flat[start : start + size])
        start += size
    return out


class TestHouseholds(unittest.TestCase):
    def test_the_train_split_never_draws_another_split(self):
        env = SampledEnv(SampledConfig(households=30, **FAST))
        pool = env.household_seeds()
        self.assertEqual(pool, split_household_seeds("train", 0, 30))
        self.assertTrue(all(split_of_seed(s) == "train" for s in pool))
        env.reset(seed=1)
        for _ in range(12):
            _, info = env.reset()
            self.assertIn(info["household_seed"], pool)
            self.assertEqual(split_of_seed(info["household_seed"]), "train")
        for other in ("validation", "test", "heldout_combo", "heldout_economy"):
            with self.assertRaises(ValueError):
                env.reset(options={"household_seed": split_household_seeds(other, 0, 1)[0]})

    def test_a_held_out_split_draws_its_own_households(self):
        env = SampledEnv(SampledConfig(split="heldout_combo", households=3, **FAST))
        _, info = env.reset(seed=2)
        self.assertEqual(split_of_seed(info["household_seed"]), "heldout_combo")
        expected = draw_household("heldout_combo", info["household_seed"])
        self.assertEqual(env.cache.household(expected.spec).key, info["household"])

    def test_a_private_path_is_refused(self):
        env = SampledEnv(SampledConfig(**FAST))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "my-models" / "household.yaml"
            with self.assertRaises(PrivateSourceError):
                env.reset(options={"spec": path})
            with self.assertRaises(PrivateSourceError):
                env.reset(options={"spec": str(path)})

    def test_a_generated_household_object(self):
        env = SampledEnv(SampledConfig(**FAST))
        household = _households(n=1)[0]
        _, info = env.reset(options={"spec": household, "trial_seed": 5})
        self.assertIsNone(info["household_seed"])
        self.assertEqual(info["household"], env.cache.household(household.spec).key)


class TestGymnasium(unittest.TestCase):
    def test_check_env(self):
        from gymnasium.utils.env_checker import check_env

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(SampledEnv(SampledConfig(households=6, **FAST)), skip_render_check=True)
        self.assertEqual([str(w.message) for w in caught if "gymnasium" in str(w.filename)], [])

    def test_vector_env(self):
        vec = make_vec_env(2, SampledConfig(households=6, levers="spend_alloc", **FAST))
        self.assertIs(vec.envs[0].cache, vec.envs[1].cache)
        observations, _ = vec.reset(seed=4)
        self.assertEqual(observations.shape, (2, len(FEATURE_NAMES)))
        for _ in range(3):
            observations, rewards, _, _, _ = vec.step(np.zeros((2, 3), dtype=np.int64))
            self.assertTrue(np.all(np.isfinite(observations)))
        self.assertTrue(math.isfinite(float(rewards.sum())))
        vec.close()


if __name__ == "__main__":
    unittest.main()
