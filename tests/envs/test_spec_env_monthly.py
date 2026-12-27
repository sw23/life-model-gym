# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the monthly decision environment: equivalence with the trials and with the yearly environment, the
random streams, month-level effects of every lever family, the edit loop, its masks and the illegal-edit rule,
determinism, look-ahead, rewards and the pluggable lever catalogue."""

import math
import unittest
import warnings

import numpy as np

from life_model_gym.actions.rules import compile_with_rules
from life_model_gym.actions.steps import FAMILIES
from life_model_gym.baselines.policies import (
    AsWritten,
    FixedRule,
    Policy,
    RandomPolicy,
    ThresholdPolicy,
    YearlyReplay,
    play_episode,
)
from life_model_gym.envs import spec_env as env_module
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
from life_model_gym.envs.spec_env import (
    ADVANCE,
    FEATURE_NAMES,
    MONTH_FEATURE_NAMES,
    SPEND_LEVELS,
    BoundLevers,
    EditSlot,
    LeverProvider,
    SimulationCache,
    edit_tokens,
    feature_names,
)
from life_model_gym.eval.evaluate import evaluate_policy
from life_model_gym.households import sample_households
from life_model_gym.reward.trials import prepare_trial_spec, simulate_trial, trial_seeds
from tests.actions.test_rules import WORKER
from tests.envs.test_spec_env import FAST, _pick

MONTH = {"cadence": "month", **FAST}


def _households(root_seed=5, n=16):
    return sample_households(n, root_seed=root_seed)


def _four(households):
    return [_pick(households, kind, working) for kind in ("single", "couple") for working in (False, True)]


def _run(env, options, edits_at=None, policy=None):
    """One monthly episode: ``edits_at(info) -> edits`` each month (or a policy's ``month_edits``); returns the final
    ``info`` and every month's ``(year, month, observation, info)``."""
    observation, info = env.reset(options=options)
    seen = []
    while True:
        seen.append((info["year"], info["month"], observation, info))
        if policy is not None:
            edits = policy.month_edits(observation, info)
        else:
            edits = edits_at(info) if edits_at is not None else []
        observation, _, terminated, _, info = env.step_month(edits)
        if terminated:
            return info, seen


def _ledger_by_month(model, year):
    """``{month: [(kind, source, sink, cause, amount), ...]}`` of the ledger entries posted in ``year``."""
    out: dict[int, list] = {}
    for entry in model.ledger.entries:
        if entry.year == year:
            row = (entry.kind, entry.source, entry.sink, entry.cause, round(entry.amount, 6))
            out.setdefault(entry.month, []).append(row)
    return out


class _At:
    """``edits_at``: the given edits in the given months."""

    def __init__(self, plan):
        self.plan = {(y, m): list(e) for (y, m), e in plan.items()}

    def __call__(self, info):
        return self.plan.get((info["year"], info["month"]), [])


# --------------------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------------------


class TestLayout(unittest.TestCase):
    def test_spaces_and_names(self):
        env = SampledEnv(SampledConfig(**MONTH))
        self.assertEqual(env.action_space.n, 33)
        self.assertEqual(env.edits[0], "spend=written")
        self.assertIn("alloc:1=100", env.edits)
        self.assertEqual(
            env.edits[-6:],
            ("claim:0=yes", "claim:1=yes", "retire:0=delay", "retire:1=delay", "roth:0=skip", "roth:1=skip"),
        )
        self.assertEqual(edit_tokens(), env.edits)
        self.assertEqual(
            edit_tokens("spend")[:5], ("spend=written", "spend=-20", "spend=-10", "spend=+10", "spend=+20")
        )
        self.assertEqual({f"spend={int(p):+d}" for (p,) in FAMILIES["spend"].grid()}, set(edit_tokens("spend")[1:]))
        self.assertEqual(feature_names("month"), MONTH_FEATURE_NAMES)
        self.assertEqual(MONTH_FEATURE_NAMES[: len(FEATURE_NAMES)], FEATURE_NAMES)
        self.assertEqual(env.observation_space.shape, (len(MONTH_FEATURE_NAMES),))
        self.assertEqual(len(set(MONTH_FEATURE_NAMES)), len(MONTH_FEATURE_NAMES))
        self.assertEqual(feature_names(), FEATURE_NAMES)
        with self.assertRaises(ValueError):
            SampledConfig(cadence="week")
        with self.assertRaises(ValueError):
            SampledConfig(lever_providers=(_ToyProvider(),))  # yearly: the action space is fixed

    def test_every_monthly_feature_is_documented(self):
        doc = env_module.__doc__
        for name in MONTH_FEATURE_NAMES[len(FEATURE_NAMES) :]:
            generic = name.replace("a0_", "a<k>_").replace("a1_", "a<k>_")
            self.assertIn(f"``{generic}``", doc, name)


# --------------------------------------------------------------------------------------------------
# Equivalence
# --------------------------------------------------------------------------------------------------


class TestAsWritten(unittest.TestCase):
    def test_no_edit_is_simulate_trial(self):
        env = SampledEnv(SampledConfig(**MONTH))
        for spec in [WORKER] + [h.spec for h in _four(_households())]:
            prepared = prepare_trial_spec(spec)
            for seed in trial_seeds(3, 2):
                final, _ = _run(env, {"spec": spec, "trial_seed": seed})
                self.assertEqual(final["record"], simulate_trial(prepared, seed)[0])
                self.assertEqual(final["paired"], 0.0)
                self.assertEqual(final["edit_log"], ())
                self.assertEqual(final["years"], len(final["record"].years))


class _Script(Policy):
    """A yearly policy that plays a fixed per-year action (a random one with the claim slots kept as written),
    recording the actions it played."""

    def __init__(self, seed, claim=False):
        self.random = RandomPolicy(seed=seed)
        self.claim = claim
        self.played = {}

    def act(self, observation, info):
        action = self.random.act(observation, info)
        if not self.claim:
            for i, name in enumerate(info["slots"]):
                if name.startswith("claim"):
                    action[i] = 0
        self.played[info["year"]] = (info["slots"], action.copy())
        return action


class TestYearlyReplay(unittest.TestCase):
    """A yearly action sequence replayed as edits in each year's first month gives the yearly environment's record
    (``spend``, ``alloc``, ``retire`` and ``roth``). A yearly claim claims at the age reached that year, in the birth
    month, so it is replayed in the birth month; claiming in the first month is a different claim."""

    @classmethod
    def setUpClass(cls):
        cls.cache = SimulationCache(**FAST)
        cls.yearly = SampledEnv(SampledConfig(**FAST), cache=cls.cache)
        cls.monthly = SampledEnv(SampledConfig(**MONTH), cache=cls.cache)
        roth = compile_with_rules(WORKER, "roth:alex:22,5@now").spec
        cls.specs = [WORKER, roth] + [h.spec for h in _four(_households())]

    def test_first_month_edits_reproduce_the_yearly_record(self):
        for i, spec in enumerate(self.specs):
            for seed in trial_seeds(4, 2):
                script = _Script(seed=100 * i + seed % 97)
                _, info = play_episode(self.yearly, script, {"spec": spec, "trial_seed": seed})

                def edits_at(minfo, played=script.played):
                    if not minfo["first_month_of_year"]:
                        return []
                    slots, action = played[minfo["year"]]
                    out = []
                    for name, value in zip(slots, action):
                        lever = name.split(":")[0]
                        current = minfo["settings"][name]
                        if lever in ("spend", "alloc"):
                            if value != current:
                                out.append((name, int(value)))
                        elif value:
                            out.append((name, 1))
                    return out

                final, _ = _run(self.monthly, {"spec": spec, "trial_seed": seed}, edits_at)
                self.assertEqual(final["illegal_edits"], [])
                self.assertEqual(final["record"], info["record"], (i, seed))

    def test_yearly_replay_policy_matches_every_lever_including_claim(self):
        for policy in (lambda: _Script(seed=7, claim=True), ThresholdPolicy, lambda: FixedRule("claim:alex@if-ddlt25")):
            for i, spec in enumerate(self.specs):
                if i > 1 and isinstance(policy(), FixedRule):
                    continue
                for seed in trial_seeds(5, 2):
                    _, yearly = play_episode(self.yearly, policy(), {"spec": spec, "trial_seed": seed})
                    _, monthly = play_episode(self.monthly, YearlyReplay(policy()), {"spec": spec, "trial_seed": seed})
                    self.assertEqual(monthly["record"], yearly["record"], (i, seed))

    def test_claiming_in_the_first_month_is_claiming_now(self):
        """A household whose adult is born after January: a claim edit in January starts benefits that January (the
        exact age then), where the yearly claim starts them in the birth month."""
        spec = dict(WORKER)
        person = dict(spec["people"][0], birth="1968-07", age=57)
        spec["people"] = [person]
        self.monthly.reset(options={"spec": spec, "trial_seed": 5})
        while (self.monthly.model.year, self.monthly.model.month) != (2031, 1):
            self.monthly.step(ADVANCE)
        self.monthly.step_month(["claim:0=yes"])
        ss = self.monthly.model.household.people["alex"].social_security
        self.assertEqual(tuple(ss.claim_period), (2031, 1))
        self.assertAlmostEqual(ss.withdrawal_start_age, 62.5)


class TestRandomStreams(unittest.TestCase):
    def test_edits_never_move_the_economy_or_the_deaths(self):
        env = SampledEnv(SampledConfig(**MONTH))
        for spec in [WORKER] + [h.spec for h in _four(_households(root_seed=8))]:
            prepared = prepare_trial_spec(spec)
            for seed in trial_seeds(6, 2):
                written = simulate_trial(prepared, seed)[0]
                policy = RandomPolicy(seed=seed % 1000)
                _, info = play_episode(env, policy, {"spec": spec, "trial_seed": seed})
                self.assertTrue(info["edit_log"])
                self.assertEqual(info["record"].economy_digest, written.economy_digest)
                self.assertEqual(info["record"].deaths, written.deaths)


# --------------------------------------------------------------------------------------------------
# A mid-year change takes effect from its month
# --------------------------------------------------------------------------------------------------


class TestMidYearEffects(unittest.TestCase):
    """Each lever edited mid-year changes nothing in the engine's ledger before that month (the edit's own month
    is the first that can differ) and acts from it."""

    @classmethod
    def setUpClass(cls):
        cls.env = SampledEnv(SampledConfig(**MONTH))

    def _pair(self, spec, plan, year):
        final, _ = _run(self.env, {"spec": spec, "trial_seed": 5}, _At(plan))
        self.assertEqual(final["illegal_edits"], [])
        edited = _ledger_by_month(self.env.model, year)
        _run(self.env, {"spec": spec, "trial_seed": 5})
        written = _ledger_by_month(self.env.model, year)
        return edited, written, final

    def _same_before(self, edited, written, month):
        for m in range(1, month):
            self.assertEqual(edited.get(m), written.get(m), m)

    def test_spend(self):
        edited, written, _ = self._pair(WORKER, {(2027, 7): ["spend=-10"]}, 2027)
        self._same_before(edited, written, 7)

        def living(entries):
            return sum(a for kind, _, sink, _, a in entries if kind == "spending" and sink == "living expenses")

        base = living(written[7]) * 12  # the year's base
        for m in range(7, 13):
            self.assertAlmostEqual(living(edited[m]), round(base * 0.9, 2) / 12, places=4)

    def test_alloc(self):
        edited, written, _ = self._pair(WORKER, {(2027, 5): ["alloc:0=40"]}, 2027)
        self._same_before(edited, written, 5)

        def growth(entries):
            return [a for kind, *_, a in entries if kind == "growth"]

        self.assertNotEqual(growth(edited[5]), growth(written[5]))
        model = self.env.model
        self.assertIsNotNone(model)

    def test_claim(self):
        edited, written, _ = self._pair(WORKER, {(2031, 7): ["claim:0=yes"]}, 2031)
        self._same_before(edited, written, 7)

        def benefits(entries):
            return [a for kind, source, *_, a in entries if kind == "benefit" and source == "Social Security"]

        for m in range(1, 13):
            self.assertEqual(bool(benefits(edited.get(m, []))), m >= 7, m)
        self.assertFalse(any(benefits(written.get(m, [])) for m in range(1, 13)))  # as written: claims at 67

    def test_retire(self):
        """Retirement is due in January 2033 (65, born January): a delay decided in its month keeps the wages
        flowing from that month; in 2032 the lever is not yet legal."""
        edited, written, _ = self._pair(WORKER, {(2033, 1): ["retire:0=delay"]}, 2033)

        def wages(entries):
            return [a for kind, *_, a in entries if kind == "wage"]

        self.assertTrue(wages(edited[1]) and wages(edited[12]))
        self.assertTrue(wages(written[1]))  # the retirement month's paycheck comes first
        self.assertFalse(wages(written[2]))
        _, seen = _run(self.env, {"spec": WORKER, "trial_seed": 5}, _At({(2032, 6): ["retire:0=delay"]}))
        after = next(info for year, month, _, info in seen if (year, month) == (2032, 7))
        self.assertEqual(after["illegal_edits"], ["retire:0=delay"])

    def test_retire_decided_late_in_the_due_year(self):
        """Born in July: retirement is due July 2033. A delay decided in May or in July itself is the same as one
        decided in January, and the months before are untouched."""
        spec = dict(WORKER)
        spec["people"] = [dict(WORKER["people"][0], birth="1968-07", age=57)]
        records = []
        for month in (1, 5, 7):
            edited, written, final = self._pair(spec, {(2033, month): ["retire:0=delay"]}, 2033)
            self._same_before(edited, written, 7)
            records.append(final["record"])
            self.assertTrue([e for e in edited[8] if e[0] == "wage"])
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[0], records[2])

    def test_roth(self):
        spec = compile_with_rules(WORKER, "roth:alex:22,5@now").spec
        edited, written, final = self._pair(spec, {(2027, 6): ["roth:0=skip"]}, 2027)
        self._same_before(edited, written, 12)

        def conversions(entries):
            return [e for e in entries if e[0] == "transfer" and e[3] == "2027 Roth conversion"]

        self.assertTrue(conversions(written[12]))
        self.assertFalse(conversions(edited[12]))
        self.assertEqual(final["lever_years"]["roth:alex"], (2027,))
        # In December itself the skip is still legal; once December has run there is nothing left to skip.
        december, _ = _run(self.env, {"spec": spec, "trial_seed": 5}, _At({(2027, 12): ["roth:0=skip"]}))
        self.assertEqual(december["record"], final["record"])


# --------------------------------------------------------------------------------------------------
# The edit loop
# --------------------------------------------------------------------------------------------------


class TestEditLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = SampledEnv(SampledConfig(**MONTH))

    def test_masks_after_each_edit_and_termination(self):
        env = self.env
        rng = np.random.default_rng(1)
        _, info = env.reset(options={"spec": _four(_households())[3].spec, "trial_seed": 9})
        slots = info["edit_slots"]
        edits_in_month, months = 0, 0
        while True:
            mask = env.action_masks()
            self.assertTrue(mask[ADVANCE])
            np.testing.assert_array_equal(mask, info["action_mask"])
            for index in np.flatnonzero(mask[1:]) + 1:
                name, value = env.edits[index - 1].split("=")
                self.assertNotIn(name, {e.split("=")[0] for e in info["edits_this_month"]})
                slot = env.edit_slots[slots.index(name)]
                if not slot.one_way:
                    self.assertNotEqual(slot.values.index(value), info["settings"][name])
            legal = np.flatnonzero(mask)
            action = int(rng.choice(legal))
            _, _, terminated, _, info = env.step(action)
            if terminated:
                break
            if action == ADVANCE:
                self.assertLessEqual(edits_in_month, len(slots))
                edits_in_month, months = 0, months + 1
            else:
                edits_in_month += 1
                name = env.edits[action - 1].split("=")[0]
                start = 1 + sum(len(s.values) - s.one_way for s in env.edit_slots[: slots.index(name)])
                slot = env.edit_slots[slots.index(name)]
                self.assertFalse(env.action_masks()[start : start + len(slot.values) - slot.one_way].any())
                self.assertEqual(info["edit"], env.edits[action - 1])
        self.assertGreater(months, 100)

    def test_every_edit_loop_ends(self):
        """Whatever a policy does, a month takes at most one edit per slot and then only ``advance`` is legal."""
        env = self.env
        env.reset(options={"spec": WORKER, "trial_seed": 3})
        for _ in range(len(env.edit_slots) + 1):
            legal = np.flatnonzero(env.action_masks()[1:])
            if not len(legal):
                break
            env.step(int(legal[0]) + 1)
        self.assertEqual(np.flatnonzero(env.action_masks()).tolist(), [ADVANCE])

    def test_persistence_and_setting_back(self):
        env = self.env
        _, info = env.reset(options={"spec": WORKER, "trial_seed": 3})
        _, _, _, _, info = env.step(env.edit_index("spend=-10"))
        self.assertEqual(info["settings"]["spend"], 2)
        self.assertFalse(info["action_mask"][env.edit_index("spend=+10")])  # one edit per slot a month
        for _ in range(14):
            _, _, _, _, info = env.step(ADVANCE)
            self.assertEqual(info["settings"]["spend"], 2)  # persists
        self.assertFalse(info["action_mask"][env.edit_index("spend=-10")])  # the value in force
        _, _, _, _, info = env.step(env.edit_index("spend=written"))
        self.assertEqual(info["settings"]["spend"], 0)

    def test_an_illegal_edit_counts_as_advance(self):
        env = SampledEnv(SampledConfig(**MONTH))
        _, info = env.reset(options={"spec": WORKER, "trial_seed": 5})
        start = (info["year"], info["month"])
        _, _, _, _, info = env.step(env.edit_index("claim:0=yes"))  # 58: too young
        self.assertEqual(info["illegal_edits"], ["claim:0=yes"])
        self.assertNotEqual((info["year"], info["month"]), start)
        _, _, _, _, info = env.step(999)
        self.assertEqual(info["illegal_edits"], ["999"])
        _, _, _, _, info = env.step_month(["spend=-10", "claim:0=yes", "spend=+10", "alloc:0=40"])
        self.assertEqual(info["illegal_edits"], ["claim:0=yes"])  # stops the month's edits
        self.assertEqual(info["settings"]["spend"], 2)
        self.assertEqual(info["settings"]["alloc:0"], 0)
        _, _, _, _, info = env.step_month(["no-such-edit"])
        self.assertEqual(info["illegal_edits"], ["no-such-edit"])
        with self.assertRaises(ValueError):
            env.step(np.zeros(9, dtype=np.int64))
        strict = SampledEnv(SampledConfig(strict_actions=True, **MONTH))
        strict.reset(options={"spec": WORKER, "trial_seed": 5})
        with self.assertRaises(ValueError):
            strict.step(strict.edit_index("claim:0=yes"))
        with self.assertRaises(ValueError):
            strict.step_month(["claim:0=yes"])

    def test_yearly_environment_has_no_month_interface(self):
        env = SampledEnv(SampledConfig(**FAST))
        env.reset(options={"spec": WORKER, "trial_seed": 5})
        with self.assertRaises(RuntimeError):
            env.step_month([])

    def test_determinism(self):
        options = {"spec": _four(_households())[3].spec, "trial_seed": 21, "profile": "legacy"}

        def episode(env):
            rng = np.random.default_rng(4)
            observation, info = env.reset(options=options)
            observations, rewards = [observation], []
            while True:
                action = int(rng.choice(np.flatnonzero(env.action_masks())))
                observation, reward, terminated, _, info = env.step(action)
                observations.append(observation)
                rewards.append(reward)
                if terminated:
                    return observations, rewards, info

        a = episode(self.env)
        _run(self.env, {"spec": WORKER, "trial_seed": 3}, policy=ThresholdPolicy())
        b = episode(self.env)
        c = episode(SampledEnv(SampledConfig(**MONTH)))
        for other in (b, c):
            self.assertEqual(len(a[0]), len(other[0]))
            for x, y in zip(a[0], other[0]):
                np.testing.assert_array_equal(x, y)
            self.assertEqual(a[1], other[1])
            self.assertEqual(a[2]["record"], other[2]["record"])
            self.assertEqual(a[2]["edit_log"], other[2]["edit_log"])


# --------------------------------------------------------------------------------------------------
# Observation, rewards, gymnasium
# --------------------------------------------------------------------------------------------------


class TestObservation(unittest.TestCase):
    def test_no_look_ahead_within_a_year(self):
        """With 2028's equity returns from April on cut by 10 points (after the year is drawn), every observation up to
        April's decision is the same, and later ones change."""
        env = SampledEnv(SampledConfig(**MONTH))
        policy = ThresholdPolicy()

        def run(crash):
            observation, info = env.reset(options={"spec": WORKER, "trial_seed": 11})
            seen = []
            while True:
                if crash and (info["year"], info["month"]) == (2028, 2):
                    series = env.model.economy.series(None)
                    months = series.monthly_by_year[2028]["equity_return"]
                    for m in range(3, 12):
                        months[m] -= 10.0
                seen.append(((info["year"], info["month"]), observation, info["observation"]))
                observation, _, terminated, _, info = env.step_month(policy.month_edits(observation, info))
                if terminated or info["year"] > 2029:
                    return seen

        calm, crashed = run(False), run(True)
        early = [i for i, (when, _, _) in enumerate(calm) if when <= (2028, 4)]
        for i in early:
            self.assertEqual(calm[i][0], crashed[i][0])
            np.testing.assert_array_equal(calm[i][1], crashed[i][1])
            self.assertEqual(calm[i][2], crashed[i][2])
        self.assertTrue(any(not np.array_equal(a[1], b[1]) for a, b in zip(calm[len(early) :], crashed[len(early) :])))

    def test_january_measures_are_the_yearly_ones(self):
        """Funding and the market level of a January are the yearly environment's, and the yearly observation (marks
        over year starts only) and masks are in ``info``; other months carry none."""
        cache = SimulationCache(**FAST)
        yearly, monthly = (
            SampledEnv(SampledConfig(**FAST), cache=cache),
            SampledEnv(SampledConfig(**MONTH), cache=cache),
        )
        for spec in [h.spec for h in _four(_households())]:
            _, yinfo = yearly.reset(options={"spec": spec, "trial_seed": 4})
            years = [yinfo]
            while True:
                _, _, terminated, _, yinfo = yearly.step(yearly.as_written_action)
                if terminated:
                    break
                years.append(yinfo)
            _, seen = _run(monthly, {"spec": spec, "trial_seed": 4})
            firsts = [info for *_, info in seen if info["first_month_of_year"]]
            self.assertEqual(len(firsts), len(years))
            for minfo, yinfo in zip(firsts, years):
                self.assertEqual(minfo["year_observation"], yinfo["observation"])
                self.assertEqual(minfo["observation"].funding, yinfo["observation"].funding)
                self.assertEqual(minfo["observation"].market, yinfo["observation"].market)
                np.testing.assert_array_equal(minfo["year_masks"], yinfo["action_mask"])
            others = [info for *_, info in seen if not info["first_month_of_year"]]
            self.assertTrue(all(i["year_observation"] is None and i["year_masks"] is None for i in others))

    def test_features_are_finite_and_in_bounds(self):
        env = SampledEnv(SampledConfig(**MONTH))
        for spec in [h.spec for h in _four(_households())]:
            observation, info = env.reset(options={"spec": spec, "trial_seed": 2})
            policy = RandomPolicy(seed=2)
            while True:
                self.assertTrue(np.all(np.isfinite(observation)))
                self.assertTrue(env.observation_space.contains(observation))
                observation, _, terminated, _, info = env.step(policy.act(observation, info))
                if terminated:
                    break


class TestRewards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = SimulationCache(**FAST)
        cls.spec = _four(_households())[3].spec

    def _rewards(self, env, act, seed):
        observation, info = env.reset(options={"spec": self.spec, "trial_seed": seed})
        rewards = []
        while True:
            observation, reward, terminated, _, info = env.step(act(observation, info))
            rewards.append(reward)
            if terminated:
                return rewards, info

    def test_absolute_and_dense_rewards(self):
        for reward in ("absolute", "paired_dense"):
            env = SampledEnv(SampledConfig(reward=reward, **MONTH), cache=self.cache)
            for seed in trial_seeds(5, 2):
                rewards, final = self._rewards(env, RandomPolicy(seed=seed % 100).act, seed)
                target = final["utility"] if reward == "absolute" else final["paired"]
                self.assertLessEqual(abs(sum(rewards) - target), 1e-9 * max(1.0, abs(target)))

    def test_as_written_pays_the_yearly_rewards_at_each_year_end(self):
        yearly = SampledEnv(SampledConfig(reward="absolute", **FAST), cache=self.cache)
        monthly = SampledEnv(SampledConfig(reward="absolute", **MONTH), cache=self.cache)
        seed = trial_seeds(7, 1)[0]
        written, _ = self._rewards(yearly, AsWritten().act, seed)
        paid, _ = self._rewards(monthly, lambda o, i: ADVANCE, seed)
        self.assertEqual([r for r in paid[:-1] if r != 0.0], [r for r in written[:-1] if r != 0.0])
        dense = SampledEnv(SampledConfig(reward="paired_dense", **MONTH), cache=self.cache)
        rewards, _ = self._rewards(dense, lambda o, i: ADVANCE, seed)
        self.assertTrue(all(r == 0.0 for r in rewards))


class TestGymnasium(unittest.TestCase):
    def test_check_env(self):
        from gymnasium.utils.env_checker import check_env

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            check_env(SampledEnv(SampledConfig(households=6, **MONTH)), skip_render_check=True)
        self.assertEqual([str(w.message) for w in caught if "gymnasium" in str(w.filename)], [])


# --------------------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------------------


class TestPolicies(unittest.TestCase):
    def test_monthly_policies_play_and_as_written_scores_zero(self):
        households = [h.spec for h in _four(_households())[:2]]
        env = SampledEnv(SampledConfig(**MONTH))
        written = evaluate_policy(AsWritten(), households, 2, env=env)
        self.assertTrue(all(e.paired == 0.0 for e in written.episodes))
        made = evaluate_policy(ThresholdPolicy(), households[:1], 1, cadence="month", levers="spend")
        self.assertEqual(len(made.episodes), 1)  # an environment of its own, deciding monthly
        for policy in (ThresholdPolicy(), FixedRule("spend:hh:-10@if-fundlt15"), RandomPolicy(seed=1)):
            result = evaluate_policy(policy, households, 2, env=env)
            self.assertEqual(len(result.episodes), 4)
            self.assertTrue(all(math.isfinite(e.paired) for e in result.episodes))

    def test_threshold_edits_only_when_its_target_moves(self):
        env = SampledEnv(SampledConfig(**MONTH))
        final, seen = _run(env, {"spec": _four(_households())[3].spec, "trial_seed": 4}, policy=ThresholdPolicy())
        policy = ThresholdPolicy()
        for _, _, observation, info in seen:
            for edit in policy.month_edits(observation, info):
                name, value = edit.split("=")
                self.assertNotEqual(
                    info["settings"][name], env.edit_slots[info["edit_slots"].index(name)].values.index(value)
                )
        self.assertLess(len(final["edit_log"]), len(seen))

    def test_a_vector_policy_cannot_be_replayed(self):
        class Vector(Policy):
            reads_vector = True

        with self.assertRaises(ValueError):
            YearlyReplay(Vector())


# --------------------------------------------------------------------------------------------------
# More levers through a provider
# --------------------------------------------------------------------------------------------------


class _ToyBound(BoundLevers):
    """A lever that changes nothing in the engine: it records what it was set to."""

    def __init__(self, adults):
        self.adults, self.value, self.applied = tuple(adults), 0, []

    def target(self, slot):
        return self.adults[0] if slot == "toy:0" else (self.adults[1] if len(self.adults) > 1 else None)

    def setting(self, slot):
        return self.value if slot == "toy:0" else 0

    def legal(self, model, slot, value):
        return int(model.month) != 3  # never in March

    def apply(self, model, slot, value):
        self.value = value
        self.applied.append((int(model.year), int(model.month), slot, value))

    def features(self, model):
        return [self.value / 2.0]


class _ToyProvider(LeverProvider):
    def slots(self):
        return (EditSlot("toy:0", "toy", ("written", "low", "high")), EditSlot("toy:1", "toy", ("no", "go"), True))

    def feature_names(self):
        return ("toy_setting",)

    def bind(self, model, data, adults):
        self.bound = _ToyBound(adults)
        return self.bound


class TestProviders(unittest.TestCase):
    def test_a_provider_adds_edits_masks_features_and_persistence(self):
        provider = _ToyProvider()
        env = SampledEnv(SampledConfig(levers="spend", lever_providers=(provider,), **MONTH))
        self.assertEqual(env.edits[len(SPEND_LEVELS) :], ("toy:0=written", "toy:0=low", "toy:0=high", "toy:1=go"))
        self.assertEqual(env.observation_space.shape, (len(MONTH_FEATURE_NAMES) + 1,))
        observation, info = env.reset(options={"spec": WORKER, "trial_seed": 5})
        mask = info["action_mask"]
        self.assertEqual(
            [env.edits[i - 1] for i in np.flatnonzero(mask[1:]) + 1 if env.edits[i - 1].startswith("toy")],
            ["toy:0=low", "toy:0=high"],  # not the value in force; toy:1 has no target in a single household
        )
        observation, _, _, _, info = env.step(env.edit_index("toy:0=high"))
        self.assertEqual(observation[-1], 1.0)
        self.assertEqual(info["settings"]["toy:0"], 2)
        self.assertFalse(info["action_mask"][env.edit_index("toy:0=low")])
        while True:
            _, _, terminated, _, info = env.step_month(["toy:0=low"] if info["month"] in (3, 4) else [])
            if terminated:
                break
            if (info["year"], info["month"]) == (2026, 4):
                self.assertEqual(info["illegal_edits"], ["toy:0=low"])  # March: not legal
                self.assertEqual(info["settings"]["toy:0"], 2)
        self.assertEqual(provider.bound.applied, [(2026, 1, "toy:0", 2), (2026, 4, "toy:0", 1)])
        self.assertEqual([t for *_, t in info["edit_log"]], ["toy:0=high", "toy:0=low"])
        self.assertEqual(info["record"], simulate_trial(prepare_trial_spec(WORKER), 5)[0])  # it touched nothing


if __name__ == "__main__":
    unittest.main()
