# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The lever registry inside the monthly decision environment (``RegistryProvider`` as a lever provider).

* With the provider attached and no edit, an episode is the plain monthly environment's (and ``simulate_trial``'s).
* An edit through the environment in month ``m`` gives exactly the record of the package's own driver with the same
  edit in month ``m``.
* The provider pickles; the environment's masks never offer a registry edit the levers refuse.
"""

import functools
import pickle
import random
import unittest
import warnings

from life_model_gym.envs.levers import lever_ready_spec, run_schedule
from life_model_gym.envs.levers.provider import RegistryProvider
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
from life_model_gym.eval.lever_checks import record_diff, shorter
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.trials import prepare_trial_spec, simulate_trial

MONTHLY = {"cadence": "month", "levers": "spend", "reference_trials": 2}
SEED = 31


@functools.cache
def _seeds() -> tuple[int, ...]:
    return tuple(split_household_seeds("train", 0, 12))


@functools.cache
def ready(index: int, years: int = 4) -> dict:
    return lever_ready_spec(shorter(draw_household("train", _seeds()[index]).spec, years))


@functools.cache
def environment(with_provider: bool = True) -> SampledEnv:
    providers = (RegistryProvider(),) if with_provider else ()
    return SampledEnv(SampledConfig(lever_providers=providers, **MONTHLY))


def episode(env: SampledEnv, data: dict, edits_at=None, seed: int = SEED):
    """Run one monthly episode: ``edits_at(month index, info) -> edit tokens`` each month. The final ``info``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = env.reset(options={"spec": data, "trial_seed": seed})
        month = 0
        while True:
            edits = edits_at(month, info) if edits_at else []
            _, _, terminated, _, info = env.step_month(edits)
            if info.get("illegal_edits"):
                raise AssertionError(f"illegal through the environment: {info['illegal_edits']}")
            month += 1
            if terminated:
                return info


class WithTheProvider(unittest.TestCase):
    def test_no_edit_is_the_plain_environment(self):
        for index in (0, 3, 6):
            data = ready(index)
            attached = episode(environment(True), data)["record"]
            plain = episode(environment(False), data)["record"]
            self.assertEqual(attached, plain)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.assertEqual(attached, simulate_trial(prepare_trial_spec(data), SEED)[0])

    def test_an_edit_through_the_environment_is_the_drivers(self):
        # (household, month index, environment token): the driver plays the slot's target in spec order.
        cases = [
            (3, 7, "k401:0=max,pre"),
            (3, 7, "k401:1=15,roth"),
            (3, 7, "ira:0=roth"),
            (3, 7, "extra:0=500"),
            (3, 7, "prepay:0=100"),
            (3, 7, "save:0=10"),
            (3, 7, "lump:0=100"),
            (3, 7, "sweep:0=6"),
            (5, 3, "card:0=full"),
            (5, 7, "hsa:0=max"),
            (0, 7, "order:0=pretax"),
        ]
        env = environment(True)
        for index, month, token in cases:
            data = ready(index)
            with self.subTest(token=token):
                final = episode(env, data, lambda m, info, month=month, token=token: [token] if m == month else [])
                self.assertEqual([t for *_, t in final["edit_log"]], [token])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    schedule = functools.partial(_first, month=month, token=token)
                    record, _, levers = run_schedule(data, SEED, schedule, lever_ready=False)
                self.assertEqual(len(levers.history), 1)
                self.assertEqual(final["record"], record, record_diff(final["record"], record))

    def test_the_provider_pickles(self):
        provider = RegistryProvider(slots={"extra": 2})
        copy = pickle.loads(pickle.dumps(provider))
        self.assertEqual(copy.slots(), provider.slots())
        env = SampledEnv(SampledConfig(lever_providers=(copy,), **MONTHLY))
        self.assertIn("k401:0=max,pre", env.edits)
        self.assertIn("extra:1=written", env.edits)
        self.assertNotIn("prepay:0=none", env.edits)  # a one-way slot has no value-0 edit

    def test_masks_offer_only_legal_registry_edits(self):
        env = environment(True)
        names = {slot.name for slot in RegistryProvider().slots()}
        for index in (3, 6, 7):
            chooser = random.Random(index)
            data = ready(index, years=3)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, info = env.reset(options={"spec": data, "trial_seed": SEED})
                applied = 0
                while True:
                    for _ in range(chooser.randint(0, 3)):
                        mask = env.action_masks()
                        offered = [
                            i for i in range(1, len(mask)) if mask[i] and env.edits[i - 1].split("=")[0] in names
                        ]
                        if not offered:
                            break
                        _, _, _, _, info = env.step(chooser.choice(offered))
                        self.assertNotIn("illegal_edits", info)
                        applied += 1
                    _, _, terminated, _, info = env.step(0)
                    self.assertFalse(info.get("illegal_edits"))
                    if terminated:
                        break
            self.assertGreater(applied, 10)


class CachedLegality(unittest.TestCase):
    def test_an_edit_of_the_environments_own_lever_is_seen(self):
        # A spending change is the environment's edit, and moves the cash reserve a lump sum must leave.
        env = environment(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            moved = 0
            for index in range(12):
                env.reset(options={"spec": ready(index), "trial_seed": SEED})
                for month in range(18):
                    before = env.action_masks()
                    if not before[env.edit_index("spend=+20")]:
                        break
                    env.step(env.edit_index("spend=+20" if month % 2 == 0 else "spend=-20"))
                    after = env.action_masks()
                    bound = env._bound[1]
                    for i, token in enumerate(env.edits, start=1):
                        name, _, value = token.partition("=")
                        if name in bound.slots and bound.target(name) is not None:
                            edit = bound._edit(name, bound.slots[name].values.index(value))
                            if after[i]:
                                self.assertTrue(bound.levers.legal(edit), token)
                            moved += before[i] != after[i]
                    env.step(0)
        self.assertGreater(moved, 0)

    def test_the_cache_always_agrees_with_the_levers(self):
        # Random legal edits of every family, several a month: after each, every slot's cached legal values and
        # setting equal what the levers say when asked afresh (an edit forgets only the families it can change).
        from life_model_gym.actions.steps import spec_data
        from life_model_gym.envs.levers import LiveTrial

        provider = RegistryProvider(builtin=True)
        for index in (2, 3, 6, 7):
            chooser = random.Random(index)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run = LiveTrial(prepare_trial_spec(ready(index, years=3)), SEED)
                bound = provider.bind(run.model, spec_data(run.model.household.spec))
                checked = 0
                while not run.finished:
                    bound.begin_month(run.model)
                    for _ in range(chooser.randint(0, 3)):
                        offered = [
                            (name, v)
                            for name, slot in bound.slots.items()
                            for v in range(len(slot.values))
                            if bound.legal(run.model, name, v) and (slot.one_way or v != bound.setting(name))
                        ]
                        if not offered:
                            break
                        bound.apply(run.model, *chooser.choice(offered))
                        for name, slot in bound.slots.items():
                            fresh = bound._read_setting(name)
                            self.assertEqual(bound.setting(name), fresh, name)
                            for v in range(len(slot.values)):
                                edit = bound._edit(name, v)
                                expected = edit is not None and bound.levers.legal(edit)
                                self.assertEqual(bound.legal(run.model, name, v), expected, (name, v))
                                checked += 1
                    run.step_month()
            self.assertGreater(checked, 1000)


def _first(run, *, month, token):
    """The driver's edit of a provider token: the slot's first target in spec order."""
    if run.month_index != month:
        return []
    slot, value = token.split("=")
    family, index = slot.split(":")
    return [f"{family}:{run.levers.targets(family)[int(index)]}:{value}"]


if __name__ == "__main__":
    unittest.main()
