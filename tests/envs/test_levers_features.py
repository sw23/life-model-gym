# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The levers' observation features: every family says what separates a good edit from an equally legal bad one,
reading them moves nothing, and those of the families the registry takes over follow the registry's edits."""

import copy
import functools
import unittest
import warnings

import numpy as np

from life_model_gym.envs.levers import REGISTRY
from life_model_gym.envs.levers.catalogue import catalogue_env_config
from life_model_gym.envs.levers.features import FEATURES
from life_model_gym.envs.levers.provider import RegistryProvider
from life_model_gym.envs.sampled_env import SampledEnv
from life_model_gym.envs.spec_env import MONTH_FEATURE_NAMES
from tests.envs.test_levers_builder import BORROWER, COUPLE, OWNERS, RETIRING, SINGLE, ready

SEED = 31
#: Families the base observation already describes: only their setting is added.
NO_FACTS = {"spend", "order"}


@functools.cache
def env() -> SampledEnv:
    return SampledEnv(catalogue_env_config())


@functools.cache
def names() -> tuple[str, ...]:
    return MONTH_FEATURE_NAMES + tuple(n for p in env().config.lever_providers for n in p.feature_names())


def start(data: dict) -> dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        observation, _ = env().reset(options={"spec": data, "trial_seed": SEED})
    return dict(zip(names(), observation.tolist()))


def edit(token: str) -> dict[str, float]:
    observation, _, _, _, info = env().step(env().edit_index(token))
    assert info["edit"] == token
    return dict(zip(names(), observation.tolist()))


def advance(edits=()) -> dict[str, float]:
    observation, *_ = env().step_month(list(edits))
    return dict(zip(names(), observation.tolist()))


def with_mortgage_rate(data: dict, rate: float) -> dict:
    data = copy.deepcopy(data)
    home = next(h for p in data["people"] for h in p.get("housing", ()) if h.get("mortgage"))
    home["mortgage"]["rate_pct"] = rate
    return data


class Layout(unittest.TestCase):
    def test_every_family_says_something(self):
        self.assertEqual(set(REGISTRY) - set(FEATURES), NO_FACTS)
        self.assertEqual(set(FEATURES) - set(REGISTRY), set())

    def test_the_names_match_the_values_in_bounds_for_every_household_and_month(self):
        self.assertEqual(len(names()), env().observation_space.shape[0])
        self.assertEqual(len(set(names())), len(names()))
        seen = np.zeros(len(names()), dtype=bool)
        for index in (COUPLE, RETIRING, OWNERS, SINGLE, 5, 13, 26):
            start(ready(index, 3))
            done = False
            while not done:
                observation, _, done, _, _ = env().step_month()
                self.assertTrue(np.isfinite(observation).all())
                self.assertTrue(((observation >= -1.2) & (observation <= 1.2)).all())
                seen |= observation != 0
        # Most families have a target somewhere in these households, so a feature stuck at zero would show.
        told = {n.split(":")[0] for n, s in zip(names(), seen) if s and ":" in n}
        self.assertGreaterEqual(len(told), 22, sorted(set(REGISTRY) - told))


class WhatTheyTell(unittest.TestCase):
    def test_two_mortgages_equally_legal_to_refinance_look_different(self):
        low, low_mask = start(with_mortgage_rate(ready(BORROWER), 3.0)), env().action_masks()
        high, high_mask = start(with_mortgage_rate(ready(BORROWER), 9.0)), env().action_masks()
        np.testing.assert_array_equal(low_mask, high_mask)
        self.assertTrue(high_mask[env().edit_index("refi:0=30")])
        self.assertLess(low["refi:0_rate_gap"], 0)
        self.assertGreater(high["refi:0_rate_gap"], 0)
        self.assertAlmostEqual(high["refi:0_rate_gap"] - low["refi:0_rate_gap"], 6 / 5, places=5) if high[
            "refi:0_rate_gap"
        ] < 1 and low["refi:0_rate_gap"] > -1 else None
        self.assertGreater(high["refi:0_yearly_saving_to_costs"], low["refi:0_yearly_saving_to_costs"])
        self.assertAlmostEqual(high["extra:0_rate"] - low["extra:0_rate"], 6 / 20, places=5)

    def test_the_unclaimed_match_closes_as_the_deferral_rises(self):
        data = copy.deepcopy(ready(COUPLE))
        account = next(a for p in data["people"] for a in p["accounts"] if a["kind"] == "401k")
        account.update(match_tiers=[{"match_pct": 100, "up_to_pay_pct": 6}], pretax_contrib_pct=0, roth_contrib_pct=0)
        account.pop("company_match_pct", None)
        before = start(data)
        slot = next(n[: -len("_unclaimed_match")] for n in names() if n.endswith("_unclaimed_match") and before[n] > 0)
        self.assertAlmostEqual(before[f"{slot}_unclaimed_match"], 0.6, places=5)
        after = edit(f"{slot}=10,pre")
        self.assertEqual(after[f"{slot}_unclaimed_match"], 0)
        self.assertAlmostEqual(after[f"{slot}_pretax_pct"], 0.4, places=5)

    def test_a_payment_out_of_cash_shows_in_the_same_month(self):
        data = ready(OWNERS)
        before = start(data)
        slot = next(n[: -len("_spare_cash")] for n in names() if n.startswith("lump:") and before[n] > 0
                    and n.endswith("_spare_cash"))  # fmt: skip
        self.assertGreater(before[f"{slot}_present"], 0)
        self.assertLess(advance([f"{slot}=100"])[f"{slot}_spare_cash"], before[f"{slot}_spare_cash"])


class RegistryFamilies(unittest.TestCase):
    """The families the registry takes over from the environment's built-in slots."""

    def test_an_allocation_edit_is_seen_and_undone(self):
        before = start(ready(COUPLE))
        after = edit("alloc:0=40")
        self.assertAlmostEqual(after["alloc:0_equity"], 0.4, places=5)
        self.assertGreater(after["alloc:0_setting"], 0)
        self.assertNotAlmostEqual(before["alloc:0_equity"], 0.4)
        advance()
        self.assertAlmostEqual(edit("alloc:0=written")["alloc:0_equity"], before["alloc:0_equity"], places=2)

    def test_a_retirement_delay_moves_the_date_and_counts(self):
        before = start(ready(RETIRING, 5))  # retires in November 2028
        self.assertAlmostEqual(before["retire:0_due"], (2 + 10 / 12) / 10, places=2)
        now = before
        while env().model.year < 2028:
            now = advance()
        after = edit("retire:0=delay")
        self.assertAlmostEqual(after["retire:0_due"] - now["retire:0_due"], 0.1, places=5)
        self.assertAlmostEqual(after["retire:0_delays"] - now["retire:0_delays"], 1 / 3, places=5)
        env().close()

    def test_a_claim_and_a_conversion_are_seen(self):
        data = ready(26, 4)  # a retired renter
        before = start(data)
        legal = env().action_masks()
        token = "roth:0=b12"
        self.assertTrue(legal[env().edit_index(token)])
        self.assertEqual((before["roth:0_filled"], edit(token)["roth:0_filled"]), (0, 1))
        waiting = start(ready(RETIRING, 5))
        if waiting["claim:0_present"]:
            self.assertGreater(waiting["claim:0_due"], 0)
            self.assertLess(advance()["claim:0_due"], waiting["claim:0_due"])


class Provider(unittest.TestCase):
    def test_a_smaller_layout_has_its_own_names(self):
        provider = RegistryProvider(families=("refi", "sweep"), slots={"sweep": 1})
        self.assertEqual(
            provider.feature_names(),
            ("refi:0_present", "refi:0_rate_gap", "refi:0_balance", "refi:0_term", "refi:0_yearly_saving_to_costs",
             "sweep:0_present", "sweep:0_setting", "sweep:0_cash"),
        )  # fmt: skip


if __name__ == "__main__":
    unittest.main()
