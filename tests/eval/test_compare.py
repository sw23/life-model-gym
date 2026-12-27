# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the per-episode helpers: slot use counted only where a value other than as written is legal and
taken, pooled and paired differences episode by episode, and the bootstrap summary."""

import unittest

import numpy as np

from life_model_gym.baselines.policies import Policy
from life_model_gym.envs.spec_env import SPEND_LEVELS, slot_names
from life_model_gym.eval.compare import Recording, paired, summarize, use_shares

SLOTS = slot_names("all")


class _Fixed(Policy):
    def __init__(self, action):
        self.action = np.asarray(action, dtype=np.int64)

    def act(self, observation, info):
        return self.action


def _info(legal_one_way):
    masks = []
    for name in SLOTS:
        lever = name.split(":")[0]
        mask = np.ones({"spend": len(SPEND_LEVELS), "alloc": 5}.get(lever, 2), dtype=bool)
        if lever in ("claim", "retire", "roth") and name not in legal_one_way:
            mask[1:] = False
        masks.append(mask)
    return {"slots": SLOTS, "action_mask": np.concatenate(masks)}


class RecordingTests(unittest.TestCase):
    def test_counts_legal_years_and_taken_values(self):
        action = np.zeros(len(SLOTS), dtype=np.int64)
        action[SLOTS.index("spend")] = 2
        action[SLOTS.index("retire:0")] = 1
        action[SLOTS.index("claim:0")] = 1  # not legal: played as written, not counted
        recording = Recording(_Fixed(action))
        recording.reset({})
        recording.act(None, _info({"retire:0"}))
        recording.act(None, _info(set()))
        self.assertEqual(recording.use["spend"], [2, 2])
        self.assertEqual(recording.use["retire:0"], [1, 1])
        self.assertEqual(recording.use["alloc:0"], [0, 2])
        self.assertNotIn("claim:0", recording.use)


def _result(seed, rows):
    return {"household_seed": seed, "rows": rows}


class PairingTests(unittest.TestCase):
    def setUp(self):
        def r(values, use=None):
            return [{"paired": v, "use": use or {}} for v in values]

        self.results = [
            _result(1, {"a": r([1.0, 3.0]), "b": r([3.0, 5.0]), "c": r([0.0, 0.0], {"spend": [1, 2]})}),
            _result(2, {"a": r([2.0, 2.0]), "b": r([2.0, 4.0]), "c": r([1.0, 1.0], {"spend": [2, 2]})}),
        ]

    def test_means_over_policies_minus_another_set(self):
        pairs = paired(self.results, ["a", "b"], ["c"])
        self.assertEqual(pairs, [(1, 2.0), (1, 4.0), (2, 1.0), (2, 2.0)])
        self.assertEqual(paired(self.results, ["a"], households={2}), [(2, 2.0), (2, 2.0)])

    def test_summary_and_use(self):
        summary = summarize(paired(self.results, ["a"]))
        self.assertEqual((summary["episodes"], summary["households"]), (4, 2))
        self.assertAlmostEqual(summary["mean"], 2.0)
        self.assertLessEqual(summary["lo"], summary["mean"])
        self.assertGreaterEqual(summary["hi"], summary["mean"])
        self.assertEqual(use_shares(self.results, ["c"])["spend"], {"share": 6 / 8, "chosen": 6, "legal": 8})
        self.assertEqual(summarize([])["episodes"], 0)


if __name__ == "__main__":
    unittest.main()
