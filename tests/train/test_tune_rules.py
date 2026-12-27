# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the cross-entropy tuner: the parameter space, the method on a synthetic objective (improvement, bounds,
ordering, determinism, resuming, the stopping rule), the episode sets and their splits, the rule-policy file, and
one tiny run on the environment."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from life_model_gym.baselines.policies import ThresholdPolicy
from life_model_gym.envs.episodes import reserved_seeds
from life_model_gym.envs.spec_env import SPEND_LEVELS
from life_model_gym.guards import PrivateSourceError
from life_model_gym.households.splits import split_of_seed
from life_model_gym.train.tune_rules import (
    CEMSettings,
    CrossEntropy,
    RulePolicyError,
    TuneConfig,
    derived_seeds,
    load_rule_policy,
    merge_split,
    run_cem,
    save_rule_policy,
    threshold_space,
    train_batch,
    tune,
    validation_set,
)

SPACE = threshold_space()
NAMES = SPACE.names
#: A target inside the bounds: thresholds 4, 12, 30; levels -20, 5, 30, 100; equity 70, 0, 10; allocation on.
TARGET = np.array([4.0, 12.0, 30.0, -20.0, 5.0, 30.0, 100.0, 70.0, 0.0, 10.0, 1.0])


def synthetic(rows: np.ndarray) -> np.ndarray:
    """A noiseless objective, best at :data:`TARGET` (scaled squared distance, plus a bonus per right level)."""
    low, high = SPACE.bounds()
    scaled = (np.asarray(rows) - TARGET) / (high - low)
    return -np.sum(scaled**2, axis=-1)


class Recorder:
    """A training function that records every candidate it scores (and can fail at a generation)."""

    def __init__(self, fail_at=None):
        self.seen, self.fail_at = [], fail_at

    def train(self, rows, generation):
        if generation == self.fail_at:
            raise KeyboardInterrupt("interrupted")
        self.seen.append((generation, np.array(rows)))
        return synthetic(rows)

    @staticmethod
    def validate(vector, generation):
        return {"mean": float(synthetic(vector[None, :])[0]), "se": 0.0, "values": [float(synthetic(vector[None])[0])]}


def _timeless(state):
    """The state without wall times (which differ between runs)."""
    out = json.loads(json.dumps(state, sort_keys=True))
    for entry in out.get("history", []):
        entry.pop("seconds", None)
    if "best" in out:
        out["best"].pop("seconds", None)
    return out


def _run(state_path=None, generations=25, recorder=None, seed=3, patience=None):
    recorder = recorder or Recorder()
    state = run_cem(
        SPACE,
        recorder.train,
        recorder.validate,
        generations=generations,
        settings=CEMSettings(candidates=24),
        seed=seed,
        init_mean=ThresholdPolicy.default_params(),
        state_path=state_path,
        identity={"test": 1},
        patience=patience,
    )
    return state, recorder


class TestParamSpace(unittest.TestCase):
    def test_repair(self):
        x = np.array([50.0, 5.0, -3.0, -13.0, 4.9, 17.5, 99.0, 30.0, -40.0, 0.0, 0.4])
        repaired = SPACE.repair(x)
        low, high = SPACE.bounds()
        self.assertTrue(np.all(repaired >= low) and np.all(repaired <= high))
        self.assertEqual(list(repaired[:3]), [0.0, 5.0, 50.0])  # clipped, then sorted
        self.assertEqual(list(repaired[3:7]), [-15.0, 5.0, 15.0, 100.0])  # nearest level, the lower at a tie
        self.assertEqual(repaired[10], 0.0)
        self.assertEqual(list(x[:3]), [50.0, 5.0, -3.0])  # the input is not changed

    def test_threshold_space_matches_the_policy(self):
        low, high = ThresholdPolicy.bounds()
        self.assertEqual(NAMES, ThresholdPolicy.PARAM_NAMES)
        np.testing.assert_array_equal(SPACE.bounds()[0], low)
        np.testing.assert_array_equal(SPACE.bounds()[1], high)
        self.assertEqual(dict(SPACE.categorical)["alloc_on"], (0.0, 1.0))
        self.assertEqual(dict(SPACE.categorical)["spend_t1_t2"], tuple(map(float, sorted(SPEND_LEVELS))))

    def test_start_is_the_mode(self):
        cem = CrossEntropy(SPACE, CEMSettings(), ThresholdPolicy.default_params())
        np.testing.assert_array_equal(cem.policy_vector(), ThresholdPolicy.default_params())


class TestBandMoves(unittest.TestCase):
    def test_merge_split_keeps_the_form_and_can_insert_a_band(self):
        trap = ThresholdPolicy.default_params().copy()
        trap[:7] = [3.5, 8.0, 45.0, -10.0, 20.0, 20.0, 20.0]  # two redundant bands at +20
        rng = np.random.default_rng(0)
        levels = set(map(float, SPEND_LEVELS))
        inserted = 0
        for _ in range(400):
            moved = merge_split(SPACE, trap, rng)
            self.assertTrue(np.all(np.diff(moved[:3]) >= 0))
            self.assertTrue(set(moved[3:7]) <= levels)
            np.testing.assert_array_equal(moved[7:], trap[7:])  # only the band rule moves
            # A deep cut inserted below the others, the rest kept: what a single-parameter change cannot reach.
            if moved[3] == -20.0 and moved[4] == -10.0 and moved[0] < moved[1] <= 3.5 < moved[2]:
                inserted += 1
        self.assertGreater(inserted, 0)


class TestMethod(unittest.TestCase):
    def test_improves_a_synthetic_objective_within_bounds_and_order(self):
        state, recorder = _run()
        history = state["history"]
        self.assertGreater(history[-1]["validation_mean"], history[0]["validation_mean"] + 0.1)
        best = np.array(state["best"]["params"])
        self.assertLess(np.max(np.abs(best[:3] - TARGET[:3])), 3.0)  # thresholds within 3 years
        grid = sorted(SPEND_LEVELS)
        for found, target in zip(best[3:7], TARGET[3:7]):  # every level found, or the one beside it
            self.assertLessEqual(abs(grid.index(int(found)) - grid.index(int(target))), 1)
        self.assertEqual(best[10], 1.0)
        low, high = SPACE.bounds()
        levels = set(map(float, SPEND_LEVELS))
        for _, rows in recorder.seen:
            self.assertTrue(np.all(rows >= low) and np.all(rows <= high))
            self.assertTrue(np.all(np.diff(rows[:, :3], axis=1) >= 0))
            self.assertTrue(set(rows[:, 3:7].ravel()) <= levels)
            self.assertTrue(set(rows[:, 10]) <= {0.0, 1.0})
        for entry in history:
            self.assertTrue(np.all(np.diff(entry["params"][:3]) >= 0))

    def test_returns_the_best_validated_vector(self):
        state, _ = _run(generations=6)
        validated = [(e["validation_mean"], e["generation"], "mean") for e in state["history"]]
        validated += [
            (e["elite"]["validation_mean"], e["generation"], "elite") for e in state["history"] if e.get("elite")
        ]
        best = max(validated, key=lambda v: v[0])
        self.assertEqual((state["best"]["generation"], state["best"]["source"]), best[1:])
        self.assertEqual(state["best"]["validation_mean"], best[0])
        self.assertIn(state["best"]["key"], state["validation_values"])
        self.assertEqual(state["history"][0]["generation"], 0)
        self.assertEqual(state["history"][0]["params"], list(ThresholdPolicy.default_params()))

    def test_deterministic_for_a_seed(self):
        a, _ = _run(generations=5)
        b, _ = _run(generations=5)
        c, _ = _run(generations=5, seed=4)
        self.assertEqual(_timeless(a), _timeless(b))
        self.assertNotEqual(a["history"][-1]["params"], c["history"][-1]["params"])

    def test_resumes_to_the_same_result(self):
        whole, _ = _run(generations=6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            with self.assertRaises(KeyboardInterrupt):
                _run(state_path=path, generations=6, recorder=Recorder(fail_at=4))
            self.assertEqual(json.loads(path.read_text())["generation"], 3)
            resumed, recorder = _run(state_path=path, generations=6)
            self.assertEqual([g for g, _ in recorder.seen], [4, 5, 6])
            with self.assertRaises(ValueError):  # another run's state is refused
                run_cem(
                    SPACE,
                    Recorder().train,
                    Recorder.validate,
                    generations=6,
                    settings=CEMSettings(candidates=24),
                    seed=3,
                    init_mean=ThresholdPolicy.default_params(),
                    state_path=path,
                    identity={"test": 2},
                )
            state = json.loads(path.read_text())
            state["cem"]["probs"][0].pop()  # a run over a menu with one value fewer
            path.write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, "other parameter values"):
                _run(state_path=path, generations=7)
        resumed, whole = _timeless(resumed), _timeless(whole)
        for key in ("history", "best", "cem", "validation_values"):
            self.assertEqual(resumed[key], whole[key], key)

    def test_no_early_stop_before_half(self):
        recorder = Recorder()
        flat = {"mean": 0.0, "se": 0.0, "values": [0.0]}
        state = run_cem(
            SPACE,
            lambda rows, g: np.zeros(len(rows)),
            lambda vector, g: flat,
            generations=10,
            settings=CEMSettings(candidates=4),
            seed=0,
            init_mean=ThresholdPolicy.default_params(),
            patience=1,
        )
        self.assertEqual(state["generation"], 5)  # the first generation allowed to stop: half of 10
        self.assertIn("after generation 5", state["stopped"])
        self.assertEqual(state["best"]["generation"], 0)  # ties keep the earliest
        del recorder


class TestEpisodeSets(unittest.TestCase):
    def setUp(self):
        self.config = TuneConfig(seed=2, households=6, futures=2, train_pool=20, val_households=5, val_futures=2,
                                 allow_small=True)  # fmt: skip
        self.seeds = derived_seeds(2)
        self.reserved = sorted(reserved_seeds())

    def test_validation_is_disjoint_from_training_and_the_train_split(self):
        validation = validation_set(self.config, self.seeds, self.reserved)
        val_households = {h for h, _ in validation.households}
        val_episodes = {(h, s) for h, eps in validation.households for s, _ in eps}
        self.assertTrue(all(split_of_seed(h) == "validation" for h in val_households))
        batches = [train_batch(self.config, g, self.seeds, self.reserved) for g in range(1, 6)]
        for batch in batches:
            households = {h for h, _ in batch.households}
            self.assertTrue(all(split_of_seed(h) == "train" for h in households))
            self.assertFalse(households & val_households)
            self.assertFalse({(h, s) for h, eps in batch.households for s, _ in eps} & val_episodes)
            self.assertEqual(len(batch.households), 6)
            for _, eps in batch.households:
                self.assertFalse({s for s, _ in eps} & set(self.reserved))
        # Resampled each generation, the same for the same generation.
        self.assertNotEqual(batches[0].households, batches[1].households)
        self.assertEqual(train_batch(self.config, 1, self.seeds, self.reserved).households, batches[0].households)

    def test_minimum_validation_size(self):
        with self.assertRaises(ValueError):
            TuneConfig(val_households=59)
        with self.assertRaises(ValueError):
            TuneConfig(val_futures=3)
        TuneConfig(val_households=60, val_futures=4)

    def test_derived_seeds(self):
        self.assertEqual(derived_seeds(5), derived_seeds(5))
        self.assertNotEqual(derived_seeds(5), derived_seeds(6))
        longer = derived_seeds(5, ("train_root", "validation_root", "validation_trial_root", "more"))
        self.assertEqual({k: longer[k] for k in derived_seeds(5)}, derived_seeds(5))


class TestRulePolicyFile(unittest.TestCase):
    def test_round_trip_and_tamper(self):
        params = ThresholdPolicy.default_params() + np.array([1.5, 0, 0, 0, 10, 0, 0, -5, 0, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            path = save_rule_policy(Path(tmp) / "rules.json", params, {"seeds": {"seed": 1}, "name": "rules"})
            policy, data = load_rule_policy(path)
            np.testing.assert_array_equal(policy.to_params(), SPACE.repair(params))
            self.assertEqual(data["format"], "life-model-rule-policy")
            self.assertTrue(data["checksum"].startswith("sha256:"))
            self.assertEqual(policy.name, "rules")
            tampered = json.loads(path.read_text())
            tampered["params"]["t1"] = 11.0
            path.write_text(json.dumps(tampered))
            with self.assertRaises(RulePolicyError):
                load_rule_policy(path)
            outside = dict(tampered)
            outside["params"] = dict(tampered["params"], t1=-5.0)
            body = {k: v for k, v in outside.items() if k != "checksum"}
            from life_model_gym.train.tune_rules import _checksum

            outside["checksum"] = _checksum(body)
            path.write_text(json.dumps(outside))
            with self.assertRaises(RulePolicyError):
                load_rule_policy(path)
            private = Path(tmp) / "my-models" / "rules.json"
            private.parent.mkdir()
            private.write_text("{}")
            with self.assertRaises(PrivateSourceError):
                load_rule_policy(private)


class TestTinyRun(unittest.TestCase):
    def test_tune_writes_a_loadable_policy_and_resumes(self):
        config = TuneConfig(seed=1, generations=1, candidates=2, households=1, futures=1, train_pool=3,
                            val_households=1, val_futures=1, workers=1, reference_trials=2,
                            allow_small=True)  # fmt: skip
        with tempfile.TemporaryDirectory() as tmp:
            result = tune(config, name="tiny", checkpoints=Path(tmp) / "c", reports=Path(tmp) / "r")
            policy, data = load_rule_policy(result["policy_path"])
            self.assertEqual(data["tuning"]["generations_run"], 1)
            self.assertTrue(all(split_of_seed(h) == "train" for h in data["train_households"]))
            self.assertTrue(all(split_of_seed(h) == "validation" for h in data["validation_households"]))
            self.assertIn("Final validation score", result["report"])
            again = tune(config, name="tiny", checkpoints=Path(tmp) / "c", reports=Path(tmp) / "r")
            self.assertEqual(_timeless(again["state"])["history"], _timeless(result["state"])["history"])
            self.assertEqual(
                load_rule_policy(again["policy_path"])[0].to_params().tolist(), policy.to_params().tolist()
            )


if __name__ == "__main__":
    unittest.main()
