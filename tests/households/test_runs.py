# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Long checks of the generator: every possible pair of facet values composes into a valid household, and
samples run under the strict checks on the fixed and stochastic economies (marked slow)."""

import json
import unittest
from itertools import combinations

import pytest

from life_model_gym.households import FACETS, SamplerConfig, sample_household, sample_households
from life_model_gym.households.facets import pair_possible
from life_model_gym.households.holdout import held_out_pairs
from life_model_gym.households.sampler import with_held_out_economy


def _unaccepted(spec):
    from life_model import api

    accepted = set(spec["meta"].get("accepted_warnings", ()))
    return [f for f in api.validate(spec, include_accepted=True) if f.level == "error" or f.code not in accepted]


@pytest.mark.slow
class TestComposition(unittest.TestCase):
    def test_every_possible_pair_composes(self):
        reserved = held_out_pairs()
        for a, b in combinations(FACETS, 2):
            for value_a in FACETS[a]:
                for value_b in FACETS[b]:
                    if not pair_possible(a, value_a, b, value_b):
                        continue
                    split = "heldout" if (a, value_a, b, value_b) in reserved else "train"
                    config = SamplerConfig(force={a: value_a, b: value_b}, split=split)
                    h = sample_household(len(value_a) * 31 + len(value_b), config)
                    self.assertEqual(_unaccepted(h.spec), [], (a, value_a, b, value_b, h.facets))


@pytest.mark.slow
class TestRuns(unittest.TestCase):
    def _run(self, households, scenario=None):
        from life_model import api

        short = 0
        for h in households:
            result = api.run(h.spec, checks="strict", scenario=scenario, seed=1)
            short += bool(api.shortfall_years(result))
        return short / len(households)

    def test_a_training_sample_runs_strict_and_is_not_mostly_hopeless(self):
        share = self._run(sample_households(120, 2026))
        self.assertLess(share, 0.5)

    def test_a_sample_runs_strict_under_the_stochastic_economy(self):
        share = self._run(sample_households(40, 7), scenario="stochastic")
        self.assertLess(share, 0.6)

    def test_every_single_facet_value_runs_strict(self):
        households = [
            sample_household(53, SamplerConfig(force={name: value}))
            for name, values in FACETS.items()
            for value in values
        ]
        self._run(households)

    def test_held_out_households_and_the_held_out_economy_run_strict(self):
        households = sample_households(20, 3, split="heldout")
        self._run(households)
        self._run([type(h)(h.scenario_id, h.seed, h.facets, with_held_out_economy(h.spec)) for h in households[:8]])


@pytest.mark.slow
class TestHeldOutEconomy(unittest.TestCase):
    """The held-out economy stays stochastic: its trials draw their own economies, around a regime no training
    economy produces."""

    TRIALS = 24
    YEARS = 10

    def _trials(self, spec):
        from life_model_gym.reward.trials import run_trials, trial_seeds

        data = json.loads(json.dumps(spec))
        data["meta"]["end_year"] = data["meta"]["start_year"] + self.YEARS - 1
        data.pop("events", None)  # a shortened run would end before the planned events (a validator warning)
        return run_trials(data, trial_seeds(11, self.TRIALS), scenario="stochastic", checks="strict")

    def test_held_out_trials_are_random_and_inflate_faster(self):
        from life_model_gym.reward.trials import economy_path, prepare_trial_spec, simulate_trial

        h = sample_household(5, SamplerConfig(force={"economy": "baseline", "life_stage": "mid_career"}))
        held_out = with_held_out_economy(h.spec)
        records = self._trials(held_out)
        digests = {r.economy_digest for r in records}
        self.assertEqual(len(digests), self.TRIALS)  # every trial draws its own economy

        def mean_inflation(spec):
            data = json.loads(json.dumps(spec))
            data["meta"]["end_year"] = data["meta"]["start_year"] + self.YEARS - 1
            data.pop("events", None)
            prepared = prepare_trial_spec(data, scenario="stochastic")
            rates = []
            for seed in range(self.TRIALS):
                _, model = simulate_trial(prepared, seed)
                rates += [row[1] for row in economy_path(model, range(data["meta"]["start_year"], model.year))]
            return sum(rates) / len(rates)

        baseline, high = mean_inflation(h.spec), mean_inflation(held_out)
        self.assertLess(abs(baseline - 3.0), 1.0, baseline)
        self.assertGreater(high - baseline, 3.0, (baseline, high))


if __name__ == "__main__":
    unittest.main()
