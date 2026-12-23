# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The live-trial driver, when an edit acts, and what no edit can change.

* A live trial with no edit is ``simulate_trial``'s trial, record for record, and the empty accounts
  ``lever_ready_spec`` opens change no number.
* An edit made before month ``m`` leaves every ledger entry before month ``m`` as it was and changes the ledger from
  month ``m`` on (the sweep: from that year's year end, when the sweep runs), checked on the engine's own ledger.
* No sequence of edits changes the trial's economy, its deaths or the model's random stream.
"""

import functools
import random
import unittest
import warnings

from life_model_gym.actions.steps import spec_data
from life_model_gym.envs.levers import LiveTrial, lever_ready_spec, run_schedule
from life_model_gym.eval.lever_checks import first_divergence, record_diff, shorter
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.trials import prepare_trial_spec, simulate_trial

SEED = 23
YEAR, MONTH = 2027, 5
MONTH_INDEX = (YEAR - 2026) * 12 + MONTH - 1


@functools.cache
def _seeds() -> tuple[int, ...]:
    return tuple(split_household_seeds("train", 0, 12))


@functools.cache
def prepared(index: int, years: int | None = 4, ready: bool = True):
    spec = draw_household("train", _seeds()[index]).spec
    data = spec_data(spec) if years is None else shorter(spec, years)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prepare_trial_spec(lever_ready_spec(data) if ready else data)


def simulate(spec, seed=SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return simulate_trial(spec, seed)


def play(spec, schedule, seed=SEED) -> LiveTrial:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = LiveTrial(spec, seed)
        run.run(schedule)
        return run


class NoEdit(unittest.TestCase):
    def test_driver_is_simulate_trial(self):
        for index, years in ((0, None), (3, None), (5, 6), (6, 6), (7, 6), (9, 6)):
            spec = prepared(index, years)
            with self.subTest(household=index):
                expected = simulate(spec)[0]
                played = play(spec, None).record()
                self.assertEqual(played, expected, record_diff(played, expected))
                self.assertEqual(played.to_json(), expected.to_json())

    def test_lever_ready_accounts_change_nothing(self):
        for index in range(12):
            with self.subTest(household=index):
                self.assertEqual(simulate(prepared(index, 6))[0], simulate(prepared(index, 6, ready=False))[0])

    def test_schedules_by_dict_and_callable(self):
        spec = prepared(3)
        by_dict = play(spec, {MONTH_INDEX: ["order:hh:roth"]})

        def policy(run):
            return ["order:hh:roth"] if run.month_index == MONTH_INDEX else []

        by_callable = play(spec, policy)
        self.assertEqual(by_dict.record(), by_callable.record())
        self.assertEqual(
            [(m, y, mo, e.token()) for m, y, mo, e in by_dict.levers.history],
            [(MONTH_INDEX, YEAR, MONTH, "order:hh:roth")],
        )

    def test_run_schedule(self):
        data = shorter(draw_household("train", _seeds()[3]).spec, 4)
        record, model, levers = run_schedule(data, SEED, {0: ["k401:k401_1:max,pre"]})
        self.assertEqual(levers.settings()[("k401", "k401_1")], "max,pre")
        self.assertTrue(model.is_finished)
        self.assertEqual(record, play(prepared(3), {0: ["k401:k401_1:max,pre"]}).record())


class WhenAnEditActs(unittest.TestCase):
    """For each family, an edit before month ``m`` and the ledger's first difference from the household as written."""

    def first_difference(self, index: int, token: str, month_index: int = MONTH_INDEX, years: int = 4):
        spec = prepared(index, years)
        base, edited = play(spec, None), play(spec, {month_index: [token]})
        self.assertEqual(edited.levers.history[0][3].token(), token)
        self.assertNotEqual(edited.record(), base.record(), token)
        return first_divergence(base.model, edited.model)

    def assert_from_month(self, index: int, token: str, stage: str | None = None, **kwargs):
        year, month, at = self.first_difference(index, token, **kwargs)
        self.assertEqual((year, month), (YEAR, MONTH), token)
        if stage is not None:
            self.assertEqual(at, stage, token)

    def test_contributions(self):
        # Payroll deferrals are booked with the month's pay (pre_step); bank contributions after its bills.
        self.assert_from_month(3, "k401:k401_1:max,pre", "pre_step")
        self.assert_from_month(3, "k401:k401_2:15,roth", "pre_step")
        self.assert_from_month(5, "hsa:hsa1:max", "pre_step")
        self.assert_from_month(3, "ira:adult1:roth", "post_step")
        self.assert_from_month(3, "save:adult1:15", "post_step")

    def test_one_time_moves(self):
        self.assert_from_month(3, "prepay:home1:100", "post_step")
        self.assert_from_month(3, "lump:brokerage1:100", "events")
        self.assert_from_month(3, "lump:adult1_roth_ira:100", "events")

    def test_debt(self):
        self.assert_from_month(3, "extra:home1:500")
        self.assert_from_month(0, "extra:student_loan:all")
        # The card is paid down within a year or two: change its payments in April of the first year.
        for value in ("full", "min"):
            year, month, _ = self.first_difference(5, f"card:credit_card:{value}", month_index=3)
            self.assertEqual((year, month), (2026, 4))

    def test_withdrawal_order(self):
        # The order decides only a month in which the waterfall draws past cash. A single earner (household 4) first
        # does so in May 2047 when pre-tax money comes first: switching then acts then, switching a month later acts
        # from that month.
        may = (2047 - 2026) * 12 + 4
        year, month, _ = self.first_difference(4, "order:hh:pretax", month_index=may, years=None)
        self.assertEqual((year, month), (2047, 5))
        year, month, _ = self.first_difference(4, "order:hh:pretax", month_index=may + 1, years=None)
        self.assertGreaterEqual((year, month), (2047, 6))

    def test_sweep_acts_at_the_year_end(self):
        year, month, _ = self.first_difference(3, "sweep:adult1:6")
        self.assertEqual((year, month), (YEAR, 12))
        year, month, _ = self.first_difference(3, "sweep:adult1:off")
        self.assertEqual((year, month), (YEAR, 12))


class NothingElseMoves(unittest.TestCase):
    def test_random_edits_keep_the_economy_and_deaths(self):
        # Up to three random legal edits a month, every month: the economy, the deaths and the model's random
        # stream are those of the household as written.
        for index in (0, 3, 6, 7):
            spec = prepared(index, 8)
            for trial_seed in (SEED, SEED + 1):
                expected, base_model = simulate(spec, trial_seed)
                chooser = random.Random(index * 1000 + trial_seed)

                def policy(run, chooser=chooser):
                    # One at a time: an edit can change what the next may do (two lumps share one surplus).
                    for _ in range(chooser.randint(0, 3)):
                        edits = run.levers.edits()
                        if edits:
                            run.levers.apply(chooser.choice(edits))
                    return []

                played = play(spec, policy, trial_seed)
                record = played.record()
                with self.subTest(household=index, seed=trial_seed):
                    self.assertGreater(len(played.levers.history), 20)
                    self.assertEqual(record.economy_digest, expected.economy_digest)
                    self.assertEqual(record.deaths, expected.deaths)
                    self.assertEqual(played.model.random.getstate(), base_model.random.getstate())
                    self.assertNotEqual(record, expected)

    def test_full_run_with_deaths(self):
        # A retired couple over its whole run, both dying within it on these seeds: the deaths stay put.
        spec = prepared(0, None)
        for trial_seed in (1, 2, 3):
            expected, _ = simulate(spec, trial_seed)
            schedule = {m: ["order:hh:roth", "extra:student_loan:250"] for m in range(0, 24, 6)}
            record = play(spec, schedule, trial_seed).record()
            self.assertEqual(record.deaths, expected.deaths)
            self.assertEqual(record.economy_digest, expected.economy_digest)


if __name__ == "__main__":
    unittest.main()
