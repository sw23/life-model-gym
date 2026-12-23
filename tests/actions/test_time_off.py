# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Time off before the final stop of work: part-time hours and the years between retiring and going back count as
leisure, and nothing changes for a household that has neither."""

import unittest
from dataclasses import replace

from life_model_gym.envs.levers.catalogue import catalogue_env_config
from life_model_gym.envs.spec_env import EnvConfig, SpecEnv
from life_model_gym.reward.objective import Reference, utility_parts, work_months
from life_model_gym.reward.trials import TrialRecord, time_off_runs
from tests.baselines.test_reactive import START, YEARS, _record
from tests.envs.test_levers_builder import COUPLE, EARNERS, OWNERS, RETIRING, SINGLE, played, ready, record


def _leisure(rec, profile="balanced"):
    return utility_parts(rec, profile, Reference(40000.0, START, 12, START))["leisure"]


class Credit(unittest.TestCase):
    def setUp(self):
        # Alex (born 1968) stops for good in January 2036.
        self.plain = _record(1, living=(40000.0,) * YEARS, short=False, people=(("alex", 1968),), stops={"alex": 2036})

    def test_a_year_off_is_worth_the_same_before_and_after_the_final_stop(self):
        sooner = replace(self.plain, work_stops=(("alex", 2035, 1),))
        gap = replace(self.plain, time_off=(("alex", 2028, 1, 12, 1.0),))
        self.assertAlmostEqual(_leisure(gap), _leisure(sooner))
        half = replace(self.plain, time_off=(("alex", 2028, 1, 24, 0.5),))
        self.assertAlmostEqual(_leisure(half), _leisure(gap))
        self.assertAlmostEqual(work_months(gap)["alex"], work_months(self.plain)["alex"] - 12)

    def test_time_off_is_discounted_and_ends_at_the_age_limit(self):
        early = replace(self.plain, time_off=(("alex", 2027, 1, 12, 1.0),))
        late = replace(self.plain, time_off=(("alex", 2034, 1, 12, 1.0),))
        self.assertGreater(_leisure(early, "spend_more"), _leisure(late, "spend_more"))
        old = replace(late, births=(("alex", 1958, 1),))  # 75 in January 2033
        self.assertAlmostEqual(_leisure(old), _leisure(replace(self.plain, births=(("alex", 1958, 1),))))

    def test_a_record_without_time_off_is_written_as_before(self):
        self.assertNotIn("time_off", self.plain.to_dict())
        some = replace(self.plain, time_off=(("alex", 2028, 3, 5, 0.25),))
        self.assertEqual(TrialRecord.from_json(some.to_json()), some)

    def test_runs_join_months_of_one_share_and_stop_at_the_final_stop(self):
        off = [("a", 2030, 12, 0.5), ("a", 2031, 1, 0.5), ("a", 2031, 2, 1.0), ("a", 2031, 4, 1.0), ("a", 2031, 5, 1.0)]
        self.assertEqual(
            time_off_runs(off, [("a", 2031, 5)]),
            (("a", 2030, 12, 2, 0.5), ("a", 2031, 2, 1, 1.0), ("a", 2031, 4, 1, 1.0)),
        )


class Simulated(unittest.TestCase):
    def test_households_as_written_have_none(self):
        for index in (COUPLE, OWNERS, SINGLE, EARNERS, RETIRING):
            self.assertEqual(record(ready(index, 5)).time_off, (), index)

    def test_part_time_counts_the_hours_cut(self):
        live, _ = played(ready(COUPLE), {12: ["parttime:job1:50"]})
        (_, year, month, months, share), *rest = live.time_off
        self.assertEqual((year, month, share, rest), (2027, 1, 0.5, []))
        self.assertGreater(months, 12)
        self.assertGreater(_leisure(live), _leisure(replace(live, time_off=())))

    def test_going_back_to_work_keeps_the_years_already_taken(self):
        data = ready(RETIRING, 5)  # retires in November 2028
        stop = record(data).work_stop_of("adult1")
        live, _ = played(data, {42: ["rework:adult1:100"]})
        # The job starts during month 42 and is first held at the start of the next, as the stop is dated.
        self.assertEqual(live.time_off, (("adult1", *stop, 43 - ((stop[0] - 2026) * 12 + stop[1] - 1), 1.0),))
        bridge, _ = played(data, {42: ["bridge:adult1:50"], 48: ["bridge:adult1:end"]})
        self.assertEqual([run[4] for run in bridge.time_off], [1.0, 0.5])

    def test_the_monthly_environment_records_the_same(self):
        env = SpecEnv(catalogue_env_config())
        self.assertIsInstance(env.config, EnvConfig)
        env.reset(options={"spec": ready(COUPLE), "trial_seed": 31})
        done, info = False, {}
        while not done:
            edits = ["parttime:0=50"] if (env.model.year, env.model.month) == (2027, 1) else []
            _, _, done, _, info = env.step_month(edits)
        live, _ = played(ready(COUPLE), {12: ["parttime:job1:50"]})
        self.assertEqual(info["record"].time_off, live.time_off)


if __name__ == "__main__":
    unittest.main()
