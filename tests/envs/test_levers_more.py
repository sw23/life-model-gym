# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The live levers beyond the first families, each against the spec field or dated event it stands for.

* ``lump`` into a savings account, a fixed-income holding and a 529 plan: the engine's ``contribute`` event of the
  same amount, in a later month.
* ``college``: a bank-sourced contribution plan into the 529 whose window starts in the edit's month.
* ``aftertax``: ``change_contribution`` into the 401(k)'s after-tax bucket (a plan with the in-plan conversion) and
  the account's ``after_tax_contrib_pct`` from the start.
* ``purchase``: the planned purchase's event re-dated (a year or two later, or this month) or dropped.
* ``floor``: the household's ``withdrawal_floors`` from the start.
* ``sep``: ``self_employment.sep_ira_contrib_pct``; an edit in any month of a year decides that year.
* ``pension``: the pension's ``lump_sum_option``, ``survivor_pct`` and ``survivor_reduction_pct`` from the start, by an
  edit in any month before payments start.
* ``line``: halving and stopping a spending line, and putting it back.

Households are generated (training split, root 0), cut to a few simulated years.
"""

import functools
import unittest
import warnings

from life_model.api import merge_patch

from life_model_gym.envs.levers import LiveTrial, lever_ready_spec, run_schedule
from life_model_gym.eval.lever_checks import record_diff, shorter
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.trials import prepare_trial_spec, simulate_trial

SEED = 31
#: Training-split households of root 0 (index into the first forty): a near-retiree with a savings account,
#: fixed-income holdings, a planned purchase in 2028 and a pension from 63 (2), a working couple (3), a single parent
#: with three 529 plans and a Treasury (5), a self-employed adult (14), a retired couple (19), a married earner aged 52
#: with a pension from 65 (34).
NEAR, COUPLE, PARENT, BUSINESS, RETIREES, PENSIONER = 2, 3, 5, 14, 19, 34


@functools.cache
def _seeds() -> tuple[int, ...]:
    return tuple(split_household_seeds("train", 0, 40))


@functools.cache
def ready(index: int, years: int = 4) -> dict:
    return lever_ready_spec(shorter(draw_household("train", _seeds()[index]).spec, years))


def record(data: dict, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return simulate_trial(prepare_trial_spec(data), seed)[0]


def live(data: dict, schedule, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_schedule(data, seed, schedule, lever_ready=False)[0]


def trial(data: dict, seed: int = SEED) -> LiveTrial:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LiveTrial(prepare_trial_spec(data), seed)


def live_at(data: dict, month_index: int, act, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = LiveTrial(prepare_trial_spec(data), seed)
        while run.month_index < month_index:
            run.step_month()
        out = act(run)
        return run.run(None), out


def _with_events(data: dict, events: list[dict]) -> dict:
    return merge_patch(data, {"events+": events})


def _account_index(data: dict, person: int, account_id: str) -> int:
    return next(i for i, a in enumerate(data["people"][person]["accounts"]) if a.get("id") == account_id)


#: July 2027.
YEAR, MONTH = 2027, 7
MONTH_INDEX = (YEAR - 2026) * 12 + MONTH - 1


class Lump(unittest.TestCase):
    def test_new_targets_against_the_contribute_event(self):
        for index, targets in ((NEAR, ("savings", "fixed1")), (PARENT, ("fixed1", "plan529_child1"))):
            data = ready(index)
            for target in targets:

                def lump(run, target=target):
                    amount = run.levers.lever("lump").amount(target, "50")
                    run.levers.apply(f"lump:{target}:50")
                    return amount

                played, amount = live_at(data, MONTH_INDEX, lump)
                event = {"action": "contribute", "person": "adult1", "account": target, "amount": amount}
                event["at"] = {"year": YEAR, "month": MONTH}
                with self.subTest(household=index, target=target):
                    self.assertGreater(amount, 0)
                    self.assertEqual(played, record(_with_events(data, [event])))
                    self.assertNotEqual(played, record(data))

    def test_targets_and_legality(self):
        run = trial(ready(NEAR))
        lump = run.levers.lever("lump")
        kinds = {t: lump.kind(t) for t in run.levers.targets("lump")}
        self.assertEqual(kinds["savings"], "bank")
        self.assertNotIn("checking", kinds)  # the bills' bank is the source, never a target
        self.assertEqual({kinds[t] for t in ("fixed1", "fixed2", "fixed3")}, {"fixed_income"})
        # A matured holding takes nothing.
        holding = run.model.household.items["fixed1"]
        holding.maturity = (int(run.model.year), int(run.model.month))
        self.assertEqual(lump.legal_values("fixed1"), ())


class College(unittest.TestCase):
    def test_against_a_dated_contribution_plan(self):
        data = ready(PARENT)
        plans = list(data["people"][0].get("contribution_plans") or [])
        for month, start in ((0, "2026-01"), (MONTH_INDEX, f"{YEAR}-{MONTH:02d}")):
            plan = {"account": "plan529_child1", "amount_annual": 3000.0, "source": "bank", "start": start}
            written = merge_patch(data, {"people": {0: {"contribution_plans": [*plans, plan]}}})
            with self.subTest(month=month):
                played = live(data, {month: ["college:plan529_child1:250"]})
                self.assertEqual(played, record(written), record_diff(played, record(written)))
                self.assertNotEqual(played, record(data))

    def test_setting_and_stop(self):
        run = trial(ready(PARENT))
        levers = run.levers
        self.assertEqual(levers.settings()[("college", "plan529_child1")], "0")
        levers.apply("college:plan529_child1:500")
        self.assertEqual(levers.settings()[("college", "plan529_child1")], "500")
        levers.apply("college:plan529_child1:0")
        self.assertTrue(levers.written("college", "plan529_child1"))


class AfterTax(unittest.TestCase):
    @functools.cached_property
    def data(self) -> dict:
        data = ready(COUPLE)
        index = _account_index(data, 0, "k401_1")
        return merge_patch(data, {"people": {0: {"accounts": {index: {"in_plan_roth_conversion": True}}}}})

    def test_against_the_event_and_the_field(self):
        data = self.data
        self.assertEqual(trial(data).levers.targets("aftertax"), ["k401_1"])
        self.assertEqual(trial(ready(COUPLE)).levers.targets("aftertax"), [])  # a plan without the feature
        event = {"action": "change_contribution", "person": "adult1", "account": "k401_1", "bucket": "after_tax"}
        event |= {"pay_pct": 10.0, "at": {"year": YEAR, "month": MONTH}}
        played = live(data, {MONTH_INDEX: ["aftertax:k401_1:10"]})
        self.assertEqual(played, record(_with_events(data, [event])))
        self.assertNotEqual(played, record(data))
        index = _account_index(data, 0, "k401_1")
        field = merge_patch(data, {"people": {0: {"accounts": {index: {"after_tax_contrib_pct": 5.0}}}}})
        self.assertEqual(live(data, {0: ["aftertax:k401_1:5"]}), record(field))


class Purchase(unittest.TestCase):
    def _redated(self, data: dict, at: dict | None) -> dict:
        index = next(i for i, e in enumerate(data["events"]) if e.get("id") == "large_expense")
        if at is None:
            return {**data, "events": [e for i, e in enumerate(data["events"]) if i != index]}
        return merge_patch(merge_patch(data, {"events": {index: {"at": None}}}), {"events": {index: {"at": at}}})

    def test_against_the_event_re_dated_or_dropped(self):
        data = ready(NEAR, 5)  # a 26,000 one-time cost in 2028
        cases = (
            (0, "d1", {"year": 2029}),
            (0, "d2", {"year": 2030}),
            (0, "now", {"year": 2026, "month": 1}),
            (MONTH_INDEX, "now", {"year": YEAR, "month": MONTH}),
            (5, "cancel", None),
        )
        for month, value, at in cases:
            with self.subTest(month=month, value=value):
                played = live(data, {month: [f"purchase:large_expense:{value}"]})
                self.assertEqual(played, record(self._redated(data, at)))
                self.assertNotEqual(played, record(data))

    def test_legality(self):
        run = trial(ready(NEAR, 5))
        levers = run.levers
        self.assertEqual(levers.lever("purchase").legal_values("large_expense"), ("now", "d1", "d2", "cancel"))
        levers.apply("purchase:large_expense:d1")
        self.assertEqual(levers.lever("purchase").legal_values("large_expense"), ())  # once a month
        run.step_month()
        levers.apply("purchase:large_expense:cancel")
        run.step_month()
        self.assertEqual(levers.lever("purchase").legal_values("large_expense"), ())  # nothing ahead


class Floor(unittest.TestCase):
    def test_against_the_households_withdrawal_floors(self):
        data = ready(RETIREES, 6)
        floor = trial(data).levers.lever("floor").floor("1")
        for target, source in (("pretax", "tax_deferred"), ("taxable", "taxable")):
            with self.subTest(target=target):
                written = merge_patch(data, {"withdrawal_floors": {source: floor}})
                self.assertEqual(live(data, {0: [f"floor:{target}:1"]}), record(written))

    def test_setting_and_written(self):
        run = trial(ready(RETIREES, 6))
        levers = run.levers
        self.assertEqual(levers.settings()[("floor", "pretax")], "0")
        levers.apply("floor:pretax:2")
        self.assertEqual(levers.settings()[("floor", "pretax")], "2")
        self.assertEqual(
            run.model.household.family.withdrawal_floors, {"tax_deferred": levers.lever("floor").floor("2")}
        )
        levers.apply("floor:pretax:written")
        self.assertEqual(run.model.household.family.withdrawal_floors, {})


class Sep(unittest.TestCase):
    def test_any_month_of_a_year_decides_its_contribution(self):
        data = ready(BUSINESS, 3)
        person = next(i for i, p in enumerate(data["people"]) if p.get("self_employment"))
        pid = data["people"][person]["id"]
        written = record(merge_patch(data, {"people": {person: {"self_employment": {"sep_ira_contrib_pct": 20}}}}))
        for month in (0, 6, 11):
            with self.subTest(month=month):
                self.assertEqual(live(data, {month: [f"sep:{pid}:20"]}), written)
        self.assertNotEqual(written, record(data))
        self.assertNotEqual(live(data, {12: [f"sep:{pid}:20"]}), written)  # a year late: the first year without


class Pension(unittest.TestCase):
    def test_an_election_before_payments_start_is_the_plans_election(self):
        # (household, years, value, the pension's fields, a future in which the spouse outlives the start age).
        cases = (
            (NEAR, 6, "lump", {"lump_sum_option": True}, SEED),
            (NEAR, 6, "life", {"survivor_pct": 0.0}, SEED),
            (PENSIONER, 15, "j100", {"survivor_pct": 100.0, "survivor_reduction_pct": "actuarial"}, 1),
        )
        for index, years, value, fields, seed in cases:
            data = ready(index, years)
            account = _account_index(data, 0, "pension1")
            written = record(merge_patch(data, {"people": {0: {"accounts": {account: fields}}}}), seed)
            for month in (0, 10):
                with self.subTest(household=index, value=value, month=month):
                    self.assertEqual(live(data, {month: [f"pension:pension1:{value}"]}, seed), written)
            if value != "life":
                self.assertNotEqual(written, record(data, seed))

    def test_legal_only_before_payments_start(self):
        run = trial(ready(NEAR, 6))  # starts at 63, in November 2028
        lever = run.levers.lever("pension")
        self.assertEqual(lever.legal_values("pension1"), ("life", "lump"))  # single: no joint form
        while (run.model.year, run.model.month) < (2028, 11):
            run.step_month()
        self.assertEqual(lever.legal_values("pension1"), ())
        in_pay = trial(ready(RETIREES, 2))  # already paid from 55
        self.assertEqual(in_pay.levers.lever("pension").legal_values("pension1"), ())


class Line(unittest.TestCase):
    @functools.cached_property
    def data(self) -> dict:
        lines = {"travel": {"amount_annual": 6000, "essential": False}, "food": {"amount_annual": 9000}}
        return merge_patch(ready(COUPLE), {"people": {0: {"spending": {"categories": lines}}}})

    def test_halve_stop_and_put_back(self):
        data = self.data
        run = trial(data)
        self.assertEqual(sorted(run.levers.targets("line")), ["adult1.food", "adult1.travel"])
        halved = merge_patch(data, {"people": {0: {"spending": {"categories": {"travel": {"amount_annual": 3000}}}}}})
        self.assertEqual(live(data, {0: ["line:adult1.travel:-50"]}), record(halved))
        stopped = merge_patch(data, {"people": {0: {"spending": {"categories": {"travel": None}}}}})
        self.assertEqual(live(data, {0: ["line:adult1.travel:stop"]}), record(stopped))
        back = live(data, {0: ["line:adult1.travel:-50"], 1: ["line:adult1.travel:written"]})
        self.assertNotEqual(back, record(data))  # one month halved
        self.assertEqual(live(data, {0: ["line:adult1.travel:-50", "line:adult1.travel:written"]}), record(data))


if __name__ == "__main__":
    unittest.main()
