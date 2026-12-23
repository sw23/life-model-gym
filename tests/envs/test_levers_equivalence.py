# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Live levers against the static vocabulary and the engine's dated events.

* **Before the first month.** For every family :func:`life_model_gym.actions.compile.compile_plan` compiles at ``now``, a live trial
  with the edit applied before the first month gives exactly the record of a trial of the compiled spec (every
  applicable step of the family, on generated households); ``save``, ``lump`` and ``card`` against the spec field or
  event they stand for.
* **In a later month.** Where the engine has a dated event for the action, a live edit in month ``m`` gives exactly the
  record of a trial of the spec carrying that event dated month ``m`` (``k401``: ``change_contribution`` and
  ``stop_contribution``; ``ira``: the same into the IRAs; ``prepay``: ``prepay_mortgage``; ``save``:
  ``change_contribution`` with ``pay_pct``; ``lump``: ``contribute``; ``hsa``: ``change_contribution`` with
  ``source: payroll``). Where the static family dates a change by a
  spec field instead (``hsa`` and ``ira`` by a contribution plan's ``start``, ``k401`` by events, ``sweep`` by a
  policy's ``start_year``), a live edit in that month is held to the compiled step or the field.

Every comparison is exact. Households are generated (training split, root 0) and cut to a few simulated years; the
slow test runs every applicable step of twenty households over their full runs.
"""

import functools
import unittest
import warnings

import pytest
from life_model.api import merge_patch

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.steps import applicable_steps
from life_model_gym.envs.levers import LiveTrial, lever_ready_spec, run_schedule
from life_model_gym.eval.lever_checks import record_diff, shorter
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.trials import prepare_trial_spec, simulate_trial

#: Families compile_plan compiles at ``now`` that have a live lever.
STATIC_FAMILIES = ("k401", "ira", "hsa", "sweep", "extra", "prepay", "order")
#: Training-split households of root 0 (index into the first twelve) that between them have every family: a retired
#: couple with a student loan (0), a working couple with two 401(k)s, a mortgage and a car loan (3), a single earner
#: with an HSA and a student loan (5), a working couple with an HSA and a car loan (6), a retired couple who move to a
#: mortgaged home (7).
HOUSEHOLDS = (0, 3, 5, 6, 7)
SEED = 11
YEARS = 4
#: The mid-run month the dated comparisons use (the run starts in January 2026).
YEAR, MONTH = 2027, 7
MONTH_INDEX = (YEAR - 2026) * 12 + MONTH - 1


@functools.cache
def _seeds() -> tuple[int, ...]:
    return tuple(split_household_seeds("train", 0, 12))


@functools.cache
def ready(index: int, years: int | None = YEARS) -> dict:
    spec = draw_household("train", _seeds()[index]).spec
    return lever_ready_spec(spec if years is None else shorter(spec, years))


def record(data: dict, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return simulate_trial(prepare_trial_spec(data), seed)[0]


def live(data: dict, schedule, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_schedule(data, seed, schedule, lever_ready=False)[0]


def live_at(data: dict, month_index: int, act, seed: int = SEED):
    """Run to ``month_index``, call ``act(trial)`` (which applies edits and returns what it needs), run to the end:
    ``(record, what act returned)``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = LiveTrial(prepare_trial_spec(data), seed)
        while run.month_index < month_index:
            run.step_month()
        out = act(run)
        return run.run(None), out


def _with_events(data: dict, events: list[dict]) -> dict:
    return merge_patch(data, {"events+": events})


class BeforeTheFirstMonth(unittest.TestCase):
    def assert_now_equivalent(self, data: dict, families=STATIC_FAMILIES) -> int:
        n = 0
        for step in applicable_steps(data, families=families):
            edit = step.token().split("@")[0]
            with self.subTest(step=step.token()):
                compiled, played = record(compile_plan(data, step.token())), live(data, {0: [edit]})
                self.assertEqual(played, compiled, record_diff(played, compiled))
            n += 1
        return n

    def test_every_applicable_step(self):
        families = set()
        for index in HOUSEHOLDS:
            data = ready(index)
            self.assert_now_equivalent(data)
            families |= {step.family for step in applicable_steps(data, families=STATIC_FAMILIES)}
        self.assertEqual(families, set(STATIC_FAMILIES))  # the households cover every family

    def test_save_and_lump(self):
        data = ready(3)
        for index, person in enumerate(data["people"]):
            brokerage = next((a["id"] for a in person["accounts"] if a["kind"] == "brokerage"), None)
            if brokerage is None:  # no bank of their own (a spouse paying from the joint account): no target
                continue
            plans = [
                *(person.get("contribution_plans") or []),
                {"account": brokerage, "pay_pct": 10.0, "source": "bank"},
            ]
            written = merge_patch(data, {"people": {index: {"contribution_plans": plans}}})
            self.assertEqual(live(data, {0: [f"save:{person['id']}:10"]}), record(written))

            def lump(run, person=person):
                amount = run.levers.lever("lump").amount(f"{person['id']}_roth_ira", "100")
                run.levers.apply(f"lump:{person['id']}_roth_ira:100")
                return amount

            played, amount = live_at(data, 0, lump)
            event = {"action": "contribute", "person": person["id"], "at": {"year": 2026, "month": 1}}
            event |= {"account": f"{person['id']}_roth_ira", "amount": amount}
            self.assertGreater(amount, 0)
            self.assertEqual(played, record(_with_events(data, [event])))

    def test_card(self):
        # The card's payment_strategy field from the start (generated cards are paid a fixed amount).
        data = ready(3)
        person = next(i for i, p in enumerate(data["people"]) if any(d["kind"] == "credit_card" for d in p["debts"]))
        index = next(i for i, d in enumerate(data["people"][person]["debts"]) if d["kind"] == "credit_card")
        for value, strategy in (("min", "minimum"), ("full", "full_balance")):
            written = merge_patch(data, {"people": {person: {"debts": {index: {"payment_strategy": strategy}}}}})
            with self.subTest(value=value):
                self.assertEqual(live(data, {0: [f"card:credit_card:{value}"]}), record(written))

    @pytest.mark.slow
    def test_twenty_households_full_runs(self):
        n = 0
        for seed in split_household_seeds("train", 0, 20):
            data = lever_ready_spec(draw_household("train", seed).spec)
            self.assertEqual(live(data, None), record(data))
            n += self.assert_now_equivalent(data)
        self.assertGreater(n, 300)


class InALaterMonth(unittest.TestCase):
    def test_k401_against_its_events(self):
        data = ready(3)
        at = {"year": YEAR, "month": MONTH}
        for account in ("k401_1", "k401_2"):
            person = "adult1" if account == "k401_1" else "adult2"
            cases = {
                "15,roth": [
                    {"action": "change_contribution", "account": account, "bucket": "roth", "pay_pct": 15.0},
                    {"action": "stop_contribution", "account": account, "bucket": "pretax"},
                ],
                "max,pre": [
                    {"action": "change_contribution", "account": account, "bucket": "pretax", "max_out": True},
                    {"action": "stop_contribution", "account": account, "bucket": "roth"},
                ],
                "0,pre": [{"action": "stop_contribution", "account": account}],
            }
            for value, events in cases.items():
                with self.subTest(account=account, value=value):
                    written = _with_events(data, [{**e, "person": person, "at": at} for e in events])
                    played = live(data, {MONTH_INDEX: [f"k401:{account}:{value}"]})
                    self.assertEqual(played, record(written), record_diff(played, record(written)))

    def test_k401_in_january_against_a_dated_step(self):
        data = ready(3)
        for value in ("10,pre", "max,roth", "0,pre"):
            step = f"k401:k401_1:{value}@y{YEAR}"
            self.assertEqual(live(data, {(YEAR - 2026) * 12: [step.split("@")[0]]}), record(compile_plan(data, step)))

    def test_ira_against_its_events(self):
        data = ready(3)
        at = {"year": YEAR, "month": MONTH}
        for kind, account_kind in (("roth", "roth_ira"), ("trad", "traditional_ira")):
            other = "traditional_ira" if account_kind == "roth_ira" else "roth_ira"
            events = [
                {"action": "change_contribution", "person": "adult1", "at": at, "account": f"adult1_{account_kind}"}
                | {"max_out": True},
                {"action": "stop_contribution", "person": "adult1", "at": at, "account": f"adult1_{other}"},
            ]
            with self.subTest(kind=kind):
                self.assertEqual(live(data, {MONTH_INDEX: [f"ira:adult1:{kind}"]}), record(_with_events(data, events)))
        # Switching from one kind to the other mid-year: the year's room is shared, as the events share it.
        switch = {(YEAR - 2026) * 12: ["ira:adult1:trad"], MONTH_INDEX: ["ira:adult1:roth"]}
        events = [
            {
                "action": "change_contribution",
                "person": "adult1",
                "at": {"year": YEAR},
                "account": "adult1_traditional_ira",
            }
            | {"max_out": True},
            {"action": "stop_contribution", "person": "adult1", "at": at, "account": "adult1_traditional_ira"},
            {"action": "change_contribution", "person": "adult1", "at": at, "account": "adult1_roth_ira"}
            | {"max_out": True},
        ]
        self.assertEqual(live(data, switch), record(_with_events(data, events)))

    def test_ira_and_hsa_in_january_against_dated_steps(self):
        for index, step in (
            (3, f"ira:adult2:trad@y{YEAR}"),
            (5, f"hsa:hsa1:max@y{YEAR}"),
            (6, f"hsa:hsa1:max@y{YEAR}"),
        ):
            data = ready(index)
            with self.subTest(step=step):
                self.assertEqual(
                    live(data, {(YEAR - 2026) * 12: [step.split("@")[0]]}), record(compile_plan(data, step))
                )

    def test_hsa_against_its_payroll_event(self):
        # A payroll HSA deferral started in July: the dated change_contribution with source payroll.
        for index in (5, 6):
            data = ready(index)
            person = next(p["id"] for p in data["people"] if any(a["kind"] == "hsa" for a in p["accounts"]))
            event = {"action": "change_contribution", "person": person, "at": {"year": YEAR, "month": MONTH}}
            event |= {"account": "hsa1", "max_out": True, "source": "payroll"}
            with self.subTest(household=index):
                played = live(data, {MONTH_INDEX: ["hsa:hsa1:max"]})
                self.assertEqual(played, record(_with_events(data, [event])), record_diff(played, record(data)))
                self.assertNotEqual(played, record(data))

    def test_prepay_against_its_event(self):
        # The second home is bought by an event in 2028: its mortgage is prepaid the year after.
        for index, home, year in ((3, "home1", YEAR), (7, "home2", YEAR + 1)):
            data = ready(index)

            def prepay(run, home=home):
                event = run.levers.lever("prepay").event(home, "100")
                run.levers.apply(f"prepay:{home}:100")
                return event

            played, event = live_at(data, MONTH_INDEX + 12 * (year - YEAR), prepay)
            written = {"action": "prepay_mortgage", "person": event.person, "home": home}
            written |= {"at": {"year": year, "month": MONTH, "day": event.at.day}}
            written |= {"cash_fraction": 1.0, "cash_floor": event.cash_floor}
            with self.subTest(home=home):
                self.assertEqual(played, record(_with_events(data, [written])))

    def test_save_and_lump_against_their_events(self):
        data = ready(3)
        at = {"year": YEAR, "month": MONTH}
        event = {
            "action": "change_contribution",
            "person": "adult1",
            "at": at,
            "account": "brokerage1",
            "pay_pct": 10.0,
        }
        self.assertEqual(live(data, {MONTH_INDEX: ["save:adult1:10"]}), record(_with_events(data, [event])))
        stop = {"action": "stop_contribution", "person": "adult1", "at": at, "account": "brokerage1"}
        schedule = {0: ["save:adult1:10"], MONTH_INDEX: ["save:adult1:0"]}
        plans = [{"account": "brokerage1", "pay_pct": 10.0, "source": "bank"}]
        written = _with_events(merge_patch(data, {"people": {0: {"contribution_plans": plans}}}), [stop])
        self.assertEqual(live(data, schedule), record(written))
        for target in ("brokerage1", "adult1_roth_ira"):

            def lump(run, target=target):
                amount = run.levers.lever("lump").amount(target, "50")
                run.levers.apply(f"lump:{target}:50")
                return amount

            played, amount = live_at(data, MONTH_INDEX, lump)
            written = {"action": "contribute", "person": "adult1", "at": at, "account": target, "amount": amount}
            with self.subTest(target=target):
                self.assertEqual(played, record(_with_events(data, [written])))

    def test_sweep_against_a_dated_policy(self):
        # A person without a sweep starting one mid-year: the year-end sweep of that year is the first, as a policy
        # with that floor and start_year sweeps.
        data = merge_patch(ready(3), {"people": {0: {"savings_policy": None}}})

        def sweep(run):
            floor = run.levers.lever("sweep").floor("3")
            run.levers.apply("sweep:adult1:3")
            return floor

        played, floor = live_at(data, MONTH_INDEX, sweep)
        policy = {"cash_floor": floor, "sweep_to": "brokerage1", "start_year": YEAR}
        written = merge_patch(data, {"people": {0: {"savings_policy": policy}}})
        self.assertEqual(played, record(written))
        self.assertNotEqual(played, record(data))


if __name__ == "__main__":
    unittest.main()
