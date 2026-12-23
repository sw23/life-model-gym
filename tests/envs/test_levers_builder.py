# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The live levers that build or remove engine objects (work, housing, a home-equity line), each against the same
spec event written into the spec dated the edit's month, in a January and a mid-year month.

* ``parttime``: ``change_job`` with the job's base pay cut to a share.
* ``bridge`` and ``rework``: ``change_job`` with a ``new_job`` at a share of the last base pay, and ``stop``.
* ``sell``: ``move`` with ``sell_home`` and ``new_rental`` at the rent convention.
* ``downsize``: ``move`` with ``sell_home`` and a cash ``buy_home`` at a share of the home's value.
* ``state``: ``move`` with ``state``.
* ``buy``: the spec's planned purchase re-dated (its price moved by the assumed appreciation) or dropped.
* ``heloc``: ``heloc_draw`` of a share of the line's undrawn credit.
* ``refi``: ``refinance`` without ``rate_pct`` (the market mortgage rate of the month), the configured closing cost.

Households are generated (training split, root 0), cut to a few simulated years.
"""

import functools
import random
import unittest
import warnings
from dataclasses import replace

from life_model.api import merge_patch

from life_model_gym.envs.levers import REGISTRY, LiveTrial, lever_ready_spec
from life_model_gym.envs.levers.builder_families import REFI_SEASONING_MONTHS, RENT_YIELD_PCT, market_mortgage_rate
from life_model_gym.envs.levers.catalogue import FAMILY_KINDS, families_of_kind
from life_model_gym.envs.levers.provider import RegistryProvider
from life_model_gym.eval.lever_checks import record_diff, shorter
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.trials import prepare_trial_spec, simulate_trial

SEED = 31
#: Training-split households of root 0 (index into the first forty): a single worker of 60 who retires in November
#: 2028 and plans to buy a home in 2028 (2), a working couple with a mortgaged home (3), a working couple owning a
#: home outright (6), a retired couple who plan to sell their home and buy another in 2027 (13), a single worker
#: with a mortgaged home (17), a retired renter in North Carolina (26), a working couple owning a home (34).
RETIRING, COUPLE, OWNERS, MOVERS, SINGLE, RENTER, EARNERS = 2, 3, 6, 13, 17, 26, 34
#: A single worker with a mortgage at 3.7% (21).
BORROWER = 21
BUILDER_FAMILIES = ("parttime", "bridge", "rework", "sell", "downsize", "state", "buy", "heloc")
#: January and July 2027.
JANUARY, JULY = 12, 18
#: A home-equity line on household 3's home (none of the generated households has one).
LINE = {"kind": "heloc", "id": "heloc1", "home": "home1", "credit_limit": 60000, "rate_pct": 8.5}


@functools.cache
def _seeds() -> tuple[int, ...]:
    return tuple(split_household_seeds("train", 0, 40))


@functools.cache
def ready(index: int, years: int = 3) -> dict:
    return lever_ready_spec(shorter(draw_household("train", _seeds()[index]).spec, years))


def with_line() -> dict:
    return merge_patch(ready(COUPLE), {"people": {0: {"debts+": [LINE]}}})


def record(data: dict):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return simulate_trial(prepare_trial_spec(data), SEED)[0]


def trial(data: dict) -> LiveTrial:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LiveTrial(prepare_trial_spec(data), SEED)


def played(data: dict, edits: dict[int, list[str]]):
    """The trial with ``edits`` (month index -> edits) applied live, and the spec events they applied, each dated
    its month (``(event or None, edit)``)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = LiveTrial(prepare_trial_spec(data), SEED)
        events = []
        while not run.finished:
            for token in edits.get(run.month_index, ()):
                family, target, value = token.split(":")
                event = run.levers.lever(family).event(target, value)
                if event is not None and "at" not in event:
                    event = {**event, "at": {"year": int(run.model.year), "month": int(run.model.month)}}
                events.append(event)
                run.levers.apply(token)
            run.step_month()
        return run.record(), events


def written(data: dict, events: list, drop: str | None = None) -> dict:
    """``data`` with ``events`` appended (and the spec event of id ``drop`` removed first)."""
    if drop is not None:
        data = {**data, "events": [e for e in data.get("events") or [] if e.get("id") != drop]}
    return merge_patch(data, {"events+": [e for e in events if e is not None]})


class Equivalent:
    """Mixin: the live edits equal the spec with their events dated their months, and change the record."""

    def assert_equivalent(self, data: dict, edits: dict[int, list[str]], drop: str | None = None):
        live, events = played(data, edits)
        spec = record(written(data, events, drop))
        if any(token.startswith(("parttime:", "bridge:")) for tokens in edits.values() for token in tokens):
            # The spec's event changes the pay; only the lever says the hours went with it (tested on its own).
            self.assertTrue(live.time_off)
            live, spec = replace(live, time_off=()), replace(spec, time_off=())
        self.assertEqual(live, spec, record_diff(live, spec))
        self.assertNotEqual(live, record(data))
        return events


class Work(Equivalent, unittest.TestCase):
    def test_parttime_against_change_job(self):
        for month, value in ((JANUARY, "50"), (JULY, "75")):
            with self.subTest(month=month):
                events = self.assert_equivalent(ready(COUPLE), {month: [f"parttime:job1:{value}"]})
                self.assertEqual(events[0]["action"], "change_job")

    def test_parttime_is_one_way(self):
        run = trial(ready(COUPLE))
        base = run.model.household.items["job1"].salary.base
        self.assertEqual(run.levers.lever("parttime").salary("job1", "50"), round(base / 2, 2))
        run.levers.apply("parttime:job1:50")
        self.assertEqual(run.levers.legal_values("parttime", "job1"), frozenset())
        run.step_month()
        self.assertEqual(run.levers.legal_values("parttime", "job1"), frozenset())

    def test_bridge_and_rework_against_change_job(self):
        data = ready(RETIRING, 5)
        cases = (
            {36: ["bridge:adult1:30"]},  # January 2029, after retiring in November 2028
            {42: ["bridge:adult1:50"], 48: ["bridge:adult1:end"]},
            {42: ["rework:adult1:100"]},
        )
        for edits in cases:
            with self.subTest(edits=edits):
                events = self.assert_equivalent(data, edits)
                self.assertTrue(events[0]["new_job"]["company"].startswith("Bridge employer"))

    def test_bridge_legality(self):
        run = trial(ready(RETIRING, 5))
        levers = run.levers
        self.assertEqual(levers.legal_values("bridge", "adult1"), frozenset())  # still working
        while run.month_index < 36:
            run.step_month()
        self.assertEqual(levers.legal_values("bridge", "adult1"), frozenset({"30", "50"}))
        self.assertEqual(levers.legal_values("rework", "adult1"), frozenset({"75", "100"}))
        job = run.model.household.items["job1"]
        self.assertEqual(levers.lever("bridge").salary("adult1", "30"), round(0.3 * job.salary.base, 2))
        levers.apply("bridge:adult1:30")
        self.assertEqual(levers.legal_values("bridge", "adult1"), frozenset())  # once a month
        run.step_month()
        self.assertEqual(levers.legal_values("bridge", "adult1"), frozenset({"end"}))
        self.assertEqual(levers.legal_values("rework", "adult1"), frozenset())  # one lever job at a time
        self.assertNotIn("bridge_adult1_1", levers.targets("parttime"))
        levers.apply("bridge:adult1:end")
        run.step_month()
        self.assertEqual(levers.legal_values("bridge", "adult1"), frozenset({"30", "50"}))


class Housing(Equivalent, unittest.TestCase):
    def test_sell_against_a_move_with_a_rental(self):
        for index, month in ((COUPLE, JANUARY), (SINGLE, JULY)):
            with self.subTest(household=index):
                events = self.assert_equivalent(ready(index), {month: ["sell:home1:rent"]})
                self.assertEqual(events[0]["sell_home"], "home1")

    def test_sell_rent_and_legality(self):
        run = trial(ready(COUPLE))
        home = run.model.household.items["home1"]
        self.assertEqual(run.levers.lever("sell").rent("home1"), round(home.home_value * RENT_YIELD_PCT / 1200, 2))
        # The rent keeps pace with the home it replaces, not with prices in general.
        growth = run.levers.lever("sell").event("home1", "rent")["new_rental"]["rent_growth_pct"]
        self.assertEqual(growth, run.model.economy.config.stochastic.home_appreciation_mean)
        run.levers.apply("sell:home1:rent")
        self.assertEqual(run.levers.legal_values("sell", "home1"), frozenset())
        self.assertEqual(run.levers.legal_values("downsize", "home1"), frozenset())
        run.step_month()
        self.assertTrue(home.sold)
        self.assertEqual(run.levers.legal_values("sell", "home1"), frozenset())
        # A home the household's own plan sells is left to that plan (``buy`` re-times or cancels it).
        movers = trial(ready(MOVERS))
        self.assertEqual(movers.levers.legal_values("sell", "home1"), frozenset())
        movers.levers.apply("buy:move_home:cancel")
        movers.step_month()
        self.assertEqual(movers.levers.legal_values("sell", "home1"), frozenset({"rent"}))

    def test_downsize_against_a_move_with_a_purchase(self):
        for index, month, value in ((OWNERS, JANUARY, "50"), (EARNERS, JULY, "75")):
            with self.subTest(household=index):
                events = self.assert_equivalent(ready(index), {month: [f"downsize:home1:{value}"]})
                self.assertEqual(events[0]["buy_home"]["down_payment"], events[0]["buy_home"]["purchase_price"])

    def test_downsize_needs_the_proceeds(self):
        from life_model_gym.envs.levers.builder_families import _closing_cost_pct, _net_proceeds

        for index in (COUPLE, OWNERS, SINGLE, EARNERS):
            run = trial(ready(index))
            lever = run.levers.lever("downsize")
            home = run.model.household.items["home1"]
            for value in lever.values:
                covered = _net_proceeds(run.levers.ctx, home) >= lever.price("home1", value) * (
                    1 + _closing_cost_pct(run.levers.ctx) / 100
                )
                with self.subTest(household=index, value=value):
                    self.assertEqual(value in run.levers.legal_values("downsize", "home1"), covered)

    def test_state_against_a_move(self):
        for month, value in ((JANUARY, "FL"), (JULY, "TX")):
            with self.subTest(month=month):
                self.assert_equivalent(ready(RENTER), {month: [f"state:hh:{value}"]})

    def test_state_legality(self):
        run = trial(ready(RENTER))
        self.assertEqual(run.levers.legal_values("state", "hh"), frozenset({"FL", "TX"}))
        run.levers.apply("state:hh:FL")
        run.step_month()
        self.assertEqual(run.model.household.people["adult1"].residence.region, "FL")
        self.assertEqual(run.levers.legal_values("state", "hh"), frozenset({"TX"}))
        # Owners and workers do not move state by this lever.
        self.assertEqual(trial(ready(COUPLE)).levers.legal_values("state", "hh"), frozenset())

    def test_buy_against_the_planned_purchase_re_dated(self):
        cases = (
            (RETIRING, {JANUARY: ["buy:buy_home:now"]}, "buy_home"),
            (RETIRING, {JULY: ["buy:buy_home:d1"]}, "buy_home"),
            (RETIRING, {JULY: ["buy:buy_home:cancel"]}, "buy_home"),
            (MOVERS, {6: ["buy:move_home:d1"]}, "move_home"),
        )
        for index, edits, event_id in cases:
            with self.subTest(household=index, edits=edits):
                self.assert_equivalent(ready(index, 4), edits, drop=event_id)

    def test_buy_moves_the_price_by_the_assumed_appreciation(self):
        run = trial(ready(RETIRING, 4))
        lever = run.levers.lever("buy")
        planned = next(e for e in ready(RETIRING, 4)["events"] if e.get("id") == "buy_home")
        growth = lever.growth(lever._home_of(lever._ahead("buy_home")[0].spec_source))
        later = lever.event("buy_home", "d1")
        self.assertEqual(later["at"], {"year": 2029, "month": 1})
        self.assertAlmostEqual(
            later["buy_home"]["purchase_price"], planned["buy_home"]["purchase_price"] * (1 + growth / 100), places=1
        )
        now = lever.event("buy_home", "now")  # January 2026, two years early
        self.assertAlmostEqual(
            now["buy_home"]["purchase_price"], planned["buy_home"]["purchase_price"] / (1 + growth / 100) ** 2, places=1
        )
        self.assertEqual(now["buy_home"]["mortgage"]["start_year"], 2026)
        run.levers.apply("buy:buy_home:cancel")
        run.step_month()
        self.assertEqual(run.levers.legal_values("buy", "buy_home"), frozenset())


class Debt(Equivalent, unittest.TestCase):
    def test_heloc_against_a_draw(self):
        for month, value in ((JANUARY, "25"), (JULY, "10")):
            with self.subTest(month=month):
                events = self.assert_equivalent(with_line(), {month: [f"heloc:heloc1:{value}"]})
                self.assertGreater(events[0]["amount"], 0)

    def test_heloc_targets(self):
        self.assertEqual(trial(ready(COUPLE)).levers.targets("heloc"), [])
        run = trial(with_line())
        self.assertEqual(run.levers.lever("heloc").amount("heloc1", "25"), 15000.0)
        run.levers.apply("heloc:heloc1:25")
        self.assertEqual(run.levers.legal_values("heloc", "heloc1"), frozenset())  # once a month


class Refi(Equivalent, unittest.TestCase):
    def test_refi_against_a_refinance_at_the_market_rate(self):
        cases = ((COUPLE, JANUARY, "keep"), (COUPLE, JULY, "30"), (SINGLE, JANUARY, "15"), (BORROWER, JULY, "keep"))
        for index, month, value in cases:
            with self.subTest(household=index, month=month, value=value):
                events = self.assert_equivalent(ready(index), {month: [f"refi:home1:{value}"]})
                self.assertNotIn("rate_pct", events[0])
                self.assertTrue(events[0]["finance_costs"])

    def test_the_new_rate_is_the_market_rate_and_the_costs_the_configured_share(self):
        run = trial(ready(SINGLE))
        while run.month_index < JULY:
            run.step_month()
        lever = run.levers.lever("refi")
        loan = run.model.household.items["home1"].mortgage
        share = run.model.base_config.housing.closing_cost_percent
        self.assertEqual(lever.costs("home1"), round(loan.principal * share / 100, 2))
        self.assertAlmostEqual(lever.rate_gap("home1"), lever.loan_rate("home1") - market_mortgage_rate(run.levers.ctx))
        run.levers.apply("refi:home1:30")
        run.step_month()
        model = run.model
        self.assertEqual(loan.quoted_rate_pct, round(model.economy.mortgage_rate(2027, JULY - 11), 3))
        self.assertEqual(loan.remaining_months, 30 * 12 - 1)

    def test_refi_seasoning(self):
        run = trial(ready(SINGLE))
        levers = run.levers
        self.assertEqual(levers.legal_values("refi", "home1"), frozenset({"keep", "15", "30"}))
        levers.apply("refi:home1:keep")
        for _ in range(REFI_SEASONING_MONTHS):
            run.step_month()
            if run.month_index < REFI_SEASONING_MONTHS:
                self.assertEqual(levers.legal_values("refi", "home1"), frozenset())
        self.assertEqual(levers.legal_values("refi", "home1"), frozenset({"keep", "15", "30"}))
        # No mortgage, no target; a home sold is not refinanced.
        self.assertEqual(trial(ready(OWNERS)).levers.targets("refi"), [])
        seller = trial(ready(COUPLE))
        seller.levers.apply("sell:home1:rent")
        seller.step_month()
        self.assertEqual(seller.levers.legal_values("refi", "home1"), frozenset())

    def test_reading_the_market_rate_draws_nothing(self):
        # Reading the rate gap every month (in January pauses too) leaves the trial as written.
        data = ready(SINGLE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = LiveTrial(prepare_trial_spec(data), SEED)
            while not run.finished:
                run.levers.lever("refi").rate_gap("home1")
                run.step_month()
        self.assertEqual(run.record(), record(data))


class Catalogue(unittest.TestCase):
    def test_every_family_is_classed(self):
        self.assertEqual(set(FAMILY_KINDS), set(REGISTRY))
        self.assertEqual(FAMILY_KINDS["refi"], "efficiency")  # no cash out: the same life, financed differently
        self.assertTrue(REGISTRY["refi"].one_time)
        for family in BUILDER_FAMILIES:
            self.assertEqual(FAMILY_KINDS[family], "preference")
            self.assertTrue(REGISTRY[family].one_time)
            self.assertNotIn(family, families_of_kind("efficiency"))
        self.assertIn("k401", families_of_kind("efficiency"))

    def test_the_provider_lays_them_out(self):
        provider = RegistryProvider(lever_ready=True)
        names = {slot.name for slot in provider.slots()}
        for family in BUILDER_FAMILIES:
            self.assertIn(f"{family}:0", names)
            self.assertTrue(next(s for s in provider.slots() if s.family == family).one_way)

    def test_random_edits_pass_the_strict_checks(self):
        # Random legal edits of these families, up to two a month, the invariant checker strict.
        rng = random.Random(3)
        applied = 0
        for index in (RETIRING, COUPLE, MOVERS, RENTER):
            run = trial(
                merge_patch(ready(index, 5), {"people": {0: {"debts+": [LINE]}}})
                if index == COUPLE
                else ready(index, 5)
            )
            run.model.checks = "strict"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                while not run.finished:
                    for _ in range(rng.randint(0, 2)):
                        offered = [e for f in (*BUILDER_FAMILIES, "refi") for e in run.levers.edits(f)]
                        if offered:
                            run.levers.apply(rng.choice(offered))
                            applied += 1
                    run.step_month()
        self.assertGreater(applied, 20)


if __name__ == "__main__":
    unittest.main()
