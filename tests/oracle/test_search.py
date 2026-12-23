# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the search oracle on small synthetic households with known answers."""

import copy
import hashlib
import io
import json
import math
import random
import unittest
from contextlib import redirect_stdout
from dataclasses import replace

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.steps import PREFERENCE_FAMILIES, Plan, Step, applicable_steps
from life_model_gym.oracle.__main__ import main
from life_model_gym.oracle.search import (
    BASES,
    HEALTH,
    Evidence,
    PlanStep,
    SearchBudget,
    SearchHooks,
    SearchResult,
    _rank_steps,
    bisect_levels,
    confirm_in_looks,
    evaluation_seeds,
    format_result,
    search_household,
    search_seeds,
    shortfall_status,
    trim_plan,
    walk_levels,
)
from life_model_gym.reward.objective import PROFILES, PreferenceProfile
from life_model_gym.reward.stats import paired_interval, within_tolerance
from life_model_gym.reward.trials import ScenarioConflict

ACCEPTED = ["cash_not_invested", "no_health_coverage", "no_end_of_life_costs"]

#: A small budget for tests: few screening, confirmation and evaluation trials.
SMALL = SearchBudget(
    max_trials=800,
    profile_allowance=400,
    screen_start=6,
    screen_max=12,
    confirm_trials=12,
    evaluation_trials=32,
    max_steps=2,
    max_attempts=3,
    confirm_max=64,
)
#: One: the suite runs in parallel already. A test about several workers names its own number.
WORKERS = 1


def household(person: dict, *, end_year: int, **meta) -> dict:
    """A one-person synthetic household."""
    return {
        "spec_version": 1,
        "meta": {
            "name": "Synthetic",
            "start_year": 2026,
            "end_year": end_year,
            "default_state": "TX",
            "accepted_warnings": ACCEPTED,
            **meta,
        },
        "people": [{"id": "alex", "name": "Alex", **person}],
    }


#: Leaves a 100% match on the first 6% of pay unused (no deferral), with cash earning nothing.
MATCH_UNUSED = household(
    {
        "age": 40,
        "birth": "1986-01",
        "retirement_age": 60,
        "mortality": "fixed_age",
        "death_age": 90,
        "spending": {"amount_annual": 45000},
        "jobs": [{"id": "alex_job", "company": "Example Co", "salary_annual": 90000}],
        "accounts": [
            {"kind": "bank", "balance": 30000},
            {
                "kind": "401k",
                "id": "alex_401k",
                "job": "alex_job",
                "pretax_balance": 40000,
                "pretax_contrib_pct": 0,
                "match_tiers": [{"match_pct": 100, "up_to_pay_pct": 6}],
            },
        ],
    },
    end_year=2046,
)
MATCH_STEPS = ["k401:alex_401k:6,pre@now", "k401:alex_401k:10,pre@now", "k401:alex_401k:6,roth@now"]

#: The same with nothing pre-tax yet: a conversion only applies once a pre-tax deferral is in the plan.
MATCH_NO_PRETAX = copy.deepcopy(MATCH_UNUSED)
MATCH_NO_PRETAX["people"][0]["accounts"][1]["pretax_balance"] = 0

#: A retiree with only cash: the withdrawal order changes nothing.
CASH_ONLY = household(
    {
        "age": 70,
        "birth": "1956-01",
        "retirement_age": 65,
        "mortality": "fixed_age",
        "death_age": 85,
        "spending": {"amount_annual": 30000},
        "accounts": [{"kind": "bank", "balance": 600000}],
    },
    end_year=2040,
)
ORDER_STEPS = ["order:hh:roth@now", "order:hh:pretax@now", "order:hh:taxable@now"]

#: Spends far more than it has, with no income: nothing rescues it.
HOPELESS = household(
    {
        "age": 70,
        "birth": "1956-01",
        "retirement_age": 65,
        "mortality": "fixed_age",
        "death_age": 85,
        "spending": {"amount_annual": 80000},
        "accounts": [{"kind": "bank", "balance": 5000}],
    },
    end_year=2036,
)
HOPELESS_STEPS = ["order:hh:roth@now", "order:hh:pretax@now"]

#: A retiree whose 600k of cash runs out before 85 at 48k a year: short only because it spends too much.
SPENDER = household(
    {
        "age": 70,
        "birth": "1956-01",
        "retirement_age": 65,
        "mortality": "fixed_age",
        "death_age": 85,
        "spending": {"amount_annual": 48000},
        "accounts": [{"kind": "bank", "balance": 600000}],
    },
    end_year=2040,
)

#: A high earner with 1.5M saved who spends 50k: comfortably funded.
COMFORTABLE = household(
    {
        "age": 55,
        "birth": "1971-01",
        "retirement_age": 62,
        "mortality": "fixed_age",
        "death_age": 72,
        "spending": {"amount_annual": 50000},
        "jobs": [{"id": "alex_job", "company": "Example Co", "salary_annual": 150000}],
        "accounts": [
            {"kind": "bank", "balance": 50000},
            {"kind": "brokerage", "balance": 800000},
            {"kind": "401k", "id": "alex_401k", "job": "alex_job", "pretax_balance": 700000, "pretax_contrib_pct": 10},
        ],
    },
    end_year=2043,
)


def null_hooks(spec: dict) -> SearchHooks:
    """Every plan is the household as written, and each runs on other seeds than the household as written."""
    base = compile_plan(spec, Plan.EMPTY)

    def compiler(_spec, _plan):
        return base

    def seed_for(token: str, seed: int) -> int:
        if token == "base":
            return seed
        return int.from_bytes(hashlib.sha256(f"{token}/{seed}".encode()).digest()[:4], "little")

    return SearchHooks(compiler=compiler, seed_for=seed_for)


class TestKnownAnswers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.match = search_household(MATCH_UNUSED, candidates=MATCH_STEPS, budget=SMALL, root_seed=3, workers=WORKERS)
        cls.comfortable = search_household(COMFORTABLE, budget=SMALL, root_seed=2, workers=WORKERS)

    def test_an_unused_match_gets_a_401k_next_step(self):
        result = self.match.profiles["balanced"]
        self.assertEqual(result.basis, "clear")
        self.assertTrue(result.next_step.startswith("k401:alex_401k:"))
        first = result.plan[0]
        self.assertGreater(first.evidence.low, 0)
        self.assertEqual(first.evidence.trials, SMALL.evaluation_trials)  # accepted at the first accepting look
        self.assertEqual(result.next_step, max(result.plan, key=lambda s: s.evidence.mean).step)
        self.assertEqual((first.year, first.month), (2026, 1))
        self.assertTrue(all(c.paired for c in self.match.candidates))
        self.assertLessEqual(self.match.trials, SMALL.max_trials)

    def test_every_result_carries_its_status_before_and_after(self):
        for result in (self.match, self.comfortable):
            for answer in result.profiles.values():
                for status in (answer.status_before, answer.status_after):
                    self.assertIn(status.status, HEALTH)
                    self.assertEqual(status.trials, SMALL.evaluation_trials)
                    self.assertLessEqual(status.low, status.shortfall_share)
                    self.assertLessEqual(status.shortfall_share, status.high)
                    self.assertEqual(status.tolerance, answer.profile.shortfall_tolerance)

    def test_a_comfortable_household_is_on_track_with_headroom_and_no_preference_step(self):
        answer = self.comfortable.profiles["balanced"]
        self.assertEqual(answer.status_before.status, "on_track")
        self.assertEqual(answer.status_after.status, "on_track")
        self.assertIsNone(answer.remedies)
        headroom = answer.headroom
        self.assertGreater(headroom.spending.value, 0)
        (retire,) = headroom.retirement
        self.assertLess(retire.value, 0)  # can retire earlier
        self.assertEqual(retire.planned_age, 62.0)
        self.assertTrue(headroom.spending.at.status.within)
        self.assertLessEqual(headroom.spending.at.status.high, answer.profile.shortfall_tolerance)
        families = {Plan.parse(s.step).steps[0].family for s in answer.plan}
        self.assertFalse(families & set(PREFERENCE_FAMILIES))
        self.assertFalse({c.family for c in self.comfortable.candidates} & set(PREFERENCE_FAMILIES))
        self.assertNotEqual(answer.basis, "no_viable")

    def test_headroom_reports_the_next_level_up(self):
        lever = self.comfortable.profiles["balanced"].headroom.spending
        self.assertEqual(list(lever.order), sorted(lever.order))  # the ladder: smallest change first
        self.assertEqual(lever.tried[0].value, lever.order[-1])  # the largest is checked first
        if lever.beyond is not None:
            self.assertFalse(lever.beyond.within)
            self.assertGreater(lever.beyond.value, lever.value)
            # The next level up was checked: the limit is bracketed by adjacent levels.
            self.assertEqual(lever.order.index(lever.beyond.value), lever.order.index(lever.value) + 1)
        text = format_result(self.comfortable)
        self.assertIn("Headroom", text)
        self.assertIn("spending +", text)

    def test_a_household_short_only_because_it_spends_too_much_gets_a_spending_remedy(self):
        result = search_household(SPENDER, candidates=ORDER_STEPS, budget=SMALL, root_seed=4, workers=WORKERS)
        answer = result.profiles["balanced"]
        self.assertEqual(answer.status_before.status, "failing")
        remedies = answer.remedies
        self.assertTrue(remedies.sufficient)
        self.assertEqual(remedies.chosen.lever, "spending")
        self.assertIn(remedies.chosen.value, (-5.0, -10.0, -15.0, -20.0, -25.0))
        self.assertIn(remedies.status.status, ("on_track", "at_risk"))
        self.assertEqual(remedies.not_worth_it, remedies.chosen.gain.high < 0)
        self.assertNotEqual(answer.basis, "no_viable")
        self.assertIsNone(answer.headroom)
        (lever,) = remedies.levers  # a retiree can only spend less
        self.assertEqual(lever.tried[0].value, -25.0)  # the most severe first
        self.assertEqual(lever.value, remedies.chosen.value)
        if lever.beyond is not None:
            self.assertGreater(lever.beyond.value, lever.value)  # the next milder cut is not enough
        text = format_result(result)
        self.assertIn("Remedy: spend", text)

    def test_a_hopeless_household_is_failing_with_no_viable_plan(self):
        result = search_household(
            HOPELESS,
            candidates=HOPELESS_STEPS,
            budget=SearchBudget.for_profiles(4, **_small()),
            root_seed=1,
            profiles=list(PROFILES),
        )
        for name, answer in result.profiles.items():
            with self.subTest(profile=name):
                self.assertEqual(answer.status_before.status, "failing")
                self.assertEqual(answer.basis, "no_viable")
                self.assertIsNone(answer.next_step)
                self.assertEqual(answer.future_steps, ())
                self.assertFalse(answer.remedies.sufficient)
                self.assertIsNotNone(answer.remedies.best)
                self.assertEqual(answer.remedies.status.status, "failing")
                self.assertIn(answer.basis, BASES)
        self.assertIn("nothing on the grid brings the household within tolerance", format_result(result, "balanced"))

    def test_nothing_to_gain_keeps_the_plan(self):
        result = search_household(CASH_ONLY, candidates=ORDER_STEPS, budget=SMALL, root_seed=1, workers=WORKERS)
        answer = result.profiles["balanced"]
        self.assertEqual(answer.plan, ())
        self.assertIsNone(answer.next_step)
        self.assertTrue(all(c.gains["balanced"].status == "no_effect" for c in result.candidates))
        self.assertEqual(answer.basis, "clear")  # every candidate shown not to help
        self.assertEqual(result.budget_use["screening"], len(ORDER_STEPS) * SMALL.screen_pilot)  # stopped at the pilot
        self.assertIn("Next step: none has evidence.", format_result(result))

    def test_a_conversion_follows_the_deferral_that_creates_pre_tax_money(self):
        result = search_household(
            MATCH_NO_PRETAX, candidates=["k401:alex_401k:6,pre@now"], budget=SMALL, root_seed=3, workers=WORKERS
        )
        attempts = result.profiles["balanced"].attempts
        self.assertEqual(attempts[0].result, "accepted")
        followed = [a for a in attempts[1:] if a.step.startswith("roth:alex:")]
        self.assertTrue(followed)
        self.assertTrue(all(a.plan.startswith("k401:alex_401k:6,pre@now+roth:") for a in followed))
        self.assertTrue(all(a.result != "invalid" for a in followed))

    def test_spending_and_retirement_candidates_are_not_scored(self):
        steps = ["spend:hh:10@now", "retire:alex@age60", *ORDER_STEPS]
        result = search_household(CASH_ONLY, candidates=steps, budget=SMALL, root_seed=1, workers=WORKERS)
        statuses = {c.step: c.gains["balanced"].status for c in result.candidates}
        self.assertEqual(statuses["spend:hh:10@now"], "preference")
        self.assertEqual(statuses["retire:alex@age60"], "preference")
        self.assertEqual(result.candidate("spend:hh:10@now").trials, 0)

    def test_a_candidate_that_compiles_to_the_household_as_written_is_not_simulated(self):
        result = search_household(
            CASH_ONLY, candidates=["order:hh:dflt@now", *ORDER_STEPS], budget=SMALL, root_seed=1, workers=WORKERS
        )
        same = result.candidate("order:hh:dflt@now")
        self.assertEqual((same.trials, same.gains["balanced"].status), (0, "no_effect"))
        self.assertIsNone(same.gains["balanced"].evidence)
        self.assertEqual(result.budget_use["screening"], len(ORDER_STEPS) * SMALL.screen_pilot)

    def test_only_the_best_few_of_one_target_keep_screening(self):
        from life_model_gym.oracle.search import _Candidate, _promising
        from life_model_gym.reward.stats import Interval

        def candidate(token, mean, p):
            c = _Candidate(step=Step.parse(token), token=token)
            c.interval = {"balanced": Interval(mean, mean - 1, mean + 1, 0.95, p, 8, True)}
            c.no_effect = {"balanced": False}
            return c

        ran = [
            candidate("alloc:alex:40@now", 0.1, 0.1),
            candidate("alloc:alex:60@now", 0.3, 0.1),
            candidate("alloc:alex:80@now", 0.2, 0.1),
            candidate("claim:alex@age70", 0.1, 0.2),
            candidate("roth:alex:12,5@now", 0.1, 0.5),  # not promising
            candidate("roth:alex:22,5@now", -0.1, 0.01),  # not promising
        ]
        profiles = [PROFILES["balanced"]]
        kept = [c.token for c in _promising(ran, profiles, {"balanced": set()}, 2)]
        self.assertEqual(kept, ["alloc:alex:60@now", "alloc:alex:80@now", "claim:alex@age70"])
        kept = [c.token for c in _promising(ran, profiles, {"balanced": {"alloc:alex:100@now"}}, 2)]
        self.assertEqual(kept, ["alloc:alex:60@now", "claim:alex@age70"])  # one of the target is already in
        self.assertEqual(len(_promising(ran, profiles, {"balanced": set()}, 0)), 4)  # no limit

    def test_a_spec_naming_another_economy_is_refused(self):
        spec = copy.deepcopy(CASH_ONLY)
        spec["meta"]["scenario"] = "recession"
        with self.assertRaises(ScenarioConflict):
            search_household(spec, candidates=ORDER_STEPS, budget=SMALL, workers=WORKERS)


def _small() -> dict:
    out = SMALL.to_dict()
    del out["max_trials"]
    return out


class TestDeterminism(unittest.TestCase):
    def test_same_result_for_any_worker_count_and_an_exact_json_round_trip(self):
        one = search_household(CASH_ONLY, candidates=ORDER_STEPS, budget=SMALL, root_seed=5, workers=1)
        many = search_household(CASH_ONLY, candidates=ORDER_STEPS, budget=SMALL, root_seed=5, workers=3)
        self.assertEqual(one.to_dict(timing=False), many.to_dict(timing=False))
        self.assertEqual((one.workers, many.workers), (1, 3))
        text = many.to_json()
        loaded = SearchResult.from_json(text)
        self.assertEqual(loaded, many)
        self.assertEqual(loaded.to_json(), text)
        self.assertIsNotNone(loaded.profiles["balanced"].headroom)
        # A result of the previous format (without the fields added since) still loads.
        old = json.loads(text)
        old["version"] = 2
        del old["budget_stopped"]
        for key in ("screen_pilot", "promising_per_target", "headroom"):
            del old["budget"][key]
        answer = old["profiles"]["balanced"]
        del answer["profile"]["wealth_risk_aversion"]
        del answer["headroom"]["not_evaluated"]
        for lever in [answer["headroom"]["spending"], *answer["headroom"]["retirement"]]:
            del lever["order"], lever["violations"]
        back = SearchResult.from_dict(old)
        self.assertEqual(back.version, 2)
        self.assertEqual(
            back.profiles["balanced"].headroom.spending.value, many.profiles["balanced"].headroom.spending.value
        )
        self.assertEqual(back.profiles["balanced"].profile, many.profiles["balanced"].profile)


class TestStatus(unittest.TestCase):
    def test_status_from_the_interval(self):
        balanced = PROFILES["balanced"]  # tolerance 10%, failing from 40%
        self.assertEqual(shortfall_status(0, 64, balanced).status, "on_track")
        self.assertEqual(shortfall_status(2, 64, balanced).status, "on_track")
        # 3 of 64 (4.7%) is below the tolerance, but the interval reaches 11.7%: not shown to be on track.
        self.assertEqual(shortfall_status(3, 64, balanced).status, "at_risk")
        self.assertEqual(shortfall_status(20, 64, balanced).status, "at_risk")  # 31%, interval straddles 40%
        self.assertEqual(shortfall_status(40, 64, balanced).status, "failing")
        self.assertEqual(shortfall_status(64, 64, balanced).status, "failing")
        status = shortfall_status(3, 64, balanced)
        self.assertEqual((status.trials, status.tolerance, status.failing_share), (64, 0.1, 0.4))
        self.assertAlmostEqual(status.resolution, 0.0457, places=4)

    def test_a_tolerance_the_trials_cannot_resolve_is_never_on_track(self):
        strict = PreferenceProfile("strict", "A test profile.", shortfall_tolerance=0.02, failing_share=0.3)
        status = shortfall_status(0, 64, strict)
        self.assertEqual(status.status, "at_risk")
        self.assertGreater(status.resolution, status.tolerance)
        self.assertEqual(shortfall_status(0, 200, strict).status, "on_track")


class TestWalk(unittest.TestCase):
    def test_stops_at_the_first_failure(self):
        results, last = walk_levels([1, 2, 3, 4], lambda v: v < 3)
        self.assertEqual((results, last), ([True, True, False], 1))
        self.assertEqual(walk_levels([1, 2], lambda v: False), ([False], None))
        self.assertEqual(walk_levels([1, 2], lambda v: True), ([True, True], 1))
        self.assertEqual(walk_levels([], lambda v: True), ([], None))

    def test_bisection_finds_what_the_walk_finds(self):
        for n in range(9):
            for cut in range(n + 1):  # levels before ``cut`` hold
                for first in ("end", "start"):
                    with self.subTest(n=n, cut=cut, first=first):
                        tested, last = bisect_levels(list(range(n)), lambda i, c=cut: i < c, first=first)
                        self.assertEqual(last, walk_levels(list(range(n)), lambda i, c=cut: i < c)[1])
                        self.assertLessEqual(len(tested), 2 + math.ceil(math.log2(max(n, 1))))
                        self.assertEqual(len({i for i, _ in tested}), len(tested))  # no level twice
        # A ladder whose top holds costs one check; a remedy whose most severe level fails costs one.
        self.assertEqual(bisect_levels(list(range(5)), lambda i: True, first="end")[0], [(4, True)])
        self.assertEqual(bisect_levels(list(range(5)), lambda i: False, first="start")[0], [(0, False)])


class TestProceduresUnderTheNull(unittest.TestCase):
    """The ladder searches on simulated trials with known shortfall shares: a reported level is beyond what holds
    at most about 5% of the time, whatever the number of levels. Each simulated trial draws one number and runs
    short at every level whose share exceeds it, so a trial short at one level is short at every later one (the
    monotonicity the search relies on)."""

    N, TOLERANCE, REPS = 64, 0.10, 4000

    def ladder(self, rng: random.Random, shares, search):
        draws = [rng.random() for _ in range(self.N)]

        def check(i):
            return within_tolerance(sum(u < shares[i] for u in draws), self.N, self.TOLERANCE)

        return search(list(range(len(shares))), check)[1]

    def searches(self, first):
        return {
            "walk": walk_levels,
            "bisect": lambda levels, check: bisect_levels(levels, check, first=first),
        }

    def test_headroom_is_not_reported_beyond_the_true_limit(self):
        # Eight spending levels; the first three hold (2% short), the rest just fail (10.5% short).
        shares = [0.02, 0.02, 0.02] + [0.105] * 5
        for name, search in self.searches("end").items():
            rng = random.Random(1)
            beyond = sum((self.ladder(rng, shares, search) or -1) >= 3 for _ in range(self.REPS))
            with self.subTest(search=name):
                self.assertLessEqual(beyond / self.REPS, 0.05 + 0.01)

    def test_a_remedy_is_not_reported_sufficient_when_it_is_not(self):
        # Five cuts, most severe first; only the two most severe suffice.
        shares = [0.01, 0.03, 0.105, 0.2, 0.3]
        for name, search in self.searches("start").items():
            rng = random.Random(2)
            wrong = sum((self.ladder(rng, shares, search) or -1) >= 2 for _ in range(self.REPS))
            with self.subTest(search=name):
                self.assertLessEqual(wrong / self.REPS, 0.05 + 0.01)

    def test_a_do_nothing_remedy_is_not_sufficient(self):
        # Every level is the household as written, just outside tolerance.
        for name, search in self.searches("start").items():
            rng = random.Random(3)
            found = sum(self.ladder(rng, [0.105] * 5, search) is not None for _ in range(self.REPS))
            with self.subTest(search=name):
                self.assertLessEqual(found / self.REPS, 0.05 + 0.01)


class TestConfirmation(unittest.TestCase):
    """The confirmation stage on simulated paired differences: per profile at most ``max_attempts`` tests in up to
    three looks; the chance that any of them accepts a step that gains nothing stays at or under ``alpha / 2``."""

    REPS = 1500

    def family_rate(self, draw, seed):
        budget = SearchBudget()
        looks, level = budget.confirm_looks, budget.confirm_level
        rng = random.Random(seed)
        wrong = 0
        for _ in range(self.REPS):
            accepted = False
            for _ in range(budget.max_attempts):
                diffs = [draw(rng) for _ in range(looks[-1])]
                result, _ = confirm_in_looks(
                    looks, lambda n, d=diffs: paired_interval(d[:n], level), accept_from=budget.evaluation_trials
                )
                accepted = accepted or result == "accepted"
            wrong += accepted
        return wrong / self.REPS

    def test_looks_accept_stop_for_futility_or_run_out(self):
        budget = SearchBudget()
        self.assertEqual(budget.confirm_looks, [24, 64, 96])
        self.assertEqual(budget.accept_looks, [64, 96])
        self.assertAlmostEqual(budget.confirm_level, 1 - 0.05 / 12)
        looks, accept = budget.confirm_looks, budget.evaluation_trials
        seen = []

        def interval_at(mean):
            def at(n):
                seen.append(n)
                return paired_interval([mean + (0.5 if i % 2 else -0.5) for i in range(n)], budget.confirm_level)

            return at

        self.assertEqual(confirm_in_looks(looks, interval_at(1.0), accept_from=accept)[0], "accepted")
        self.assertEqual(seen, [24, 64])  # clear at 24 already, but accepted only on all 64 evaluation trials
        seen.clear()
        self.assertEqual(confirm_in_looks(looks, interval_at(-0.1), accept_from=accept)[0], "futile")
        self.assertEqual(seen, [24])  # futility may stop early
        seen.clear()
        self.assertEqual(confirm_in_looks(looks, interval_at(0.17), accept_from=accept)[0], "accepted")
        self.assertEqual(seen, [24, 64, 96])
        seen.clear()
        self.assertEqual(confirm_in_looks(looks, interval_at(0.05), accept_from=accept)[0], "not_confirmed")
        self.assertEqual(seen, [24, 64, 96])

    def test_a_step_that_harms_one_future_in_ten_is_not_accepted_on_its_early_trials(self):
        # Small gains in every trial, and a large loss in about one trial in ten, none of them among the first 24.
        rng = random.Random(20261217)
        harmed = {24 + 7 * k for k in range(10)}  # 6 of the 64 evaluation trials, 10 of 96
        diffs = [-3.0 if i in harmed else 0.05 + rng.uniform(-0.002, 0.002) for i in range(96)]
        budget = SearchBudget()
        level = budget.confirm_level

        def interval_at(n):
            return paired_interval(diffs[:n], level)

        result, interval = confirm_in_looks(budget.confirm_looks, interval_at, accept_from=budget.evaluation_trials)
        self.assertNotEqual(result, "accepted")
        self.assertLess(interval.mean, 0)
        # Accepting from the first look, as the search once did, takes it on its first 24 trials.
        self.assertEqual(confirm_in_looks([24, 48, 96], interval_at)[0], "accepted")

    def test_do_nothing_and_noise_are_not_confirmed(self):
        alpha = SearchBudget().alpha
        noises = {
            "do nothing": lambda r: 0.0,
            "normal": lambda r: r.gauss(0, 1),
            "heavy tails (t, 3 df)": lambda r: r.gauss(0, 1) / math.sqrt(sum(r.gauss(0, 1) ** 2 for _ in range(3)) / 3),
            "independent draws of a skewed utility": lambda r: (
                (math.exp(r.gauss(0, 1)) - (3.0 if r.random() < 0.2 else 0.0))
                - (math.exp(r.gauss(0, 1)) - (3.0 if r.random() < 0.2 else 0.0))
            ),
            "rare large gains": lambda r: math.exp(r.gauss(0, 1)) - math.exp(0.5),
        }
        for i, (name, draw) in enumerate(noises.items()):
            with self.subTest(noise=name):
                self.assertLessEqual(self.family_rate(draw, i), alpha / 2 + 0.012)


class TestPlanCheck(unittest.TestCase):
    def test_steps_are_dropped_from_the_end_until_the_plan_gains(self):
        gains = {1: 0.5, 2: -0.1, 3: 0.2}
        self.assertEqual(trim_plan(["a", "b", "c"], gains.__getitem__), (["a", "b", "c"], []))
        gains = {1: 0.5, 2: -0.1, 3: -0.2}
        self.assertEqual(trim_plan(["a", "b", "c"], gains.__getitem__), (["a"], ["b", "c"]))
        self.assertEqual(trim_plan(["a", "b"], {1: 0.0, 2: -1.0}.__getitem__), ([], ["a", "b"]))
        self.assertEqual(trim_plan([], {}.__getitem__), ([], []))

    def test_a_plan_records_its_gain_and_the_shortfalls_it_adds_and_removes(self):
        result = search_household(MATCH_UNUSED, candidates=MATCH_STEPS, budget=SMALL, root_seed=3, workers=WORKERS)
        answer = result.profiles["balanced"]
        self.assertTrue(answer.plan)
        check = answer.plan_check
        self.assertEqual(check.evidence.trials, SMALL.evaluation_trials)
        self.assertGreater(check.evidence.mean, 0)
        self.assertEqual(check.dropped, ())
        self.assertGreaterEqual(check.adds_shortfall, 0)
        self.assertGreaterEqual(check.removes_shortfall, 0)
        self.assertNotIn("dropped_by_plan_check", [a.result for a in answer.attempts])
        for step in answer.plan:
            self.assertGreaterEqual(step.evidence.trials, SMALL.evaluation_trials)  # accepted on every evaluation trial
        self.assertEqual(SearchResult.from_json(result.to_json()), result)
        self.assertEqual(result.budget_use["profiles"]["balanced"]["status"], 0)  # the plan already ran on them


def _mark_worker(path: str) -> None:
    """A pool initializer for the test below: leaves a file named after the worker's process id."""
    import os

    with open(os.path.join(path, str(os.getpid())), "w") as handle:
        handle.write("ok")


class TestForCallers(unittest.TestCase):
    def test_the_seed_blocks(self):
        seeds = search_seeds(3, SMALL)
        self.assertEqual(len(seeds.screening), SMALL.screen_max)
        self.assertEqual(len(seeds.evaluation), SMALL.evaluation_trials)
        self.assertEqual(len(seeds.confirmation), SMALL.confirm_max)
        self.assertEqual(seeds.confirmation[: SMALL.evaluation_trials], seeds.evaluation)
        self.assertFalse(set(seeds.screening) & set(seeds.confirmation))
        self.assertEqual(evaluation_seeds(3, SMALL), seeds.evaluation)
        self.assertEqual(search_seeds(3, SMALL), seeds)

    def test_the_household_as_written_on_the_evaluation_trials_and_guarded_workers(self):
        import tempfile

        with tempfile.TemporaryDirectory() as marks:
            result = search_household(
                CASH_ONLY,
                candidates=ORDER_STEPS,
                budget=SMALL,
                root_seed=1,
                workers=2,
                initializer=_mark_worker,
                initargs=(marks,),
            )
            import os

            self.assertTrue(os.listdir(marks))  # the initializer ran in the workers
        records = result.evaluation_records
        self.assertEqual([r.seed for r in records], list(evaluation_seeds(1, SMALL)))
        self.assertNotIn("evaluation_records", result.to_dict())
        with_records = result.to_dict(records=True)
        self.assertEqual(len(with_records["evaluation_records"]), SMALL.evaluation_trials)
        self.assertEqual(SearchResult.from_dict(with_records).evaluation_records, records)
        self.assertEqual(
            result.profiles["balanced"].status_before.shortfall_share,
            round(sum(1 for r in records if r.shortfall_years) / len(records), 4),
        )


class TestBudget(unittest.TestCase):
    def test_the_budget_is_never_exceeded(self):
        tight = replace(SMALL, max_trials=SMALL.shared_minimum + SMALL.profile_allowance + 30)
        steps = [s.token() for s in applicable_steps(MATCH_UNUSED)]
        result = search_household(MATCH_UNUSED, candidates=steps, budget=tight, root_seed=4, workers=WORKERS)
        self.assertLessEqual(result.trials, tight.max_trials)
        self.assertTrue(result.budget_exhausted)
        self.assertIn("not_scored", {c.gains["balanced"].status for c in result.candidates})
        use = result.budget_use
        self.assertEqual(
            use["reference"] + use["screening"] + sum(sum(v.values()) for v in use["profiles"].values()), result.trials
        )
        self.assertEqual(use["total"], result.trials)

    @staticmethod
    def starved(budget: SearchBudget, allowance: int, max_trials: int) -> SearchBudget:
        """A budget below the validated minimum, to force stages to run out."""
        budget = replace(budget)
        object.__setattr__(budget, "profile_allowance", allowance)
        object.__setattr__(budget, "max_trials", max_trials)
        return budget

    def test_each_stage_says_when_the_budget_stopped_it(self):
        # Screening: a candidate's look does not fit.
        tight = replace(SMALL, max_trials=SMALL.shared_minimum + SMALL.profile_allowance + 30)
        steps = [s.token() for s in applicable_steps(MATCH_UNUSED, ["k401", "ira", "sweep", "alloc"])]
        result = search_household(MATCH_UNUSED, candidates=steps, budget=tight, root_seed=4, workers=WORKERS)
        self.assertTrue(result.budget_stopped["screening"])
        loaded = SearchResult.from_json(result.to_json(timing=False))
        self.assertEqual(loaded.budget_stopped, result.budget_stopped)
        old = result.to_dict(timing=False)
        del old["budget_stopped"]
        self.assertEqual(SearchResult.from_dict(old).budget_stopped, {})  # a result made before the field
        # The plan and the headroom: an allowance too small to confirm a step or check a headroom level.
        pilot = len(MATCH_STEPS) * SMALL.screen_pilot
        budget = self.starved(SMALL, 10, SMALL.shared_minimum + pilot + 10)
        result = search_household(MATCH_UNUSED, candidates=MATCH_STEPS, budget=budget, root_seed=3, workers=WORKERS)
        stopped = result.budget_stopped["profiles"]["balanced"]
        self.assertTrue(stopped["plan"])
        self.assertTrue(stopped["headroom"])
        self.assertFalse(stopped["status"])
        self.assertLessEqual(result.trials, budget.max_trials)
        # Remedies: too little for one remedy level.
        budget = self.starved(SMALL, 10, SMALL.shared_minimum + len(ORDER_STEPS) * SMALL.screen_pilot + 10)
        result = search_household(SPENDER, candidates=ORDER_STEPS, budget=budget, root_seed=4, workers=WORKERS)
        self.assertTrue(result.budget_stopped["profiles"]["balanced"]["remedies"])
        self.assertFalse(result.budget_stopped["profiles"]["balanced"]["headroom"])

    def test_a_ladder_left_out_by_the_budget_is_not_a_stop(self):
        budget = replace(SMALL, headroom="spending")
        result = search_household(COMFORTABLE, candidates=["alloc:alex:60@now"], budget=budget, workers=WORKERS)
        self.assertEqual(result.profiles["balanced"].headroom.not_evaluated, ("retirement:alex",))
        self.assertFalse(result.budget_stopped["profiles"]["balanced"]["headroom"])

    def test_a_later_profile_keeps_its_allowance(self):
        # The first profile's headroom could use far more than its allowance; the second still gets its plan,
        # status and confirmation runs.
        allowance = SMALL.reserve + 10  # too little for one headroom level
        steps = ["k401:alex_401k:15,pre@now", "k401:alex_401k:max,pre@now"]
        screening = len(steps) * SMALL.screen_pilot  # room for the pilot look only
        budget = replace(
            SMALL, profile_allowance=allowance, max_trials=SMALL.shared_minimum + screening + 2 * allowance
        )
        result = search_household(
            COMFORTABLE,
            candidates=steps,
            budget=budget,
            root_seed=6,
            profiles=["balanced", "security_first"],
            workers=WORKERS,
        )
        self.assertLessEqual(result.trials, budget.max_trials)
        use = result.budget_use
        leftover = budget.screening_cap(2) - use["reference"] - use["screening"]
        first = sum(use["profiles"]["balanced"].values())
        self.assertLessEqual(first, allowance + leftover)
        balanced = result.profiles["balanced"]
        self.assertLessEqual(first, budget.max_trials - allowance - use["reference"] - use["screening"])
        self.assertIsNotNone(balanced.status_after)
        second = result.profiles["security_first"]
        self.assertIsNotNone(second.status_after)
        self.assertNotIn("budget", [a.result for a in second.attempts])

    def test_a_ladder_the_budget_cut_short_is_not_reported_as_zero(self):
        small = replace(SMALL, evaluation_trials=40)  # a level costs more than half of what is left for headroom
        budget = replace(small, profile_allowance=small.reserve, max_trials=small.shared_minimum + small.reserve)
        result = search_household(
            COMFORTABLE, candidates=["alloc:alex:60@now"], budget=budget, root_seed=6, workers=WORKERS
        )
        headroom = result.profiles["balanced"].headroom
        ladders = [headroom.spending, *headroom.retirement]
        cut = [lever for lever in ladders if not lever.complete]
        self.assertTrue(cut)
        for lever in cut:
            self.assertTrue(lever.value is None or any(c.within for c in lever.tried))
        self.assertTrue(any(lever.value is None for lever in cut))
        self.assertIn("not evaluated", format_result(result))

    def test_a_budget_can_leave_headroom_ladders_out_and_says_so(self):
        budget = replace(SMALL, headroom="spending")
        result = search_household(COMFORTABLE, candidates=["alloc:alex:60@now"], budget=budget, workers=WORKERS)
        headroom = result.profiles["balanced"].headroom
        self.assertEqual(headroom.retirement, ())
        self.assertEqual(headroom.not_evaluated, ("retirement:alex",))
        self.assertIsNotNone(headroom.spending)
        self.assertEqual(SearchBudget.for_dataset().headroom, "spending")
        self.assertEqual(SearchBudget.for_dataset().promising_per_target, 1)
        self.assertEqual(SearchBudget.for_dataset(2).max_trials, 1000 + 2 * 600)
        with self.assertRaises(ValueError):
            replace(SMALL, headroom="some")

    def test_settings_are_checked(self):
        with self.assertRaises(ValueError):
            SearchBudget(max_trials=10)
        with self.assertRaises(ValueError):
            SearchBudget(screen_start=1)
        with self.assertRaises(ValueError):
            SearchBudget(screen_start=16, screen_max=8)
        with self.assertRaises(ValueError):
            SearchBudget(profile_allowance=50)  # less than one plan's confirmations and status
        with self.assertRaises(ValueError):
            SearchBudget(evaluation_trials=10)  # fewer than the confirmation trials
        with self.assertRaises(ValueError):
            SearchBudget().check_profiles(4)  # four profiles need more than the one-profile default
        self.assertEqual(SearchBudget.for_profiles(4).max_trials, 1000 + 4 * SearchBudget().profile_allowance)
        SearchBudget.for_profiles(4).check_profiles(4)
        with self.assertRaises(ValueError):
            search_household(CASH_ONLY, candidates=ORDER_STEPS, budget=SMALL, profiles=list(PROFILES), workers=WORKERS)
        self.assertEqual(SearchBudget(screen_start=8, screen_max=32).looks, 3)
        self.assertEqual(SearchBudget.from_dict({**SMALL.to_dict(), "unknown": 1}), SMALL)


class TestUnpairedFallback(unittest.TestCase):
    def test_unpaired_candidates_use_an_unpaired_interval_and_say_so(self):
        steps = ["order:hh:roth@now", "order:hh:pretax@now", "order:hh:taxable@now"]
        result = search_household(
            CASH_ONLY, candidates=steps, budget=SMALL, root_seed=2, hooks=null_hooks(CASH_ONLY), workers=WORKERS
        )
        self.assertTrue(result.hooks)
        for c in result.candidates:
            self.assertFalse(c.paired)
            self.assertFalse(c.gains["balanced"].evidence.paired)
        self.assertEqual(result.profiles["balanced"].plan, ())
        self.assertIn("test hooks", format_result(result))


class TestRanking(unittest.TestCase):
    @staticmethod
    def step(token, year, month, gain):
        return PlanStep(token, year, month, Evidence(gain, gain / 2, gain * 2, 0.99, 24, True))

    def test_next_step_is_the_largest_now_gain_and_the_rest_are_in_time_order(self):
        steps = [
            self.step("k401:a.401k:max,pre@now", 2026, 1, 0.4),
            self.step("claim:a@age70", 2041, 3, 0.9),
            self.step("sweep:a:6@now", 2026, 1, 0.6),
            self.step("roth:a:22,5@age62", 2033, 3, 0.2),
        ]
        next_step, future = _rank_steps(steps)
        self.assertEqual(next_step, "sweep:a:6@now")
        self.assertEqual(future, ["k401:a.401k:max,pre@now", "roth:a:22,5@age62", "claim:a@age70"])

    def test_no_now_step_means_no_next_step(self):
        next_step, future = _rank_steps([self.step("claim:a@age70", 2041, 3, 0.9)])
        self.assertIsNone(next_step)
        self.assertEqual(future, ["claim:a@age70"])
        self.assertEqual(_rank_steps([]), (None, []))


class TestCommand(unittest.TestCase):
    def test_the_command_reads_any_spec_path_and_leads_with_the_status(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "household.json"
            path.write_text(json.dumps(SPENDER))
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["--spec", str(path), "--budget", "1200", "--workers", "2", "--json"]), 0)
            result = SearchResult.from_json(out.getvalue())
            self.assertEqual(set(result.profiles), {"balanced"})
            self.assertEqual(result.budget.max_trials, 1200)
            out = io.StringIO()
            with redirect_stdout(out):
                main(["--spec", str(path), "--profile", "legacy", "--workers", str(WORKERS)])
            text = out.getvalue()
        self.assertIn("profile: legacy", text)
        order = [text.index(s) for s in ("Status as written", "Status with the plan", "Next step", "Remedy:")]
        self.assertEqual(order, sorted(order))
        self.assertLess(text.index("Remedies tried"), text.index("Candidates scored"))


if __name__ == "__main__":
    unittest.main()
