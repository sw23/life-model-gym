# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the plan-step vocabulary: types, tokens and per-household candidates."""

import copy
import unittest

from hypothesis import given, settings
from hypothesis import strategies as st
from life_model.api import example_spec
from life_model.spec import EXAMPLES

from life_model_gym.actions.steps import (
    EFFICIENCY_FAMILIES,
    FAMILIES,
    HEADROOM_RETIRE_YEARS,
    HEADROOM_SPEND_PCTS,
    HOUSEHOLD,
    PREFERENCE_FAMILIES,
    REMEDY_SPEND_CUTS,
    REMEDY_WORK_YEARS,
    Plan,
    Step,
    Timing,
    TokenError,
    applicable_steps,
    candidate_bound,
    combined_remedy,
    headroom_steps,
    is_efficiency,
    planned_retirement_age,
    pretax_sources,
    remedy_steps,
    spec_data,
)

_CANDIDATES = {name: applicable_steps(example_spec(name)) for name in EXAMPLES}


def minimal_household(**person) -> dict:
    """A one-person synthetic household (a renter with a bank account), with ``person`` fields merged in."""
    base = {
        "id": "alex",
        "name": "Alex",
        "age": 40,
        "birth": "1985-06",
        "retirement_age": 65,
        "spending": {"amount_annual": 30000, "growth_pct": "economy"},
        "accounts": [{"kind": "bank", "balance": 20000}],
    }
    base.update(person)
    return {
        "spec_version": 1,
        "meta": {
            "name": "Synthetic single",
            "start_year": 2026,
            "end_year": 2075,
            "default_state": "TX",
            "accepted_warnings": ["cash_not_invested", "no_health_coverage"],
        },
        "people": [base],
    }


def working_household(**person) -> dict:
    job = {"id": "alex_job", "company": "Example Co", "salary_annual": 80000, "raise_pct": "economy"}
    fields = {
        "jobs": [job],
        "accounts": [
            {"kind": "bank", "balance": 20000},
            {"kind": "401k", "job": "alex_job", "pretax_balance": 40000, "pretax_contrib_pct": 6},
        ],
        "social_security": {"claim_age": 67, "assumed_career_start_age": 22},
    }
    fields.update(person)
    return minimal_household(**fields)


class TestTokens(unittest.TestCase):
    def test_timing_tokens(self):
        cases = {
            Timing.now(): "now",
            Timing.at_age(62): "age62",
            Timing.in_year(2031): "y2031",
            Timing.when("market_down"): "if-market_down",
        }
        for timing, token in cases.items():
            self.assertEqual(timing.token(), token)
            self.assertEqual(Timing.parse(token), timing)

    def test_step_and_plan_tokens(self):
        step = Step("k401", "john.401k", ("10", "roth"), Timing.now())
        self.assertEqual(step.token(), "k401:john.401k:10,roth@now")
        self.assertEqual(Step.parse(step.token()), step)
        self.assertEqual(Step.parse("claim:jane@age70"), Step("claim", "jane", (), Timing.at_age(70)))
        plan = Plan.of("retire:john@age62", "claim:john@age70", "spend:hh:-5@y2030")
        self.assertEqual(plan.token(), "retire:john@age62+claim:john@age70+spend:hh:-5@y2030")
        self.assertEqual(Plan.parse(plan.token()), plan)

    def test_empty_plan(self):
        self.assertEqual(Plan.EMPTY.token(), "base")
        self.assertIs(Plan.parse("base"), Plan.EMPTY)
        self.assertEqual(len(Plan.EMPTY), 0)

    def test_malformed_tokens_raise(self):
        bad = [
            "",
            "k401:john.401k:10,roth",  # no timing
            "k401:john.401k:11,roth@now",  # off the grid
            "k401:john.401k:0,roth@now",  # excluded combination (0 stops both buckets: written 0,pre)
            "nope:john@now",  # unknown family
            "claim:john@age",  # no age
            "claim:john@y31",  # not a 4-digit year
            "claim:jo hn@age70",  # space
            "spend:john:5@now",  # a household family must target hh
            "alloc:john:60@age50",  # a timing the family does not take
            "retire:john:5@age60",  # parameters on a family without any
            "claim:john@if-Down",  # a condition is lower case
            "claim:john@age70+",  # empty step
        ]
        for token in bad:
            with self.subTest(token=token), self.assertRaises(TokenError):
                Plan.parse(token)

    def test_steps_are_hashable_values(self):
        a = Step.parse("sweep:alex:6@now")
        self.assertEqual(a, Step("sweep", "alex", ("6",), Timing.now()))
        self.assertEqual(len({a, Step.parse("sweep:alex:6@now")}), 1)


class TestFamilies(unittest.TestCase):
    def test_grids_are_small(self):
        for name, family in FAMILIES.items():
            with self.subTest(family=name):
                if name != "spend":  # spend carries the remedy and headroom levels
                    for _, values in family.params:
                        self.assertLessEqual(len(values), 5)
                    self.assertLessEqual(len(family.grid()), 9)
                self.assertIn("now", family.timings)
                self.assertIn("condition", family.timings)
                self.assertTrue(family.doc)

    def test_spend_grid_holds_every_remedy_and_headroom_level(self):
        values = {int(v) for (v,) in FAMILIES["spend"].grid()}
        self.assertTrue({-10, -5, 5, 10} <= values)
        self.assertTrue({-c for c in REMEDY_SPEND_CUTS} <= values)
        self.assertTrue(set(HEADROOM_SPEND_PCTS) <= values)
        for pct in values:
            self.assertEqual(Step.parse(f"spend:hh:{pct}@now").params, (str(pct),))

    def test_two_kinds_of_family(self):
        self.assertEqual(set(PREFERENCE_FAMILIES), {"spend", "retire"})
        self.assertEqual(set(EFFICIENCY_FAMILIES) | set(PREFERENCE_FAMILIES), set(FAMILIES))
        self.assertFalse(set(EFFICIENCY_FAMILIES) & set(PREFERENCE_FAMILIES))
        self.assertTrue(is_efficiency("k401:a.401k:max,pre@now"))
        self.assertTrue(is_efficiency(Step.parse("roth:a:22,rmd@age65")))
        self.assertFalse(is_efficiency("spend:hh:-5@now"))
        self.assertFalse(is_efficiency("retire:a@age60"))

    def test_timings_follow_what_the_spec_can_express(self):
        # Standing fields with no event to change them later take effect now only.
        for name in ("alloc", "extra", "order"):
            self.assertEqual(FAMILIES[name].timings, frozenset({"now", "condition"}))
        self.assertNotIn("year", FAMILIES["retire"].timings)
        self.assertNotIn("age", FAMILIES["prepay"].timings)
        for name in ("k401", "ira", "hsa", "sweep", "claim", "roth", "spend"):
            self.assertTrue({"now", "age", "year"} <= FAMILIES[name].timings, name)


ALL_CANDIDATES = [step for steps in _CANDIDATES.values() for step in steps]


class TestRoundTrip(unittest.TestCase):
    def test_every_candidate_round_trips(self):
        for step in ALL_CANDIDATES:
            token = step.token()
            with self.subTest(token=token):
                self.assertTrue(token.isascii())
                self.assertFalse(any(ch.isspace() for ch in token))
                self.assertEqual(Step.parse(token), step)
                self.assertEqual(Step.parse(token).token(), token)

    @settings(max_examples=200, deadline=None)
    @given(st.lists(st.sampled_from(ALL_CANDIDATES), max_size=6))
    def test_plans_of_candidates_round_trip(self, steps):
        plan = Plan(tuple(steps))
        self.assertEqual(Plan.parse(plan.token()), plan)

    @settings(max_examples=300, deadline=None)
    @given(
        st.sampled_from(sorted(FAMILIES)),
        st.sampled_from(["alex", "john.401k", "jane.bank.1", "jane_brokerage", "a-b_C9"]),
        st.data(),
    )
    def test_any_valid_step_round_trips(self, name, target, data):
        family = FAMILIES[name]
        params = data.draw(st.sampled_from(family.grid()))
        kind = data.draw(st.sampled_from(sorted(family.timings)))
        if kind == "now":
            timing = Timing.now()
        elif kind == "age":
            timing = Timing.at_age(data.draw(st.integers(0, 120)))
        elif kind == "year":
            timing = Timing.in_year(data.draw(st.integers(1000, 9999)))
        else:
            timing = Timing.when(data.draw(st.from_regex(r"[a-z][a-z0-9_]{0,12}", fullmatch=True)))
        step = Step(name, HOUSEHOLD if family.target_kind == "household" else target, params, timing)
        self.assertEqual(Step.parse(step.token()), step)


class TestApplicableSteps(unittest.TestCase):
    def test_candidates_are_bounded_and_stable(self):
        for name in EXAMPLES:
            with self.subTest(example=name):
                steps = _CANDIDATES[name]
                self.assertTrue(steps)
                self.assertLessEqual(len(steps), candidate_bound(example_spec(name)))
                self.assertLessEqual(len(steps), 110)
                self.assertEqual(len(set(steps)), len(steps))
                self.assertEqual(applicable_steps(example_spec(name)), steps)

    def test_does_not_mutate_its_input(self):
        data = spec_data(example_spec("married_homeowners"))
        before = copy.deepcopy(data)
        applicable_steps(data)
        self.assertEqual(data, before)

    def test_no_restatements(self):
        tokens = {s.token() for s in _CANDIDATES["married_homeowners"]}
        # Jane defers 15% pre-tax; both plan to retire at 60 and claim at 67; the order is the default.
        self.assertNotIn("k401:jane.401k:15,pre@now", tokens)
        self.assertIn("k401:jane.401k:15,roth@now", tokens)
        self.assertNotIn("retire:john@age60", tokens)
        self.assertNotIn("claim:jane@age67", tokens)
        self.assertNotIn("order:hh:dflt@now", tokens)
        # Lee's claim event already claims at 70.
        retiree = {s.token() for s in _CANDIDATES["retiree_couple"]}
        self.assertNotIn("claim:lee@age70", retiree)
        self.assertIn("claim:lee@now", retiree)

    def test_steps_that_cannot_apply_are_left_out(self):
        retiree = {s.token() for s in _CANDIDATES["retiree_couple"]}
        # Pat already claims; nobody works (no contribution or retirement steps); no mortgage.
        self.assertFalse(any(t.startswith("claim:pat") for t in retiree))
        self.assertFalse(any(t.split(":")[0] in ("k401", "ira", "hsa", "retire", "extra", "prepay") for t in retiree))
        renter = {s.token() for s in _CANDIDATES["single_renter"]}
        # The condo is bought by a later event, so there is no mortgage to pay down now.
        self.assertFalse(any(t.startswith(("extra:sam.home", "prepay:")) for t in renter))
        self.assertIn("extra:sam.student:250@now", renter)

    def test_no_job_means_no_contribution_or_retirement_steps(self):
        families = {s.family for s in applicable_steps(minimal_household())}
        # No job, no Social Security, no pre-tax money, no loan and no investment account.
        self.assertFalse(families & {"k401", "ira", "hsa", "retire", "claim", "roth", "extra", "prepay", "alloc"})
        self.assertEqual(families, {"sweep", "spend", "order"})

    def test_worker_candidates(self):
        tokens = {s.token() for s in applicable_steps(working_household())}
        self.assertNotIn("k401:alex.401k:6,pre@now", tokens)  # what the household already does
        self.assertIn("k401:alex.401k:max,roth@now", tokens)
        self.assertIn("k401:alex.401k:0,pre@now", tokens)
        self.assertIn("retire:alex@age62", tokens)
        self.assertNotIn("retire:alex@now", tokens)  # 40 is younger than any retirement candidate
        self.assertEqual({t for t in tokens if t.startswith("claim:")}, {f"claim:alex@age{a}" for a in (62, 65, 70)})
        self.assertIn("roth:alex:22,rmd@age65", tokens)  # from retirement until required distributions

    def test_families_limit_the_candidates(self):
        spec = working_household()
        everything = applicable_steps(spec)
        efficient = applicable_steps(spec, EFFICIENCY_FAMILIES)
        self.assertEqual(efficient, [s for s in everything if s.family in EFFICIENCY_FAMILIES])
        self.assertFalse({s.family for s in efficient} & set(PREFERENCE_FAMILIES))
        # spend candidates stay the four small changes even though the grid is wider.
        self.assertEqual(
            {s.token() for s in everything if s.family == "spend"},
            {f"spend:hh:{p}@now" for p in ("-10", "-5", "5", "10")},
        )
        with self.assertRaises(KeyError):
            applicable_steps(spec, ["nope"])

    def test_a_conversion_counts_the_pre_tax_saving_that_is_planned(self):
        no_balance = working_household(
            accounts=[
                {"kind": "bank", "balance": 20000},
                {"kind": "401k", "id": "alex_401k", "job": "alex_job", "pretax_balance": 0, "pretax_contrib_pct": 0},
            ]
        )
        self.assertNotIn("roth", {s.family for s in applicable_steps(no_balance)})
        from life_model_gym.actions.compile import compile_plan

        deferring = compile_plan(no_balance, "k401:alex_401k:10,pre@now")
        self.assertEqual(len(pretax_sources(deferring["people"][0], deferring)), 1)
        self.assertIn("roth:alex:22,rmd@age65", {s.token() for s in applicable_steps(deferring)})
        roth_only = compile_plan(no_balance, "k401:alex_401k:10,roth@now")
        self.assertEqual(pretax_sources(roth_only["people"][0], roth_only), [])

    def test_someone_already_claiming_gets_no_claim_step(self):
        spec = working_household(age=68, birth="1957-06", retirement_age=70)
        families = {s.family for s in applicable_steps(spec)}
        self.assertNotIn("claim", families)
        self.assertIn("retire", families)


class TestRemediesAndHeadroom(unittest.TestCase):
    def test_remedy_ladders(self):
        levers = remedy_steps(working_household())  # 40, retiring at 65
        self.assertEqual([lever.name for lever in levers], ["spending", "retirement"])
        spending, work = levers
        self.assertEqual([v for v, _ in spending.levels], [-c for c in REMEDY_SPEND_CUTS])
        self.assertEqual(spending.levels[0][1], (Step.parse("spend:hh:-5@now"),))
        self.assertEqual([v for v, _ in work.levels], [float(y) for y in REMEDY_WORK_YEARS])
        self.assertEqual(
            [s.token() for _, (s,) in work.levels], [f"retire:alex@age{65 + y}" for y in REMEDY_WORK_YEARS]
        )
        self.assertEqual(work.planned_age, 65.0)
        combo = combined_remedy(working_household())
        self.assertEqual(combo.levels[0][1], (Step.parse("spend:hh:-5@now"), Step.parse("retire:alex@age66")))
        # A retiree can only spend less.
        self.assertEqual(
            [lever.name for lever in remedy_steps(minimal_household(age=70, retirement_age=65))], ["spending"]
        )
        self.assertIsNone(combined_remedy(minimal_household(age=70, retirement_age=65)))

    def test_work_longer_levels_stop_at_the_end_of_the_run(self):
        spec = working_household()
        spec["meta"]["end_year"] = 2053  # alex (born 1985) turns 68 in 2053
        (work,) = [lever for lever in remedy_steps(spec) if lever.name == "retirement"]
        self.assertEqual([v for v, _ in work.levels], [1.0, 2.0, 3.0])

    def test_headroom_ladders(self):
        spending, retire = headroom_steps(working_household())
        self.assertEqual([v for v, _ in spending.levels], [float(p) for p in HEADROOM_SPEND_PCTS])
        self.assertEqual([v for v, _ in retire.levels], [-float(y) for y in HEADROOM_RETIRE_YEARS])
        self.assertEqual(retire.levels[-1][1][0].token(), "retire:alex@age60")
        # Close to the planned retirement the ladder ends with retiring now.
        near = working_household(age=63, birth="1963-06")
        (_, retire) = headroom_steps(near)
        self.assertEqual([v for v, _ in retire.levels], [-1.0, -2.0])
        self.assertEqual(retire.levels[-1][1][0].token(), "retire:alex@now")

    def test_the_planned_retirement_counts_an_earlier_retire_event(self):
        spec = spec_data(working_household())
        self.assertEqual(planned_retirement_age(spec, spec["people"][0]), 65.0)
        spec["events"] = [{"action": "retire", "person": "alex", "at": {"age": 58}}]
        self.assertEqual(planned_retirement_age(spec, spec["people"][0]), 58.0)
        (work,) = [lever for lever in remedy_steps(spec) if lever.name == "retirement"]
        self.assertEqual(work.levels[0][1][0].token(), "retire:alex@age59")


if __name__ == "__main__":
    unittest.main()
