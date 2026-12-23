# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for compiling plans into household specs: shape, mapping, errors, validation and strict runs."""

import copy
import itertools
import json
import unittest
import warnings

import pytest
from life_model import api
from life_model.api import example_spec
from life_model.spec import EXAMPLES, HouseholdSpec

from life_model_gym.actions.compile import RETIREMENT_SPENDING_ID, compile_plan, retirement_spending_events
from life_model_gym.actions.steps import (
    ConditionalStepUnsupported,
    ConflictingSteps,
    Plan,
    StepNotApplicable,
    applicable_steps,
    planned_retirement_age,
    spec_data,
)
from tests.actions.test_steps import working_household

_CANDIDATES = {name: applicable_steps(example_spec(name)) for name in EXAMPLES}

#: Multi-step plans exercising every timing a family compiles to, several families at once.
MULTI_STEP = {
    "married_homeowners": [
        "k401:jane.401k:max,roth@now+ira:john:roth@now+sweep:john:6@now+extra:jane.car:250@now",
        "retire:john@age62+claim:john@age70+roth:john:12,rmd@age62+spend:hh:-10@age62",
        "k401:john.401k:10,pre@now+k401:john.401k:max,pre@age50+k401:john.401k:0,pre@y2040",
        "ira:jane:trad@now+ira:jane:roth@y2030+sweep:jane:3@now+sweep:jane:off@y2035",
        "prepay:john.home:50@now+prepay:john.home:100@y2031+alloc:jane:60@now+order:hh:pretax@now",
    ],
    "retiree_couple": [
        "claim:lee@age67+roth:pat:22,5@now+roth:lee:12,10@y2027+order:hh:roth@now+spend:hh:5@y2030",
        "alloc:pat:60@now+alloc:lee:40@now+sweep:pat:12@now+roth:pat:24,rmd@now",
    ],
    "single_renter": ["k401:sam.401k:max,pre@age35+ira:sam:roth@now+retire:sam@age60+claim:sam@y2063"],
    "self_employed": ["hsa:morgan.hsa:max@age40+ira:morgan:trad@y2027+retire:morgan@age55+claim:morgan@age70"],
}


def _quiet_run(spec, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a warning from a compiled spec is a failure
        return api.run(spec, checks="strict", scenario="stochastic", seed=3, **kwargs)


def _first_of_each_family(steps):
    seen, out = set(), []
    for step in steps:
        if step.family not in seen:
            seen.add(step.family)
            out.append(step)
    return out


class TestCompileShape(unittest.TestCase):
    def test_empty_plan_is_the_household_as_written(self):
        for name in EXAMPLES:
            spec = example_spec(name)
            self.assertEqual(compile_plan(spec, Plan.EMPTY), spec_data(spec))
            self.assertEqual(compile_plan(spec, "base"), spec_data(spec))

    def test_never_mutates_its_input(self):
        data = spec_data(example_spec("married_homeowners"))
        before = copy.deepcopy(data)
        model = HouseholdSpec.model_validate(copy.deepcopy(data))
        model_before = model.model_dump()
        plan = Plan.parse(MULTI_STEP["married_homeowners"][0])
        for spec in (data, model):
            compile_plan(spec, plan)
        self.assertEqual(data, before)
        self.assertEqual(model.model_dump(), model_before)

    def test_output_is_plain_json(self):
        out = compile_plan(example_spec("married_homeowners"), MULTI_STEP["married_homeowners"][1])
        self.assertEqual(json.loads(json.dumps(out)), json.loads(json.dumps(out)))
        self.assertIsInstance(out, dict)
        # The JSON form validates too (integer map keys become strings).
        self.assertFalse([f for f in api.validate(json.loads(json.dumps(out))) if f.level == "error"])


class TestCompileValidates(unittest.TestCase):
    def test_every_candidate_validates_clean(self):
        for name, steps in _CANDIDATES.items():
            spec = example_spec(name)
            for step in steps:
                with self.subTest(step=step.token()):
                    out = compile_plan(spec, Plan((step,)))
                    self.assertEqual([(f.level, f.code, f.message) for f in api.validate(out)], [])

    def test_a_step_of_each_family_runs_strict(self):
        for name, steps in _CANDIDATES.items():
            spec = example_spec(name)
            for step in _first_of_each_family(steps):
                with self.subTest(step=step.token()):
                    _quiet_run(compile_plan(spec, Plan((step,))))

    def test_multi_step_plans_validate_and_run_strict(self):
        for name, plans in MULTI_STEP.items():
            for token in plans:
                with self.subTest(plan=token):
                    out = compile_plan(example_spec(name), token)
                    self.assertEqual([(f.level, f.code, f.message) for f in api.validate(out)], [])
                    _quiet_run(out)


@pytest.mark.slow
class TestEveryCandidateRunsStrict(unittest.TestCase):
    def test_every_candidate_runs_strict(self):
        for name, steps in _CANDIDATES.items():
            spec = example_spec(name)
            for step in steps:
                with self.subTest(step=step.token()):
                    _quiet_run(compile_plan(spec, Plan((step,))))


def _person(data, pid):
    return next(p for p in data["people"] if p["id"] == pid)


class TestMapping(unittest.TestCase):
    def setUp(self):
        self.spec = example_spec("married_homeowners")

    def test_k401_now_sets_the_standing_rates(self):
        out = compile_plan(self.spec, "k401:john.401k:10,roth@now")
        account = next(a for a in _person(out, "john")["accounts"] if a["kind"] == "401k")
        self.assertEqual((account["pretax_contrib_pct"], account["roth_contrib_pct"]), (0.0, 10.0))
        self.assertEqual(account["id"], "john_401k")  # named so a later step or event can refer to it

    def test_k401_max_is_a_payroll_plan(self):
        out = compile_plan(self.spec, "k401:jane.401k:max,pre@now")
        self.assertEqual(
            _person(out, "jane")["contribution_plans"],
            [{"account": "jane_401k", "max_out": True, "source": "payroll", "bucket": "pretax"}],
        )

    def test_k401_later_is_a_pair_of_events(self):
        out = compile_plan(self.spec, "k401:jane.401k:6,roth@age50")
        added = out["events"][-2:]
        self.assertEqual([e["action"] for e in added], ["change_contribution", "stop_contribution"])
        self.assertEqual(added[0]["at"], {"age": 50})
        self.assertEqual((added[0]["bucket"], added[0]["pay_pct"], added[1]["bucket"]), ("roth", 6.0, "pretax"))

    def test_claim_age_replaces_claim_events(self):
        out = compile_plan(example_spec("retiree_couple"), "claim:lee@age67")
        self.assertFalse([e for e in out["events"] if e["action"] == "claim_social_security"])
        self.assertEqual(_person(out, "lee")["social_security"]["claim_age"], 67.0)

    def test_retire_keeps_the_claim(self):
        spec = working_household(social_security={"assumed_career_start_age": 22})  # claim follows retirement
        out = compile_plan(spec, "retire:alex@age55")
        alex = _person(out, "alex")
        self.assertEqual((alex["retirement_age"], alex["social_security"]["claim_age"]), (55.0, 65.0))
        self.assertEqual([(f.level, f.code) for f in api.validate(out)], [])

    def test_roth_window_is_one_event_a_year(self):
        out = compile_plan(example_spec("retiree_couple"), "roth:pat:22,5@y2028")
        conversions = [e for e in out["events"] if e["action"] == "convert_to_roth"]
        self.assertEqual([e["at"] for e in conversions], [{"year": y} for y in range(2028, 2033)])
        self.assertTrue(all(e["fill_bracket_pct"] == 22.0 and e["person"] == "pat" for e in conversions))
        # Until required distributions: Lee (born 1959) starts them at 73, in 2032.
        out = compile_plan(example_spec("retiree_couple"), "roth:lee:12,rmd@now")
        years = [e["at"]["year"] for e in out["events"] if e["action"] == "convert_to_roth"]
        self.assertEqual(years, list(range(2026, 2032)))

    def test_roth_from_a_401k_converts_in_plan(self):
        out = compile_plan(self.spec, "roth:john:12,5@now")
        sources = {e.get("source") for e in out["events"] if e["action"] == "convert_to_roth"}
        self.assertEqual(sources, {"john_401k"})

    def test_sweep_opens_a_brokerage_when_needed(self):
        out = compile_plan(self.spec, "sweep:john:6@now")
        john = _person(out, "john")
        self.assertEqual(john["savings_policy"], {"cash_floor": 12000.0, "sweep_to": "john_brokerage"})
        self.assertIn({"kind": "brokerage", "balance": 0.0, "id": "john_brokerage"}, john["accounts"])
        out = compile_plan(self.spec, "sweep:jane:3@y2030")
        self.assertEqual(
            _person(out, "jane")["savings_policy"],
            {"cash_floor": 6000.0, "sweep_to": "jane_brokerage", "start_year": 2030},
        )

    def test_generated_ids_are_unique(self):
        out = compile_plan(self.spec, "ira:john:roth@now+sweep:john:6@now+roth:john:12,5@now+prepay:john.home:50@now")
        ids = [a.get("id") for p in out["people"] for a in p["accounts"] + p.get("housing", []) if a.get("id")]
        self.assertEqual(len(ids), len(set(ids)))

    def test_spend_now_scales_every_budget(self):
        out = compile_plan(self.spec, "spend:hh:-10@now")
        self.assertEqual([p["spending"]["amount_annual"] for p in out["people"]], [10800.0, 10800.0])
        out = compile_plan(self.spec, "spend:hh:5@age55")
        added = [e for e in out["events"] if e["action"] == "change_spending" and e.get("change_pct") == 5.0]
        self.assertEqual(
            [(e["person"], e["at"]) for e in added], [(p, {"age": 55, "person": "john"}) for p in ("john", "jane")]
        )


#: A worker whose 401(k) holds no pre-tax money and takes no deferral.
NO_PRETAX = working_household(
    accounts=[
        {"kind": "bank", "balance": 20000},
        {"kind": "401k", "id": "alex_401k", "job": "alex_job", "pretax_balance": 0, "pretax_contrib_pct": 0},
    ]
)


class TestLaterStepsSeeEarlierOnes(unittest.TestCase):
    def test_a_conversion_after_a_pre_tax_deferral_compiles_and_runs(self):
        with self.assertRaises(StepNotApplicable):
            compile_plan(NO_PRETAX, "roth:alex:12,rmd@age65")  # nothing pre-tax, and nothing saved pre-tax
        out = compile_plan(NO_PRETAX, "k401:alex_401k:10,pre@now+roth:alex:12,rmd@age65")
        conversions = [e for e in out["events"] if e["action"] == "convert_to_roth"]
        self.assertEqual({e["source"] for e in conversions}, {"alex_401k"})
        self.assertEqual(conversions[0]["at"], {"year": 2050})  # alex turns 65 in 2050
        _quiet_run(out)
        from life_model_gym.reward.trials import run_trials

        (converted,) = run_trials(out, [3])
        (deferred,) = run_trials(compile_plan(NO_PRETAX, "k401:alex_401k:10,pre@now"), [3])
        self.assertNotEqual(converted.lifetime_taxes, deferred.lifetime_taxes)  # the conversions happen
        # A later pre-tax deferral (an event) counts too; a Roth deferral does not.
        compile_plan(NO_PRETAX, "k401:alex_401k:10,pre@age50+roth:alex:12,rmd@age65")
        with self.assertRaises(StepNotApplicable):
            compile_plan(NO_PRETAX, "k401:alex_401k:10,roth@now+roth:alex:12,rmd@age65")

    def test_the_widened_spending_grid_compiles(self):
        spec = example_spec("married_homeowners")
        base = [p["spending"]["amount_annual"] for p in compile_plan(spec, Plan.EMPTY)["people"]]
        for pct in (-25, -20, -15, 15, 20, 25, 30, 40, 50):
            out = compile_plan(spec, f"spend:hh:{pct}@now")
            self.assertEqual(
                [p["spending"]["amount_annual"] for p in out["people"]], [round(b * (1 + pct / 100), 2) for b in base]
            )


def _generated_with_retirement_spending(force: dict) -> tuple[dict, list[str]]:
    """A generated household of the forced facets whose spending steps down when its earners retire, and the
    earners whose events those are."""
    from life_model_gym.households import SamplerConfig, sample_household

    for seed in range(20):
        spec = sample_household(seed, SamplerConfig(force=force)).spec
        earners = [
            e["id"][len(RETIREMENT_SPENDING_ID) :].split("__")[0]
            for e in spec.get("events") or []
            if str(e.get("id", "")).startswith(RETIREMENT_SPENDING_ID)
        ]
        if earners:
            return spec, sorted(set(earners))
    raise AssertionError(f"no generated household of {force} steps its spending down at retirement")


def _living_spending_drops(spec: dict) -> tuple[list[tuple[int, int]], dict]:
    """The months living spending falls by more than 3% from the month before, and the trial's record."""
    from collections import defaultdict

    from life_model_gym.reward.trials import _prepared, simulate_trial

    record, model = simulate_trial(_prepared(spec, None, "off"), 1)
    by_month: dict[tuple[int, int], float] = defaultdict(float)
    for entry in model.ledger.between(0):
        outflow = entry.to_account is None and entry.from_account is not None
        if outflow and entry.kind == "spending" and str(entry.sink or "").startswith("living"):
            by_month[(entry.year, entry.month)] += entry.amount
    months = sorted(by_month)
    drops = [b for a, b in itertools.pairwise(months) if by_month[b] < 0.97 * by_month[a]]
    return drops, record


def _month_before(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


class TestRetirementSpendingMovesWithRetirement(unittest.TestCase):
    def check(self, force: dict):
        spec, earners = _generated_with_retirement_spending(force)
        earner = earners[0]
        person = next(p for p in spec["people"] if p["id"] == earner)
        planned = int(planned_retirement_age(spec_data(spec), person))  # an early retire event counts
        base_drops, base = _living_spending_drops(compile_plan(spec, Plan.EMPTY))
        others = {
            spec["events"][i]["id"]: spec["events"][i] for p in earners[1:] for i in retirement_spending_events(spec, p)
        }
        earlier = max(planned - 3, int(person["age"]) + 2)  # a later month than the run's first
        self.assertLess(earlier, planned)
        for age in (planned + 2, earlier):
            with self.subTest(earner=earner, age=age):
                out = compile_plan(spec, f"retire:{earner}@age{age}")
                moved = [out["events"][i] for i in retirement_spending_events(out, earner)]
                self.assertTrue(moved)
                for event, original in zip(
                    moved, (spec["events"][i] for i in retirement_spending_events(spec, earner))
                ):
                    self.assertEqual(event["at"], {"age": age, "person": earner})
                    self.assertEqual(event["change_pct"], original["change_pct"])
                    self.assertEqual(event["person"], original["person"])
                moved_ids = {e.get("id"): e for e in out["events"]}
                for event_id, event in others.items():
                    self.assertEqual(moved_ids[event_id], event)  # another earner's step-down stays put
                drops, record = _living_spending_drops(out)
                stop = record.work_stop_of(earner)
                # Spending steps down in the earner's last working month, not at the old age.
                self.assertIn(_month_before(*stop), drops)
                self.assertNotIn(_month_before(*base.work_stop_of(earner)), drops)
                self.assertEqual(
                    set(base_drops) - {_month_before(*base.work_stop_of(earner))}, set(drops) - {_month_before(*stop)}
                )

    def test_one_earner(self):
        self.check({"household": "couple_one_earner", "life_stage": "mid_career"})

    def test_two_earners(self):
        self.check({"household": "couple_two_earners", "life_stage": "late_career"})

    def test_retiring_now_moves_the_step_down_to_the_first_month(self):
        spec, (earner, *_) = _generated_with_retirement_spending({"household": "single", "life_stage": "late_career"})
        out = compile_plan(spec, f"retire:{earner}@now")
        start = {"year": out["meta"]["start_year"], "month": 1}
        self.assertTrue(all(out["events"][i]["at"] == start for i in retirement_spending_events(out, earner)))

    def test_a_couple_holding_spending_on_both_adults_changes_both(self):
        spec, earners = _generated_with_retirement_spending(
            {"household": "couple_two_earners", "life_stage": "mid_career"}
        )
        holders = [p["id"] for p in spec["people"] if (p.get("spending") or {}).get("amount_annual")]
        base = compile_plan(spec, Plan.EMPTY)
        amounts = {p["id"]: p["spending"]["amount_annual"] for p in base["people"] if p["id"] in holders}
        for pct in (-15, 20):
            out = compile_plan(spec, f"spend:hh:{pct}@now")
            for person in out["people"]:
                if person["id"] in holders:
                    self.assertEqual(
                        person["spending"]["amount_annual"], round(amounts[person["id"]] * (1 + pct / 100), 2)
                    )
        # Every holder's step-down moves with the earner's retirement, and only that earner's.
        earner = earners[0]
        out = compile_plan(spec, f"retire:{earner}@age60")
        mine = retirement_spending_events(out, earner)
        self.assertEqual(len(mine), len(retirement_spending_events(spec, earner)))
        self.assertTrue(all(out["events"][i]["at"] == {"age": 60, "person": earner} for i in mine))
        self.assertEqual(
            sorted(out["events"][i]["person"] for i in mine),
            sorted(spec["events"][i]["person"] for i in retirement_spending_events(spec, earner)),
        )
        # Living spending in the record is the household's total over every holder, scaled alike.
        from life_model_gym.reward.trials import run_trials

        (whole,) = run_trials(base, [2])
        (less,) = run_trials(compile_plan(spec, "spend:hh:-15@now"), [2])
        cut = whole.living[1] - less.living[1]  # other spending (medical, children) is not cut
        self.assertAlmostEqual(cut / (0.15 * sum(amounts.values())), 1.0, delta=0.03)

    def test_only_the_earners_own_events_match(self):
        data = {
            "events": [
                {"id": "retirement_spending_adult1"},
                {"id": "retirement_spending_adult1__adult2"},
                {"id": "retirement_spending_adult10"},
                {"id": "retirement_spending_adult10__adult1"},
                {"id": "retirement_spending_adult1x"},
                {"id": "other_adult1"},
                {},
            ]
        }
        self.assertEqual(retirement_spending_events(data, "adult1"), [0, 1])
        self.assertEqual(retirement_spending_events(data, "adult10"), [2, 3])

    def test_a_spec_without_the_events_compiles_as_before(self):
        spec = working_household()
        spec["events"] = [{"action": "change_spending", "person": "alex", "at": {"age": 65}, "change_pct": -20}]
        out = compile_plan(spec, "retire:alex@age60")
        self.assertEqual(out["events"], compile_plan(spec, Plan.EMPTY)["events"])
        self.assertEqual(out["people"][0]["retirement_age"], 60.0)


class TestErrors(unittest.TestCase):
    def setUp(self):
        self.spec = example_spec("married_homeowners")

    def test_condition_is_unsupported(self):
        with self.assertRaises(ConditionalStepUnsupported):
            compile_plan(self.spec, "spend:hh:-5@if-market_down")
        with self.assertRaises(ConditionalStepUnsupported):
            compile_plan(self.spec, "k401:john.401k:10,pre@now+retire:john@if-funded")

    def test_two_steps_setting_the_same_thing_conflict(self):
        conflicting = [
            "k401:john.401k:10,pre@now+k401:john.401k:max,roth@now",
            "retire:john@age62+retire:john@age65",  # a person retires once
            "claim:jane@age70+claim:jane@y2045",
            "order:hh:roth@now+order:hh:pretax@now",
            "roth:john:12,10@now+roth:john:22,5@y2030",  # overlapping conversion years
            "ira:john:roth@now+ira:john:trad@y2026",  # both from January 2026, the first month
        ]
        for token in conflicting:
            with self.subTest(plan=token), self.assertRaises(ConflictingSteps):
                compile_plan(self.spec, token)

    def test_the_same_setting_at_different_times_is_a_schedule(self):
        for token in (
            "k401:john.401k:10,pre@now+k401:john.401k:max,pre@age50",
            "roth:john:12,5@now+roth:john:22,5@y2031",
            "spend:hh:-5@now+spend:hh:-10@age60",
        ):
            with self.subTest(plan=token):
                self.assertEqual([f for f in api.validate(compile_plan(self.spec, token)) if f.level == "error"], [])

    def test_steps_the_household_cannot_take(self):
        retiree = example_spec("retiree_couple")
        cases = [
            (self.spec, "k401:nobody.401k:10,pre@now"),  # no such account
            (self.spec, "extra:jane.home:100@now"),  # Jane owns no home
            (self.spec, "sweep:john:off@now"),  # no savings policy to end
            (self.spec, "claim:john@age61"),  # before 62
            (self.spec, "k401:john.401k:10,pre@age40"),  # John is already 44
            (self.spec, "spend:hh:5@y2090"),  # after the run
            (retiree, "claim:pat@age69"),  # Pat already claims
            (retiree, "ira:pat:roth@now"),  # no pay to contribute from
            (retiree, "retire:lee@age67"),  # nothing to retire from
            (example_spec("self_employed"), "roth:morgan:12,rmd@age80"),  # past required distributions
        ]
        for spec, token in cases:
            with self.subTest(plan=token), self.assertRaises(StepNotApplicable):
                compile_plan(spec, token)


if __name__ == "__main__":
    unittest.main()
