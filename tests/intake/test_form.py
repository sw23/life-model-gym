# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The intake form: the round trip from a generated spec, validation of rebuilt specs, and the three lists
``form_to_spec`` returns (the spec, the missing required fields, the assumptions)."""

import gc
import json
import unittest

from life_model import api

from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.intake.form import (
    ASKED,
    K401,
    NOT_ASKED,
    Adult,
    Allocation,
    Cash,
    Child,
    FormError,
    Housing,
    IntakeForm,
    Pension,
    SocialSecurityFacts,
    Spending,
    canonical,
    field_kind,
    flatten,
    form_from_dict,
    form_problems,
    form_to_dict,
    form_to_spec,
    generic_path,
    is_detail,
    spec_to_form,
    unflatten,
)
from life_model_gym.intake_lab.round_trip import ROUND_TRIP_SPLITS, canonical_json, differences, measure, provenance


def _households(per_split: int, root_seed: int = 0):
    for split in ROUND_TRIP_SPLITS:
        for seed in split_household_seeds(split, root_seed, per_split):
            yield split, seed, draw_household(split, seed).spec


def _minimal() -> IntakeForm:
    """A renter's form with every required and asked fact (no bonus, no payroll premium, no children, no debts)."""
    return IntakeForm(
        state="TX",
        adults=[
            Adult(
                age=45,
                birth_month=1,
                sex="female",
                work="employee",
                pay_annual=85_000,
                retirement_age=65,
                bonus_pct=0,
                health_premium_monthly=0,
                social_security=SocialSecurityFacts(claim_age=67),
            )
        ],
        children=[],
        debts=[],
        housing=Housing(kind="rent", rent_monthly=1_500),
        spending=Spending(living_annual=40_000, retirement_ratio_pct=80),
        cash=Cash(checking_balance=8_000, savings_balance=0, savings_interest_pct=4),
    )


class TestRoundTrip(unittest.TestCase):
    def test_every_split_round_trips_exactly(self):
        for split, seed, spec in _households(12, root_seed=3):
            with self.subTest(split=split, seed=seed):
                rebuilt = form_to_spec(spec_to_form(spec), meta=provenance(spec))
                self.assertEqual(rebuilt.missing, [])
                self.assertEqual(
                    canonical_json(rebuilt.spec), canonical_json(spec), differences(rebuilt.spec, spec)[:5]
                )

    def test_round_trip_survives_json(self):
        for split, seed, spec in _households(3, root_seed=5):
            form = spec_to_form(spec)
            again = form_from_dict(json.loads(json.dumps(form_to_dict(form))))
            self.assertEqual(form_to_dict(again), form_to_dict(form))
            self.assertEqual(form_to_dict(again, compact=False), form_to_dict(form, compact=False))

    def test_rebuilt_specs_validate_without_errors_or_warnings(self):
        for split, seed, spec in _households(2, root_seed=7):
            rebuilt = form_to_spec(spec_to_form(spec), meta=provenance(spec), validate=True).spec
            findings = api.validate(rebuilt)
            self.assertEqual([(f.level, f.code, f.path) for f in findings], [], (split, seed))

    def test_round_trip_measure_reports_exact(self):
        seeds = {split: split_household_seeds(split, 11, 2) for split in ("validation", "heldout_economy")}
        report = measure(seeds, validate=False)
        self.assertEqual((report.exact, report.households, report.inexact, report.unsupported), (4, 4, [], []))

    def test_form_from_a_spec_holds_detail_and_summaries(self):
        for _, _, spec in _households(4, root_seed=2):
            form = spec_to_form(spec)
            for a in form.adults:
                if a.work == "retired" and a.social_security.earnings_record:
                    self.assertIsNotNone(a.social_security.final_pay_annual)
            if form.brokerage is not None:
                self.assertEqual(form.brokerage.value, sum(lot.value for lot in form.brokerage.lots))
            if form.housing.mortgage is not None:
                self.assertIsNotNone(form.housing.mortgage.balance)
                self.assertGreater(form.housing.mortgage.months_left, 0)


class TestRoundTripMany(unittest.TestCase):
    def test_three_hundred_households_round_trip_and_validate(self):
        seeds = {split: split_household_seeds(split, 0, 60) for split in ROUND_TRIP_SPLITS}
        report = measure(seeds, validate=True)
        self.assertEqual(report.exact, report.households)
        self.assertEqual((report.validation_errors, report.validation_warnings), (0, 0))


class TestLists(unittest.TestCase):
    def test_a_complete_minimal_form_builds_and_lists_its_defaults(self):
        result = form_to_spec(_minimal(), validate=True)
        self.assertEqual(result.missing, [])
        self.assertIsNotNone(result.spec)
        assumed = {a.field: a for a in result.assumptions}
        self.assertEqual(assumed["adults[0].social_security.career_start_age"].value, 22)
        self.assertEqual(assumed["cash.keep_in_checking"].value, 10_000)
        self.assertEqual(assumed["brokerage"].kind, "absent")
        self.assertEqual(assumed["economy"].kind, "absent")  # promoted by the ablation, kept as a default
        self.assertNotIn("children", assumed)
        job = result.spec["people"][0]["jobs"][0]
        self.assertNotIn("bonus_pct", job)  # a bonus of 0 is no bonus
        self.assertNotIn("health_premium_monthly", job["payroll"])
        self.assertEqual(result.spec["people"][0]["birth"], "1981-01")
        self.assertEqual(result.spec["people"][0]["savings_policy"]["cash_floor"], 10_000)

    def test_a_missing_required_field_is_asked_for_and_gives_no_spec(self):
        form = _minimal()
        form.cash = None
        form.adults[0].retirement_age = None
        result = form_to_spec(form)
        self.assertIsNone(result.spec)
        self.assertEqual(
            [m.field for m in result.missing],
            ["adults[0].retirement_age", "cash.checking_balance", "cash.savings_balance", "cash.savings_interest_pct"],
        )
        self.assertTrue(all(m.question.endswith("?") for m in result.missing))

    def test_an_empty_form_asks_for_the_basics(self):
        result = form_to_spec(IntakeForm())
        self.assertEqual([m.field for m in result.missing], ["state", "adults"])
        result = form_to_spec(IntakeForm(adults=[Adult(age=30)]))
        missing = [m.field for m in result.missing]
        for field in ("state", "adults[0].work", "cash.checking_balance", "housing.kind", "spending.living_annual"):
            self.assertIn(field, missing)
        for field in (
            "adults[0].birth_month",
            "adults[0].sex",
            "adults[0].social_security.claim_age",
            "children",
            "debts",
        ):
            self.assertIn(field, missing)

    def test_asked_defaults_are_missing_with_a_question_when_their_thing_is_stated(self):
        form = _minimal()
        form.adults[0].birth_month = None
        form.adults[0].k401 = K401(pretax_balance=50_000, match=[])
        form.children = [Child(age=8, college_annual=0)]
        form.housing = Housing(kind="own", home_value=300_000, has_mortgage=False, hoa_monthly=0)
        missing = {m.field: m.question for m in form_to_spec(form).missing}
        self.assertEqual(
            set(missing),
            {
                "adults[0].birth_month",
                "adults[0].k401.pretax_contrib_pct",
                "children[0].annual_cost",
                "housing.property_tax_pct",
                "allocation",
            },
        )
        self.assertEqual(missing["adults[0].birth_month"], "What is your birth month?")
        self.assertIn("child 1", missing["children[0].annual_cost"])
        for path in missing:
            self.assertIn(generic_path(path), ASKED)

    def test_asked_fields_follow_the_ablation_and_the_economy_is_exempt(self):
        for field in (
            "children[].annual_cost",
            "children[].college_annual",
            "cash.savings_interest_pct",
            "spending.retirement_ratio_pct",
            "adults[].social_security.claim_age",
        ):
            self.assertIn(field, ASKED)
        for field in ("housing.maintenance_annual", "economy"):
            self.assertNotIn(field, ASKED)
        self.assertIn("economy", NOT_ASKED)

    def test_what_was_costly_to_leave_out_is_asked(self):
        """The rate of the account spare cash goes to, even one opened empty; an employer's match; and a pension's
        survivor share, of a couple only."""
        form = _minimal()
        form.cash.savings_interest_pct = None
        form.adults[0].k401 = K401(pretax_balance=50_000, pretax_contrib_pct=5)
        form.adults[0].pension = Pension(benefit_annual=9_000, start_age=65, cola_pct=0)
        form.allocation = Allocation(equity_pct=60, bond_pct=40)
        missing = {m.field: m.question for m in form_to_spec(form).missing}
        self.assertEqual(set(missing), {"cash.savings_interest_pct", "adults[0].k401.match"})
        self.assertIn("spare cash", missing["cash.savings_interest_pct"])
        form.adults.append(Adult(age=44, birth_month=2, sex="female", work="none", retirement_age=65))
        self.assertIn("adults[0].pension.survivor_pct", [m.field for m in form_to_spec(form).missing])

    def test_marketplace_cover_is_asked_only_of_someone_stopping_before_65(self):
        form = _minimal()
        form.adults[0].retirement_age = 60
        self.assertIn("adults[0].marketplace_plan", [m.field for m in form_to_spec(form).missing])
        form.adults[0].retirement_age = 66
        result = form_to_spec(form)
        self.assertEqual(result.missing, [])
        self.assertEqual({a.field: a.kind for a in result.assumptions}["adults[0].marketplace_plan"], "absent")

    def test_required_fields_of_stated_things(self):
        form = _minimal()
        form.adults[0].k401 = K401()
        form.housing = Housing(kind="own", home_value=300_000)
        form.children = [Child()]
        missing = [m.field for m in form_to_spec(form).missing]
        self.assertIn("adults[0].k401.pretax_balance", missing)
        self.assertIn("housing.has_mortgage", missing)
        self.assertIn("children[0].age", missing)

    def test_a_stated_value_is_never_an_assumption(self):
        for _, _, spec in _households(3, root_seed=9):
            form = spec_to_form(spec)
            stated = flatten(form)
            for assumption in form_to_spec(form).assumptions:
                self.assertNotIn(assumption.field, stated, assumption)

    def test_dropping_an_optional_fact_lists_it_and_dropping_a_required_one_asks(self):
        _, _, spec = next(_households(1, root_seed=4))
        form = canonical(spec_to_form(spec))
        leaves = flatten(form)
        optional = "cash.checking_interest_pct"
        self.assertIn(optional, leaves)
        result = form_to_spec(unflatten({k: v for k, v in leaves.items() if k != optional}))
        self.assertIn(optional, {a.field for a in result.assumptions})
        self.assertEqual(result.missing, [])
        result = form_to_spec(unflatten({k: v for k, v in leaves.items() if k != "spending.living_annual"}))
        self.assertEqual([m.field for m in result.missing], ["spending.living_annual"])

    def test_defaulted_forms_from_any_household_validate(self):
        """A form with only the facts it needs (every other leaf dropped, its default listed) builds a spec that
        validates."""
        for split, seed, spec in _households(1, root_seed=13):
            leaves = flatten(canonical(spec_to_form(spec)))
            for path in list(leaves):
                if field_kind(path) in ("structure", "count"):
                    continue
                trial = {k: v for k, v in leaves.items() if k != path}
                if not form_to_spec(unflatten(trial)).missing:
                    leaves = trial
            result = form_to_spec(unflatten(leaves), validate=True)
            self.assertEqual(result.missing, [], (split, seed))
            self.assertGreater(len(result.assumptions), 10)


class TestFormChecks(unittest.TestCase):
    def test_unknown_keys_and_wrong_types_are_refused(self):
        with self.assertRaises(FormError) as caught:
            form_from_dict({"state": "TX", "adults": [{"age": "forty"}], "pets": 2})
        problems = " ".join(caught.exception.problems)
        self.assertIn("pets", problems)
        self.assertIn("adults[0].age", problems)
        with self.assertRaises(FormError):
            form_from_dict({"housing": {"kind": "castle"}})
        with self.assertRaises(FormError):
            form_from_dict({"cash": {"checking_balance": -5}})
        with self.assertRaises(FormError):
            form_from_dict(["not", "an", "object"])

    def test_values_that_cannot_hold_together(self):
        cases = [
            {"adults": [{"work": "not_working", "k401": {"pretax_balance": 1}}]},
            {"adults": [{"work": "retired", "pay_annual": 50_000}]},
            {"children": [{"age": 3, "due_year": 2028}]},
            {"adults": [{}, {}, {}]},
            {"debts": [{"kind": "credit_card"}, {"kind": "credit_card"}]},
            {"allocation": {"equity_pct": 70, "bond_pct": 40}},
            {"housing": {"kind": "rent", "home_value": 1}},
            {"adults": [{"retirement_age": 60, "early_retirement_age": 62}]},
            {"state": "ZZ"},
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(FormError):
                form_from_dict(case)
        self.assertEqual(form_problems(_minimal()), [])

    def test_flatten_and_unflatten_are_inverse(self):
        for _, _, spec in _households(2, root_seed=21):
            form = canonical(spec_to_form(spec))
            self.assertEqual(form_to_dict(unflatten(flatten(form))), form_to_dict(form))

    def test_flatten_orders_children_and_addresses_keyed_items(self):
        form = IntakeForm(children=[Child(age=3), Child(due_year=2028), Child(age=9)], debts=[])
        leaves = flatten(form)
        self.assertEqual(leaves["children[0].age"], 9)
        self.assertEqual(leaves["children[2].due_year"], 2028)
        self.assertEqual((leaves["children.count"], leaves["debts.count"]), (3, 0))
        self.assertEqual(field_kind("debts[credit_card].balance"), "amount")
        self.assertEqual(field_kind("adults[0].k401"), "structure")
        self.assertEqual(field_kind("children.count"), "count")
        self.assertIsNone(field_kind("adults[0].pets"))
        self.assertTrue(is_detail("adults[1].social_security.earnings_record"))
        self.assertTrue(is_detail("brokerage.lots[0].value"))
        self.assertFalse(is_detail("brokerage.value"))


class TestLoanSummary(unittest.TestCase):
    def test_balance_and_payments_left_are_the_engine_s(self):
        """The balance and payments left that spec_to_form computes for a loan are the engine's own schedule."""
        from life_model.base_classes import Loan

        from life_model_gym.intake.form import _amortized

        checked = 0
        for _, _, spec in _households(4, root_seed=1):
            loans = [d for d in spec["people"][0].get("debts", []) if d["kind"] != "credit_card"]
            loans += [h["mortgage"] for h in spec["people"][0]["housing"] if h.get("mortgage")]
            if not loans:
                continue
            model = api.build(spec, checks="off")
            engine = [o for o in gc.get_objects() if isinstance(o, Loan) and getattr(o, "model", None) is model]
            for loan in loans:
                months = loan.get("term_months") or loan["term_years"] * 12
                balance, left = _amortized(
                    loan["original_amount"], loan["rate_pct"], months, loan["origination"], spec["meta"]["start_year"]
                )
                same = [e for e in engine if abs(e.loan_amount - loan["original_amount"]) < 1e-6]
                self.assertTrue(same)
                self.assertAlmostEqual(same[0].principal, balance, places=6)
                self.assertEqual(same[0].remaining_months, left)
                checked += 1
        self.assertGreater(checked, 3)
