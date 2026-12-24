# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The default ablation: blanking fields, the table, the promotion rule, and that what it promoted is asked."""

import unittest

from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.intake.form import ASKED, ASKED_FOR_COST, NOT_ASKED, form_to_spec, spec_to_form
from life_model_gym.intake_lab.ablation import ABLATIONS, PROMOTE_MEDIAN_GAP, Ablation, blank, promoted, table
from life_model_gym.intake_lab.round_trip import projection, projection_gap, provenance


def _household(predicate, split="validation", n=40):
    for seed in split_household_seeds(split, 0, n):
        spec = draw_household(split, seed).spec
        form = spec_to_form(spec)
        if predicate(form):
            return spec, form
    raise AssertionError("no such household")


def _row(name, original, rebuilt, nw=0.0, tax=0.0):
    gap = {"net_worth_10y_relative": nw, "lifetime_taxes_relative": tax, "shortfall_years": rebuilt - original}
    return {"ablation": name, "original": {"shortfall_years": original}, "rebuilt": {"shortfall_years": rebuilt},
            "gap": gap}  # fmt: skip


class TestBlank(unittest.TestCase):
    def test_blanks_every_match_and_only_under_its_condition(self):
        _, form = _household(lambda f: f.housing.kind == "own" and len(f.adults) == 2)
        out, present = blank(form, Ablation("tax", (r"housing\.property_tax_pct",)))
        self.assertTrue(present)
        self.assertIsNone(out.housing.property_tax_pct)
        self.assertIsNotNone(form.housing.property_tax_pct)  # the original is untouched
        out, present = blank(form, Ablation("birth", (r"adults\[\]\.birth_month",)))
        self.assertTrue(all(a.birth_month is None for a in out.adults))
        never = Ablation("x", (r"adults\[\]\.birth_month",), condition=lambda f, p: False)
        self.assertEqual(blank(form, never)[1], False)

    def test_every_ablation_is_well_formed(self):
        names = [a.name for a in ABLATIONS]
        self.assertEqual(len(names), len(set(names)))
        _, form = _household(lambda f: True)
        for ablation in ABLATIONS:
            blank(form, ablation)

    def test_a_loan_written_by_balance_and_months_left_projects_the_same(self):
        spec, form = _household(lambda f: f.housing.mortgage is not None)
        out, present = blank(form, Ablation("m", (r"housing\.mortgage\.(original_amount|term_years|origination)",)))
        self.assertTrue(present)
        rebuilt = form_to_spec(out, meta=provenance(spec)).spec
        self.assertIn("balance", rebuilt["people"][0]["housing"][0]["mortgage"])
        gap = projection_gap(projection(spec), projection(rebuilt))
        self.assertEqual(gap["shortfall_years"], 0)
        self.assertLess(abs(gap["net_worth_10y_relative"]), 1e-6)


class TestRule(unittest.TestCase):
    def test_table_and_promotion(self):
        rows = [_row("adults[].birth_month", 0, 0, nw=0.001)] * 3 + [_row("children[].annual_cost", 0, 4)]
        rows += [_row("housing.maintenance_annual", 2, 3, nw=0.03, tax=0.0)] * 3
        rows += [{"ablation": "cash.savings_balance", "missing": ["cash.savings_balance"]}]
        summary = {r["ablation"]: r for r in table(rows, households=10)}
        self.assertEqual(summary["children[].annual_cost"]["status_changes"], 1)
        self.assertEqual(summary["housing.maintenance_annual"]["status_changes"], 0)
        self.assertAlmostEqual(summary["housing.maintenance_annual"]["net_worth_median"], 0.03)
        self.assertEqual(summary["cash.savings_balance"]["asked_already"], 1)
        self.assertEqual(summary["adults[].birth_month"]["present_share"], 0.3)
        self.assertEqual(promoted(table(rows, households=10)), ["children[].annual_cost", "housing.maintenance_annual"])
        self.assertEqual(PROMOTE_MEDIAN_GAP, 0.02)

    def test_promoted_fields_are_asked_or_named_as_kept(self):
        """The fields the measured ablation promoted are in ASKED (or NOT_ASKED, with the reason)."""
        measured = [
            "adults[].birth_month", "adults[].sex", "adults[].bonus_pct", "adults[].stock.refresher_annual",
            "adults[].stock.espp_contribution_pct", "adults[].health_premium_monthly",
            "adults[].k401.pretax_contrib_pct", "adults[].pension.cola_pct", "adults[].social_security.claim_age",
            "adults[].social_security.spousal_benefit", "adults[].ltc_insurance.benefit_growth_pct",
            "adults[].marketplace_plan", "adults[].marketplace_plan.premium_annual", "adults[].job_end.month",
            "adults[].job_end.severance", "adults[].next_job.month", "children", "children[].annual_cost",
            "children[].college_annual", "housing.property_tax_pct", "housing.hoa_monthly", "debts",
            "debts[credit_card].payment_monthly", "debts[car_loan].term_months", "debts[student_loan].term_years",
            "cash.savings_balance", "cash.savings_interest_pct", "brokerage.dividend_yield_pct", "allocation",
            "economy", "spending.retirement_ratio_pct", "spending.later_steps",
        ]  # fmt: skip
        for field in measured:
            self.assertTrue(field in ASKED or field in NOT_ASKED, field)
        self.assertEqual(set(ASKED) | set(NOT_ASKED), set(measured) | ASKED_FOR_COST)
