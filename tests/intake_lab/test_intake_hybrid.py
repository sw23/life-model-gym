# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The hybrid extractor (the pattern matcher where it is measured precise, a model elsewhere, grounding on the
merged form), the end-to-end comparison of the advice, and the hand-written spot-check descriptions."""

import unittest

from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.intake.extractors import pattern_extractor
from life_model_gym.intake.form import flatten, form_from_dict, form_to_dict, spec_to_form
from life_model_gym.intake_lab import end_to_end as ee
from life_model_gym.intake_lab import finetune as ft
from life_model_gym.intake_lab import hybrid
from life_model_gym.intake_lab.harness import evaluation_cases, score_case, score_extractor

_TEXT = "I'm 45 and single, and I live in Texas. My salary is $85,000 a year. I have 40k in my 401(k)."


class TestHybrid(unittest.TestCase):
    def test_precise_fields_are_measured_from_a_scored_run(self):
        cases = evaluation_cases("validation", 0, 20)
        report = score_extractor(pattern_extractor, cases, bootstrap=0)
        precise = hybrid.precise_fields(report, min_precision=0.98, min_filled=5)
        self.assertIn("adults.count", precise)
        loose = hybrid.precise_fields(report, min_precision=0.0, min_filled=1)
        self.assertLess(len(precise), len(loose))

    def test_pattern_values_replace_the_models_on_precise_fields_only(self):
        model = {"adults": [{"age": 46, "pay_annual": 85000, "work": "employee"}], "state": "TX"}
        pattern = {"adults": [{"age": 45, "pay_annual": 90000, "work": "employee"}]}
        merged = hybrid.merge(model, pattern, frozenset({"adults[].age"}))
        self.assertEqual(merged["adults"][0]["age"], 45)
        self.assertEqual(merged["adults"][0]["pay_annual"], 85000)
        self.assertEqual(merged["state"], "TX")

    def test_the_pattern_matchers_untraced_numbers_are_dropped_and_the_result_validates(self):
        def model(text):
            return {"adults": [{"age": 45, "work": "employee", "k401": {"pretax_balance": 40000}}]}

        def pattern(text):
            return {"state": "TX", "adults": [{"age": 47, "pay_annual": 86000, "work": "employee"}]}

        precise = frozenset({"state", "adults[].age", "adults[].work"})
        out = hybrid.hybrid_extractor(model, pattern, precise, start_year=2026)(_TEXT)
        form_from_dict(out)
        self.assertEqual(out["state"], "TX")
        self.assertEqual(out["adults"][0]["age"], 45)
        self.assertEqual(out["adults"][0]["work"], "employee")
        self.assertNotIn("pay_annual", out["adults"][0])
        self.assertEqual(out["adults"][0]["k401"], {"pretax_balance": 40000})


class TestEndToEnd(unittest.TestCase):
    def test_asked_fields_are_answered_from_the_household_and_filled_ones_kept(self):
        seed = split_household_seeds("validation", 0, 1)[0]
        truth = spec_to_form(draw_household("validation", seed).spec)
        stated = {"adults": [{"age": 50}]}
        filled, asked, _ = ee.answered(form_from_dict(stated), truth)
        flat = flatten(filled)
        self.assertEqual(flat["adults[0].age"], 50)
        self.assertGreater(asked, 3)
        from life_model_gym.intake.form import form_to_spec

        self.assertEqual(form_to_spec(filled).missing, [])

    def test_the_expected_form_projects_beside_the_household(self):
        case = evaluation_cases("validation", 0, 1)[0]
        rows = ee.compare([case], {"expected": lambda c: form_to_dict(c.description.expected)})
        summary = ee.summary(rows["expected"])
        self.assertEqual(summary["households"], 1)
        self.assertEqual(summary["no_spec"], 0)
        self.assertIn("net_worth_10y_relative", summary)


class TestHandwritten(unittest.TestCase):
    def test_twelve_hand_written_cases_of_validation_households_stating_their_facts(self):
        cases = ft.handwritten_cases()
        self.assertEqual(len(cases), 12)
        seeds = set(split_household_seeds("validation", 0, 312)[300:])
        styles = set()
        for case in cases:
            self.assertIn(case.household_seed, seeds)
            styles.add(case.description.style["style"])
            truth = flatten(spec_to_form(draw_household("validation", case.household_seed).spec))
            for path, value in flatten(case.description.expected).items():
                self.assertIn(path, truth, path)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.assertLessEqual(abs(value - truth[path]), max(1, 0.03 * abs(truth[path])), path)
                else:
                    self.assertEqual(value, truth[path], path)
            self.assertEqual(score_case(case.description.expected, form_to_dict(case.description.expected)).wrong, [])
        self.assertEqual(len(styles), 12)
        self.assertTrue(any(case.description.missing for case in cases))


if __name__ == "__main__":
    unittest.main()
