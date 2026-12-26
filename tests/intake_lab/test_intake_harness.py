# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The intake scoring harness: each metric on hand-built cases, the reference extractors' scores, and the
guards (evaluation splits only, private paths refused, no network)."""

import io
import json
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from life_model_gym.guards import PrivateSourceError, require_synthetic_source
from life_model_gym.intake.extractors import (
    amounts,
    empty_extractor,
    oracle_extractor,
    pattern_extractor,
    resolve_extractor,
    word_number,
)
from life_model_gym.intake.form import Adult, Cash, Housing, IntakeForm, Spending, values_match
from life_model_gym.intake_lab.__main__ import main
from life_model_gym.intake_lab.harness import (
    SplitRefused,
    check_evaluation_split,
    evaluation_cases,
    parse_output,
    score_case,
    score_extractor,
    summarize,
)


def _expected() -> IntakeForm:
    return IntakeForm(
        state="TX",
        adults=[Adult(age=45, work="employee", pay_annual=85_000, retirement_age=65)],
        housing=Housing(kind="rent", rent_monthly=1_500),
        spending=Spending(living_annual=40_000),
    )


_EXACT = {
    "state": "TX",
    "adults": [{"age": 45, "work": "employee", "pay_annual": 85_000, "retirement_age": 65}],
    "housing": {"kind": "rent", "rent_monthly": 1_500},
    "spending": {"living_annual": 40_000},
}
# Leaves of _expected(): state, adults.count, 4 adult fields, housing, housing.kind, housing.rent_monthly,
# spending, spending.living_annual.
_STATED = 11


def _net_extractor(text: str) -> dict:
    """An extractor that tries to reach the network (the harness must refuse it)."""
    socket.create_connection(("192.0.2.1", 80), timeout=0.1)
    return {}


class TestOneCase(unittest.TestCase):
    def test_an_exact_output_is_all_correct(self):
        score = score_case(_expected(), dict(_EXACT))
        self.assertEqual((score.status, score.stated, score.filled, len(score.correct)), ("ok", _STATED, _STATED, 11))
        self.assertTrue(score.whole_right)
        self.assertIn("cash.checking_balance", score.missing_expected)
        self.assertIn("children", score.missing_expected)  # asked: the text does not say whether there are any
        self.assertEqual(score.missing_output, score.missing_expected)

    def test_wrong_missed_and_invented(self):
        output = json.loads(json.dumps(_EXACT))
        output["adults"][0]["age"] = 46  # wrong
        del output["housing"]["rent_monthly"]  # missed
        output["adults"][0]["sex"] = "female"  # invented
        output["cash"] = {"checking_balance": 5_000}  # invented (two leaves: the object and its balance)
        score = score_case(_expected(), output)
        self.assertEqual(score.wrong, ["adults[0].age"])
        self.assertEqual(score.missed, ["housing.rent_monthly"])
        self.assertEqual(sorted(score.invented), ["adults[0].sex", "cash", "cash.checking_balance"])
        self.assertFalse(score.whole_right)
        # The invented balance means checking is not asked for; the missed rent is.
        self.assertIn("housing.rent_monthly", score.missing_output)
        self.assertNotIn("cash.checking_balance", score.missing_output)
        self.assertNotIn("housing.rent_monthly", score.missing_expected)

    def test_unparseable_and_invalid_outputs(self):
        for output, status in (
            ("not json at all", "unparseable"),
            ("[1, 2]", "unparseable"),
            (None, "unparseable"),
            ({"pets": 3}, "invalid"),
            ({"adults": [{"age": "old"}]}, "invalid"),
        ):
            score = score_case(_expected(), output)
            self.assertEqual(score.status, status, output)
            self.assertEqual((score.filled, len(score.missed), score.missing_output), (0, _STATED, []))
        self.assertEqual(parse_output("```json\n" + json.dumps(_EXACT) + "\n```")[1], "ok")
        self.assertEqual(parse_output(json.dumps(_EXACT))[1], "ok")

    def test_tolerances(self):
        self.assertTrue(values_match("amount", 85_800, 85_000))
        self.assertFalse(values_match("amount", 86_000, 85_000))
        self.assertTrue(values_match("amount", 100.9, 100))
        self.assertFalse(values_match("amount", 102, 100))
        self.assertTrue(values_match("pct", 6.105, 6.1))
        self.assertFalse(values_match("pct", 6.2, 6.1))
        self.assertTrue(values_match("int", 45.0, 45))
        self.assertFalse(values_match("age", 46, 45))
        self.assertFalse(values_match("bool", 1, True))
        self.assertFalse(values_match("amount", True, 1))
        self.assertTrue(values_match("category", "rent", "rent"))


class TestSummaries(unittest.TestCase):
    def test_rates_over_households(self):
        exact = score_case(_expected(), dict(_EXACT))
        empty = score_case(_expected(), {})
        bad = score_case(_expected(), "garbage")
        report = summarize("x", "validation", [[exact], [empty], [bad]], bootstrap=200)
        m = {k: v["value"] for k, v in report.metrics.items()}
        self.assertAlmostEqual(m["parse_rate"], 2 / 3)
        self.assertAlmostEqual(m["valid_rate"], 2 / 3)
        self.assertAlmostEqual(m["accuracy"], 11 / 33)
        self.assertAlmostEqual(m["missed_rate"], 22 / 33)
        self.assertEqual(m["invented_rate"], 0.0)
        self.assertAlmostEqual(m["whole_form_rate"], 1 / 3)
        # Missing lists: the exact output asks for every expected field; the empty one asks for the state and the
        # adults (both stated, so wrong); the unparseable one asks nothing.
        n = len(exact.missing_expected)
        self.assertAlmostEqual(m["missing_recall"], n / (3 * n))
        self.assertAlmostEqual(m["missing_precision"], n / (n + 2))
        for name, metric in report.metrics.items():
            if metric["value"] is not None and metric["low"] is not None:
                self.assertLessEqual(metric["low"], metric["value"] + 1e-12, name)
                self.assertGreaterEqual(metric["high"], metric["value"] - 1e-12, name)

    def test_identical_households_give_a_point_interval_and_invented_rates(self):
        output = dict(_EXACT, cash={"checking_interest_pct": 0.1})
        scores = [[score_case(_expected(), output)] for _ in range(5)]
        report = summarize("x", "validation", scores, bootstrap=100)
        invented = report.metrics["invented_rate"]
        self.assertAlmostEqual(invented["value"], 2 / 13)
        self.assertAlmostEqual(invented["low"], invented["high"])
        self.assertEqual(report.metrics["households_with_invented"]["value"], 1.0)
        self.assertEqual(report.metrics["invented_per_household"]["value"], 2.0)
        self.assertEqual(report.fields["cash.checking_interest_pct"]["invented"], 5)
        self.assertEqual(report.fields["adults[].age"]["accuracy"], 1.0)

    def test_several_descriptions_of_a_household_are_one_bootstrap_unit(self):
        exact = score_case(_expected(), dict(_EXACT))
        empty = score_case(_expected(), {})
        report = summarize("x", "validation", [[exact, empty], [exact, empty]], bootstrap=100)
        self.assertEqual((report.households, report.cases), (2, 4))
        accuracy = report.metrics["accuracy"]
        self.assertAlmostEqual(accuracy["value"], 0.5)
        self.assertAlmostEqual(accuracy["low"], 0.5)
        self.assertAlmostEqual(accuracy["high"], 0.5)


class TestReferenceExtractors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = evaluation_cases("validation", 0, 40)

    def test_oracle_scores_perfectly(self):
        report = score_extractor(oracle_extractor(self.cases), self.cases, name="oracle", bootstrap=50)
        m = {k: v["value"] for k, v in report.metrics.items()}
        self.assertEqual((m["accuracy"], m["valid_rate"], m["whole_form_rate"]), (1.0, 1.0, 1.0))
        self.assertEqual((m["invented_rate"], m["missed_rate"], m["wrong_rate"]), (0.0, 0.0, 0.0))
        self.assertEqual((m["missing_precision"], m["missing_recall"]), (1.0, 1.0))

    def test_empty_invents_nothing_and_gets_nothing(self):
        report = score_extractor(empty_extractor, self.cases, name="empty", bootstrap=50)
        m = {k: v["value"] for k, v in report.metrics.items()}
        self.assertEqual((m["invented_rate"], m["accuracy"], m["valid_rate"]), (0.0, 0.0, 1.0))
        self.assertEqual(report.totals["filled"], 0)

    def test_the_pattern_matcher_is_a_baseline_not_a_solution(self):
        """Fixed patterns read much of the text but far from all of it: the descriptions are not regular enough
        for a pattern matcher to solve them (if this starts to pass 0.9, the text has become too regular)."""
        report = score_extractor(pattern_extractor, self.cases, name="pattern", bootstrap=50)
        m = {k: v["value"] for k, v in report.metrics.items()}
        self.assertGreater(m["valid_rate"], 0.9)
        self.assertGreater(m["accuracy"], 0.5)
        self.assertLess(m["accuracy"], 0.9)
        self.assertLess(m["whole_form_rate"], 0.2)

    def test_an_extractor_that_raises_or_reaches_the_network_fails_its_case(self):
        def broken(text):
            raise RuntimeError("no")

        report = score_extractor(broken, self.cases[:3], bootstrap=0)
        self.assertEqual(report.statuses, {"unparseable": 3})

    def test_resolve(self):
        self.assertIs(resolve_extractor("empty", []), empty_extractor)
        self.assertIs(resolve_extractor("life_model_gym.intake.extractors:pattern_extractor", []), pattern_extractor)
        with self.assertRaises(ValueError):
            resolve_extractor("nope", [])


class TestPatternHelpers(unittest.TestCase):
    def test_numbers_and_amounts(self):
        self.assertEqual(word_number("forty-five"), 45)
        self.assertEqual(word_number("12"), 12)
        found = [(v, p) for v, p, _ in amounts("We have $85k, 1,200 dollars a month, 3.5 thousand and 2.1 million.")]
        self.assertEqual(found, [(85_000, None), (1_200, "month"), (3_500, None), (2_100_000, None)])
        self.assertEqual(amounts("In 2028 we turn 45 and pay 6.1%."), [])


class TestGuards(unittest.TestCase):
    def test_scoring_refuses_train_and_unknown_splits(self):
        for split in ("train", "any", "heldout", "everything"):
            with self.assertRaises(SplitRefused):
                check_evaluation_split(split)
            with self.assertRaises(SplitRefused):
                evaluation_cases(split, 0, 1)
        for split in ("validation", "test", "heldout_combo", "heldout_economy"):
            self.assertEqual(check_evaluation_split(split), split)

    def test_the_command_line_refuses_train_and_private_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / "my-models" / "report.json"
            with self.assertRaises(PrivateSourceError):
                require_synthetic_source(private)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(main(["score", "--split", "train", "--households", "1"]), 2)
                self.assertEqual(main(["score", "--households", "1", "--json", str(private)]), 2)
                self.assertEqual(main(["pairs", "--households", "1", "--out", str(private)]), 2)
            self.assertIn("train split", err.getvalue())
            self.assertFalse(private.parent.exists())

    def test_the_command_line_scores_and_writes_where_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "r.json"
            with redirect_stdout(io.StringIO()) as printed:
                code = main(
                    [
                        "score",
                        "--extractor",
                        "oracle",
                        "--split",
                        "test",
                        "--households",
                        "3",
                        "--bootstrap",
                        "20",
                        "--json",
                        str(out),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("whole form right", printed.getvalue())
            data = json.loads(out.read_text())
            self.assertEqual(data["metrics"]["accuracy"]["value"], 1.0)
            self.assertEqual(data["split"], "test")

    def test_scoring_runs_with_the_network_refused(self):
        with redirect_stdout(io.StringIO()) as printed:
            code = main(
                [
                    "score",
                    "--extractor",
                    "tests.intake_lab.test_intake_harness:_net_extractor",
                    "--households",
                    "2",
                    "--bootstrap",
                    "0",
                ]
            )
        self.assertEqual(code, 0)
        self.assertIn("'unparseable': 2", printed.getvalue())

    def test_cash_shorthand_is_a_form(self):
        self.assertEqual(Cash(checking_balance=1).checking_balance, 1)
