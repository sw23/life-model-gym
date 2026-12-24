# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Generated descriptions: determinism, variety, and the bookkeeping of what each text states and leaves out."""

import contextlib
import io
import json
import re
import unittest

from life_model_gym.guards import assert_seed_reproducible
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.intake.form import (
    ASKED_FOR_COST,
    canonical,
    field_kind,
    flatten,
    form_problems,
    form_to_dict,
    form_to_spec,
    generic_path,
    is_detail,
    spec_to_form,
)
from life_model_gym.intake_lab.__main__ import main
from life_model_gym.intake_lab.describe import IRRELEVANT, IRRELEVANT_THIRD, describe, description_seed


def _forms(n: int, split: str = "validation", root_seed: int = 0):
    for seed in split_household_seeds(split, root_seed, n):
        yield seed, spec_to_form(draw_household(split, seed).spec)


_FORMS = list(_forms(120))


def _serialize(d) -> bytes:
    payload = {
        "text": d.text,
        "expected": form_to_dict(d.expected),
        "missing": d.missing,
        "omitted": d.omitted,
        "style": d.style,
    }
    return json.dumps(payload, sort_keys=True).encode()


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_bytes_and_another_seed_differs(self):
        _, form = _FORMS[0]
        assert_seed_reproducible(lambda seed: describe(form, seed), 11, serialize=_serialize, other_seed=12)

    def test_description_seed_is_a_function_of_household_and_variant(self):
        self.assertEqual(description_seed(5, 0), description_seed(5, 0))
        self.assertNotEqual(description_seed(5, 0), description_seed(5, 1))
        self.assertNotEqual(description_seed(5, 0), description_seed(6, 0))

    def test_a_description_does_not_depend_on_what_was_described_before(self):
        seed, form = _FORMS[3]
        alone = describe(form, description_seed(seed)).text
        for other_seed, other in _FORMS[:3]:
            describe(other, description_seed(other_seed))
        self.assertEqual(describe(form, description_seed(seed)).text, alone)


class TestVariety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.descriptions = [describe(form, description_seed(seed)) for seed, form in _FORMS]
        cls.texts = [d.text for d in cls.descriptions]

    def test_voices_lengths_and_number_styles_all_occur(self):
        styles = [d.style for d in self.descriptions]
        self.assertEqual({s["voice"] for s in styles}, {"first", "third"})
        self.assertEqual({s["length"] for s in styles}, {"long", "short", "notes"})
        self.assertGreaterEqual(len({s["numbers"] for s in styles}), 5)
        joined = "\n".join(self.texts)
        for pattern in (
            r"\$\d{1,3}(,\d{3})+",
            r"\d+(\.\d)?k\b",
            r"\d+ thousand",
            r"\d+ grand",
            r"[a-z]+ thousand",
            r"\$\d+(\.\d+)? million|\d+(\.\d+)?M\b|\d+(\.\d+)? mil\b",
        ):
            self.assertRegex(joined, pattern)

    def test_monthly_and_yearly_amounts_relative_years_and_pronouns_occur(self):
        joined = "\n".join(self.texts)
        for pattern in (
            r"(a|per) month|/month|monthly",
            r"(a|per) year|/year|annually",
            r"next year|in \w+ years",
            r"\b(She|she|He|he) (is|has|puts|plans|will|earns|makes)\b",
            r"(, well,|\(sorry,|, actually) ",
            r"\bAbout|about\b",
        ):
            self.assertRegex(joined, pattern)

    def test_irrelevant_sentences_and_omissions_occur(self):
        joined = "\n".join(self.texts)
        self.assertTrue(any(line in joined for line in IRRELEVANT + IRRELEVANT_THIRD))
        omitted = [d for d in self.descriptions if d.omitted]
        complete = [d for d in self.descriptions if not d.omitted]
        self.assertGreater(len(omitted), 20)
        self.assertGreater(len(complete), 10)
        self.assertTrue(any(d.missing for d in omitted))

    def test_texts_differ_in_order_and_wording(self):
        openings = {re.split(r"(?<=[.!?])\s", t.strip().lstrip("-* "))[0] for t in self.texts}
        self.assertGreater(len(openings), len(self.texts) // 2)
        self.assertEqual(len(set(self.texts)), len(self.texts))

    def test_only_placeholder_names(self):
        for text in self.texts:
            self.assertEqual(set(re.findall(r"Adult (\d+)", text)) - {"1", "2"}, set())
            self.assertNotRegex(text, r"Employer [A-Z]|Example \w+|Business [A-Z]")


class TestBookkeeping(unittest.TestCase):
    def test_expected_form_is_valid_and_its_missing_list_is_form_to_spec_s(self):
        for seed, form in _FORMS:
            d = describe(form, description_seed(seed))
            self.assertEqual(form_problems(d.expected), [], seed)
            self.assertEqual(d.missing, [m.field for m in form_to_spec(d.expected).missing], seed)

    def test_stated_values_are_the_household_s_as_written(self):
        """Every stated value is the household's own, up to the rounding the text shows (an amount within 6%, a
        percentage within half a point, a loan's months to the whole year)."""
        for seed, form in _FORMS:
            truth = flatten(canonical(form))
            expected = describe(form, description_seed(seed)).expected
            # A child whose age the text leaves out is ordered last, so positions only line up when all are known.
            children_align = all(k.age is not None or k.due_year is not None for k in expected.children or [])
            for path, value in flatten(expected).items():
                if path not in truth or (path.startswith("children[") and not children_align):
                    continue  # a value written another way (a 401(k) total less its Roth part)
                if path.endswith(".count"):
                    continue  # a list with an item left out is shorter
                want, kind = truth[path], field_kind(path)
                if kind == "amount":
                    self.assertLessEqual(abs(value - want), max(1.0, 0.06 * abs(want)), (seed, path, value, want))
                elif kind == "pct":
                    self.assertLessEqual(abs(value - want), 0.51, (seed, path, value, want))
                elif path.endswith("months_left"):
                    self.assertLessEqual(abs(value - want), 12, (seed, path))
                else:
                    self.assertEqual(value, want, (seed, path))

    def test_detail_is_never_stated(self):
        for seed, form in _FORMS:
            for path in flatten(describe(form, description_seed(seed)).expected):
                self.assertFalse(is_detail(path), (seed, path))

    def test_an_omitted_required_fact_is_null_and_asked_for(self):
        seen = 0
        for seed, form in _FORMS:
            d = describe(form, description_seed(seed), omit_rate=0.3)
            if "checking" in d.omitted:
                self.assertIsNone(d.expected.cash.checking_balance if d.expected.cash else None)
                self.assertIn("cash.checking_balance", d.missing)
                seen += 1
            if "spending" in d.omitted:
                self.assertIn("spending.living_annual", d.missing)
                seen += 1
            if "state" in d.omitted:
                self.assertIsNone(d.expected.state)
                self.assertIn("state", d.missing)
                seen += 1
        self.assertGreater(seen, 5)

    def test_nothing_is_left_out_without_omissions(self):
        for seed, form in _FORMS[:60]:
            d = describe(form, description_seed(seed), omit_rate=0.0)
            asked_later = [m for m in d.missing if generic_path(m) not in ASKED_FOR_COST]
            self.assertEqual((d.omitted, asked_later), ([], []), seed)

    def test_everything_states_more_than_a_typical_description(self):
        more = 0
        for seed, form in _FORMS[:30]:
            typical = flatten(describe(form, description_seed(seed), omit_rate=0.0).expected)
            full = flatten(describe(form, description_seed(seed), omit_rate=0.0, everything=True).expected)
            more += len(full) > len(typical)
            self.assertTrue({generic_path(p) for p in full} >= {"adults.count"})
        self.assertGreater(more, 20)


class TestCommand(unittest.TestCase):
    def _output(self, *arguments: str) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["describe", "--split", "validation", "--index", "1", *arguments]), 0)
        return out.getvalue()

    def test_describe_prints_the_text_and_its_answers(self):
        seed = split_household_seeds("validation", 0, 2)[1]
        expected = describe(spec_to_form(draw_household("validation", seed).spec), description_seed(seed))
        self.assertTrue(self._output().startswith(expected.text))
        payload = json.loads(self._output("--json"))
        self.assertEqual((payload["household_seed"], payload["text"]), (seed, expected.text))
        self.assertEqual(payload["missing"], expected.missing)
