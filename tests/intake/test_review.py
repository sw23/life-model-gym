# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The review stage: items with the sentence supporting each value and their run-time signals, priority order,
the oracle and terminal confirmers, and the reviewed form going to the form builder. A memoised extractor with
written raw answers stands in for the model; nothing here imports ``torch``."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from life_model_gym.intake import model_extractor as mx
from life_model_gym.intake import review as rv
from life_model_gym.intake.form import flatten, form_from_dict, form_to_spec
from life_model_gym.intake_lab.harness import score_case

TEXT = (
    "I'm a 45-year-old man and my wife is 43. We live in Texas. I make $85k a year at my job. "
    "The plan is to retire at 65. I have 40k in my 401(k). Rent is $1,500 a month."
)


def _extractor(answers: dict[str, dict], gates: dict[str, float] | None = None, probs: dict | None = None):
    raw = {name: json.dumps(answer) for name, answer in answers.items()}
    for s in mx.sections(2):
        if s.gated:
            raw[s.name + mx.GATE] = f"{(gates or {}).get(s.name, 0.99 if s.name in answers else 0.01):.6f}"
    for name, p in (probs or {}).items():
        raw[name + mx.CONFIDENCE] = json.dumps(p)
    ex = mx.ModelExtractor(mx.LocalModel("stub"), prompt_version=2, gate_threshold=0.95, start_year=2026)
    ex.memo[TEXT] = raw
    return ex


ANSWERS = {
    "household": {"state": "TX", "adults": 2, "no_debts": None, "children_count": None},
    "adults[0]": {"age": 45, "sex": "male", "work": "employee", "pay_annual": "$85k a year", "retirement_age": 65},
    "adults[1]": {"age": 43, "sex": "female", "retirement_age": 65},
    "adults[0].k401": {"pretax_balance": "40k"},
    "housing": {"kind": "rent", "rent_monthly": "$1,500 a month"},
}


def _expected():
    return form_from_dict(
        {
            "state": "TX",
            "adults": [
                {"age": 45, "sex": "male", "work": "employee", "pay_annual": 85000, "k401": {"pretax_balance": 40000}},
                {"age": 43, "sex": "female", "retirement_age": 65},
            ],
            "housing": {"kind": "rent", "rent_monthly": 1500},
        }
    )


class TestItems(unittest.TestCase):
    def test_every_filled_leaf_is_an_item_with_its_supporting_sentence(self):
        draft, items = rv.draft_items(_extractor(ANSWERS), TEXT)
        self.assertEqual({i.path for i in items}, set(flatten(form_from_dict(draft))))
        by = {i.path: i for i in items}
        self.assertEqual(by["adults[0].pay_annual"].quote, "I make $85k a year at my job.")
        self.assertEqual(by["housing.rent_monthly"].quote, "Rent is $1,500 a month.")
        self.assertEqual(by["state"].quote, "We live in Texas.")
        self.assertEqual(by["adults[1].retirement_age"].quote, "The plan is to retire at 65.")
        self.assertIn("45-year-old man", by["adults[0].sex"].quote)
        self.assertIn("401(k)", by["adults[0].k401"].quote)
        self.assertEqual(by["adults[0].pay_annual"].section, "adults[0]")

    def test_signals_raise_the_priority_of_likely_mistakes(self):
        _, items = rv.draft_items(_extractor(ANSWERS), TEXT)
        by = {i.path: i for i in items}
        # the first adult's retirement age copies the second's: a twin (the expected form states it for the second)
        self.assertIn("twin", by["adults[0].retirement_age"].signals)
        self.assertIn("analogy", by["adults[0].retirement_age"].signals)
        self.assertNotIn("no_quote", by["adults[0].pay_annual"].signals)
        self.assertGreater(by["adults[0].retirement_age"].priority, by["adults[0].pay_annual"].priority)
        self.assertEqual(items, sorted(items, key=lambda i: (-i.priority, i.path)))
        self.assertEqual(rv.field_label("adults[1].k401.pretax_balance"), "second adult: 401(k) pretax balance")

    def test_an_unsure_token_and_a_missing_sentence_are_signals(self):
        answers = dict(ANSWERS, **{"adults[0].k401": {"pretax_balance": "40k", "roth_balance": 7000}})
        answer = json.dumps(answers["adults[0]"])
        at = answer.index("$85k") + 4
        ex = _extractor(answers, probs={"adults[0]": [[at, 0.4]]})
        _, items = rv.draft_items(ex, TEXT)
        by = {i.path: i for i in items}
        self.assertAlmostEqual(by["adults[0].pay_annual"].confidence, 0.4)
        self.assertGreater(by["adults[0].pay_annual"].priority, 1.0)
        self.assertNotIn("adults[0].k401.roth_balance", by)  # 7,000 is not written: dropped by grounding


class TestReview(unittest.TestCase):
    def test_the_oracle_keeps_corrects_and_rejects(self):
        draft, items = rv.draft_items(_extractor(ANSWERS), TEXT)
        done = rv.review(draft, items, rv.oracle_confirmer(_expected()))
        decisions = {item.path: d.kind for item, d in done.shown}
        self.assertEqual(decisions["adults[0].retirement_age"], "reject")
        self.assertEqual(decisions["adults[0].pay_annual"], "keep")
        score = score_case(_expected(), done.form)
        self.assertEqual(score.invented + score.wrong, [])
        self.assertEqual(done.corrections, 1)
        self.assertEqual(len(done.shown), len(items))

    def test_a_budget_shows_the_first_items_only_and_skips_what_a_rejection_removed(self):
        draft, items = rv.draft_items(_extractor(ANSWERS), TEXT)
        done = rv.review(draft, items, lambda item: rv.KEEP, budget=3)
        self.assertEqual([i.path for i, _ in done.shown], [i.path for i in items[:3]])
        k401 = next(i for i in items if i.path == "adults[0].k401")
        rest = [i for i in items if i.path.startswith("adults[0].k401.")]
        done = rv.review(draft, [k401, *rest], lambda item: rv.REJECT)
        self.assertEqual(len(done.shown), 1)
        self.assertNotIn("k401", done.form["adults"][0])

    def test_a_rejected_required_field_is_asked_for(self):
        draft, items = rv.draft_items(_extractor(ANSWERS), TEXT)
        state = [i for i in items if i.path == "state"]
        done = rv.review(draft, state, lambda item: rv.REJECT)
        self.assertNotIn("state", done.form)
        self.assertIn("state", [m.field for m in form_to_spec(form_from_dict(done.form)).missing])
        result, _ = rv.confirm_draft(_extractor(ANSWERS), TEXT, rv.oracle_confirmer(_expected()))
        self.assertIn("adults[0].retirement_age", [m.field for m in result.missing])

    def test_corrections_are_applied(self):
        draft, items = rv.draft_items(_extractor(ANSWERS), TEXT)
        pay = [i for i in items if i.path == "adults[0].pay_annual"]
        done = rv.review(draft, pay, lambda item: rv.Decision("correct", 90000))
        self.assertEqual(done.form["adults"][0]["pay_annual"], 90000)


class TestTerminal(unittest.TestCase):
    def test_a_scripted_read_back(self):
        replies = iter(["", "n", "a lot", "$7,000 a month", "yes"])
        lines = []
        confirm = rv.terminal_confirmer(read=lambda prompt: next(replies), write=lines.append)
        item = rv.Item("adults[0].pay_annual", 85000, "I make $85k a year at my job.")
        self.assertEqual(confirm(item), rv.KEEP)
        self.assertEqual(confirm(item), rv.REJECT)
        self.assertEqual(confirm(item), rv.Decision("correct", 84000))
        self.assertIn("first adult: pay a year = 85000, from: 'I make $85k a year at my job.'", lines[0])
        self.assertIn("could not read 'a lot'", lines[3])
        flag = rv.Item("housing.has_mortgage", False, None)
        self.assertEqual(confirm(flag), rv.KEEP)
        self.assertIn("no sentence in the description says this", lines[-1])

    def test_the_read_back_over_the_review_stage(self):
        replies = iter(["n"] + [""] * 40)
        lines = []
        result, done = rv.read_back(
            _extractor(ANSWERS), TEXT, budget=5, read=lambda p: next(replies), write=lines.append
        )
        self.assertEqual(len(done.shown), 5)
        self.assertEqual(done.shown[0][1], rv.REJECT)
        self.assertIn("5 values checked, 1 changed.", lines)
        self.assertIn("Still to answer:", lines)
        self.assertTrue(any(line.startswith("- ") for line in lines))
        self.assertTrue(result.missing)

    def test_the_command_reads_a_description_from_a_private_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "my-models" / "d.txt"
            self.assertEqual(rv.main([str(path)]), 2)  # missing
            path.parent.mkdir()
            path.write_text(TEXT, encoding="utf-8")
            with (
                mock.patch("life_model_gym.intake.adapter.finetuned_extractor", lambda: _extractor(ANSWERS)),
                mock.patch.object(rv, "read_back") as read_back,
            ):
                self.assertEqual(rv.main([str(path)]), 0)
            self.assertEqual(read_back.call_args.args[1], TEXT)

    def test_replies_are_read_like_the_description(self):
        self.assertEqual(rv.parse_reply("adults[0].retirement_age", "67"), 67)
        self.assertEqual(rv.parse_reply("housing.rent_monthly", "$18,000 a year"), 1500)
        self.assertEqual(rv.parse_reply("housing.kind", "own"), "own")
        self.assertIsNone(rv.parse_reply("housing.kind", "a castle"))
        self.assertTrue(rv.parse_reply("housing.has_mortgage", "yes"))
        self.assertEqual(rv.parse_reply("children.count", "2"), 2)
        self.assertEqual(rv.parse_reply("plans.home_purchase.year", "next year"), 2027)


if __name__ == "__main__":
    unittest.main()
