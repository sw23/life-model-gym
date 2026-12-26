# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The local-model intake extractor: sections derived from the schema (both prompt versions), tolerant parsing,
values written as in the text and converted in code, the grounding filter and the attribution check, assembly into
a valid form without defaults, the gate, and offline loading (with the smallest cached model)."""

import dataclasses
import subprocess
import sys
import time
import unittest
from pathlib import Path

import pytest

from life_model_gym.guards import network_disabled
from life_model_gym.intake import model_extractor as mx
from life_model_gym.intake import written
from life_model_gym.intake.extractors import resolve_extractor
from life_model_gym.intake.form import IntakeForm, form_from_dict, generic_path, is_detail
from life_model_gym.intake_lab.harness import evaluation_cases, score_case

_ROOT = Path(__file__).resolve().parents[2]
_SMALL = "smollm2-135m"
_YEAR = 2026


def _section(name: str, version: int = 1) -> mx.Section:
    return next(s for s in mx.sections(version) if s.name == name)


def _asked_paths(version: int = 1) -> set[str]:
    """Every generic leaf path a section asks for (``adults[].k401.match[].match_pct``, ...)."""
    out = set()
    for s in mx.sections(version):
        if s.name == "household":
            base = ""
        elif len(s.where) == 3 and isinstance(s.where[1], str):
            base = f"{s.where[0]}[{s.where[2]}]."
        else:
            base = "".join("[]" if isinstance(w, int) else f".{w}" for w in s.where).lstrip(".")
            base = base + "." if base else ""
        for q in s.questions:
            if q.kind == "list":
                out |= {f"{base}{q.name}[].{i.name}" for i in q.item}
            elif q.kind in ("adults",) or q.name.startswith("no_") or q.name == "children_count":
                continue
            else:
                out.add(f"{base}{q.name}")
    return out


def _schema_paths(cls: type = IntakeForm, base: str = "") -> set[str]:
    """Every non-detail scalar leaf of the schema as a generic path (keyed lists by each allowed key)."""
    out = set()
    for f in dataclasses.fields(cls):
        meta = f.metadata
        path = f"{base}{f.name}"
        if meta["kind"] == "object":
            out |= _schema_paths(meta["item"], path + ".")
        elif meta["kind"] == "list":
            if meta["key"]:
                key_meta = next(g for g in dataclasses.fields(meta["item"]) if g.name == meta["key"]).metadata
                for choice in key_meta["choices"]:
                    out |= {
                        p
                        for p in _schema_paths(meta["item"], f"{path}[{choice}].")
                        if not p.endswith("." + meta["key"])
                    }
            else:
                out |= _schema_paths(meta["item"], path + "[].")
        elif not is_detail(path.replace("[]", "[0]")):
            out.add(path)
    return out


class _FakeModel(mx.LocalModel):
    """A stand-in for a loaded model: answers each question from a table, and each gate with a probability."""

    def __init__(self, answers: dict[str, str], gates: dict[str, float] | None = None, default_gate: float = 0.9):
        super().__init__("fake")
        self.answers, self.gates, self.default_gate = answers, gates or {}, default_gate
        self.calls = 0

    def load(self):
        return self

    def prompt_parts(self, system, user_prefix, marker="\u0000"):
        return system + user_prefix, "|"

    def encode(self, text):
        return [len(text)] if not text.startswith("Question.") else [hash(text) % 997, len(text)]

    def generate(self, prefix, suffixes, max_new, starts):
        self.calls += 1
        out = []
        for _ in starts:
            name = self._pending.pop(0)
            out.append((self.answers.get(name, "{}"), 5, True))
        return out

    def yes_probability(self, prefix, suffixes):
        return [self.gates.get(s.name, self.default_gate) for s in mx.sections() if s.gated][: len(suffixes)]


def _fake_extractor(answers, gates=None, default_gate=0.9, **kwargs):
    fake = _FakeModel(answers, gates, default_gate)
    ex = mx.ModelExtractor(fake, start_year=_YEAR, **kwargs)
    original = ex._generate

    def generate(local, prefix, asks, counts):
        fake._pending = [name for name, _ in asks]
        return original(local, prefix, asks, counts)

    ex._generate = generate
    return ex, fake


class TestSections(unittest.TestCase):
    def test_every_stated_field_of_the_schema_is_asked_once_and_no_detail_is(self):
        schema = _schema_paths()
        for version in mx.PROMPT_VERSIONS:
            asked = _asked_paths(version)
            self.assertEqual(asked, schema, version)
            names = [s.name for s in mx.sections(version)]
            self.assertEqual(len(names), len(set(names)))
            for path in asked:
                self.assertFalse(is_detail(path.replace("[]", "[0]")), path)

    def test_version_two_asks_children_one_at_a_time_after_a_count(self):
        v1 = [s.name for s in mx.sections(1)]
        v2 = [s.name for s in mx.sections(2)]
        self.assertIn("children", v1)
        self.assertNotIn("children", v2)
        self.assertEqual(
            [n for n in v2 if n.startswith("children[")], [f"children[{n}]" for n in range(mx.MAX_CHILDREN)]
        )
        self.assertIn("children_count", [q.name for q in _section("household", 2).questions])
        self.assertEqual(mx.sections(), mx.sections(mx.PROMPT_VERSION))
        with self.assertRaises(ValueError):
            mx.sections(7)

    def test_version_one_prompts_are_unchanged(self):
        """The prompts version 1 was scored with (their hash then), so its numbers can be reproduced."""
        import hashlib

        text = "\n".join(mx.question_text(x) + mx.gate_text(x) for x in mx.sections(1))
        self.assertEqual(hashlib.sha1(text.encode()).hexdigest()[:12], "3636cfeaf635")
        self.assertEqual(mx.system_prompt(1), mx.SYSTEM_PROMPT)

    def test_sections_are_small_and_each_adult_has_its_own(self):
        secs = mx.sections()
        self.assertLessEqual(max(len(s.questions) for s in secs), 12)
        for i in range(mx.MAX_ADULTS):
            own = _section(f"adults[{i}]")
            self.assertFalse(own.gated)
            self.assertIn("age", [q.name for q in own.questions])
            self.assertTrue(_section(f"adults[{i}].k401").gated)
        household = _section("household")
        self.assertEqual([q.kind for q in household.questions if q.name == "adults"], ["adults"])
        self.assertIn("no_debts", [q.name for q in household.questions])
        lists = {q.name: q.none_allowed for s in mx.sections(1) for q in s.questions if q.kind == "list"}
        self.assertTrue(lists["children"] and lists["later_steps"] and lists["match"])
        self.assertFalse(lists["grants"])

    def test_version_two_asks_for_values_as_written(self):
        text = mx.question_text(_section("adults[0]", 2))
        self.assertIn('"pay_annual": Salary, or a business\'s net profit, a year (the amount as written', text)
        self.assertIn("in 20 years", text)
        self.assertIn("as written", mx.question_text(_section("housing.mortgage", 2)))
        self.assertIn("Copy each amount", mx.system_prompt(2))
        for s in mx.sections(2):
            self.assertLessEqual(s.max_new_tokens, 420)
            self.assertEqual(s.version, 2)

    def test_prompts_carry_the_schema_docs_and_allowed_values(self):
        text = mx.question_text(_section("adults[0]"))
        self.assertIn('"work"', text)
        self.assertIn('"self_employed"', text)
        self.assertIn("Salary, or a business's net profit, a year", text)
        self.assertTrue(mx.answer_start(_section("adults[0]")).startswith('{"age":'))
        self.assertIn("yes or no", mx.gate_text(_section("housing.mortgage")))
        for s in mx.sections():
            self.assertLessEqual(s.max_new_tokens, 420)
            self.assertNotIn("85000", mx.question_text(s))


class TestParsing(unittest.TestCase):
    def test_tolerant_but_never_completed(self):
        self.assertEqual(mx.parse_answer('{"age": 45, "sex": null}'), {"age": 45, "sex": None})
        self.assertEqual(mx.parse_answer('```json\n{"age": 45,}\n```'), {"age": 45})
        self.assertEqual(mx.parse_answer('{"ok": True, "x": None} trailing words'), {"ok": True, "x": None})
        self.assertEqual(mx.parse_answer('{"a": {"b": "}"}} {"c": 1}'), {"a": {"b": "}"}})
        self.assertIsNone(mx.parse_answer('{"age": 45, "sex": '))
        self.assertIsNone(mx.parse_answer("I think the age is 45"))
        self.assertIsNone(mx.parse_answer('{"age": 45, null, null}'))
        self.assertIsNone(mx.parse_answer("[1, 2]"))

    def test_values_coerced_to_their_kind_or_dropped(self):
        q = {q.name: q for q in _section("adults[0]").questions}
        self.assertEqual(mx.coerce(q["pay_annual"], "$85,000"), 85000)
        self.assertEqual(mx.coerce(q["pay_annual"], "85k"), 85000)
        self.assertEqual(mx.coerce(q["pay_annual"], 85000.0), 85000)
        self.assertIsNone(mx.coerce(q["pay_annual"], -5))
        self.assertIsNone(mx.coerce(q["pay_annual"], "a lot"))
        self.assertEqual(mx.coerce(q["bonus_pct"], "7%"), 7)
        self.assertEqual(mx.coerce(q["work"], "Self-employed"), "self_employed")
        self.assertIsNone(mx.coerce(q["work"], "part time"))
        self.assertIsNone(mx.coerce(q["birth_month"], 2.5))
        self.assertIsNone(mx.coerce(q["age"], "unknown"))
        state = next(x for x in _section("household").questions if x.name == "state")
        self.assertEqual(mx.coerce(state, "Texas"), "TX")
        self.assertEqual(mx.coerce(state, "wa"), "WA")
        self.assertIsNone(mx.coerce(state, "XX"))
        adults = next(x for x in _section("household").questions if x.name == "adults")
        self.assertEqual(mx.coerce(adults, 2), 2)
        self.assertIsNone(mx.coerce(adults, 3))
        mortgage = {q.name: q for q in _section("housing.mortgage").questions}
        self.assertEqual(mx.coerce(mortgage["origination"], "2011-11"), "2011-11")
        self.assertEqual(mx.coerce(mortgage["origination"], "Nov 2011"), "2011-11")
        self.assertIsNone(mx.coerce(mortgage["origination"], "2011"))
        housing = {q.name: q for q in _section("housing").questions}
        self.assertTrue(mx.coerce(housing["has_mortgage"], "yes"))
        self.assertIsNone(mx.coerce(housing["has_mortgage"], "maybe"))


class TestGrounding(unittest.TestCase):
    def test_written_numbers_in_every_style(self):
        text = (
            "I make $85k a year. My wife makes eighty-five thousand. The house is worth $1.2 million. Savings: "
            "42 grand. Checking has 11,200. My birthday is in February. We plan to buy next year, and retire in "
            "two years. Rent is $1,500 a month."
        )
        g = mx.Grounding.of(text, _YEAR)
        for value in (85000, 85, 1_200_000, 42000, 11200, 2, 2027, 2028, 1500, 18000):
            self.assertTrue(g.number(value, kind="amount"), value)
        for value in (90000, 1_000_000, 2029, 3):
            self.assertFalse(g.number(value, kind="int"), value)

    def test_conversions_only_where_the_sentence_allows_them(self):
        g = mx.Grounding.of("Rent is $1,500 a month. The bonus is 10% of pay. We would need 12% less.", _YEAR)
        self.assertTrue(g.number(18000, kind="amount"))
        self.assertFalse(g.number(90, kind="pct"))
        self.assertTrue(g.number(88, kind="pct"))
        g = mx.Grounding.of("My 401(k) is at $400k, $50k of it in the Roth part.", _YEAR)
        self.assertTrue(g.number(350000, kind="amount"))
        g = mx.Grounding.of("The mortgage has 22 years to go.", _YEAR)
        self.assertTrue(g.number(264, kind="int"))

    def test_a_zero_needs_a_sentence_stating_it_about_the_field(self):
        fields = {q.name: q for s in mx.sections() for q in s.questions}
        savings, checking = mx.field_words(fields["savings_balance"]), mx.field_words(fields["checking_balance"])
        bonus, premium = mx.field_words(fields["bonus_pct"]), mx.field_words(fields["health_premium_monthly"])
        self.assertFalse(mx.Grounding.of("We have no pets and do not travel.", _YEAR).number(0, words=savings))
        g = mx.Grounding.of("The savings account is empty. Checking has $4,000. There's no bonus.", _YEAR)
        self.assertTrue(g.number(0, words=savings))
        self.assertFalse(g.number(0, words=checking))
        self.assertTrue(g.number(0, words=bonus))
        self.assertFalse(g.number(0, words=premium))
        self.assertFalse(g.number(0))
        self.assertTrue(mx.Grounding.of("Checking: $0.", _YEAR).number(0, words=checking))
        g = mx.Grounding.of("We bought it in 2030.", _YEAR)
        self.assertTrue(g.number(2030))
        self.assertFalse(g.number(2031))
        self.assertTrue(g.number(2030.0 * 1.001, kind="amount"))

    def test_an_age_from_the_adults_own_age_and_a_written_span(self):
        g = mx.Grounding.of("I'm 45. I plan to retire in 20 years.", _YEAR)
        self.assertTrue(g.number(65, own_age=45, kind="age"))
        self.assertFalse(g.number(66, own_age=45, kind="age"))
        self.assertFalse(g.number(65, kind="age"))


class TestAssembly(unittest.TestCase):
    TEXT = (
        "I'm 45 and single, and I live in Texas. My salary is $85,000 a year. I have 40k in my 401(k). The "
        "investments are 60% stocks."
    )

    def answers(self, **extra):
        base = {
            "household": {"state": "TX", "adults": 1, "no_debts": None},
            "adults[0]": {"age": 45, "work": "employee", "pay_annual": 85000, "retirement_age": None},
            "adults[0].k401": {"pretax_balance": 40000, "roth_balance": 5000, "match": None},
        }
        base.update(extra)
        return base

    def test_grounding_drops_what_the_text_does_not_say(self):
        on = mx.assemble(self.answers(), self.TEXT, grounding=True, start_year=_YEAR)
        off = mx.assemble(self.answers(), self.TEXT, grounding=False, start_year=_YEAR)
        self.assertEqual(off["adults"][0]["k401"], {"pretax_balance": 40000, "roth_balance": 5000})
        self.assertEqual(on["adults"][0]["k401"], {"pretax_balance": 40000})
        for form in (on, off):
            form_from_dict(form)
            self.assertEqual(form["state"], "TX")
            self.assertEqual(len(form["adults"]), 1)

    def test_nothing_stated_gives_an_empty_form_and_no_defaults(self):
        empty = {s.name: None for s in mx.sections()}
        self.assertEqual(mx.assemble(empty, self.TEXT, grounding=True, start_year=_YEAR), {})
        nulls = {s.name: {q.name: None for q in s.questions} for s in mx.sections()}
        self.assertEqual(mx.assemble(nulls, self.TEXT, grounding=False, start_year=_YEAR), {})

    def test_the_output_always_validates(self):
        answers = self.answers(
            **{
                "adults[0]": {"age": 45, "work": "retired", "pay_annual": 85000},
                "housing": {"kind": "rent", "home_value": 40000},
                "allocation": {"equity_pct": 60, "bond_pct": 60},
                "debts[credit_card]": {"balance": 40000, "months_left": 45},
            }
        )
        for grounding in (True, False):
            form = mx.assemble(answers, self.TEXT, grounding=grounding, start_year=_YEAR)
            form_from_dict(form)
            adult = form["adults"][0]
            self.assertNotIn("pay_annual", adult)
            self.assertNotIn("k401", adult)
            self.assertNotIn("home_value", form["housing"])
            self.assertNotIn("allocation", form)
            self.assertEqual(form["debts"], [{"kind": "credit_card", "balance": 40000}])

    def test_adults_lists_and_none(self):
        answers = self.answers(
            **{
                "household": {"state": None, "adults": None, "no_debts": True},
                "adults[1]": {"age": 45},
                "children": {"children": []},
            }
        )
        form = mx.assemble(answers, self.TEXT, grounding=True, start_year=_YEAR)
        self.assertEqual(len(form["adults"]), 2)
        self.assertEqual(form["debts"], [])
        self.assertEqual(form["children"], [])
        answers["household"]["adults"] = 1
        self.assertEqual(len(mx.assemble(answers, self.TEXT, grounding=True, start_year=_YEAR)["adults"]), 1)

    def test_a_list_item_with_nothing_grounded_is_dropped(self):
        text = "We have a kid, age 7."
        answers = {"children": {"children": [{"age": 7}, {"age": 3}]}}
        self.assertEqual(mx.assemble(answers, text, grounding=True, start_year=_YEAR)["children"], [{"age": 7}])
        self.assertEqual(len(mx.assemble(answers, text, grounding=False, start_year=_YEAR)["children"]), 2)


class TestExtractor(unittest.TestCase):
    def test_gates_memo_and_variants(self):
        answers = {
            "household": '{"state": "TX", "adults": 1, "no_debts": null}',
            "adults[0]": '{"age": 45, "work": "employee", "pay_annual": 85000}',
            "adults[0].k401": '{"pretax_balance": 40000}',
            "cash": '{"checking_balance": 99999}',
        }
        ex, fake = _fake_extractor(answers, gates={"adults[0].k401": 0.7, "cash": 0.95}, default_gate=0.2)
        out = ex(TestAssembly.TEXT)
        self.assertEqual(out["adults"][0]["k401"], {"pretax_balance": 40000})
        self.assertNotIn("cash", out)
        self.assertEqual(fake.calls, 1)
        raw = ex.raw_answers(TestAssembly.TEXT)
        self.assertEqual(float(raw["cash" + mx.GATE]), 0.95)
        self.assertNotIn("ira", raw)
        off = ex.variant(grounding=False)
        self.assertEqual(off(TestAssembly.TEXT)["cash"], {"checking_balance": 99999})
        strict = ex.variant(grounding=False, gate_threshold=0.8)
        self.assertNotIn("k401", strict(TestAssembly.TEXT)["adults"][0])
        self.assertEqual(fake.calls, 1)
        self.assertEqual(len(ex.runs), 1)
        with self.assertRaises(ValueError):
            ex.variant(grounding=True, gate_threshold=0.3)

    def test_named_extractors_resolve_without_loading_anything(self):
        for name in (
            "qwen2_5_1_5b",
            "qwen2_5_1_5b_ungrounded",
            "qwen2_5_0_5b",
            "smollm2_135m_ungrounded",
            "qwen2_5_1_5b_v2",
            "qwen2_5_1_5b_v2_ungrounded",
        ):
            extractor = resolve_extractor(f"life_model_gym.intake.model_extractor:{name}", [])
            self.assertTrue(callable(extractor))
        self.assertEqual(set(mx.MODELS), {"qwen2.5-1.5b", "qwen2.5-0.5b", "smollm2-135m"})

    def test_importing_the_intake_or_these_tests_does_not_import_torch_or_transformers(self):
        code = (
            "import sys; import life_model_gym.intake, life_model_gym.intake_lab.harness, life_model_gym.intake.extractors, "
            "life_model_gym.intake.model_extractor as m, life_model_gym.intake.written; m.sections(1); m.sections(2); "
            "import tests.intake.test_model_extractor; "
            "print(sorted(k for k in ('torch', 'transformers', 'huggingface_hub') if k in sys.modules))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONPATH": f"{_ROOT}:{_ROOT / 'src'}", "PATH": ""},
        )
        self.assertEqual(result.stdout.strip(), "[]")


class TestWritten(unittest.TestCase):
    def test_numbers_with_their_scale(self):
        cases = {
            "$2,917 /month": 2917,
            "184 grand": 184000,
            "eighty-five thousand dollars": 85000,
            "$1.2 million": 1_200_000,
            "1.2 mil": 1_200_000,
            "$85K": 85000,
            "$85,000.00": 85000,
            "sixty-four": 64,
            "nothing": None,
        }
        for text, value in cases.items():
            self.assertEqual(written.number(text), value, text)
        self.assertIsNone(written.number(True))

    def test_amounts_converted_to_the_fields_period(self):
        self.assertEqual(written.amount("$2,917 /month", "pay_annual"), 35004)
        self.assertEqual(written.amount("$167 per month", "annual_cost"), 2004)
        self.assertEqual(written.amount("$2,400 a year", "premium_monthly"), 200)
        self.assertEqual(written.amount("$1,000 annually", "premium_monthly"), 83.33)
        self.assertEqual(written.amount("12 grand annually", "living_annual"), 12000)
        self.assertEqual(written.amount("$500 a month", "balance"), 500)
        self.assertEqual(written.amount(35004, "pay_annual"), 35004)
        self.assertIsNone(written.amount("a lot", "pay_annual"))

    def test_spans_years_and_ages(self):
        self.assertEqual(written.months("22 years left"), 264)
        self.assertEqual(written.months("one year to go"), 12)
        self.assertEqual(written.months("198 payments"), 198)
        self.assertEqual(written.years("360 months"), 30)
        self.assertEqual(written.calendar_year("next year", _YEAR), 2027)
        self.assertEqual(written.calendar_year("in two years", _YEAR), 2028)
        self.assertEqual(written.calendar_year("5 years ago", _YEAR), 2021)
        self.assertEqual(written.calendar_year("in 2031", _YEAR), 2031)
        self.assertEqual(written.age("in four years", 64), 68)
        self.assertEqual(written.age("6 years ago", 70), 64)
        self.assertIsNone(written.age("in four years", None))
        self.assertEqual(written.age("at 65", None), 65)
        self.assertEqual(written.month("February"), 2)
        self.assertEqual(written.month("Feb"), 2)
        self.assertIsNone(written.month("one year to go"))

    def test_money_spans_are_amounts_only(self):
        text = "I have 324 thousand in a 401(k) and 20k in a 401k at 4.8%, born 2028, paying $2,400 a year."
        self.assertEqual(written.money_spans(text), ["324 thousand", "20k", "$2,400 a year"])

    def test_version_two_coercion(self):
        q = {q.name: q for q in _section("adults[0]", 2).questions}
        self.assertEqual(mx.coerce_written(q["pay_annual"], "$2,917 /month", start_year=_YEAR), 35004)
        self.assertEqual(mx.coerce_written(q["retirement_age"], "in 20 years", start_year=_YEAR, own_age=45), 65)
        self.assertEqual(mx.coerce_written(q["birth_month"], "June", start_year=_YEAR), 6)
        self.assertEqual(mx.coerce_written(q["work"], "Self-employed", start_year=_YEAR), "self_employed")
        loan = {q.name: q for q in _section("debts[car_loan]", 2).questions}
        self.assertEqual(mx.coerce_written(loan["months_left"], "3 more years", start_year=_YEAR), 36)
        plan = {q.name: q for q in _section("plans.home_purchase", 2).questions}
        self.assertEqual(mx.coerce_written(plan["year"], "next year", start_year=_YEAR), 2027)


class TestConfidence(unittest.TestCase):
    def test_value_spans_and_unsure_values_dropped(self):
        answer = '{"age": 45, "note": "a,b}", "match": [{"x": 1}, {"x": 2}], "pay": "$2,917 /month", "z": null}'
        spans = {k: answer[a:b] for k, (a, b) in mx.value_spans(answer).items()}
        self.assertEqual(spans["note"], '"a,b}"')
        self.assertEqual(spans["match"], '[{"x": 1}, {"x": 2}]')
        self.assertEqual(spans["pay"], '"$2,917 /month"')
        probs = [[answer.index("45") + 2, 0.9], [answer.index("2,917") + 5, 0.3]]
        out = mx.drop_unsure(mx.parse_answer(answer), answer, probs, 0.5)
        self.assertEqual(out["age"], 45)
        self.assertIsNone(out["pay"])
        self.assertEqual(mx.drop_unsure(mx.parse_answer(answer), answer, probs, 0.2)["pay"], "$2,917 /month")


class TestAttribution(unittest.TestCase):
    def test_who_a_sentence_names(self):
        self.assertEqual(mx.sentence_subjects("I have $324k in a 401(k).", True), frozenset({0}))
        self.assertEqual(mx.sentence_subjects("My wife's 401k has $314k.", True), frozenset({1}))
        self.assertEqual(mx.sentence_subjects("She puts in 8%.", True), frozenset({1}))
        self.assertIsNone(mx.sentence_subjects("We have $11k in checking.", True))
        self.assertEqual(mx.sentence_subjects("I make 85k and my husband makes 60k.", True), frozenset({0, 1}))
        self.assertEqual(mx.sentence_subjects("Adult 2 is 61.", False), frozenset({1}))
        self.assertIsNone(mx.sentence_subjects("She retired at 60.", False))

    def test_a_number_only_the_other_adult_has_is_dropped(self):
        text = "I'm 59 and my wife is 64. I have around $324 thousand in a 401(k). My wife's 401k has $200k."
        answers = {
            "household": {"adults": 2},
            "adults[0]": {"age": 59, "work": "employee"},
            "adults[1]": {"age": 64, "work": "employee"},
            "adults[0].k401": {"pretax_balance": "$324 thousand"},
            "adults[1].k401": {"pretax_balance": "$324 thousand"},
        }
        on = mx.assemble(answers, text, grounding=True, start_year=_YEAR, version=2, attribution=True)
        off = mx.assemble(answers, text, grounding=True, start_year=_YEAR, version=2, attribution=False)
        self.assertEqual(on["adults"][0]["k401"], {"pretax_balance": 324000})
        self.assertNotIn("k401", on["adults"][1])
        self.assertEqual(off["adults"][1]["k401"], {"pretax_balance": 324000})


class TestVersionTwoAssembly(unittest.TestCase):
    TEXT = (
        "I'm 45 and single, and I live in Texas. My salary is $2,500 a month. I plan to retire in 20 years. "
        "I have an IRA too. I have 2 kids, ages 7 and 3; the oldest costs $200 a month."
    )

    def answers(self, **extra):
        base = {
            "household": {"state": "TX", "adults": 1, "no_debts": None, "children_count": 2},
            "adults[0]": {
                "age": 45,
                "work": "employee",
                "pay_annual": "$2,500 a month",
                "retirement_age": "in 20 years",
            },
            "children[0]": {"age": 7, "annual_cost": "$200 a month"},
            "children[1]": {"age": 3},
            "adults[0].ira": {"balance": None, "sep_contrib_pct": None},
        }
        base.update(extra)
        return base

    def test_values_as_written_children_and_the_trusted_gate(self):
        out = mx.assemble(self.answers(), self.TEXT, grounding=True, start_year=_YEAR, version=2, trust_gate=True)
        form_from_dict(out)
        adult = out["adults"][0]
        self.assertEqual(adult["pay_annual"], 30000)
        self.assertEqual(adult["retirement_age"], 65)
        self.assertEqual(adult["ira"], {})
        self.assertEqual(out["children"], [{"age": 7, "annual_cost": 2400}, {"age": 3}])
        untrusted = mx.assemble(self.answers(), self.TEXT, grounding=True, start_year=_YEAR, version=2)
        self.assertNotIn("ira", untrusted["adults"][0])

    def test_a_count_pads_the_children_and_a_written_zero_means_none(self):
        answers = self.answers(**{"children[1]": None})
        out = mx.assemble(answers, self.TEXT, grounding=True, start_year=_YEAR, version=2)
        self.assertEqual(out["children"], [{"age": 7, "annual_cost": 2400}, {}])
        text = "I'm 45 and single. We have no kids."
        none = {"household": {"adults": 1, "children_count": 0}, "adults[0]": {"age": 45}}
        self.assertEqual(mx.assemble(none, text, grounding=True, start_year=_YEAR, version=2)["children"], [])
        unsaid = mx.assemble(none, "I'm 45 and single.", grounding=True, start_year=_YEAR, version=2)
        self.assertNotIn("children", unsaid)

    def test_grounding_in_version_two(self):
        answers = self.answers(**{"adults[0]": {"age": 45, "pay_annual": "$3,000 a month", "bonus_pct": 0}})
        out = mx.assemble(answers, self.TEXT, grounding=True, start_year=_YEAR, version=2)
        self.assertNotIn("pay_annual", out["adults"][0])
        self.assertNotIn("bonus_pct", out["adults"][0])
        text = "I'm 45. Everything I invest is in stocks. I have an HSA with zero in it."
        answers = {
            "adults[0]": {"age": 45},
            "allocation": {"equity_pct": 100},
            "adults[0].hsa": {"balance": 0},
        }
        out = mx.assemble(answers, text, grounding=True, start_year=_YEAR, version=2)
        self.assertEqual(out["allocation"], {"equity_pct": 100})
        self.assertEqual(out["adults"][0]["hsa"], {"balance": 0})
        self.assertNotIn("allocation", mx.assemble(answers, "I'm 45.", grounding=True, start_year=_YEAR, version=2))
        steps = {"adults[0]": {"age": 45}, "spending": {"living_annual": "$30k a year", "later_steps": []}}
        level = "I'm 45. We spend $30k a year. No later cutbacks in spending are expected."
        out = mx.assemble(steps, level, grounding=True, start_year=_YEAR, version=2)
        self.assertEqual(out["spending"]["later_steps"], [])
        out = mx.assemble(steps, "I'm 45. We spend $30k a year.", grounding=True, start_year=_YEAR, version=2)
        self.assertNotIn("later_steps", out["spending"])


@pytest.mark.slow
class TestLocalModel(unittest.TestCase):
    """Tests that load a real model (``torch`` and ``transformers`` are imported here only, never at
    collection): slow, and skipped when the model is not cached."""

    def setUp(self):
        try:
            cached = mx.is_cached(_SMALL)
        except ImportError:
            cached = False
        if not cached:
            self.skipTest(f"{_SMALL} is not in the local Hugging Face cache")

    def test_loading_offline_opens_no_socket(self):
        with network_disabled() as guard:
            local = mx.LocalModel(_SMALL, device="cpu").load()
            p = local.yes_probability(local.encode("Is the sky blue? Answer yes or no.\n"), [local.encode("Answer:")])
        self.assertEqual(guard.attempts, [])
        self.assertEqual(len(p), 1)
        self.assertTrue(0.0 <= p[0] <= 1.0)

    def test_the_extractor_runs_offline_and_its_output_validates(self):
        case = evaluation_cases("validation", 0, 1)[0]
        began = time.perf_counter()
        with network_disabled() as guard:
            extractor = mx.ModelExtractor(mx.LocalModel(_SMALL, device="cpu"))
            out = extractor(case.text)
            again = extractor.variant(grounding=True)(case.text)
        self.assertEqual(guard.attempts, [])
        self.assertEqual(out, again)
        form_from_dict(out)
        score = score_case(case.description.expected, out, case.description.missing)
        self.assertEqual(score.status, "ok")
        self.assertLess(time.perf_counter() - began, 600)
        for path in score.invented + score.correct:
            self.assertFalse(is_detail(path), generic_path(path))


if __name__ == "__main__":
    unittest.main()
