# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The session from a description to advice: a full scripted session on a generated household through to a
built spec (the adviser stubbed), the provenance summary, private inputs, the refusals of unsafe outputs, the pattern
fallback and a clear message for an unusable adapter, saving and resuming, and the unattended warning. One slow
test runs the real adapter and the real adviser."""

import argparse
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from life_model_gym.guards import network_disabled
from life_model_gym.households.splits import draw_household
from life_model_gym.intake import adapter
from life_model_gym.intake import review as rv
from life_model_gym.intake import session as ss
from life_model_gym.intake.extractors import pattern_extractor
from life_model_gym.intake.form import flatten, form_from_dict, spec_to_form
from life_model_gym.intake_lab import finetune as ft
from life_model_gym.intake_lab.harness import evaluation_cases

_REPO = Path(__file__).resolve().parents[2]


class _Advice:
    def __init__(self, spec):
        self.spec = spec

    def to_text(self):
        return "ADVICE: on track (stub)\n"


def _case(index: int = 2):
    case = evaluation_cases("validation", 0, index + 1)[index]
    return case, spec_to_form(draw_household("validation", case.household_seed).spec)


def _session(case, truth, **kwargs):
    lines = []
    keeps = iter([""] * 200)
    options = {
        "extractor": pattern_extractor,
        "extractor_name": "pattern",
        "confirmer": rv.terminal_confirmer(read=lambda p: next(keeps), write=lines.append),
        "answerer": ss.oracle_answerer(truth),
        "read": lambda prompt: "",
        "write": lines.append,
        "adviser": _Advice,
    }
    options.update(kwargs)
    with network_disabled():
        return (*ss.run_session(case.text, **options), lines)


class TestSession(unittest.TestCase):
    def test_a_full_session_builds_the_spec_and_hands_it_to_the_adviser(self):
        case, truth = _case()
        state, result, advice, report, lines = _session(case, truth)
        self.assertEqual(state.stage, "answered")
        self.assertIsNotNone(result.spec)
        self.assertEqual(result.missing, [])
        self.assertIs(advice.spec, result.spec)
        self.assertTrue(report.rstrip().endswith("ADVICE: on track (stub)"))
        self.assertIn("Checking up to 25 values of the draft:", lines)
        self.assertEqual(state.reviewed, 25)
        self.assertGreater(state.seconds["draft"], 0)

    def test_the_provenance_summary_gives_every_value_a_source_before_the_advice(self):
        case, truth = _case()
        state, result, _, report, _ = _session(case, truth, budget=None)
        summary = report[: report.index("ADVICE")]
        flat = flatten(form_from_dict(state.form))
        for path, value in flat.items():
            if not path.endswith(("k401", "ira", "hsa")) and "structure" != ss.field_kind(path):
                self.assertIn(f"{rv.field_label(path)} = {value!r}", summary, path)
        self.assertEqual(set(state.sources.values()) - set(ss.SOURCES), set())
        self.assertNotIn(ss.UNREVIEWED.capitalize(), summary)  # everything was reviewed
        self.assertIn(ss.CONFIRMED.capitalize(), summary)
        self.assertIn(ss.ANSWERED.capitalize(), summary)
        self.assertIn(ss.DEFAULT.capitalize(), summary)
        self.assertIn("Modelling rules applied to every household", summary)
        self.assertEqual(len(state.listed_defaults), len(result.assumptions))

    def test_values_past_the_budget_are_shown_as_not_confirmed(self):
        case, truth = _case()
        state, _, _, report, _ = _session(case, truth, budget=3)
        self.assertEqual(state.reviewed, 3)
        self.assertIn(ss.UNREVIEWED.capitalize(), report)

    def test_unattended_needs_asking_for_and_warns(self):
        case, truth = _case()
        with self.assertRaises(ss.SessionError):
            _session(case, truth, budget=0)
        state, _, _, report, lines = _session(case, truth, unattended=True)
        self.assertEqual(state.reviewed, 0)
        self.assertTrue(report.startswith("WARNING: these values were not confirmed."))
        self.assertTrue(any(line.startswith("WARNING") for line in lines))

    def test_listed_defaults_can_be_answered_instead(self):
        case, truth = _case()
        state, _, _, _, _ = _session(case, truth)
        chosen = next(
            n
            for n, d in enumerate(state.listed_defaults, start=1)
            if d["kind"] == "value" and isinstance(d["value"], (int, float)) and ss.field_kind(d["field"]) == "pct"
        )
        path = state.listed_defaults[chosen - 1]["field"]
        again = ss.State.from_json(state.to_json())
        again.accepted = [p for p in again.accepted if p != path]
        replies = iter(["99", str(chosen), "", ""])
        answers = iter(["4.5"])
        lines = []

        def read(prompt):
            return next(replies) if prompt.startswith("Enter") else next(answers)

        with network_disabled():
            ss.listed_defaults_stage(again, read, lines.append)
        self.assertIn("  Please give one of the numbers, or Enter.", lines)
        self.assertEqual(flatten(form_from_dict(again.form))[path], 4.5)
        self.assertEqual(again.sources[path], ss.ANSWERED)
        self.assertNotIn(path, [d["field"] for d in again.listed_defaults])


class TestAnswers(unittest.TestCase):
    def test_answers_read_like_a_description(self):
        self.assertEqual(
            ss.read_answer("spending.living_annual", "$4,000 a month").leaves, {"spending.living_annual": 48000}
        )
        self.assertEqual(ss.read_answer("debts", "none").leaves, {"debts.count": 0})
        self.assertEqual(
            ss.read_answer("debts", "a car loan and a credit card").leaves,
            {"debts[car_loan].kind": "car_loan", "debts[credit_card].kind": "credit_card"},
        )
        self.assertEqual(ss.read_answer("children", "2").leaves, {"children.count": 2})
        self.assertEqual(
            ss.read_answer("allocation", "60/40").leaves, {"allocation.equity_pct": 60, "allocation.bond_pct": 40}
        )
        self.assertEqual(ss.read_answer("housing", "we own it").leaves, {"housing.kind": "own"})
        self.assertEqual(
            ss.read_answer("adults[0].marketplace_plan", "$700 a month").leaves,
            {"adults[0].marketplace_plan.premium_annual": 8400},
        )
        match = "adults[0].k401.match"
        self.assertEqual(ss.read_answer(match, "none").leaves, {f"{match}.count": 0})
        self.assertEqual(
            ss.read_answer(match, "50% up to 6% of pay").leaves,
            {f"{match}[0].match_pct": 50, f"{match}[0].up_to_pay_pct": 6},
        )
        self.assertIsNone(ss.read_answer(match, "yes"))
        self.assertEqual(
            ss.read_answer("adults[0].pension.survivor_pct", "none").leaves, {"adults[0].pension.survivor_pct": 0}
        )
        self.assertIsNone(ss.read_answer("adults[0].age", "old"))
        self.assertEqual(ss.read_answer("cash.savings_balance", "none").leaves, {"cash.savings_balance": 0})

    def test_the_terminal_asks_until_it_can_read_and_shows_the_listed_default(self):
        lines = []
        replies = iter(["", "old", "45"])
        ask = ss.terminal_answerer(read=lambda p: next(replies), write=lines.append)
        self.assertEqual(ask("adults[0].age", "How old are you?", None).leaves, {"adults[0].age": 45})
        self.assertIn("  An answer is needed here.", lines)
        self.assertIn("  Could not read 'old'; please answer again.", lines)
        default = ss.asked_defaults(form_from_dict({"adults": [{"age": 45, "work": "employee", "pay_annual": 50000}]}))
        path = next(p for p in default if p.endswith("bonus_pct"))
        got = ss.terminal_answerer(read=lambda p: "", write=lines.append)(path, "Bonus?", default[path])
        self.assertTrue(got.default)
        self.assertTrue(any("Enter for the listed default" in line for line in lines))


class TestCommand(unittest.TestCase):
    def args(self, description, **kw):
        parser = argparse.ArgumentParser()
        ss.add_arguments(parser)
        argv = [str(description), "--extractor", "pattern"]
        for key, value in kw.items():
            argv += [f"--{key}", str(value)]
        return parser.parse_args(argv)

    def test_a_description_and_a_saved_session_in_a_private_directory_are_read(self):
        case, truth = _case()
        with tempfile.TemporaryDirectory() as tmp:
            private = Path(tmp) / "my-models"
            private.mkdir()
            source, saved, out = private / "d.txt", private / "session.json", private / "report.txt"
            source.write_text(case.text, encoding="utf-8")
            _session(case, truth, save=lambda state: saved.write_text(state.to_json(), encoding="utf-8"))
            code = ss.run_command(
                self.args(source, resume=saved, out=out), read=lambda p: "", write=lambda line: None, adviser=_Advice
            )
            self.assertEqual(code, 0)
            self.assertIn("ADVICE: on track (stub)", out.read_text(encoding="utf-8"))
            self.assertEqual(source.read_text(encoding="utf-8"), case.text)

    def test_a_report_never_overwrites_an_input_or_the_saved_session(self):
        case, truth = _case()
        with tempfile.TemporaryDirectory() as tmp:
            source, saved = Path(tmp) / "d.txt", Path(tmp) / "session.json"
            source.write_text(case.text, encoding="utf-8")
            _session(case, truth, save=lambda state: saved.write_text(state.to_json(), encoding="utf-8"))
            before = saved.read_text(encoding="utf-8")
            for options in (
                {"out": source},
                {"save": source},
                {"resume": saved, "out": saved},
                {"save": saved, "out": saved},
            ):
                lines = []
                code = ss.run_command(self.args(source, **options), write=lines.append, adviser=_Advice)
                self.assertEqual(code, 2, options)
            self.assertEqual(source.read_text(encoding="utf-8"), case.text)
            self.assertEqual(saved.read_text(encoding="utf-8"), before)

    def test_an_unreadable_saved_session_is_an_error_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, saved = Path(tmp) / "d.txt", Path(tmp) / "session.json"
            source.write_text("I'm 45.", encoding="utf-8")
            for text in ("not json", "[]", '{"version": 1, "nope": 2}'):
                saved.write_text(text, encoding="utf-8")
                lines = []
                self.assertEqual(ss.run_command(self.args(source, resume=saved), write=lines.append), 2)
                self.assertIn("saved session", lines[-1])

    def test_the_tradeoffs_option_reaches_the_adviser(self):
        case, truth = _case()
        seen = {}

        def adviser(spec, *args, **kwargs):
            seen.update(kwargs)
            return _Advice(spec)

        with tempfile.TemporaryDirectory() as tmp:
            source, saved = Path(tmp) / "d.txt", Path(tmp) / "session.json"
            source.write_text(case.text, encoding="utf-8")
            _session(case, truth, save=lambda state: saved.write_text(state.to_json(), encoding="utf-8"))
            for flags, expected in (([], False), (["--tradeoffs"], True)):
                args = self.args(source, resume=saved)
                args.tradeoffs = "--tradeoffs" in flags
                with mock.patch("life_model_gym.baselines.adviser.advise.advise", adviser):
                    self.assertEqual(ss.run_command(args, read=lambda p: "", write=lambda line: None), 0)
                self.assertIs(seen["tradeoffs"], expected)
        parser = argparse.ArgumentParser()
        ss.add_arguments(parser)
        self.assertTrue(parser.parse_args(["d.txt", "--tradeoffs"]).tradeoffs)

    def test_unsafe_outputs_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "d.txt"
            source.write_text("I'm 45.", encoding="utf-8")
            for option in ("out", "save"):
                lines = []
                inside = _REPO / "src" / "life_model_gym" / "intake" / "report.txt"
                self.assertEqual(ss.run_command(self.args(source, **{option: inside}), write=lines.append), 2)
                self.assertIn("inside the repository and not git-ignored", lines[-1])
                self.assertFalse(inside.exists())
            self.assertEqual(ss.run_command(self.args(source, out=source), write=lines.append), 2)

    def test_save_and_resume_without_asking_twice(self):
        case, truth = _case()
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "session.json"
            calls = []
            _session(case, truth, save=lambda state: (saved.write_text(state.to_json()), calls.append(state.stage)))
            self.assertEqual(calls, ["reviewed", "answered"])
            state = ss.State.from_json(saved.read_text())

            def never(*args):
                raise AssertionError("asked again")

            _, result, _, _, _ = _session(case, truth, state=state, confirmer=never, answerer=never, read=never)
            self.assertIsNotNone(result.spec)
            other = evaluation_cases("validation", 0, 4)[3]
            with self.assertRaises(ss.SessionError):
                ss.run_session(other.text, state=ss.State.from_json(saved.read_text()), adviser=_Advice)

    def test_the_command_writes_the_report_where_allowed(self):
        case, truth = _case()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "d.txt"
            source.write_text(case.text, encoding="utf-8")
            out = Path(tmp) / "report.txt"
            replies = iter([""] * 400)
            answers = ss.oracle_answerer(truth)

            def read(prompt):
                return next(replies)

            # the questions are answered through the terminal answerer: give each the oracle's value as text
            original = ss.terminal_answerer
            ss.terminal_answerer = lambda read, write, start_year=2026: answers
            try:
                code = ss.run_command(self.args(source, out=out), read=read, write=lambda line: None, adviser=_Advice)
            finally:
                ss.terminal_answerer = original
            self.assertEqual(code, 0)
            text = out.read_text()
            self.assertIn("Where each value of the household comes from:", text)
            self.assertIn("ADVICE: on track (stub)", text)

    def test_an_unusable_adapter_names_the_pattern_fallback_and_pattern_loads_no_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = adapter.SELECTED
            adapter.SELECTED = Path(tmp) / "no-adapter"
            try:
                with self.assertRaises(ss.SessionError) as raised:
                    ss.make_extractor("model")
            finally:
                adapter.SELECTED = original
            self.assertIn("--extractor pattern", str(raised.exception))
            manifest = ft.make_manifest(ft.TrainConfig(households=1), "0" * 64, {})
            manifest["prompt_version"] = 1
            (Path(tmp) / "bad").mkdir()
            (Path(tmp) / "bad" / adapter.MANIFEST).write_text(json.dumps(manifest))
            adapter.SELECTED = Path(tmp) / "bad"
            try:
                with self.assertRaises(ss.SessionError) as raised:
                    ss.make_extractor("model")
            finally:
                adapter.SELECTED = original
            self.assertIn("--extractor pattern", str(raised.exception))
        code = (
            "import sys; from life_model_gym.intake import session as ss; "
            "from life_model_gym.intake_lab.harness import evaluation_cases; from life_model_gym.intake.form import spec_to_form; "
            "from life_model_gym.households.splits import draw_household; case = evaluation_cases('validation', 0, 3)[2]; "
            "truth = spec_to_form(draw_household('validation', case.household_seed).spec); "
            "state, result, _, _ = ss.run_session(case.text, extractor=ss.make_extractor('pattern'), "
            "extractor_name='pattern', confirmer=lambda i: ss.rv.KEEP, answerer=ss.oracle_answerer(truth), "
            "read=lambda p: '', write=lambda l: None); assert result.spec is not None; "
            "print(sorted(k for k in ('torch', 'transformers', 'peft') if k in sys.modules))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=_REPO,
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONPATH": f"{_REPO}:{_REPO / 'src'}", "PATH": ""},
        )
        self.assertEqual(result.stdout.strip(), "[]")

    def test_the_intake_command_has_advise(self):
        from life_model_gym.intake.session import main

        with self.assertRaises(SystemExit) as raised:
            main(["--help"])
        self.assertEqual(raised.exception.code, 0)


@pytest.mark.slow
class TestRealSession(unittest.TestCase):
    """The selected adapter and the real adviser (quick budget) on one generated household (slow; skipped
    without the adapter or the base model)."""

    def setUp(self):
        if not (adapter.SELECTED / adapter.MANIFEST).is_file():
            self.skipTest(f"no adapter at {adapter.SELECTED}")
        try:
            cached = ft.mx.is_cached(ft.BASE_MODEL)
        except ImportError:
            cached = False
        if not cached:
            self.skipTest(f"{ft.BASE_MODEL} is not in the local Hugging Face cache")

    def test_from_a_description_to_advice(self):
        from life_model_gym.baselines.adviser.advise import advise

        case, truth = _case()
        with network_disabled() as guard:
            _, result, advice, report = ss.run_session(
                case.text,
                extractor_name="model",
                confirmer=rv.oracle_confirmer(case.description.expected),
                answerer=ss.oracle_answerer(truth),
                read=lambda p: "",
                write=lambda line: None,
                budget=5,
                adviser=lambda spec: advise(spec, budget="quick"),
            )
        self.assertEqual(guard.attempts, [])
        self.assertIsNotNone(result.spec)
        self.assertIn(advice.evaluation.status.status, ("on_track", "at_risk", "failing"))
        self.assertIn("Where each value of the household comes from:", report)


if __name__ == "__main__":
    unittest.main()
