# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Fine-tuning the local model extractor: the per-question examples (from train seeds only, byte-reproducible,
in the extractor's own prompt format, labels that read back to the expected form), the tokenised layout (loss on
answer tokens only), the battery pause, the manifest checks, and the held-out phrasings of the describer. A stub
tokenizer stands in for the model; nothing here imports ``torch``, ``transformers`` or ``peft``, except the slow
test, which loads a trained adapter when one is present."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import pytest

from life_model_gym.guards import PrivateSourceError, assert_seed_reproducible, network_disabled
from life_model_gym.households.splits import split_household_seeds, split_of_seed
from life_model_gym.intake import adapter
from life_model_gym.intake import model_extractor as mx
from life_model_gym.intake.form import flatten, form_from_dict, spec_to_form
from life_model_gym.intake_lab import finetune as ft
from life_model_gym.intake_lab import finetune_data as fd
from life_model_gym.intake_lab.describe import PHRASINGS, describe, description_seed
from life_model_gym.intake_lab.harness import evaluation_cases, score_case

_REPO = Path(__file__).resolve().parents[2]
_YEAR = 2026


def _records(n: int = 12) -> list[dict]:
    return [json.loads(line) for line in fd.dataset_lines(0, n)]


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = _records()

    def test_bytes_depend_on_the_seed_alone(self):
        data = assert_seed_reproducible(lambda seed: fd.dataset_bytes(seed, 3), 0, other_seed=1)
        self.assertEqual(data.count(b"\n"), 3)
        self.assertEqual(fd.sha256(data), fd.sha256(fd.dataset_bytes(0, 3)))

    def test_the_first_households_do_not_depend_on_how_many_are_drawn(self):
        self.assertEqual(fd.dataset_lines(2, 5)[:2], fd.dataset_lines(2, 2))

    def test_households_come_from_the_train_split_only(self):
        seeds = split_household_seeds("train", 0, len(self.records))
        for record, seed in zip(self.records, seeds, strict=True):
            self.assertEqual(record["split"], "train")
            self.assertEqual(record["household_seed"], seed)
            self.assertEqual(split_of_seed(record["household_seed"]), "train")
            self.assertEqual(record["prompt_version"], fd.PROMPT_VERSION)

    def test_written_file_is_the_bytes_and_private_paths_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, digest = fd.write_dataset(Path(tmp) / "d.jsonl", root_seed=1, households=2)
            self.assertEqual(path.read_bytes(), fd.dataset_bytes(1, 2))
            self.assertEqual(digest, fd.sha256(path.read_bytes()))
            with self.assertRaises(PrivateSourceError):
                fd.write_dataset(Path(tmp) / "my-models" / "d.jsonl", households=1)
            self.assertFalse((Path(tmp) / "my-models").exists())

    def test_the_default_locations_are_git_ignored(self):
        for path in (fd.default_path(0, 300), ft.CHECKPOINTS / "h300" / "adapter_model.safetensors", ft.SELECTED):
            relative = path.relative_to(_REPO)
            result = subprocess.run(["git", "check-ignore", "-q", str(relative)], cwd=_REPO, check=False)
            self.assertEqual(result.returncode, 0, f"{relative} is not ignored by git")

    def test_examples_are_the_extractors_questions_with_gates_both_ways(self):
        names = {s.name: s for s in mx.sections(fd.PROMPT_VERSION)}
        kinds = {"yes": 0, "no": 0, "json": 0, "null_json": 0}
        for record in self.records:
            flat = flatten(_expected(record))
            gated_yes = set()
            for name, kind, answer in record["examples"]:
                section = names[name]
                if kind == "gate":
                    self.assertTrue(section.gated)
                    self.assertEqual(answer == "yes", fd.section_present(section, flat), name)
                    kinds[answer] += 1
                    if answer == "yes":
                        gated_yes.add(name)
                    continue
                self.assertTrue(answer.startswith(mx.answer_start(section)), name)
                parsed = mx.parse_answer(answer)
                self.assertEqual(list(parsed), [q.name for q in section.questions])
                kinds["json"] += 1
                kinds["null_json"] += all(v is None for v in parsed.values())
            for s in names.values():
                if s.gated and fd.section_present(s, flat):
                    self.assertIn(s.name, gated_yes)
        self.assertGreater(kinds["no"], kinds["yes"] / 2)
        self.assertGreater(kinds["null_json"], len(self.records))

    def test_the_other_adults_twin_of_a_stated_section_is_always_a_no_gate(self):
        for record in self.records:
            flat = flatten(_expected(record))
            gates = {name: answer for name, kind, answer in record["examples"] if kind == "gate"}
            for s in mx.sections(fd.PROMPT_VERSION):
                twin = fd._twin(s)
                if twin and fd.section_present(s, flat) and twin not in gates:
                    self.fail(f"{twin} has no gate example though {s.name} is stated")

    def test_labels_read_back_to_the_expected_form(self):
        """Every section answered with its label, read by the extractor's own code, gives the expected form."""
        for record in self.records:
            expected = _expected(record)
            flat = flatten(expected)
            answers = {}
            for s in mx.sections(fd.PROMPT_VERSION):
                if s.gated and not fd.section_present(s, flat):
                    continue
                answer = fd.section_answer(s, flat, record["text"], start_year=_YEAR)
                answers[s.name] = mx.parse_answer(fd.answer_text(s, answer))
            out = mx.assemble(answers, record["text"], grounding=False, start_year=_YEAR, version=2, trust_gate=True)
            score = score_case(expected, out)
            self.assertEqual(score.wrong + score.missed + score.invented, [], record["household_seed"])

    def test_values_are_labelled_as_written_where_code_converts_them(self):
        text = (
            "I make $2,917 /month. Our kid costs $167 per month. I plan to retire in four years. "
            "There's 20k left on the car loan, 3 more years of payments. We plan to buy next year for 400k."
        )
        q = {q.name: q for s in mx.sections(2) for q in s.questions if s.name in ("adults[0]", "debts[car_loan]")}
        self.assertEqual(fd.label(q["pay_annual"], 35004, text, start_year=_YEAR), "$2,917 /month")
        self.assertEqual(fd.label(q["retirement_age"], 65, text, start_year=_YEAR, own_age=61), "in four years")
        self.assertEqual(fd.label(q["months_left"], 36, text, start_year=_YEAR), "3 more years")
        self.assertEqual(fd.label(q["balance"], 20000, text, start_year=_YEAR), "20k")
        year = next(
            q for s in mx.sections(2) if s.name == "plans.home_purchase" for q in s.questions if q.name == "year"
        )
        self.assertEqual(fd.label(year, 2027, text, start_year=_YEAR), "next year")
        self.assertEqual(fd.label(q["pay_annual"], 50000, text, start_year=_YEAR), 50000)
        self.assertEqual(fd.label(q["bonus_pct"], 0, text, start_year=_YEAR), 0)


def _expected(record: dict):
    from life_model_gym.households.splits import draw_household

    form = spec_to_form(draw_household("train", record["household_seed"]).spec)
    d = describe(form, record["describe_seed"], phrasing=record["phrasing"])
    assert d.text == record["text"]
    return d.expected


class _Tokenizer:
    """One token per character (ids are code points), with the chat template's markers as single tokens."""

    unk_token_id = -1
    eos_token_id = 1
    pad_token_id = 0
    special: ClassVar[dict[str, int]] = {"<|im_end|>": 2, "<|im_start|>": 3}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) + 10 for ch in text]}

    def convert_tokens_to_ids(self, token):
        return self.special.get(token, -1)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        body = "".join(f"[{m['role']}]{m['content']}[/]" for m in messages)
        return body + ("[assistant]" if add_generation_prompt else "")

    def decode(self, ids):
        return "".join(chr(i - 10) if i >= 10 else "" for i in ids)


class _StubModel(mx.LocalModel):
    def __init__(self):
        super().__init__("stub")
        self.tokenizer = _Tokenizer()

    def load(self):
        return self


class TestTokenising(unittest.TestCase):
    def test_loss_is_on_the_answer_tokens_only_and_the_layout_is_the_extractors(self):
        record = _records(1)[0]
        local = _StubModel()
        extractor = mx.ModelExtractor(local, prompt_version=2, start_year=_YEAR)
        house = ft.tokenize_record(record, local, extractor)
        before, after = local.prompt_parts(extractor.system(), extractor.prompt_prefix(record["text"]))
        self.assertEqual(house.prefix, local.encode(before))
        names = {s.name: s for s in mx.sections(2)}
        for branch, (name, kind, answer) in zip(house.branches, record["examples"], strict=True):
            section = names[name]
            if kind == "gate":
                self.assertEqual(branch.input_ids, local.encode(mx.gate_text(section) + after))
                self.assertEqual(branch.targets, local.encode(answer)[:1])
                self.assertEqual(branch.positions, [len(branch.input_ids) - 1])
                continue
            question = local.encode(mx.question_text(section) + after) + local.encode(mx.answer_start(section))
            self.assertEqual(branch.input_ids[: len(question)], question)
            # each target is the next token of the sequence, from the last question token to the answer's end
            full = branch.input_ids + [branch.targets[-1]]
            for pos, target in zip(branch.positions, branch.targets, strict=True):
                self.assertEqual(full[pos + 1], target)
            self.assertEqual(branch.positions[0], len(question) - 1)
            self.assertEqual(local.tokenizer.decode(branch.targets[:-1]), answer[len(mx.answer_start(section)) :])
            self.assertEqual(branch.targets[-1], _Tokenizer.special["<|im_end|>"])

    def test_micro_batches_stay_within_the_budget(self):
        branches = [ft.Branch(list(range(n)), [0], [0], "gate") for n in (50, 300, 120, 40, 290, 10)]
        groups = ft.micro_batches(branches, 600)
        self.assertEqual(sorted(len(b.input_ids) for g in groups for b in g), [10, 40, 50, 120, 290, 300])
        for group in groups:
            self.assertLessEqual(len(group) * max(len(b.input_ids) for b in group), max(600, len(group[0].input_ids)))


class TestPower(unittest.TestCase):
    def test_no_pause_when_charged_and_a_pause_until_over_the_resume_level(self):
        logs = []
        self.assertEqual(ft.wait_for_power(30, 50, logs.append, poll=0, read=lambda: (80, "charging")), 0.0)
        readings = iter([(25, "discharging"), (40, "charging"), (49, "charging"), (51, "charging")])
        ft.wait_for_power(30, 50, logs.append, poll=0, read=lambda: next(readings))
        self.assertEqual(len(logs), 4)
        self.assertIn("pausing", logs[0])
        self.assertEqual(ft.wait_for_power(30, 50, logs.append, poll=0, read=lambda: (None, "")), 0.0)
        sources = iter([False, False, True])
        ft.wait_for_power(30, 50, logs.append, poll=0, read=lambda: (80, "discharging"), ac=lambda: next(sources))
        self.assertIn("on battery power", logs[4])


class TestManifest(unittest.TestCase):
    def manifest(self, **changes):
        config = ft.TrainConfig(households=3)
        m = ft.make_manifest(config, "0" * 64, {"steps": 3})
        m.update(changes)
        return m

    def test_a_matching_manifest_passes_and_a_mismatched_one_is_refused(self):
        ft.verify_manifest(self.manifest())
        ft.verify_manifest(self.manifest(), prompt_version=2)
        for changes in (
            {"prompt_version": 1},
            {"prompts_sha256": "x"},
            {"form_version": 1},
            {"describe_version": 1},
            {"base_model": "another/model"},
            {"prompt_version": 9},
        ):
            with self.assertRaises(ft.AdapterMismatch, msg=str(changes)):
                ft.verify_manifest(self.manifest(**changes))
        with self.assertRaises(ft.AdapterMismatch):
            ft.verify_manifest(self.manifest(), prompt_version=1)

    def test_the_manifest_records_data_seeds_hash_and_hyperparameters(self):
        m = self.manifest()
        self.assertEqual(m["data"]["root_seed"], 0)
        self.assertEqual(m["data"]["split"], "train")
        self.assertEqual(m["data"]["households"], 3)
        self.assertEqual(len(m["data"]["sha256"]), 64)
        self.assertEqual(m["hyperparameters"]["lora_rank"], 16)
        self.assertEqual(m["prompts_sha256"], ft.prompts_sha256(2))
        self.assertNotEqual(ft.prompts_sha256(1), ft.prompts_sha256(2))

    def test_loading_refuses_before_anything_is_imported(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ft.AdapterMismatch):
                adapter.FineTunedModel(tmp)
            (Path(tmp) / ft.MANIFEST).write_text(json.dumps(self.manifest(form_version=1)))
            with self.assertRaises(ft.AdapterMismatch):
                adapter.FineTunedModel(tmp)
            (Path(tmp) / ft.MANIFEST).write_text(json.dumps(self.manifest()))
            model = adapter.FineTunedModel(tmp)
            self.assertEqual(model.prompt_version, 2)
            self.assertIsNone(model.model)
            with self.assertRaises(ft.AdapterMismatch):
                adapter.FineTunedModel(tmp, prompt_version=1)
            with self.assertRaises(PrivateSourceError):
                adapter.FineTunedModel(Path(tmp) / "my-models" / "adapter")


class TestPhrasings(unittest.TestCase):
    def test_held_out_phrasings_are_disjoint_from_common_ones_and_default_text_is_unchanged(self):
        from life_model_gym.households.splits import draw_household

        seeds = split_household_seeds("validation", 0, 8)
        default = [c.text for c in evaluation_cases("validation", 0, 8)]
        held, common = [], []
        for seed, text in zip(seeds, default, strict=True):
            form = spec_to_form(draw_household("validation", seed).spec)
            self.assertEqual(describe(form, description_seed(seed)).text, text)
            for phrasing, out in (("held_out", held), ("common", common)):
                d = describe(form, description_seed(seed), phrasing=phrasing)
                form_from_dict(json.loads(json.dumps(_dict(d.expected))))
                out.append(d.text)
        for marker in ("approximately", "/month", "/year", "workplace retirement plan"):
            self.assertFalse(any(marker in t for t in common), marker)
        self.assertTrue(any("approximately" in t or "/month" in t or "/year" in t for t in held))
        self.assertEqual(set(PHRASINGS), {"common", "held_out"})
        self.assertEqual([c.text for c in ft.phrasing_cases("validation", 0, 8, "held_out")], held)
        with self.assertRaises(ValueError):
            describe(form, 0, phrasing="other")


def _dict(form):
    from life_model_gym.intake.form import form_to_dict

    return form_to_dict(form)


class TestTargetedOmissions(unittest.TestCase):
    def test_omit_weights_leave_out_the_named_facts_more_often_and_change_nothing_by_default(self):
        from life_model_gym.households.splits import draw_household

        seeds = split_household_seeds("train", 0, 40)
        weights = {"adults[].retirement_age": 5.0}
        plain = boosted = 0
        for seed in seeds:
            form = spec_to_form(draw_household("train", seed).spec)
            base = describe(form, description_seed(seed), omit_rate=0.3)
            self.assertEqual(describe(form, description_seed(seed), omit_rate=0.3, omit_weights={}).text, base.text)
            more = describe(form, description_seed(seed), omit_rate=0.3, omit_weights=weights)
            plain += sum("retirement_age" in o for o in base.omitted)
            boosted += sum("retirement_age" in o for o in more.omitted)
            again = describe(form, description_seed(seed), omit_rate=0.3, omit_weights=weights)
            self.assertEqual(again.text, more.text)
        self.assertGreater(boosted, plain)

    def test_negatives_add_null_answers_for_twins_and_the_next_child(self):
        plain = [json.loads(line) for line in fd.dataset_lines(0, 6)]
        more = [json.loads(line) for line in fd.dataset_lines(0, 6, negatives=True)]
        names = {s.name: s for s in mx.sections(fd.PROMPT_VERSION)}
        added = 0
        for a, b in zip(plain, more, strict=True):
            self.assertEqual(a["text"], b["text"])
            extra = [e for e in b["examples"] if e not in a["examples"]]
            for name, kind, answer in extra:
                self.assertEqual(kind, "json")
                self.assertTrue(all(v is None for v in mx.parse_answer(answer).values()), name)
                self.assertTrue(names[name].gated)
            added += len(extra)
        self.assertGreater(added, 0)


class TestImports(unittest.TestCase):
    def test_importing_these_modules_does_not_import_torch_transformers_or_peft(self):
        code = (
            "import sys; import life_model_gym.intake_lab.finetune, life_model_gym.intake_lab.finetune_data, life_model_gym.intake.written, "
            "life_model_gym.intake_lab.hybrid, life_model_gym.intake.review, life_model_gym.intake_lab.end_to_end; import tests.intake_lab.test_intake_finetune; "
            "print(sorted(k for k in ('torch', 'transformers', 'peft', 'huggingface_hub') if k in sys.modules))"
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


@pytest.mark.slow
class TestTrainedAdapter(unittest.TestCase):
    """Loads the selected adapter (slow; skipped when it or the base model is absent)."""

    def setUp(self):
        if not (ft.SELECTED / ft.MANIFEST).is_file():
            self.skipTest(f"no adapter at {ft.SELECTED}")
        try:
            cached = mx.is_cached(ft.BASE_MODEL)
        except ImportError:
            cached = False
        if not cached:
            self.skipTest(f"{ft.BASE_MODEL} is not in the local Hugging Face cache")

    def test_the_adapter_runs_offline_and_its_output_validates(self):
        case = evaluation_cases("validation", 0, 1)[0]
        with network_disabled() as guard:
            extractor = ft.finetuned_extractor(ft.SELECTED)
            out = extractor(case.text)
        self.assertEqual(guard.attempts, [])
        form_from_dict(out)
        score = score_case(case.description.expected, out, case.description.missing)
        self.assertEqual(score.status, "ok")
        self.assertGreater(len(score.correct), len(score.invented))


if __name__ == "__main__":
    unittest.main()
