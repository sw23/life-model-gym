# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Training pairs: byte-reproducible from their seeds, from the train split only, with omitted facts and their
missing lists, written only where a generated dataset may go."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from life_model_gym.guards import PrivateSourceError, assert_seed_reproducible
from life_model_gym.households.splits import split_of_seed
from life_model_gym.intake.form import form_from_dict, form_to_spec
from life_model_gym.intake_lab.pairs import DEFAULT_OUT, pair_lines, pairs_bytes, write_pairs

_REPO = Path(__file__).resolve().parents[2]


class TestPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [json.loads(line) for line in pair_lines(0, 40)]

    def test_bytes_depend_on_the_seed_alone(self):
        data = assert_seed_reproducible(lambda seed: pairs_bytes(seed, 4), 0, other_seed=1)
        self.assertEqual(data.count(b"\n"), 4)
        self.assertEqual(pairs_bytes(0, 6, variants=2).count(b"\n"), 12)

    def test_the_first_households_do_not_depend_on_how_many_are_drawn(self):
        self.assertEqual(pair_lines(3, 5)[:3], pair_lines(3, 3))

    def test_every_pair_is_a_train_household_with_a_valid_target(self):
        for record in self.records:
            self.assertEqual(record["split"], "train")
            self.assertEqual(split_of_seed(record["household_seed"]), "train")
            target = form_from_dict(record["target"])
            self.assertEqual(record["missing"], [m.field for m in form_to_spec(target).missing])
            self.assertTrue(record["text"].strip())

    def test_pairs_include_omitted_facts_and_their_missing_lists(self):
        omitted = [r for r in self.records if r["omitted"]]
        self.assertGreater(len(omitted), 10)
        self.assertTrue(any(r["missing"] for r in omitted))
        self.assertTrue(any(not r["omitted"] for r in self.records))

    def test_lines_are_canonical_json(self):
        for line in pair_lines(0, 3):
            self.assertEqual(
                line, json.dumps(json.loads(line), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            )

    def test_written_file_is_the_bytes_and_private_paths_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_pairs(Path(tmp) / "out" / "pairs.jsonl", root_seed=2, households=3)
            self.assertEqual(path.read_bytes(), pairs_bytes(2, 3))
            with self.assertRaises(PrivateSourceError):
                write_pairs(Path(tmp) / "my-models" / "pairs.jsonl", households=1)
            self.assertFalse((Path(tmp) / "my-models").exists())

    def test_the_default_location_is_git_ignored(self):
        relative = DEFAULT_OUT.relative_to(_REPO)
        result = subprocess.run(["git", "check-ignore", "-q", str(relative)], cwd=_REPO, check=False)
        self.assertEqual(result.returncode, 0, f"{relative} is not ignored by git")
