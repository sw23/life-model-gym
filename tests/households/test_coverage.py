# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The coverage report: marginal and pairwise counts, gaps, impossible and reserved cells."""

import contextlib
import io
import json
import unittest
from itertools import combinations

from life_model_gym.households import FACETS, SamplerConfig, coverage_report, sample_households
from life_model_gym.households.coverage import format_report, main
from life_model_gym.households.facets import pair_possible
from life_model_gym.households.sampler import household_seed, sample_facets


class TestCoverageReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [sample_facets(household_seed(0, i)) for i in range(400)]
        cls.report = coverage_report(cls.rows, min_count=3)

    def test_marginals_count_every_value(self):
        marginals = self.report["marginals"]
        self.assertEqual(set(marginals), set(FACETS))
        for name, values in FACETS.items():
            self.assertEqual(list(marginals[name]), list(values))
            self.assertEqual(sum(marginals[name].values()), 400)

    def test_pairs_cover_every_pair_of_facets(self):
        pairs = self.report["pairs"]
        self.assertEqual(len(pairs), len(list(combinations(FACETS, 2))))
        table = pairs["life_stage|state"]
        self.assertEqual(len(table), len(FACETS["life_stage"]) * len(FACETS["state"]))
        self.assertEqual(sum(table.values()), 400)

    def test_impossible_cells_are_not_gaps(self):
        impossible = {(tuple(c["facets"]), tuple(c["values"])) for c in self.report["impossible"]}
        self.assertIn((("life_stage", "income_type"), ("retired", "stock_comp")), impossible)
        for cell in self.report["impossible"]:
            self.assertEqual(cell["count"], 0)
            self.assertFalse(pair_possible(cell["facets"][0], cell["values"][0], cell["facets"][1], cell["values"][1]))
        gaps = {(tuple(c["facets"]), tuple(c["values"])) for c in self.report["gaps"]}
        self.assertFalse(gaps & impossible)

    def test_reserved_cells_are_not_gaps_in_training(self):
        reserved = {(tuple(c["facets"]), tuple(c["values"])) for c in self.report["reserved"]}
        self.assertIn((("life_stage", "event"), ("pre_retirement", "job_loss")), reserved)
        unreserved = coverage_report(self.rows, min_count=3, exclude_held_out=False)
        gaps = {(tuple(c["facets"]), tuple(c["values"])) for c in unreserved["gaps"]}
        self.assertIn((("life_stage", "event"), ("pre_retirement", "job_loss")), gaps)

    def test_gaps_are_the_possible_cells_below_the_minimum(self):
        summary = self.report["summary"]
        self.assertEqual(summary["cells_below_min"], len(self.report["gaps"]))
        for cell in self.report["gaps"]:
            self.assertLess(cell["count"], 3)
        counts = [c["count"] for c in self.report["gaps"]]
        self.assertEqual(counts, sorted(counts))
        self.assertEqual(
            summary["possible_cells"] + summary["impossible_cells"] + summary["reserved_cells"],
            sum(len(table) for table in self.report["pairs"].values()),
        )

    def test_the_report_is_json_and_accepts_households(self):
        json.dumps(self.report)
        households = sample_households(5, 0)
        report = coverage_report(households)
        self.assertEqual(report["n"], 5)
        self.assertEqual(report["distinct_combinations"], 5)
        self.assertEqual(
            report["marginals"]["state"][households[0].facets["state"]],
            sum(h.facets["state"] == households[0].facets["state"] for h in households),
        )

    def test_an_empty_set_is_all_gaps(self):
        report = coverage_report([])
        self.assertEqual(report["summary"]["filled_cells"], 0)
        self.assertEqual(report["summary"]["cells_below_min"], report["summary"]["possible_cells"])

    def test_format_and_command_line(self):
        self.assertIn("Marginal counts", format_report(self.report))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main(["--n", "60", "--seed", "1"]), 0)
        self.assertIn("Households: 60", out.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["--n", "20", "--seed", "1", "--json", "--split", "heldout"])
        self.assertEqual(json.loads(out.getvalue())["n"], 20)

    def test_facets_only_sampling_matches_full_households(self):
        config = SamplerConfig(split="any")
        for h in sample_households(5, 9, config, split="any"):
            self.assertEqual(sample_facets(h.seed, config), h.facets)


if __name__ == "__main__":
    unittest.main()
