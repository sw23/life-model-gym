# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the training-record format: building, validation, canonical bytes and label usability."""

import copy
import json
import unittest

from life_model_gym.actions.spec_tools import spec_digest
from life_model_gym.households.splits import profiles_for, split_household_seeds
from life_model_gym.oracle.generate import HouseholdTask, household_records
from life_model_gym.oracle.records import (
    LABEL_KINDS,
    PROFILE_STAGES,
    RECORD_VERSION,
    STAGE_STATES,
    STAGES,
    RecordError,
    build_records,
    dump_record,
    household_trial_root,
    label_usability,
    load_record,
    stage_states,
)
from life_model_gym.oracle.search import SearchBudget
from tests.oracle.test_generate import stub_search


def _records(n: int = 12, policy: str = "all") -> list[dict]:
    out = []
    for seed in split_household_seeds("train", 7, n):
        task = HouseholdTask("train", seed, profiles_for(seed, policy), 0, SearchBudget.for_profiles(4).to_dict(), "d")
        out.extend(json.loads(line) for line in household_records(task, stub_search))
    return out


RECORDS = _records()


def _find(predicate) -> dict:
    return copy.deepcopy(next(r for r in RECORDS if predicate(r)))


def _restage(record: dict) -> dict:
    record["stages"] = stage_states(record["result"])
    return record


def _sync(record: dict, screening: bool | None = None) -> dict:
    """After a test edits a record's result, set the profile's ``budget_stopped`` flags as the search would have
    reported them for that result (and ``screening`` when given), then its stages."""
    result = record["result"]
    stopped = result["budget_stopped"]
    if screening is not None:
        stopped["screening"] = screening
    headroom, remedies = result["headroom"], result["remedies"]
    ladders = (
        [] if headroom is None else ([headroom["spending"]] if headroom["spending"] else []) + headroom["retirement"]
    )
    stopped["profile"].update(
        plan=any(a["result"] == "budget" for a in result["attempts"]),
        remedies=remedies is not None and not remedies["complete"],
        headroom=any(not ladder["complete"] for ladder in ladders),
    )
    result["budget_exhausted"] = result["budget_exhausted"] or stopped["screening"] or any(stopped["profile"].values())
    return _restage(record)


def _build(result: dict, spec: dict) -> list[dict]:
    """Records of ``result`` for household seed 1 of a run with trial seed 0 (the result's root set to that
    household's own trial root, as the dataset tool would have searched it)."""
    return build_records(
        {**result, "root_seed": household_trial_root(0, 1)},
        split="train",
        scenario_id="g0-x",
        household_seed=1,
        facets={},
        spec=spec,
        generator_version=0,
        economy="training",
        budget_name="d",
        run_trial_seed=0,
    )


def _stub_result(spec: dict, budget: SearchBudget | None = None) -> dict:
    """The stub search's result for ``spec`` under all four profiles, as plain data."""
    profiles = ["security_first", "balanced", "spend_more", "legacy"]
    return stub_search(spec, profiles=profiles, budget=budget or SearchBudget.for_profiles(4)).to_dict(timing=False)


#: A household whose stub result has a profile on track (headroom) and a profile that needs a remedy.
MIXED_SPEC = next(
    r["household"]["spec"]
    for r in RECORDS
    if {p["headroom"] is None for p in _stub_result(r["household"]["spec"])["profiles"].values()} == {True, False}
)


class TestFormat(unittest.TestCase):
    def test_round_trip_is_byte_identical(self):
        for record in RECORDS[:8]:
            line = dump_record(record)
            self.assertNotIn("\n", line)
            self.assertEqual(dump_record(load_record(line)), line)
            self.assertEqual(json.loads(line), record)

    def test_layout(self):
        record = RECORDS[0]
        self.assertEqual(record["record_version"], RECORD_VERSION)
        self.assertEqual(set(record), {"record_version", "split", "household", "profile", "search", "result", "stages"})
        self.assertEqual(
            set(record["household"]),
            {"scenario_id", "seed", "generator_version", "economy", "facets", "spec_digest", "spec"},
        )
        self.assertEqual(record["household"]["spec_digest"], spec_digest(record["household"]["spec"]))
        self.assertEqual(set(record["stages"]), set(STAGES))
        for key in ("basis", "status_before", "status_after", "plan", "plan_token", "next_step", "future_steps"):
            self.assertIn(key, record["result"])
        for key in ("remedies", "headroom", "candidates", "budget_use", "reference", "baseline"):
            self.assertIn(key, record["result"])
        line = dump_record(record)
        for word in ("wall_seconds", "cpu_seconds", "workers", "hostname", "/Users/", "/home/"):
            self.assertNotIn(word, line)

    def test_typed_views(self):
        record = load_record(dump_record(RECORDS[0]))
        self.assertEqual(record.profile().name, RECORDS[0]["profile"]["name"])
        self.assertEqual(record.profile_result().basis, RECORDS[0]["result"]["basis"])
        self.assertEqual(len(record.candidate_scores()), len(RECORDS[0]["result"]["candidates"]))
        self.assertEqual(record.budget(), SearchBudget.for_profiles(4))
        self.assertEqual(record.key, ("train", RECORDS[0]["household"]["seed"], RECORDS[0]["profile"]["name"]))

    def test_one_record_per_profile_with_its_own_gains(self):
        seed = split_household_seeds("train", 7, 1)[0]
        names = [r["profile"]["name"] for r in RECORDS if r["household"]["seed"] == seed]
        self.assertEqual(len(names), 4)
        for record in RECORDS:
            for candidate in record["result"]["candidates"]:
                self.assertEqual(list(candidate["gains"]), [record["profile"]["name"]])


class TestValidation(unittest.TestCase):
    def assertRefused(self, record, message):
        with self.assertRaisesRegex(RecordError, message):
            load_record(json.dumps(record))

    def test_unknown_version_is_refused_with_a_clear_message(self):
        record = copy.deepcopy(RECORDS[0])
        record["record_version"] = RECORD_VERSION + 1
        self.assertRefused(record, r"unknown record_version .*regenerate")
        del record["record_version"]
        self.assertRefused(record, "unknown record_version None")

    def test_missing_fields(self):
        for path in (("split",), ("household", "spec"), ("search", "budget"), ("result", "basis"), ("stages",)):
            record = copy.deepcopy(RECORDS[0])
            parent = record
            for key in path[:-1]:
                parent = parent[key]
            del parent[path[-1]]
            self.assertRefused(record, "missing|stages")

    def test_inconsistent_records(self):
        record = copy.deepcopy(RECORDS[0])
        record["household"]["spec"]["meta"]["name"] = "Changed"
        self.assertRefused(record, "spec_digest")

        record = copy.deepcopy(RECORDS[0])
        record["split"] = "heldout_economy"
        self.assertRefused(record, "economy")

        record = copy.deepcopy(RECORDS[0])
        record["split"] = "somewhere"
        self.assertRefused(record, "split must be")

        record = copy.deepcopy(RECORDS[0])
        record["stages"]["plan"] = "budget" if record["stages"]["plan"] == "complete" else "complete"
        self.assertRefused(record, "stages do not agree")

        record = copy.deepcopy(RECORDS[0])
        record["result"]["basis"] = "maybe"
        self.assertRefused(record, "basis")

        record = copy.deepcopy(RECORDS[0])
        record["search"]["profiles"] = ["someone_else"]
        self.assertRefused(record, "search.profiles")

        record = copy.deepcopy(RECORDS[0])
        candidate = record["result"]["candidates"][0]
        candidate["gains"]["other"] = candidate["gains"][record["profile"]["name"]]
        self.assertRefused(record, "gains")

        record = copy.deepcopy(RECORDS[0])
        record["household"]["seed"] = "12"
        self.assertRefused(record, "household.seed must be an integer")

    def test_not_a_record(self):
        with self.assertRaisesRegex(RecordError, "not a JSON line"):
            load_record('{"record_version": 1,')
        with self.assertRaisesRegex(RecordError, "must be a JSON object"):
            load_record("[1, 2]")

    def test_nan_is_refused(self):
        record = copy.deepcopy(RECORDS[0])
        record["result"]["shortfall_share"] = float("nan")
        with self.assertRaises(RecordError):
            dump_record(record)

    def test_a_result_made_with_test_hooks_is_refused(self):
        spec = RECORDS[0]["household"]["spec"]
        result = stub_search(spec, profiles=["balanced"], budget=SearchBudget.for_profiles(1)).to_dict(timing=False)
        result["hooks"] = True
        with self.assertRaisesRegex(RecordError, "test hooks"):
            _build(result, {})

    def test_a_result_without_budget_stopped_is_refused(self):
        spec = RECORDS[0]["household"]["spec"]
        result = _stub_result(spec)
        self.assertEqual(len(_build(result, spec)), 4)
        old = copy.deepcopy(result)
        del old["budget_stopped"]  # a result saved before the search reported it loads it as {}
        for stale in (old, {**result, "budget_stopped": {}}):
            with self.assertRaisesRegex(RecordError, r"which stages the budget stopped.*regenerate"):
                _build(stale, spec)
        partial = copy.deepcopy(result)
        del partial["budget_stopped"]["profiles"]["legacy"]
        with self.assertRaisesRegex(RecordError, "which stages the budget stopped"):
            _build(partial, spec)

    def test_budget_stopped_must_agree_with_the_result(self):
        record = _find(lambda r: r["stages"]["plan"] == "complete")
        record["result"]["budget_stopped"]["profile"]["plan"] = True
        record["result"]["budget_exhausted"] = True
        self.assertRefused(record, "plan disagrees with the attempts")

        record = _find(lambda r: r["result"]["headroom"] is not None)
        record["result"]["budget_stopped"]["profile"]["headroom"] = record["stages"]["headroom"] != "budget"
        record["result"]["budget_exhausted"] = True
        self.assertRefused(record, "headroom disagrees")

        record = _find(lambda r: r["result"]["remedies"] is not None)
        record["result"]["budget_stopped"]["profile"]["remedies"] = record["stages"]["remedies"] != "budget"
        record["result"]["budget_exhausted"] = True
        self.assertRefused(record, "remedies disagrees")

        record = _find(lambda r: r["result"]["headroom"] is None)
        record["result"]["budget_stopped"]["profile"]["headroom"] = True
        record["result"]["budget_exhausted"] = True
        self.assertRefused(record, "headroom disagrees")

        record = _find(lambda r: not r["result"]["budget_exhausted"])
        record["result"]["budget_stopped"]["screening"] = True
        self.assertRefused(record, "budget_exhausted is false")

        record = copy.deepcopy(RECORDS[0])
        record["result"]["budget_stopped"]["profile"]["status"] = 0
        self.assertRefused(record, "true or false flag")

        record = copy.deepcopy(RECORDS[0])
        del record["result"]["budget_stopped"]["profile"]["status"]
        self.assertRefused(record, "budget_stopped.profile is missing status")

        record = copy.deepcopy(RECORDS[0])
        del record["result"]["budget_stopped"]
        self.assertRefused(record, "missing budget_stopped")

    def test_a_finished_headroom_ladder_without_a_value_is_refused(self):
        record = _find(
            lambda r: r["result"]["headroom"] is not None and r["result"]["headroom"]["spending"]["complete"]
        )
        record["result"]["headroom"]["spending"]["value"] = None
        self.assertRefused(record, "None means not evaluated, never zero")

    def test_a_malformed_left_out_list_is_refused(self):
        record = _find(lambda r: r["result"]["headroom"] is not None)
        record["result"]["headroom"]["not_evaluated"] = ["spending"]
        _restage(record)
        self.assertRefused(record, "left out and also holds it")
        record["result"]["headroom"]["not_evaluated"] = ["somewhere"]
        _restage(record)
        self.assertRefused(record, "not_evaluated names")


class TestStages(unittest.TestCase):
    def test_every_stage_stopped_by_the_budget(self):
        """A result in which the budget stopped every stage: the stages say ``budget`` and no label that comes from
        a stopped stage is usable."""
        result = _stub_result(MIXED_SPEC)
        result["budget_exhausted"] = True
        result["budget_stopped"]["screening"] = True
        for name, profile in result["profiles"].items():
            profile["attempts"].append({"step": "x", "plan": "base", "result": "budget", "evidence": None})
            if profile["remedies"] is not None:
                profile["remedies"]["complete"] = False
            else:
                spending = profile["headroom"]["spending"]
                spending.update(complete=False, value=None)  # cut short before any level settled it
            result["budget_stopped"]["profiles"][name] = {stage: True for stage in PROFILE_STAGES}
            result["budget_stopped"]["profiles"][name]["remedies"] = profile["remedies"] is not None
            result["budget_stopped"]["profiles"][name]["headroom"] = profile["headroom"] is not None
        records = _build(result, MIXED_SPEC)
        self.assertEqual(len(records), 4)
        for record in records:
            on_track = record["result"]["headroom"] is not None
            self.assertEqual(
                record["stages"],
                {
                    "screening": "budget",
                    "plan": "budget",
                    "status": "budget",
                    "remedies": "not_applicable" if on_track else "budget",
                    "headroom": "budget" if on_track else "not_applicable",
                },
            )
            loaded = load_record(dump_record(record))
            self.assertEqual(loaded.data["stages"], record["stages"])
            usability = label_usability(loaded)
            stopped = ["status_before", "status_after", "plan"] + (["headroom_spending"] if on_track else ["remedy"])
            for kind in stopped:
                self.assertEqual((usability[kind].state, usability[kind].cause), ("not_evaluated", "budget"), kind)
            if on_track:
                self.assertIsNone(record["result"]["headroom"]["spending"]["value"])  # unknown, not zero
                self.assertEqual(usability["remedy"].state, "not_applicable")
                self.assertEqual(usability["headroom_retirement"].state, "usable")
            else:
                self.assertEqual(usability["headroom_spending"].state, "not_applicable")

    def test_nothing_stopped(self):
        result = _stub_result(MIXED_SPEC)
        for name, profile in result["profiles"].items():
            profile["attempts"] = [a for a in profile["attempts"] if a["result"] != "budget"]
            if profile["remedies"] is not None:
                profile["remedies"]["complete"] = True
            else:
                profile["headroom"]["spending"].update(complete=True, value=5.0)
            result["budget_stopped"]["profiles"][name] = {stage: False for stage in PROFILE_STAGES}
        result["budget_stopped"]["screening"] = False
        for record in _build(result, MIXED_SPEC):
            on_track = record["result"]["headroom"] is not None
            self.assertEqual(
                record["stages"],
                {
                    "screening": "complete",
                    "plan": "complete",
                    "status": "complete",
                    "remedies": "not_applicable" if on_track else "complete",
                    "headroom": "complete" if on_track else "not_applicable",
                },
            )

    def test_screening_state_is_what_the_search_reported(self):
        """An unscored candidate no longer makes screening count as stopped: the search says whether it was."""
        record = _find(lambda r: r["stages"]["screening"] == "complete" and r["result"]["candidates"])
        gain = next(iter(record["result"]["candidates"][0]["gains"].values()))
        gain.update(status="not_scored", evidence=None)
        self.assertEqual(stage_states(record["result"])["screening"], "complete")
        self.assertEqual(_sync(record, screening=True)["stages"]["screening"], "budget")
        load_record(dump_record(record))

    def test_ladders_left_out_by_the_budget_setting_are_not_a_stop(self):
        spec = next(r["household"]["spec"] for r in RECORDS if r["result"]["headroom"] is not None)
        result = _stub_result(spec, SearchBudget.for_dataset(4))
        records = [r for r in _build(result, spec) if r["result"]["headroom"] is not None]
        self.assertTrue(records)
        for record in records:
            headroom = record["result"]["headroom"]
            self.assertEqual((headroom["retirement"], headroom["not_evaluated"]), ([], ["retirement:alex"]))
            self.assertFalse(
                record["result"]["budget_stopped"]["profile"]["headroom"] and headroom["spending"]["complete"]
            )
            expected = "left_out" if headroom["spending"]["complete"] else "budget"
            self.assertEqual(record["stages"]["headroom"], expected)
            usability = label_usability(record)["headroom_retirement"]
            self.assertEqual((usability.state, usability.cause), ("not_evaluated", "left_out"))

        # A budget that measures no headroom: every ladder left out, none stopped.
        record = copy.deepcopy(records[0])
        record["result"]["headroom"].update(spending=None, not_evaluated=["spending", "retirement:alex"])
        _sync(record)
        self.assertEqual(record["stages"]["headroom"], "left_out")
        self.assertFalse(record["result"]["budget_stopped"]["profile"]["headroom"])
        usability = label_usability(load_record(dump_record(record)))
        for kind in ("headroom_spending", "headroom_retirement"):
            self.assertEqual((usability[kind].state, usability[kind].cause), ("not_evaluated", "left_out"), kind)

    def test_states_are_known(self):
        for record in RECORDS:
            self.assertTrue(set(record["stages"].values()) <= set(STAGE_STATES))


class TestUsability(unittest.TestCase):
    def use(self, record) -> dict:
        return {kind: u.state for kind, u in label_usability(_sync(record)).items()}

    def clean(self, predicate) -> dict:
        record = _find(lambda r: predicate(r) and r["stages"]["screening"] == r["stages"]["plan"] == "complete")
        return record

    def test_every_kind_is_answered(self):
        for record in RECORDS:
            usability = label_usability(record)
            self.assertEqual(set(usability), set(LABEL_KINDS))
            self.assertTrue(all(u.state in ("usable", "not_evaluated", "not_applicable") for u in usability.values()))
            self.assertTrue(all(u.reason for u in usability.values()))
            for u in usability.values():
                self.assertEqual(u.cause is not None, u.state == "not_evaluated")

    def test_clear_and_equivalent_plans_are_labels(self):
        self.assertEqual(self.use(self.clean(lambda r: r["result"]["basis"] == "clear"))["plan"], "usable")
        record = self.clean(lambda r: r["result"]["basis"] == "equivalent")
        usability = label_usability(record)["plan"]
        self.assertTrue(usability.usable)
        self.assertIn("no step has evidence", usability.reason)

    def test_a_stage_the_budget_stopped_is_not_evaluated(self):
        record = self.clean(lambda r: r["result"]["basis"] == "equivalent")
        _sync(record, screening=True)
        usability = label_usability(load_record(dump_record(record)))["plan"]
        self.assertEqual((usability.state, usability.cause), ("not_evaluated", "budget"))

        record = self.clean(lambda r: r["result"]["basis"] == "clear")
        record["result"]["attempts"].append({"step": "x", "plan": "base", "result": "budget", "evidence": None})
        self.assertEqual(self.use(record)["plan"], "not_evaluated")
        load_record(dump_record(record))

    def test_no_viable(self):
        record = _find(lambda r: r["result"]["basis"] == "no_viable")
        record["result"]["remedies"]["complete"] = True
        self.assertEqual(self.use(record)["plan"], "usable")
        self.assertEqual(self.use(record)["remedy"], "usable")
        record["result"]["remedies"]["complete"] = False
        self.assertEqual(self.use(record)["plan"], "not_evaluated")
        self.assertEqual(self.use(record)["remedy"], "not_evaluated")
        load_record(dump_record(record))

    def test_headroom(self):
        record = _find(lambda r: r["result"]["headroom"] is not None)
        record["result"]["headroom"]["spending"].update(complete=True, value=0.0)
        uses = self.use(record)
        # 0 is a measured answer (the first level is already outside tolerance), not a missing one.
        self.assertEqual((uses["headroom_spending"], uses["remedy"]), ("usable", "not_applicable"))
        record["result"]["headroom"]["spending"].update(complete=False, value=None)
        self.assertEqual(self.use(record)["headroom_spending"], "not_evaluated")
        self.assertEqual(label_usability(record)["headroom_spending"].cause, "budget")
        record["result"]["headroom"]["retirement"] = []
        record["result"]["headroom"]["not_evaluated"] = ["retirement:alex"]
        self.assertEqual(self.use(record)["headroom_retirement"], "not_evaluated")
        self.assertEqual(label_usability(record)["headroom_retirement"].cause, "left_out")
        record["result"]["headroom"]["not_evaluated"] = []
        self.assertEqual(self.use(record)["headroom_retirement"], "not_applicable")
        load_record(dump_record(record))

        record = _find(lambda r: r["result"]["headroom"] is None)
        uses = self.use(record)
        self.assertEqual((uses["headroom_spending"], uses["headroom_retirement"]), ("not_applicable",) * 2)


if __name__ == "__main__":
    unittest.main()
