# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the dataset generator: splits, profile policy, sharding, resume, failures and the datasheet.

The fast tests replace the search with :func:`stub_search`, which returns a well-formed
:class:`~life_model_gym.oracle.search.SearchResult` built from the household's real efficiency candidates and a hash of the
spec, without simulating anything. Tests that run the real search are marked ``slow``.
"""

import hashlib
import io
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from life_model_gym.actions.spec_tools import spec_digest
from life_model_gym.actions.steps import EFFICIENCY_FAMILIES, applicable_steps
from life_model_gym.guards import PrivateSourceError, assert_seed_reproducible, network_disabled
from life_model_gym.households import FACETS, is_held_out
from life_model_gym.households.holdout import HELD_OUT_ECONOMY
from life_model_gym.households.splits import (
    DATASET_PROFILES,
    SPLIT_BUCKETS,
    SPLITS,
    draw_household,
    profiles_for,
    split_household_seeds,
    split_of_seed,
)
from life_model_gym.oracle import generate
from life_model_gym.oracle.generate import (
    HouseholdTask,
    RunConfig,
    RunMismatchError,
    build_datasheet,
    household_records,
    main,
    run_dataset,
    verify_dataset,
)
from life_model_gym.oracle.records import (
    RecordError,
    dump_record,
    household_trial_root,
    label_usability,
    load_record,
    read_records,
    record_key,
    trial_seeding,
)
from life_model_gym.oracle.search import (
    Attempt,
    CandidateScore,
    Evidence,
    Headroom,
    LevelCheck,
    LeverResult,
    Outcomes,
    PlanStep,
    ProfileGain,
    ProfileResult,
    Remedies,
    RemedyOption,
    SearchBudget,
    SearchResult,
    shortfall_status,
)
from life_model_gym.reward.objective import Reference, get_profile

_ROOT = Path(__file__).resolve().parents[2]

#: A small budget for the real-search tests: a household takes well under a minute.
TINY = SearchBudget(
    max_trials=120,
    profile_allowance=60,
    screen_start=2,
    screen_max=4,
    confirm_trials=2,
    evaluation_trials=4,
    max_steps=1,
    max_attempts=2,
    screen_pilot=0,
)


# --------------------------------------------------------------------------------------------------
# The stub search
# --------------------------------------------------------------------------------------------------


def _rng(spec, *parts) -> random.Random:
    text = json.dumps(spec, sort_keys=True) + "|" + "|".join(str(p) for p in parts)
    return random.Random(hashlib.sha256(text.encode()).hexdigest())


def _evidence(rng: random.Random, trials: int, positive: bool) -> Evidence:
    mean = round(rng.uniform(0.05, 0.5) if positive else rng.uniform(-0.2, 0.1), 4)
    half = round(rng.uniform(0.01, 0.04) if positive else rng.uniform(0.2, 0.4), 4)
    return Evidence(
        mean=mean, low=round(mean - half, 4), high=round(mean + half, 4), level=0.95, trials=trials, paired=True
    )


def _outcomes(rng: random.Random) -> Outcomes:
    p50 = round(rng.uniform(1e5, 2e6), 2)
    return Outcomes(
        trials=8,
        shortfall_share=round(rng.random() / 4, 4),
        terminal_p10=round(p50 / 3, 2),
        terminal_p50=p50,
        terminal_p90=round(p50 * 2, 2),
        consumption_ratio=1.0,
    )


def _ladder(rng, lever: str, target: str, profile, complete: bool, base: str, violations: int = 0) -> LeverResult:
    values = (5.0, 10.0, 20.0) if lever == "spending" else (-1.0, -2.0)
    reach = rng.randrange(len(values) + 1)
    tried = []
    for index, value in enumerate(values[: reach + 1]):
        k = 0 if index < reach else 20
        tried.append(LevelCheck(value, (f"spend:hh:{int(value)}@now",), base, shortfall_status(k, 64, profile)))
    # Cut short before any level held, a ladder has no value: not evaluated, never zero.
    value = values[reach - 1] if reach else (0.0 if complete else None)
    return LeverResult(
        lever=lever,
        target=target,
        unit="pct" if lever == "spending" else "years",
        planned_age=None,
        tried=tuple(tried),
        value=value,
        complete=complete,
        order=values,
        violations=violations,
    )


def stub_search(spec, *, profiles, root_seed=0, budget=None, workers=1, scenario="stochastic", **_):
    """A deterministic stand-in for :func:`~life_model_gym.oracle.search.search_household` (no simulation)."""
    budget = budget or SearchBudget.for_profiles(len(profiles))
    chosen = [get_profile(p) for p in profiles]
    steps = [s.token() for s in applicable_steps(spec, EFFICIENCY_FAMILIES)][:6]
    rng = _rng(spec, root_seed, ",".join(profiles))
    screening_budget = rng.random() < 0.1
    out_profiles = {}
    stopped: dict[str, dict[str, bool]] = {}
    gains: dict[str, dict[str, ProfileGain]] = {s: {} for s in steps}
    for profile in chosen:
        prng = _rng(spec, root_seed, profile.name)
        kind = prng.choices(["clear", "equivalent", "no_viable", "at_risk"], [6, 2, 1, 2])[0]
        accepted = []
        attempts = []
        for i, step in enumerate(steps):
            if screening_budget and i == len(steps) - 1:
                gains[step][profile.name] = ProfileGain("not_scored", None)
            elif kind == "clear" and i < 2:
                evidence = _evidence(prng, 8, True)
                gains[step][profile.name] = ProfileGain("screened_in", evidence)
                accepted.append(PlanStep(step, 2026, 1, _evidence(prng, 24, True)))
                attempts.append(Attempt(step, step, "accepted", accepted[-1].evidence))
            elif kind == "equivalent" and i == 0:
                gains[step][profile.name] = ProfileGain("not_proven", _evidence(prng, 32, False))
            else:
                gains[step][profile.name] = ProfileGain("ruled_out", Evidence(-0.5, -0.9, -0.1, 0.95, 8, True))
        plan_stopped = kind == "clear" and prng.random() < 0.2
        if plan_stopped:
            attempts.append(Attempt(steps[-1] if steps else "base", "base", "budget"))
        # Violations come from their own stream so that the rest of the stub's draws do not depend on them.
        vrng = _rng(spec, root_seed, profile.name, "violations")
        violations = [vrng.randrange(1, 4) if vrng.random() < 0.2 else 0 for _ in range(2)]
        token = "+".join(s.step for s in accepted) or "base"
        before = shortfall_status(prng.randrange(0, 4), 64, profile)
        headroom = remedies = None
        if kind in ("no_viable", "at_risk"):
            after = shortfall_status(40 if kind == "no_viable" else 12, 64, profile)
            status = shortfall_status(40 if kind == "no_viable" else 0, 64, profile)
            option = RemedyOption("spending", "hh", "pct", -10.0, ("spend:hh:-10@now",), token, status, None)
            sufficient = kind == "at_risk"
            remedies = Remedies(
                levers=(),
                options=(option,) if sufficient else (),
                sufficient=sufficient,
                chosen=option if sufficient else None,
                best=option,
                status=status,
                complete=prng.random() < 0.8,
            )
        else:
            after = shortfall_status(prng.randrange(0, 2), 64, profile)
            spending = _ladder(prng, "spending", "hh", profile, prng.random() < 0.85, token, violations[0])
            retirement = _ladder(prng, "retirement", "alex", profile, True, token, violations[1])
            left_out = budget.headroom == "spending"
            headroom = Headroom(
                trials=64,
                resolution=0.0457,
                spending=spending,
                retirement=() if left_out else (retirement,),
                not_evaluated=("retirement:alex",) if left_out else (),
            )
        stopped[profile.name] = {
            "plan": plan_stopped,
            "status": False,
            "remedies": remedies is not None and not remedies.complete,
            "headroom": headroom is not None
            and not all(
                r.complete for r in ([headroom.spending] if headroom.spending else []) + list(headroom.retirement)
            ),
        }
        ranked = sorted(accepted, key=lambda s: -s.evidence.mean)
        out_profiles[profile.name] = ProfileResult(
            profile=profile,
            basis="equivalent" if kind == "at_risk" else kind,
            plan=tuple(accepted),
            next_step=ranked[0].step if ranked and kind != "no_viable" else None,
            future_steps=tuple(s.step for s in ranked[1:]) if kind != "no_viable" else (),
            outcomes=_outcomes(prng),
            shortfall_share=after.shortfall_share,
            attempts=tuple(attempts),
            status_before=before,
            status_after=after,
            headroom=headroom,
            remedies=remedies,
        )
    candidates = tuple(
        CandidateScore(
            step=s,
            family=s.split(":", 1)[0],
            trials=0 if any(g.status == "not_scored" for g in gains[s].values()) else 8,
            paired=True,
            outcomes=_outcomes(rng),
            gains=gains[s],
        )
        for s in steps
    )
    use_profiles = {p.name: {"plan": 40, "status": 32, "remedies": 0, "headroom": 64} for p in chosen}
    trials = 96 + 8 * len(steps) + sum(sum(v.values()) for v in use_profiles.values())
    return SearchResult(
        household={"name": "stub", "spec_digest": "0" * 20, "candidates": len(steps)},
        root_seed=int(root_seed),
        scenario=scenario,
        budget=budget,
        reference=Reference(consumption=50000.0, year=2027, trials=32),
        baseline=_outcomes(rng),
        candidates=candidates,
        profiles=out_profiles,
        trials=trials,
        budget_exhausted=screening_budget or any(any(v.values()) for v in stopped.values()),
        budget_stopped={"screening": screening_budget, "profiles": stopped},
        budget_use={
            "reference": 96,
            "screening": budget.max_trials if screening_budget else 8 * len(steps),
            "profiles": use_profiles,
            "total": trials,
        },
        wall_seconds=1.5,
        cpu_seconds=1.4,
        workers=workers,
    )


def flaky_search(spec, **kwargs):
    """:func:`stub_search`, except that about one household in four raises."""
    if _rng(spec, "flaky").random() < 0.25:
        raise ArithmeticError("a deliberate failure for this household")
    return stub_search(spec, **kwargs)


def slow_stub_search(spec, **kwargs):
    """:func:`stub_search` that takes a moment, so a run can be killed partway."""
    time.sleep(0.4)
    return stub_search(spec, **kwargs)


class _Interrupt(BaseException):
    """Stands in for the process being killed (not an ``Exception``, so it is not recorded as a failure)."""


_CALLS = {"n": 0, "limit": None}


def interrupting_search(spec, **kwargs):
    """:func:`stub_search` that raises :class:`_Interrupt` on the call after ``_CALLS['limit']`` calls."""
    _CALLS["n"] += 1
    if _CALLS["limit"] is not None and _CALLS["n"] > _CALLS["limit"]:
        raise _Interrupt
    return stub_search(spec, **kwargs)


def _config(n: int = 6, split: str = "train", policy: str = "one", root: int = 3, trial_seed: int = 0) -> RunConfig:
    return RunConfig(
        split=split, root_seed=root, households=n, profile_policy=policy, budget_name="default", trial_seed=trial_seed
    )


def as_version_2(record: dict) -> dict:
    """A record as the version-2 dataset tool wrote it: no ``search.run_trial_seed``, and the run's one trial seed
    as every household's ``trial_root_seed`` (the rest of the record is the same layout)."""
    old = json.loads(json.dumps(record))
    old["record_version"] = 2
    old["search"]["trial_root_seed"] = old["search"].pop("run_trial_seed")
    return old


def _roots(path: Path) -> dict[int, int]:
    """Each household's trial root seed in a dataset file, by household seed."""
    return {r.data["household"]["seed"]: r.data["search"]["trial_root_seed"] for r in read_records(path)}


# --------------------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------------------


class _TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gym-generate-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def run_stub(self, config, name="data", search=stub_search, **kwargs):
        out = self.tmp / name
        return run_dataset(config, out, name=config.split, search=search, budget=kwargs.pop("budget", None), **kwargs)

    def dataset_bytes(self, name="data", split="train") -> bytes:
        return (self.tmp / name / f"{split}.jsonl").read_bytes()


class TestSplits(unittest.TestCase):
    def test_buckets_cover_0_to_999_without_overlap(self):
        covered = sorted(b for low, high in SPLIT_BUCKETS.values() for b in range(low, high))
        self.assertEqual(covered, list(range(1000)))
        self.assertEqual(set(SPLIT_BUCKETS), set(SPLITS))

    def test_splits_never_share_a_household_seed(self):
        seen = {}
        for root in (0, 1, 2):
            for split in SPLITS:
                for seed in split_household_seeds(split, root, 40):
                    self.assertEqual(split_of_seed(seed), split)
                    self.assertIn(seen.setdefault(seed, split), (split,))

    def test_first_households_do_not_depend_on_the_count(self):
        self.assertEqual(split_household_seeds("validation", 5, 30)[:10], split_household_seeds("validation", 5, 10))

    def test_a_seed_is_refused_outside_its_split(self):
        seed = split_household_seeds("train", 0, 1)[0]
        with self.assertRaisesRegex(ValueError, "belongs to the 'train' split"):
            draw_household("test", seed)

    def test_households_of_each_split(self):
        for split in ("train", "validation", "test"):
            for seed in split_household_seeds(split, 1, 4):
                household = draw_household(split, seed)
                self.assertFalse(is_held_out(household.facets))
                self.assertEqual(household.economy, "training")
        for seed in split_household_seeds("heldout_combo", 1, 4):
            household = draw_household("heldout_combo", seed)
            self.assertTrue(is_held_out(household.facets))
        for seed in split_household_seeds("heldout_economy", 1, 3):
            household = draw_household("heldout_economy", seed)
            self.assertFalse(is_held_out(household.facets))
            self.assertEqual(household.economy, "held_out")
            self.assertNotIn("scenario", household.spec["meta"])
            self.assertEqual(household.spec["economy"]["inflation_pct"], HELD_OUT_ECONOMY["inflation_pct"])


class TestProfilePolicy(unittest.TestCase):
    def test_one_profile_from_the_seed(self):
        seeds = split_household_seeds("train", 0, 400)
        chosen = [profiles_for(seed) for seed in seeds]
        self.assertTrue(all(len(c) == 1 and c[0] in DATASET_PROFILES for c in chosen))
        self.assertEqual(chosen, [profiles_for(seed) for seed in seeds])
        counts = {p: sum(1 for c in chosen if c[0] == p) for p in DATASET_PROFILES}
        for profile, count in counts.items():  # uniform: 100 each expected, 4 standard deviations either side
            self.assertTrue(65 <= count <= 135, (profile, count))

    def test_all_profiles(self):
        self.assertEqual(profiles_for(12345, "all"), DATASET_PROFILES)
        with self.assertRaises(ValueError):
            profiles_for(1, "some")


class TestHouseholdRecords(unittest.TestCase):
    def task(self, seed, profiles=None, split="train"):
        return HouseholdTask(
            split, seed, profiles or profiles_for(seed), 0, SearchBudget.for_profiles(4).to_dict(), "x"
        )

    def test_records_are_a_function_of_the_seed(self):
        seeds = split_household_seeds("train", 0, 2)
        assert_seed_reproducible(
            lambda seed: "\n".join(household_records(self.task(seed), stub_search)), seeds[0], other_seed=seeds[1]
        )

    def test_all_profiles_give_four_records_in_order(self):
        seed = split_household_seeds("test", 0, 1)[0]
        lines = household_records(self.task(seed, DATASET_PROFILES, "test"), stub_search)
        names = [json.loads(line)["profile"]["name"] for line in lines]
        self.assertEqual(names, list(DATASET_PROFILES))
        for line in lines:
            record = load_record(line)
            self.assertEqual(record.data["search"]["profiles"], list(DATASET_PROFILES))
            self.assertNotIn("cpu_seconds", line)
            self.assertNotIn("wall_seconds", line)

    def test_held_out_economy_records(self):
        seed = split_household_seeds("heldout_economy", 0, 1)[0]
        record = load_record(household_records(self.task(seed, split="heldout_economy"), stub_search)[0])
        self.assertEqual(record.data["household"]["economy"], "held_out")


class TestRun(_TempDir):
    def test_writes_sorted_records_datasheet_and_manifest(self):
        summary = self.run_stub(_config(6))
        records = read_records(summary.dataset)
        self.assertEqual(len(records), 6)
        self.assertEqual([r.key for r in records], sorted(r.key for r in records))
        self.assertEqual(summary.households, 6)
        for suffix in (".datasheet.json", ".datasheet.txt"):
            self.assertTrue((self.tmp / "data" / f"train{suffix}").exists())
        manifest = json.loads((self.tmp / "data" / ".work-train" / "manifest.json").read_text())
        self.assertEqual(sorted(int(s) for s in manifest["completed"]), sorted(split_household_seeds("train", 3, 6)))
        self.assertFalse(list((self.tmp / "data").rglob("*.tmp")))

    def test_bytes_do_not_depend_on_workers_shards_or_resumes(self):
        config = _config(7, policy="all")
        self.run_stub(config, name="a", shard_size=100)
        reference = self.dataset_bytes("a")
        self.run_stub(config, name="b", shard_size=1, workers=2)
        self.assertEqual(self.dataset_bytes("b"), reference)
        # Interrupted twice, then finished with a different shard size.
        for limit in (2, 3):
            _CALLS.update(n=0, limit=limit)
            with self.assertRaises(_Interrupt):
                self.run_stub(config, name="c", search=interrupting_search, shard_size=2, flush_seconds=0)
        _CALLS.update(n=0, limit=None)
        summary = self.run_stub(config, name="c", search=interrupting_search, shard_size=3)
        self.assertEqual(self.dataset_bytes("c"), reference)
        self.assertEqual(summary.skipped, 5)
        self.assertEqual(_CALLS["n"], 2)

    def test_resume_skips_done_households_and_grows(self):
        self.run_stub(_config(3), shard_size=1)
        _CALLS.update(n=0, limit=None)
        summary = self.run_stub(_config(5), search=interrupting_search)
        self.assertEqual((summary.skipped, summary.computed, _CALLS["n"]), (3, 2, 2))
        smaller = self.run_stub(_config(2), search=interrupting_search)
        self.assertEqual(smaller.records, 2)
        self.assertEqual(_CALLS["n"], 2)

    def test_stray_temporary_files_are_removed(self):
        self.run_stub(_config(2))
        shards = self.tmp / "data" / ".work-train" / "shards"
        (shards / ".shard-000009.jsonl.1234.tmp").write_text('{"seed": 1, "outc')
        summary = self.run_stub(_config(2))
        self.assertEqual(summary.computed, 0)
        self.assertFalse(list(shards.glob("*.tmp")))

    def test_changed_parameters_are_refused(self):
        self.run_stub(_config(2))
        with self.assertRaisesRegex(RunMismatchError, "profile_policy"):
            self.run_stub(_config(2, policy="all"))
        with self.assertRaisesRegex(RunMismatchError, "versions"):
            original = generate.versions
            generate.versions = lambda: {**original(), "generator": -1}
            try:
                self.run_stub(_config(2))
            finally:
                generate.versions = original

    def test_failures_are_recorded_and_the_run_carries_on(self):
        summary = self.run_stub(_config(12), search=flaky_search)
        failures = [json.loads(line) for line in (self.tmp / "data" / "train.failures.jsonl").read_text().splitlines()]
        self.assertGreater(len(failures), 0)
        self.assertEqual(summary.failed, len(failures))
        self.assertEqual(summary.records + summary.failed, 12)
        self.assertEqual({f["error_type"] for f in failures}, {"ArithmeticError"})
        self.assertTrue(all(f["error"] == "a deliberate failure for this household" for f in failures))
        self.assertTrue(all("/" not in f["where"] for f in failures))
        self.assertFalse(summary.ok)  # above 2%
        self.assertEqual(summary.datasheet["failures"]["count"], len(failures))
        # Failures count as done; retry_failures searches them again.
        again = self.run_stub(_config(12), search=flaky_search)
        self.assertEqual(again.computed, 0)
        retried = self.run_stub(_config(12), search=flaky_search, retry_failures=True)
        self.assertEqual(retried.computed, len(failures))

    def test_private_paths_are_refused(self):
        private = self.tmp / "my-models"
        private.mkdir()
        with self.assertRaises(PrivateSourceError):
            run_dataset(_config(1), private / "out", search=stub_search)
        with self.assertRaises(PrivateSourceError):
            run_dataset(_config(1), self.tmp / "out", work_dir=private / "work", search=stub_search)
        with self.assertRaises(PrivateSourceError):
            verify_dataset(private / "train.jsonl")
        self.assertEqual(list(private.iterdir()), [])
        with redirect_stderr(io.StringIO()) as err:
            code = main(["run", "--split", "train", "--root-seed", "0", "--households", "1", "--out", str(private)])
        self.assertEqual(code, 2)
        self.assertIn("private directory", err.getvalue())

    def test_the_command_takes_no_spec(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["run", "--split", "train", "--root-seed", "0", "--households", "1", "--out", "x", "--spec", "h.yaml"])

    def test_network_stays_off_during_a_run(self):
        def calling_search(spec, **kwargs):
            import socket

            socket.getaddrinfo("example.com", 443)
            return stub_search(spec, **kwargs)

        summary = run_dataset(_config(1), self.tmp / "net", search=calling_search)
        self.assertEqual(summary.failed, 1)
        failure = json.loads((self.tmp / "net" / "train.failures.jsonl").read_text())
        self.assertEqual(failure["error_type"], "NetworkDisabledError")

    def test_verify_compares_regenerated_records(self):
        summary = self.run_stub(_config(4, policy="all"))
        results = verify_dataset(summary.dataset, k=3, search=stub_search)
        self.assertEqual([r.outcome for r in results], ["same"] * 3)
        lines = summary.dataset.read_text().splitlines()
        record = json.loads(lines[1])
        record["result"]["shortfall_share"] = 0.123456
        lines[1] = json.dumps(record, sort_keys=True, separators=(",", ":"))
        summary.dataset.write_text("\n".join(lines) + "\n")
        results = verify_dataset(summary.dataset, k=len(lines), search=stub_search)
        self.assertEqual(sum(r.outcome == "differs" for r in results), 1)
        self.assertIn("first difference", next(r.detail for r in results if r.outcome == "differs"))

    def test_verify_reports_stale_versions(self):
        summary = self.run_stub(_config(1))
        original = generate.versions
        generate.versions = lambda: {**original(), "generator": original()["generator"] + 1}
        try:
            results = verify_dataset(summary.dataset, k=1, search=stub_search)
        finally:
            generate.versions = original
        self.assertEqual(results[0].outcome, "stale")
        self.assertIn("regenerate", results[0].detail)

    def test_verify_reports_a_changed_household_without_searching(self):
        summary = self.run_stub(_config(1))
        record = json.loads(summary.dataset.read_text())
        record["household"]["spec"]["meta"]["name"] = "Another synthetic household"
        record["household"]["spec_digest"] = spec_digest(record["household"]["spec"])
        summary.dataset.write_text(json.dumps(record) + "\n")

        def no_search(spec, **kwargs):
            raise AssertionError("the search must not run when the household itself differs")

        results = verify_dataset(summary.dataset, k=1, search=no_search)
        self.assertEqual(results[0].outcome, "differs")
        self.assertIn("different household", results[0].detail)


class TestTrialSeeds(_TempDir):
    """Each household is searched on economies of its own: a root derived from the run's trial seed and its seed."""

    def test_the_root_is_a_stable_hash_of_the_two_seeds(self):
        # Pinned: the derivation is SHA-256 of the two seeds, never Python's hash() or a global random state.
        self.assertEqual(household_trial_root(0, 12345), 7375072030609145107)
        self.assertEqual(household_trial_root(1, 12345), 6396595788344743430)
        self.assertEqual(household_trial_root(0, 12346), 3130403103209674802)
        seeds = split_household_seeds("train", 0, 500)
        roots = [household_trial_root(0, seed) for seed in seeds]
        self.assertEqual(len(set(roots)), len(seeds))
        self.assertTrue(all(0 <= root < 2**63 for root in roots))

    def test_two_households_of_a_run_get_different_roots(self):
        for trial_seed in (0, 5):
            summary = self.run_stub(_config(6, trial_seed=trial_seed), name=f"t{trial_seed}")
            records = read_records(summary.dataset)
            roots = _roots(summary.dataset)
            self.assertEqual(len(set(roots.values())), 6)
            for record in records:
                search, seed = record.data["search"], record.data["household"]["seed"]
                self.assertEqual(search["run_trial_seed"], trial_seed)
                self.assertEqual(search["trial_root_seed"], household_trial_root(trial_seed, seed))
                self.assertNotEqual(search["trial_root_seed"], trial_seed)
            self.assertEqual(summary.datasheet["run"]["trial_seed"], trial_seed)
        self.assertFalse(set(_roots(self.tmp / "t0" / "train.jsonl").values()) & set(roots.values()))

    def test_the_search_runs_with_the_households_root(self):
        seen: dict[str, int] = {}

        def recording_search(spec, **kwargs):
            seen[spec_digest(spec)] = kwargs["root_seed"]
            return stub_search(spec, **kwargs)

        summary = self.run_stub(_config(4, trial_seed=2), search=recording_search)
        for record in read_records(summary.dataset):
            household = record.data["household"]
            self.assertEqual(seen[household["spec_digest"]], household_trial_root(2, household["seed"]))

    def test_a_household_keeps_its_root_across_runs_workers_and_resumes(self):
        config = _config(6)
        reference = _roots(self.run_stub(config, name="a").dataset)
        self.assertEqual(_roots(self.run_stub(config, name="b", workers=2, shard_size=1).dataset), reference)
        _CALLS.update(n=0, limit=3)
        with self.assertRaises(_Interrupt):
            self.run_stub(config, name="c", search=interrupting_search, shard_size=1, flush_seconds=0)
        _CALLS.update(n=0, limit=None)
        resumed = self.run_stub(config, name="c", search=interrupting_search)
        self.assertEqual(resumed.skipped, 3)
        self.assertEqual(_roots(resumed.dataset), reference)
        # Another run, its own work directory, the same parameters: the same roots.
        self.assertEqual(_roots(self.run_stub(config, name="d").dataset), reference)

    def test_the_root_does_not_depend_on_the_number_of_households(self):
        small = _roots(self.run_stub(_config(2), name="small").dataset)
        large = _roots(self.run_stub(_config(9), name="large").dataset)
        self.assertEqual(len(small), 2)
        self.assertEqual({seed: large[seed] for seed in small}, small)

    def test_a_record_whose_seeds_disagree_is_refused(self):
        record = json.loads(self.run_stub(_config(1)).dataset.read_text())
        record["search"]["run_trial_seed"] = 1
        with self.assertRaisesRegex(RecordError, "household's own root"):
            load_record(json.dumps(record))
        del record["search"]["run_trial_seed"]
        with self.assertRaisesRegex(RecordError, "run_trial_seed"):
            load_record(json.dumps(record))

    def test_a_search_on_another_root_does_not_become_a_record(self):
        def shared_root_search(spec, **kwargs):
            return stub_search(spec, **{**kwargs, "root_seed": 0})

        seed = split_household_seeds("train", 0, 1)[0]
        task = HouseholdTask("train", seed, profiles_for(seed), 0, SearchBudget.for_profiles(1).to_dict(), "x")
        with self.assertRaisesRegex(RecordError, "own trial root"):
            household_records(task, shared_root_search)

    def test_the_datasheet_states_the_seeding(self):
        summary = self.run_stub(_config(3))
        self.assertEqual(summary.datasheet["trial_seeding"]["rule"], "per_household")
        text = (self.tmp / "data" / "train.datasheet.txt").read_text()
        self.assertIn("Trial seeds: per-household", text)
        records = [json.loads(line) for line in summary.dataset.read_text().splitlines()]
        old = build_datasheet([as_version_2(r) for r in records], [], {}, _config(3), requested=3, done=3)
        self.assertEqual(old["trial_seeding"]["rule"], "shared")
        self.assertIn(
            "Trial seeds: shared (every household's trial root seed is the run's", generate.datasheet_text(old)
        )
        # A datasheet written before the field existed belongs to a version-2 file.
        written_before = {k: v for k, v in old.items() if k != "trial_seeding"}
        self.assertIn("Trial seeds: shared (every household's", generate.datasheet_text(written_before))
        mixed = build_datasheet(records[:1] + [as_version_2(records[1])], [], {}, _config(3), requested=3, done=3)
        self.assertEqual(mixed["trial_seeding"]["rule"], "mixed")


class TestVersion2Files(_TempDir):
    """Files of record version 2 (one trial seed shared by every household) still load everywhere."""

    def old_file(self, n=3) -> Path:
        summary = self.run_stub(_config(n), name="new")
        path = self.tmp / "old" / "train.jsonl"
        path.parent.mkdir()
        lines = [dump_record(as_version_2(json.loads(line))) for line in summary.dataset.read_text().splitlines()]
        path.write_text("".join(line + "\n" for line in lines))
        return path

    def test_a_version_2_record_still_loads(self):
        path = self.old_file()
        records = read_records(path)
        self.assertEqual(len(records), 3)
        for record in records:
            self.assertEqual(record.data["record_version"], 2)
            self.assertEqual(trial_seeding(record), "shared")
            self.assertEqual(record.data["search"]["trial_root_seed"], 0)
            self.assertNotIn("run_trial_seed", record.data["search"])
            self.assertEqual(dump_record(record), dump_record(load_record(dump_record(record))))
            self.assertEqual(set(label_usability(record)), set(label_usability(load_record(dump_record(record)))))
        with_new_field = json.loads(path.read_text().splitlines()[0])
        with_new_field["search"]["run_trial_seed"] = 0
        with self.assertRaisesRegex(RecordError, "version 2 record has no search.run_trial_seed"):
            load_record(json.dumps(with_new_field))

    def test_verify_says_an_old_file_predates_per_household_seeds(self):
        path = self.old_file()

        def no_search(spec, **kwargs):
            raise AssertionError("a version-2 record cannot be regenerated, so the search must not run")

        results = verify_dataset(path, k=2, search=no_search)
        self.assertEqual([r.outcome for r in results], ["stale", "stale"])
        for result in results:
            self.assertIn("predates per-household trial seeds", result.detail)
            self.assertIn("cannot regenerate", result.detail)
            self.assertNotIn("first difference", result.detail)
        with self.assertRaisesRegex(RecordError, "predates per-household trial seeds"):
            generate.regenerate_record(read_records(path)[0], no_search)
        with redirect_stdout(io.StringIO()) as stdout:
            code = main(["verify", str(path), "-k", "1"])
        self.assertEqual(code, 1)
        self.assertIn("predates per-household trial seeds", stdout.getvalue())


class TestKill(_TempDir):
    def test_a_killed_run_resumes_to_the_same_bytes(self):
        """SIGKILL a real run partway; no line is half written and the resumed dataset matches a clean run."""
        out, work = self.tmp / "killed", self.tmp / "killed-work"
        script = (
            "import sys; sys.path[:0] = [{src!r}, {root!r}]\n"
            "from life_model_gym.oracle.generate import run_dataset, RunConfig\n"
            "from tests.oracle.test_generate import slow_stub_search\n"
            "run_dataset(RunConfig('train', 3, 8, 'one', 'default'), {out!r}, work_dir={work!r},\n"
            "            search=slow_stub_search, shard_size=1)\n"
        ).format(src=str(_ROOT / "src"), root=str(_ROOT), out=str(out), work=str(work))
        process = subprocess.Popen([sys.executable, "-c", script], cwd=str(self.tmp))
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and len(list((work / "shards").glob("shard-*.jsonl"))) < 2:
                time.sleep(0.05)
            os.kill(process.pid, signal.SIGKILL)
        finally:
            process.wait()
        shards = list((work / "shards").glob("shard-*.jsonl"))
        self.assertGreaterEqual(len(shards), 2)
        self.assertFalse((out / "train.jsonl").exists())
        for shard in shards:
            for line in shard.read_text().splitlines():
                json.loads(line)
        summary = run_dataset(_config(8), out, work_dir=work, search=stub_search, workers=2)
        self.assertGreaterEqual(summary.skipped, 2)
        clean = run_dataset(_config(8), self.tmp / "clean", search=stub_search)
        self.assertEqual(summary.dataset.read_bytes(), clean.dataset.read_bytes())


class TestDatasheet(unittest.TestCase):
    def records(self, n=8, policy="all", budget=None):
        budget = budget or SearchBudget.for_profiles(4)
        out = []
        for seed in split_household_seeds("train", 0, n):
            task = HouseholdTask("train", seed, profiles_for(seed, policy), 0, budget.to_dict(), "d")
            out.extend(json.loads(line) for line in household_records(task, stub_search))
        return out

    def test_arithmetic(self):
        records = self.records()
        sheet = build_datasheet(records, [], {1: 10.0, 2: 30.0, 3: None}, _config(8, policy="all"), requested=8, done=8)
        n = len(records)
        self.assertEqual(sheet["counts"]["records"], n)
        self.assertEqual(sum(v["count"] for v in sheet["basis"].values()), n)
        self.assertAlmostEqual(sum(v["share"] for v in sheet["basis"].values()), 1.0, places=3)
        self.assertAlmostEqual(sum(sheet["status_after"].values()), 1.0, places=3)
        self.assertEqual(sum(sheet["profiles"].values()), n)
        self.assertEqual(sheet["profiles"], {p: 8 for p in sorted(DATASET_PROFILES)})
        for facet, cells in sheet["facets"].items():
            self.assertEqual(set(FACETS[facet]), set(cells))
            self.assertEqual(sum(c["records"] for c in cells.values()), n)
        clear = sum(1 for r in records if r["result"]["basis"] == "clear")
        self.assertEqual(sum(c["clear"] for c in sheet["facets"]["state"].values()), clear)
        needed = [r for r in records if r["result"]["remedies"] is not None]
        self.assertEqual(sheet["remedies"]["needed"], len(needed))
        self.assertEqual(
            sheet["remedies"]["sufficient"], sum(1 for r in needed if r["result"]["remedies"]["sufficient"])
        )
        self.assertEqual(sum(sheet["next_step_families"].values()), n)
        self.assertEqual(
            sheet["cost"]["cpu_seconds_per_household"],
            {"n": 2, "median": 20.0, "min": 10.0, "max": 30.0, "total": 40.0},
        )
        for stage, cell in sheet["budget"]["stages"].items():
            stopped = [r for r in records if r["stages"][stage] == "budget"]
            self.assertEqual(cell["budget"], len(stopped))
            self.assertEqual(sum(cell["states"].values()), n)
            self.assertEqual(cell["share_of_records"], round(len(stopped) / n, 4))
            self.assertEqual(cell["households"], len({r["household"]["seed"] for r in stopped}))
        self.assertTrue(any(cell["budget"] for cell in sheet["budget"]["stages"].values()))
        for kind, counts in sheet["labels"].items():
            self.assertEqual(sum(counts.values()), n, kind)
            self.assertEqual(sum(sheet["labels_not_evaluated"][kind].values()), counts.get("not_evaluated", 0), kind)

    def test_headroom_ladders_left_out_cut_short_and_violations(self):
        records = self.records(8, budget=SearchBudget.for_dataset(4))
        sheet = build_datasheet(records, [], {}, _config(8, policy="all"), requested=8, done=8)
        on_track = [r["result"]["headroom"] for r in records if r["result"]["headroom"] is not None]
        head = sheet["headroom"]
        # The dataset budget leaves every retirement ladder out: counted as left out, never as a value or a zero.
        self.assertEqual(head["left_out"], len(on_track))
        self.assertEqual(head["left_out_by_lever"], {"spending": 0, "retirement": len(on_track)})
        self.assertEqual(head["ladders"], 2 * len(on_track))
        self.assertEqual(head["share_left_out"], 0.5)
        self.assertEqual(head["retirement_years"], {})
        cut = [h["spending"] for h in on_track if not h["spending"]["complete"]]
        self.assertTrue(cut)
        self.assertEqual(head["cut_short"], len(cut))
        self.assertEqual(head["spending_pct"]["not_evaluated"], len(cut))
        self.assertNotIn("none", head["spending_pct"])
        self.assertEqual(sheet["budget"]["stages"]["headroom"]["states"]["left_out"], len(on_track) - len(cut))
        self.assertEqual(sheet["labels_not_evaluated"]["headroom_retirement"]["left_out"], len(on_track))
        self.assertEqual(sheet["labels_not_evaluated"]["headroom_spending"], {"budget": len(cut), "left_out": 0})

        ladders = [
            ladder
            for r in records
            for ladder in (
                ([r["result"]["headroom"]["spending"]] if r["result"]["headroom"] else [])
                + ((r["result"]["remedies"] or {}).get("levers") or [])
            )
        ]
        broken = [ladder for ladder in ladders if ladder["violations"] > 0]
        self.assertTrue(broken)
        vio = sheet["violations"]
        self.assertEqual((vio["ladders"], vio["with_violations"]), (len(ladders), len(broken)))
        self.assertEqual(vio["trials"], sum(ladder["violations"] for ladder in broken))
        text = generate.datasheet_text(sheet)
        self.assertIn(f"Ladder monotonicity violations: {len(broken)} of {len(ladders)} ladders", text)
        self.assertIn(f"left out by the budget's headroom setting {len(on_track)} (50.0%", text)

    def test_the_datasheet_view_keeps_what_the_datasheet_reads(self):
        records = self.records(4)
        views = [generate._sheet_view(r) for r in records]
        full = build_datasheet(records, [], {}, _config(4, policy="all"), requested=4, done=4)
        self.assertEqual(build_datasheet(views, [], {}, _config(4, policy="all"), requested=4, done=4), full)

    def test_gates(self):
        records = self.records(4)
        sheet = build_datasheet(records, [], {}, _config(4, policy="all"), requested=4, done=4)
        gates = {g["name"]: g for g in sheet["gates"]}
        self.assertFalse(gates["clear_per_facet_value"]["pass"])  # far fewer than 200 per value
        equivalent = sheet["basis"]["equivalent"]["share"]
        self.assertEqual(gates["equivalent_share"]["pass"], equivalent < 0.25)
        no_viable = sheet["basis"]["no_viable"]["share"]
        self.assertEqual(gates["no_viable_share"]["pass"], no_viable < 0.03)
        # Make every record clear and copy them up to 200 per facet value: the facet gate passes only for values
        # present, so a value with no household still fails.
        for r in records:
            r["result"]["basis"] = "clear"
        sheet = build_datasheet(records * 200, [], {}, _config(4), requested=4, done=4)
        gates = {g["name"]: g for g in sheet["gates"]}
        self.assertTrue(gates["equivalent_share"]["pass"])
        self.assertTrue(gates["no_viable_share"]["pass"])
        present = {(f, v) for r in records for f, v in r["household"]["facets"].items()}
        absent = sum(len(values) for values in FACETS.values()) - len(present)
        self.assertEqual(len(gates["clear_per_facet_value"]["short"]), absent)

    def test_text_summary(self):
        records = self.records(3)
        failures = [{"seed": 1, "error_type": "ValueError", "error": "x", "where": "", "split": "train"}]
        sheet = build_datasheet(records, failures, {}, _config(4, policy="all"), requested=4, done=4)
        text = generate.datasheet_text(sheet)
        self.assertIn("Gate equivalent_share", text)
        self.assertIn("Failures: 1 (25.0%): ValueError 1", text)


class TestCommand(_TempDir):
    def test_run_and_verify_commands(self):
        out = self.tmp / "cmd"
        original = generate.run_dataset

        def with_stub(*args, **kwargs):
            return original(*args, **kwargs, search=stub_search)

        generate.run_dataset = with_stub
        try:
            with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                code = main(
                    ["run", "--split", "validation", "--root-seed", "2", "--households", "3", "--out", str(out)]
                )
        finally:
            generate.run_dataset = original
        self.assertEqual(code, 0)
        self.assertIn("Gate no_viable_share", stdout.getvalue())
        records = read_records(out / "validation.jsonl")
        self.assertEqual({r.data["split"] for r in records}, {"validation"})
        self.assertEqual([r.key for r in records], sorted(record_key(r.data) for r in records))

        original_records = generate.household_records
        generate.household_records = lambda task, search=None: original_records(task, stub_search)
        try:
            with redirect_stdout(io.StringIO()) as stdout:
                code = main(["verify", str(out / "validation.jsonl"), "-k", "2"])
        finally:
            generate.household_records = original_records
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().count("same"), 2)


class TestCheckedInSample(unittest.TestCase):
    """The checked-in sample must come from the code as it is now; when it does not, regenerate it rather than
    compare bytes."""

    REGENERATE = "regenerate it with `python -m life_model_gym.oracle.generate sample --workers 4`"

    def test_sample_matches_the_code_versions(self):
        path = generate.DATA_DIR / f"{generate.SAMPLE['name']}.jsonl"
        sheet_path = generate.DATA_DIR / f"{generate.SAMPLE['name']}.datasheet.json"
        self.assertTrue(path.exists() and sheet_path.exists(), f"the sample is missing: {self.REGENERATE}")
        now = generate.versions()
        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertTrue(lines, f"the sample is empty: {self.REGENERATE}")
        for number, line in enumerate(lines, 1):
            data = json.loads(line)
            made = {
                "record": data.get("record_version"),
                "generator": data.get("household", {}).get("generator_version"),
                "result": data.get("search", {}).get("result_version"),
            }
            stale = {k: (made[k], now[k]) for k in now if made[k] != now[k]}
            self.assertFalse(stale, f"sample line {number} was made by other versions {stale}: {self.REGENERATE}")
        records = read_records(path)  # every line validates
        sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
        self.assertEqual(sheet["counts"]["records"], len(records), f"the datasheet is out of date: {self.REGENERATE}")
        self.assertEqual(
            sheet["versions"],
            {"record": [now["record"]], "generator": [now["generator"]], "result": [now["result"]]},
            f"the datasheet is out of date: {self.REGENERATE}",
        )
        self.assertEqual([r.key for r in records], sorted(r.key for r in records))


# --------------------------------------------------------------------------------------------------
# Real search
# --------------------------------------------------------------------------------------------------


@pytest.mark.slow
class TestRealSearch(_TempDir):
    def test_records_from_the_real_search_are_reproducible(self):
        seed = split_household_seeds("train", 0, 1)[0]
        task = HouseholdTask("train", seed, profiles_for(seed), 0, TINY.to_dict(), "custom")
        with network_disabled():
            lines = assert_seed_reproducible(lambda _: "\n".join(household_records(task)), seed).decode().split("\n")
        record = load_record(lines[0])
        self.assertEqual(record.data["household"]["seed"], seed)
        self.assertEqual(record.data["search"]["budget"], TINY.to_dict())

    def test_interrupted_real_run_resumes_to_identical_records(self):
        """Kill a real two-household run after its first household, resume it, and regenerate the first
        household's record from its seed: the stored and regenerated bytes agree."""
        out, work = self.tmp / "real", self.tmp / "real-work"
        budget = repr(TINY.to_dict())
        script = (
            "import sys; sys.path[:0] = [{src!r}, {root!r}]\n"
            "from life_model_gym.oracle.generate import run_dataset, RunConfig\n"
            "from life_model_gym.oracle.search import SearchBudget\n"
            "if __name__ == '__main__':\n"
            "    run_dataset(RunConfig('train', 11, 2, 'one', 'default'), {out!r}, work_dir={work!r},\n"
            "                budget=SearchBudget.from_dict({budget}), shard_size=1)\n"
        ).format(src=str(_ROOT / "src"), root=str(_ROOT), out=str(out), work=str(work), budget=budget)
        process = subprocess.Popen([sys.executable, "-c", script], cwd=str(self.tmp))
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline and not list((work / "shards").glob("shard-*.jsonl")):
                if process.poll() is not None:
                    break
                time.sleep(0.2)
            if process.poll() is None:
                os.kill(process.pid, signal.SIGKILL)
        finally:
            process.wait()
        first = list((work / "shards").glob("shard-*.jsonl"))
        self.assertEqual(len(first), 1)
        summary = run_dataset(_config(2, root=11), out, work_dir=work, budget=TINY)
        self.assertEqual((summary.skipped, summary.households), (1, 2))
        done_seed = json.loads(first[0].read_text().splitlines()[0])["seed"]
        stored = next(r for r in read_records(summary.dataset) if r.data["household"]["seed"] == done_seed)
        from life_model_gym.oracle.generate import regenerate_record

        with network_disabled():
            self.assertEqual(
                regenerate_record(stored),
                json.dumps(stored.data, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
            )
