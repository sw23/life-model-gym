# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Dataset records: one generated household's search result under one preference profile, as one JSON line.

A record holds everything needed to read the result and to regenerate it from seeds: the household (its seed,
split, facets, full spec and a digest of the spec, the generator version), the profile and its parameters, how the
search ran (trial root seed, budget, the profiles searched together, the result version) and the search's answer
for that profile. It never holds timing, CPU time, worker counts, host names, paths, user names or dates, so a
record is a function of its seeds and the code alone and is byte-reproducible.

Trial seeds. Every household of a dataset is searched on simulated economies of its own: its trial root seed is
:func:`household_trial_root` of the run's trial seed and the household seed (a SHA-256 hash), so two households
of a run share no economy but by chance, and a household's root depends on nothing else (not on the run's size,
worker count or resumes). A record keeps both seeds (``search.run_trial_seed`` and ``search.trial_root_seed``) and
is refused on load when they do not agree.

Layout (``RECORD_VERSION`` 3; every key is always present)::

    record_version   int      RECORD_VERSION
    split            str      one of SPLITS
    household        object
        scenario_id        str      from life_model_gym.households
        seed               int      the household seed
        generator_version  int      life_model_gym.households.GENERATOR_VERSION when it was drawn
        economy            str      "training", or "held_out" (spec run under the held-out economy)
        facets             object   facet name -> value
        spec_digest        str      "sha256:" + hex digest of the canonical JSON of ``spec``
        spec               object   the household spec exactly as searched
    profile          object
        name               str
        params             object   PreferenceProfile.to_dict() as used
    search           object
        result_version     int      life_model_gym.oracle.search.RESULT_VERSION of the result
        vocabulary         str      the step vocabulary, only when it is not ``base``
        add_ons, limits             only when the search tried add-on steps or was given limits
        run_trial_seed     int      the dataset run's trial seed (``--trial-seed``)
        trial_root_seed    int      root seed of this household's trial seeds, the ``root_seed`` the search ran with:
                                    household_trial_root(run_trial_seed, household.seed)
        budget_name        str      the named budget ("custom" for a budget given as an object)
        budget             object   SearchBudget.to_dict() as used
        profiles           [str]    the profiles searched together, in order (they share the household's budget)
        scenario           str|null economy scenario of the trials
        household          object   the search's own household summary (name, spec digest, candidate count)
    result           object   ProfileResult.to_dict() for this profile without "profile" (basis, status_before,
                              status_after, plan with per-step evidence, plan_token, next_step, future_steps,
                              attempts, outcomes, shortfall_share, headroom, remedies), plus:
        candidates         [object] every candidate's CandidateScore.to_dict() with ``gains`` cut to this profile
        reference          object   the household's reference consumption
        baseline           object   outcomes of the household as written
        trials             int      trials the household's search simulated (all profiles)
        budget_exhausted   bool     whether the household's search hit its budget anywhere
        budget_use         object   {"reference", "screening", "profile": {plan, status, remedies, headroom},
                                    "total"}: trials per stage (reference, screening and total are shared by
                                    the profiles searched together)
        budget_stopped     object   {"screening": bool, "profile": {plan, status, remedies, headroom: bool}}: as
                                    the search reported it (``SearchResult.budget_stopped``), whether the budget
                                    stopped each stage before it finished (screening is shared by the profiles
                                    searched together; a stage that did not run is false)
    stages           object   per stage ("screening", "plan", "status", "remedies", "headroom"): "complete",
                              "budget" (the budget stopped it, so it was not fully evaluated), "left_out" (the
                              budget's headroom setting left out a headroom ladder; the ladders walked finished)
                              or "not_applicable"; read from ``result.budget_stopped`` and checked on load

A headroom ladder's ``value`` of None means the budget stopped it before any level settled it: not evaluated,
never zero (0 means the first level is already outside the tolerance). A ladder the budget's ``headroom`` setting
left out is not in the result at all; it is named in ``headroom.not_evaluated``. Each ladder carries
``violations``, the trials that broke the monotonicity the ladder walk relies on.

:func:`dump_record` writes the canonical line (sorted keys, no spaces, UTF-8, no NaN); :func:`load_record` parses
and validates one, refusing an unknown ``record_version`` with a message that says what to do.
:func:`label_usability` says, per output kind, whether the record holds a measured answer.

A record whose ``search.result_version`` is not :data:`life_model_gym.oracle.search.RESULT_VERSION` was made by another engine or
objective: its numbers are not this code's for the same seeds (``python -m life_model_gym.oracle.generate verify`` reports it as
stale).

Older versions still read (:data:`READABLE_RECORD_VERSIONS`): version 2 is version 3 without
``search.run_trial_seed``. Its dataset tool searched every household of a run with the run's one trial seed as
``trial_root_seed`` (all households on the same simulated economies), so each record is still a valid search result
of its household, but statistics and models across its households see correlated economies. :func:`trial_seeding`
says which rule a record was made under. The code no longer writes version 2 and cannot regenerate one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from life_model_gym.actions.spec_tools import canonical_json, spec_digest
from life_model_gym.households.splits import SPLITS

__all__ = [
    "ECONOMIES",
    "LABEL_KINDS",
    "NOT_EVALUATED_CAUSES",
    "PROFILE_STAGES",
    "READABLE_RECORD_VERSIONS",
    "RECORD_VERSION",
    "STAGES",
    "STAGE_STATES",
    "Record",
    "RecordError",
    "Usability",
    "build_records",
    "dump_record",
    "household_trial_root",
    "label_usability",
    "load_record",
    "read_records",
    "record_key",
    "stage_states",
    "trial_seeding",
]

#: Version of the record layout. Bumped whenever a field is added, removed or changes meaning.
RECORD_VERSION = 3

#: Record versions :func:`load_record` reads (see the module docstring); only :data:`RECORD_VERSION` is written.
READABLE_RECORD_VERSIONS = (2, 3)

#: The first record version whose households each have their own trial root seed.
PER_HOUSEHOLD_SEEDS_VERSION = 3


#: What economy a household's spec carries.
ECONOMIES = ("training", "held_out")

#: The search stages a record reports on.
STAGES = ("screening", "plan", "status", "remedies", "headroom")
#: What a stage can be (see :func:`stage_states`).
STAGE_STATES = ("complete", "budget", "left_out", "not_applicable")

#: Output kinds a record can hold.
LABEL_KINDS = ("status_before", "status_after", "plan", "remedy", "headroom_spending", "headroom_retirement")

_TIMING_KEYS = ("wall_seconds", "cpu_seconds", "workers")


class RecordError(ValueError):
    """A record that does not parse, has an unknown version, or is inconsistent."""


def household_trial_root(run_trial_seed: int, household_seed: int) -> int:
    """The trial root seed of one household of a dataset run: the first 8 bytes of the SHA-256 of
    ``life-model-dataset:trial-root:<run trial seed>:<household seed>``, as a non-negative 63-bit integer. A
    function of the two seeds alone, so a household keeps its root whatever else the run holds; two households
    (or two run seeds) share one only by chance."""
    text = f"life-model-dataset:trial-root:{int(run_trial_seed)}:{int(household_seed)}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 1


def trial_seeding(record: Record | Mapping[str, Any]) -> str:
    """How a record's trial root seed was chosen: ``per_household`` (:func:`household_trial_root`, version 3 on) or
    ``shared`` (version 2: the run's one trial seed for every household)."""
    data = record.data if isinstance(record, Record) else record
    return "per_household" if int(data["record_version"]) >= PER_HOUSEHOLD_SEEDS_VERSION else "shared"


# --------------------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------------------

#: The stages of one profile in a search result's ``budget_stopped["profiles"][name]``.
PROFILE_STAGES = ("plan", "status", "remedies", "headroom")


def _ladders(headroom: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The headroom ladders that were walked (spending first)."""
    return ([headroom["spending"]] if headroom.get("spending") else []) + list(headroom.get("retirement") or [])


def stage_states(result: Mapping[str, Any]) -> dict[str, str]:
    """Each stage's state from a record's ``result`` block, read from what the search reported in
    ``result["budget_stopped"]``:

    * ``budget``: the budget stopped the stage before it finished; its numbers are what was measured before it
      stopped and are never to be read as a zero or a final answer;
    * ``left_out``: the budget's ``headroom`` setting left out at least one headroom ladder (listed in
      ``headroom.not_evaluated``) and every ladder that was walked finished (headroom only);
    * ``not_applicable``: the stage does not apply to the household (remedies on track, headroom not on track);
    * ``complete``: otherwise."""
    stopped = result["budget_stopped"]
    profile = stopped["profile"]
    states = {"screening": "budget" if stopped["screening"] else "complete"}
    for stage in ("plan", "status"):
        states[stage] = "budget" if profile[stage] else "complete"
    states["remedies"] = (
        "not_applicable" if result["remedies"] is None else "budget" if profile["remedies"] else "complete"
    )
    headroom = result["headroom"]
    if headroom is None:
        states["headroom"] = "not_applicable"
    elif profile["headroom"]:
        states["headroom"] = "budget"
    elif headroom.get("not_evaluated"):
        states["headroom"] = "left_out"
    else:
        states["headroom"] = "complete"
    return states


def _check_budget_stopped(result: Mapping[str, Any]) -> None:
    """Refuse a ``budget_stopped`` block that is malformed or disagrees with the result it describes."""
    stopped = result["budget_stopped"]
    _require(stopped, ("screening", "profile"), "result.budget_stopped")
    _require(stopped["profile"], PROFILE_STAGES, "result.budget_stopped.profile")
    flags = [stopped["screening"], *(stopped["profile"][s] for s in PROFILE_STAGES)]
    if not all(isinstance(flag, bool) for flag in flags):
        raise RecordError("result.budget_stopped holds a true or false flag per stage")
    profile = stopped["profile"]
    if any(flags) and not result["budget_exhausted"]:
        raise RecordError("result.budget_stopped names a stage the budget stopped, but budget_exhausted is false")
    if profile["plan"] != any(a.get("result") == "budget" for a in result["attempts"]):
        raise RecordError("result.budget_stopped.profile.plan disagrees with the attempts the budget stopped")
    remedies = result["remedies"]
    if profile["remedies"] != (remedies is not None and not remedies.get("complete", True)):
        raise RecordError("result.budget_stopped.profile.remedies disagrees with result.remedies.complete")
    headroom = result["headroom"]
    ladders = [] if headroom is None else _ladders(headroom)
    if profile["headroom"] != any(not ladder.get("complete", True) for ladder in ladders):
        raise RecordError("result.budget_stopped.profile.headroom disagrees with the headroom ladders' complete")
    for ladder in ladders:
        if ladder.get("value") is None and ladder.get("complete", True):
            raise RecordError("a finished headroom ladder has no value (None means not evaluated, never zero)")
    if headroom is not None:
        left_out = headroom.get("not_evaluated") or []
        if not all(name == "spending" or str(name).startswith("retirement:") for name in left_out):
            raise RecordError("result.headroom.not_evaluated names 'spending' or 'retirement:<person id>' only")
        if "spending" in left_out and headroom.get("spending") is not None:
            raise RecordError("result.headroom lists the spending ladder as left out and also holds it")


# --------------------------------------------------------------------------------------------------
# Building records from a search result
# --------------------------------------------------------------------------------------------------


def _result_dict(result: Any) -> dict[str, Any]:
    data = result.to_dict(timing=False) if hasattr(result, "to_dict") else json.loads(json.dumps(result))
    for key in _TIMING_KEYS:
        data.pop(key, None)
    return data


def build_records(
    result: Any,
    *,
    split: str,
    scenario_id: str,
    household_seed: int,
    facets: Mapping[str, str],
    spec: Mapping[str, Any],
    generator_version: int,
    economy: str,
    budget_name: str,
    run_trial_seed: int,
) -> list[dict[str, Any]]:
    """One record per profile of a search result (a :class:`~life_model_gym.oracle.search.SearchResult` or its ``to_dict``
    form), in the order the profiles were searched. Each record is validated before it is returned.

    ``run_trial_seed`` is the dataset run's trial seed; the search must have run with the household's own root,
    :func:`household_trial_root` of it and ``household_seed``, or :class:`RecordError` is raised."""
    data = _result_dict(result)
    if data.get("hooks"):
        raise RecordError("a search run with test hooks is not evidence about a household and cannot be a record")
    expected = household_trial_root(run_trial_seed, household_seed)
    if int(data["root_seed"]) != expected:
        raise RecordError(
            f"the search ran with root seed {data['root_seed']}, not household {household_seed}'s own trial root "
            f"{expected} (household_trial_root of the run's trial seed {run_trial_seed})"
        )
    profiles = list(data["profiles"])
    use = data["budget_use"]
    stopped = data.get("budget_stopped") or {}
    stopped_profiles = stopped.get("profiles") or {}
    if "screening" not in stopped or any(name not in stopped_profiles for name in profiles):
        raise RecordError(
            "the search result does not say which stages the budget stopped (no budget_stopped for every profile): "
            "it was made by an older search; rerun the search and regenerate the dataset with "
            "`python -m life_model_gym.oracle.generate`"
        )
    out = []
    for name in profiles:
        profile_result = dict(data["profiles"][name])
        params = profile_result.pop("profile")
        candidates = []
        for candidate in data["candidates"]:
            candidate = dict(candidate)
            candidate["gains"] = {name: candidate["gains"][name]}
            candidates.append(candidate)
        search = {
            "result_version": int(data["version"]),
            "run_trial_seed": int(run_trial_seed),
            "trial_root_seed": int(data["root_seed"]),
            "budget_name": budget_name,
            "budget": data["budget"],
            "profiles": profiles,
            "scenario": data["scenario"],
            "household": data["household"],
            # What the candidates were drawn from; a base search's record reads as it did before this field.
            **{key: data[key] for key in ("vocabulary", "add_ons", "limits") if key in data},
        }
        body = {
            **profile_result,
            "candidates": candidates,
            "reference": data["reference"],
            "baseline": data["baseline"],
            "trials": int(data["trials"]),
            "budget_exhausted": bool(data["budget_exhausted"]),
            "budget_use": {
                "reference": int(use["reference"]),
                "screening": int(use["screening"]),
                "profile": dict(use["profiles"][name]),
                "total": int(use.get("total", data["trials"])),
            },
            "budget_stopped": {
                "screening": stopped["screening"],
                "profile": {stage: stopped_profiles[name].get(stage) for stage in PROFILE_STAGES},
            },
        }
        record = {
            "record_version": RECORD_VERSION,
            "split": split,
            "household": {
                "scenario_id": scenario_id,
                "seed": int(household_seed),
                "generator_version": int(generator_version),
                "economy": economy,
                "facets": dict(facets),
                "spec_digest": spec_digest(spec),
                "spec": json.loads(json.dumps(spec)),
            },
            "profile": {"name": name, "params": params},
            "search": search,
            "result": body,
        }
        _check_budget_stopped(body)
        record["stages"] = stage_states(body)
        out.append(Record.from_dict(record).to_dict())
    return out


# --------------------------------------------------------------------------------------------------
# The typed record
# --------------------------------------------------------------------------------------------------

_TOP = ("record_version", "split", "household", "profile", "search", "result", "stages")
_HOUSEHOLD = ("scenario_id", "seed", "generator_version", "economy", "facets", "spec_digest", "spec")
_PROFILE = ("name", "params")
_SEARCH = ("result_version", "trial_root_seed", "budget_name", "budget", "profiles", "scenario", "household")
_RESULT = (
    "basis",
    "status_before",
    "status_after",
    "plan",
    "plan_token",
    "next_step",
    "future_steps",
    "attempts",
    "outcomes",
    "shortfall_share",
    "headroom",
    "remedies",
    "candidates",
    "reference",
    "baseline",
    "trials",
    "budget_exhausted",
    "budget_use",
    "budget_stopped",
)


def _require(data: Any, keys: Sequence[str], where: str) -> None:
    if not isinstance(data, Mapping):
        raise RecordError(f"{where} must be an object, got {type(data).__name__}")
    missing = [k for k in keys if k not in data]
    if missing:
        raise RecordError(f"{where} is missing {', '.join(missing)}")


def _int(value: Any, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise RecordError(f"{where} must be an integer, got {value!r}")
    return value


@dataclass(frozen=True)
class Record:
    """A validated record. ``data`` is the full record as plain JSON data; the properties read it typed."""

    data: dict[str, Any]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Record:
        """Validate ``data`` and wrap it; raises :class:`RecordError` naming the first problem."""
        if not isinstance(data, Mapping):
            raise RecordError(f"a record must be a JSON object, got {type(data).__name__}")
        version = data.get("record_version")
        if isinstance(version, bool) or version not in READABLE_RECORD_VERSIONS:
            readable = " and ".join(str(v) for v in READABLE_RECORD_VERSIONS)
            raise RecordError(
                f"unknown record_version {version!r}: this code reads versions {readable} (and writes "
                f"{RECORD_VERSION}); regenerate the dataset with `python -m life_model_gym.oracle.generate` (or read it with the "
                "code that wrote it)"
            )
        _require(data, _TOP, "record")
        if data["split"] not in SPLITS:
            raise RecordError(f"split must be one of {SPLITS}, got {data['split']!r}")
        household = data["household"]
        _require(household, _HOUSEHOLD, "household")
        _int(household["seed"], "household.seed")
        _int(household["generator_version"], "household.generator_version")
        if household["economy"] not in ECONOMIES:
            raise RecordError(f"household.economy must be one of {ECONOMIES}, got {household['economy']!r}")
        if (household["economy"] == "held_out") != (data["split"] == "heldout_economy"):
            raise RecordError("household.economy is 'held_out' exactly when the split is 'heldout_economy'")
        if not isinstance(household["facets"], Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in household["facets"].items()
        ):
            raise RecordError("household.facets must map facet names to values")
        if not isinstance(household["spec"], Mapping):
            raise RecordError("household.spec must be an object")
        if spec_digest(household["spec"]) != household["spec_digest"]:
            raise RecordError("household.spec_digest does not match household.spec")

        profile = data["profile"]
        _require(profile, _PROFILE, "profile")
        search = data["search"]
        _require(search, _SEARCH, "search")
        _int(search["result_version"], "search.result_version")
        _int(search["trial_root_seed"], "search.trial_root_seed")
        from life_model_gym.actions.steps import BASE_VOCABULARY, VOCABULARIES

        if search.get("vocabulary", BASE_VOCABULARY) not in VOCABULARIES:
            raise RecordError(f"search.vocabulary {search['vocabulary']!r} is not a vocabulary this code knows")
        if version >= PER_HOUSEHOLD_SEEDS_VERSION:
            _require(search, ("run_trial_seed",), "search")
            _int(search["run_trial_seed"], "search.run_trial_seed")
            if search["trial_root_seed"] != household_trial_root(search["run_trial_seed"], household["seed"]):
                raise RecordError(
                    "search.trial_root_seed is not the household's own root "
                    "(household_trial_root of search.run_trial_seed and household.seed)"
                )
        elif "run_trial_seed" in search:
            raise RecordError(f"a version {version} record has no search.run_trial_seed (one trial seed per run)")
        if not isinstance(search["profiles"], list) or profile["name"] not in search["profiles"]:
            raise RecordError("search.profiles must list the record's profile")

        result = data["result"]
        _require(result, _RESULT, "result")
        if result["basis"] not in ("clear", "equivalent", "no_viable"):
            raise RecordError(f"result.basis is not a known basis: {result['basis']!r}")
        _require(result["budget_use"], ("reference", "screening", "profile", "total"), "result.budget_use")
        for candidate in result["candidates"]:
            _require(candidate, ("step", "family", "trials", "gains"), "a candidate")
            if list(candidate["gains"]) != [profile["name"]]:
                raise RecordError(f"candidate {candidate['step']} must carry gains for {profile['name']!r} only")

        _check_budget_stopped(result)
        stages = data["stages"]
        _require(stages, STAGES, "stages")
        if any(stages[s] not in STAGE_STATES for s in STAGES):
            raise RecordError(f"each stage must be one of {STAGE_STATES}")
        if dict(stages) != stage_states(result):
            raise RecordError("stages do not agree with the result")

        try:
            record = cls(json.loads(canonical_json(data)))
            record.profile_result()
            record.candidate_scores()
            record.budget()
        except RecordError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise RecordError(f"the result does not load as a search result: {type(error).__name__}: {error}") from None
        return record

    def to_dict(self) -> dict[str, Any]:
        return json.loads(canonical_json(self.data))

    # Typed views (imported lazily so the module loads without the simulator).

    def profile(self) -> Any:
        """The :class:`~life_model_gym.reward.objective.PreferenceProfile` used."""
        from life_model_gym.reward.objective import PreferenceProfile

        return PreferenceProfile.from_dict(self.data["profile"]["params"])

    def profile_result(self) -> Any:
        """The search's :class:`~life_model_gym.oracle.search.ProfileResult` for this record's profile."""
        from .search import ProfileResult

        result = {k: v for k, v in self.data["result"].items()}
        return ProfileResult.from_dict({**result, "profile": self.data["profile"]["params"]})

    def candidate_scores(self) -> list[Any]:
        """Every candidate's :class:`~life_model_gym.oracle.search.CandidateScore` (gains under this profile only)."""
        from .search import CandidateScore

        return [CandidateScore.from_dict(c) for c in self.data["result"]["candidates"]]

    def budget(self) -> Any:
        """The :class:`~life_model_gym.oracle.search.SearchBudget` the search ran with."""
        from .search import SearchBudget

        return SearchBudget.from_dict(self.data["search"]["budget"])

    @property
    def key(self) -> tuple[str, int, str]:
        return record_key(self.data)


def record_key(record: Mapping[str, Any]) -> tuple[str, int, str]:
    """The stable sort key of a record: split, household seed, profile name."""
    return (record["split"], int(record["household"]["seed"]), record["profile"]["name"])


def dump_record(record: Record | Mapping[str, Any]) -> str:
    """The canonical one-line JSON of a record (validated first), without a newline."""
    data = record.data if isinstance(record, Record) else Record.from_dict(record).data
    return canonical_json(data)


def load_record(line: str | bytes) -> Record:
    """Parse and validate one record line."""
    try:
        data = json.loads(line)
    except json.JSONDecodeError as error:
        raise RecordError(f"not a JSON line: {error}") from None
    return Record.from_dict(data)


def read_records(path: Any) -> list[Record]:
    """Every record of a JSON-lines file, validated; a bad line raises :class:`RecordError` naming its number."""
    out = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                out.append(load_record(line))
            except RecordError as error:
                raise RecordError(f"line {number}: {error}") from None
    return out


# --------------------------------------------------------------------------------------------------
# Label usability
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Usability:
    """Whether a record labels one output kind.

    ``state`` is ``usable``, ``not_evaluated`` (the label is unknown, never zero) or ``not_applicable`` (the
    household does not have this output, for example headroom for a household that is not on track); ``reason``
    says why in words. For ``not_evaluated``, ``cause`` says what kept the label from being measured: ``budget``
    (the budget stopped the stage before it finished) or ``left_out`` (the budget's ``headroom`` setting left the
    ladder out, so it never ran); it is None otherwise.
    """

    state: str
    reason: str
    cause: str | None = None

    @property
    def usable(self) -> bool:
        return self.state == "usable"


#: What can keep a label from being measured (:attr:`Usability.cause`).
NOT_EVALUATED_CAUSES = ("budget", "left_out")


def _use(reason: str) -> Usability:
    return Usability("usable", reason)


def _stopped(reason: str) -> Usability:
    return Usability("not_evaluated", reason, "budget")


def _left_out(reason: str) -> Usability:
    return Usability("not_evaluated", reason, "left_out")


def _not_applicable(reason: str) -> Usability:
    return Usability("not_applicable", reason)


def _ladder_finished(ladder: Mapping[str, Any]) -> bool:
    """A headroom ladder that settled its answer: finished, with a value (None is not evaluated, never zero)."""
    return bool(ladder.get("complete", True)) and ladder.get("value") is not None


def label_usability(record: Record | Mapping[str, Any]) -> dict[str, Usability]:
    """Per output kind (:data:`LABEL_KINDS`), whether the record holds a measured answer.

    * ``status_before`` / ``status_after``: usable when measured and the status stage was not stopped.
    * ``plan`` (plan, next step and future steps): with basis ``clear``, usable when screening and the plan stage
      both finished; ``equivalent`` means "no step has evidence", itself a label, under the same condition (else
      the lack of evidence may be the budget's); ``no_viable`` means "nothing on the grid suffices, no next step",
      usable when the remedy walk finished.
    * ``remedy``: for a household not on track with the plan, usable when the remedy walk finished.
    * ``headroom_spending`` / ``headroom_retirement``: for a household on track, usable when its ladders finished;
      ``not_evaluated`` with cause ``left_out`` when the budget's headroom setting left a ladder out, and with cause
      ``budget`` when the budget cut a ladder short.
    """
    data = record.data if isinstance(record, Record) else record
    result, stages = data["result"], data["stages"]
    out: dict[str, Usability] = {}
    for kind in ("status_before", "status_after"):
        if stages["status"] == "budget":
            out[kind] = _stopped("the budget stopped the status stage")
        elif result[kind] is None:
            out[kind] = _stopped("not measured")
        else:
            out[kind] = _use("measured")

    basis = result["basis"]
    if basis == "no_viable":
        out["plan"] = (
            _use("no viable plan: nothing on the grid suffices")
            if stages["remedies"] == "complete"
            else _stopped("the remedy walk was stopped by the budget, so 'no viable plan' is not shown")
        )
    else:
        cut = [s for s in ("screening", "plan") if stages[s] == "budget"]
        if cut:
            out["plan"] = _stopped(f"the budget stopped {' and '.join(cut)}")
        elif basis == "clear":
            out["plan"] = _use("clear basis")
        else:
            out["plan"] = _use("equivalent basis: no step has evidence")

    if result["remedies"] is None:
        out["remedy"] = _not_applicable("on track with the plan; no remedy is needed")
    elif stages["remedies"] == "budget":
        out["remedy"] = _stopped("the budget stopped the remedy walk")
    else:
        out["remedy"] = _use("remedy walk finished")

    headroom = result["headroom"]
    if headroom is None:
        out["headroom_spending"] = _not_applicable("not on track; headroom is measured only on track")
        out["headroom_retirement"] = _not_applicable("not on track; headroom is measured only on track")
        return out
    left_out = list(headroom.get("not_evaluated") or [])
    spending = headroom.get("spending")
    if "spending" in left_out:
        out["headroom_spending"] = _left_out("the budget's headroom setting left the spending ladder out")
    elif spending is None:
        out["headroom_spending"] = _not_applicable("no living spending to raise")
    elif not _ladder_finished(spending):
        out["headroom_spending"] = _stopped("the budget stopped the spending ladder")
    else:
        out["headroom_spending"] = _use("spending ladder finished")
    ladders = list(headroom.get("retirement") or [])
    skipped = [name.split(":", 1)[-1] for name in left_out if name.startswith("retirement")]
    stopped = [ladder["target"] for ladder in ladders if not _ladder_finished(ladder)]
    if stopped:
        also = f" (and its setting left out {', '.join(skipped)})" if skipped else ""
        out["headroom_retirement"] = _stopped(f"the budget stopped the retirement ladder of {', '.join(stopped)}{also}")
    elif skipped:
        out["headroom_retirement"] = _left_out(
            f"the budget's headroom setting left out the retirement ladder of {', '.join(skipped)}"
        )
    elif not ladders:
        out["headroom_retirement"] = _not_applicable("no working adult")
    else:
        out["headroom_retirement"] = _use("retirement ladders finished")
    return out
