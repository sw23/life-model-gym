# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The dataset generator: generated households in, search records out.

``python -m life_model_gym.oracle.generate run`` draws households from :mod:`life_model_gym.households` by seed, runs
:func:`~life_model_gym.oracle.search.search_household` on each, and writes one record per (household, profile)
(:mod:`life_model_gym.oracle.records`). Its inputs are seeds and counts only: there is no way to hand it a household spec, so
nothing in the dataset path reads a user-supplied household. Every path it is given goes through
:func:`~life_model_gym.guards.require_synthetic_source`, and the run executes under
:func:`~life_model_gym.guards.network_disabled` (in the parent and in every worker).

Splits
------

Every household seed belongs to exactly one split, by a hash of the seed alone (:func:`split_of_seed`, a bucket in
0..999): ``train`` 0-699, ``validation`` 700-799, ``test`` 800-899, ``heldout_combo`` 900-949,
``heldout_economy`` 950-999. A split's households are the seeds of the stream
``life_model_gym.households.sampler.household_seed(root_seed, i)``, ``i = 0, 1, ...``, that fall in its bucket, in stream
order, so the first ``n`` of a split do not depend on how many households any split draws, and two splits never
share a household seed, whatever root seeds they are drawn from. Then:

* ``train``, ``validation``, ``test``: ``sample_household(seed)`` with the sampler's training split (never a
  held-out facet combination), under the household's own (training) economy;
* ``heldout_combo``: ``sample_household(seed, SamplerConfig(split="heldout"))``, held-out facet combinations only;
* ``heldout_economy``: the training-split household of the seed with its economy replaced by the held-out one
  (``with_held_out_economy``).

Trial seeds
-----------

Each household is searched on simulated economies of its own: its search's root seed is
:func:`~life_model_gym.oracle.records.household_trial_root` of the run's trial seed (``--trial-seed``, default 0) and the
household seed, a SHA-256 hash of the two. Two households of one run therefore share no trial economy but by
chance, so statistics and models across households do not see one set of economies over and over, and a
household's root depends only on the two seeds, never on how many households the run has, the worker count or
resumes. Each record keeps the run's trial seed and the household's root (``search.run_trial_seed``,
``search.trial_root_seed``). Files of record version 2 were made with the run's one trial seed as every
household's root; they still load, but ``verify`` cannot regenerate them (it says so).

Profiles
--------

``--profiles one`` (the default) searches each household under one profile, chosen from its seed uniformly over
:data:`DATASET_PROFILES` (:func:`profiles_for`); ``--profiles all`` searches all four in one call (they share the
reference and screening trials, so it costs less than four searches) and writes four records.

Running, resuming, failures
---------------------------

Households run in a process pool, one search per worker with the search itself single-process (one pool across
households keeps every worker busy for a whole search; a pool inside each search idles while it waits on a
search's sequential stages). Finished households are written to shards in the work directory (a temporary file,
then an atomic rename), and ``manifest.json`` lists every completed household seed. A rerun with the same
parameters skips what is done, so a run can be killed or the machine can sleep at any point and lose at most the
households in flight and those not yet flushed. The final dataset is every record of the requested households
sorted by (split, household seed, profile) and written atomically, so its bytes do not depend on the worker count,
the shard boundaries or how many times the run was resumed.

A household whose search raises is written to the failures file (seed, exception type and message) and the run
carries on; the command exits 1 when the failure share exceeds ``--max-failure-share`` (default
:data:`MAX_FAILURE_SHARE`, 2%: a few failures in a thousand are bugs to look at, more means the run is not a
sample of the generator).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import statistics
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from life_model_gym.actions.spec_tools import spec_digest
from life_model_gym.guards import network_disabled, require_synthetic_source
from life_model_gym.households.splits import (
    PROFILE_POLICIES,
    SPLIT_BUCKETS,
    SPLITS,
    draw_household,
    profiles_for,
    split_household_seeds,
)
from life_model_gym.paths import DATA

from .records import (
    LABEL_KINDS,
    NOT_EVALUATED_CAUSES,
    RECORD_VERSION,
    STAGE_STATES,
    STAGES,
    Record,
    RecordError,
    build_records,
    dump_record,
    household_trial_root,
    label_usability,
    load_record,
    record_key,
    trial_seeding,
)

__all__ = [
    "MAX_FAILURE_SHARE",
    "SAMPLE",
    "HouseholdTask",
    "RunConfig",
    "RunMismatchError",
    "RunSummary",
    "build_datasheet",
    "datasheet_text",
    "household_records",
    "main",
    "resolve_budget",
    "run_dataset",
    "verify_dataset",
]


#: The economy scenario of every trial: random economy draws around the household's own economy block.
SCENARIO = "stochastic"

#: Default largest share of households whose search may raise before the command exits 1.
MAX_FAILURE_SHARE = 0.02

#: The checked-in sample (``python -m life_model_gym.oracle.generate sample`` regenerates it).
SAMPLE: dict[str, Any] = {
    "name": "sample_train",
    "split": "train",
    "root_seed": 0,
    "households": 12,
    "profile_policy": "one",
    "budget": None,  # the search's dataset budget when it offers one, else the default
    "trial_seed": 0,
}

#: Where the sample lives.
DATA_DIR = DATA

# Gates evaluated on every datasheet (reported, never stopping a run).
EQUIVALENT_MAX = 0.25
CLEAR_PER_FACET_VALUE_MIN = 200
NO_VIABLE_MAX = 0.03

SearchFn = Callable[..., Any]


class RunMismatchError(ValueError):
    """A work directory holds a run with different parameters or code versions."""


# --------------------------------------------------------------------------------------------------
# Versions, read at run time
# --------------------------------------------------------------------------------------------------


def _generator_version() -> int:
    from life_model_gym import households as scenarios

    return int(scenarios.GENERATOR_VERSION)


def _result_version() -> int:
    from . import search

    return int(search.RESULT_VERSION)


def versions() -> dict[str, int]:
    """The record, generator and result versions of the code now."""
    return {"record": RECORD_VERSION, "generator": _generator_version(), "result": _result_version()}


# --------------------------------------------------------------------------------------------------
# Splits, households, profiles, budgets
# --------------------------------------------------------------------------------------------------


#: The named budgets: each is a :class:`~life_model_gym.oracle.search.SearchBudget` class method taking the number of profiles.
#: ``dataset`` is the search's cheaper budget for datasets, used when the search offers it.
_BUDGET_METHODS = {"default": "for_profiles", "dataset": "for_dataset"}


def budget_names() -> tuple[str, ...]:
    """The budget names the search offers now (``default`` always)."""
    from .search import SearchBudget

    return tuple(name for name, method in _BUDGET_METHODS.items() if hasattr(SearchBudget, method))


def default_budget_name() -> str:
    """``dataset`` when the search offers it, else ``default``."""
    return "dataset" if "dataset" in budget_names() else "default"


def resolve_budget(name: str, profiles: int) -> Any:
    """The :class:`~life_model_gym.oracle.search.SearchBudget` called ``name`` for ``profiles`` profiles."""
    from .search import SearchBudget

    if name not in budget_names():
        raise ValueError(f"unknown budget {name!r}; expected one of {', '.join(budget_names())}")
    return getattr(SearchBudget, _BUDGET_METHODS[name])(profiles)


# --------------------------------------------------------------------------------------------------
# One household
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HouseholdTask:
    """Everything a worker needs to turn one household seed into record lines. ``trial_seed`` is the run's trial
    seed; the household is searched with its own root, :attr:`trial_root`."""

    split: str
    seed: int
    profiles: tuple[str, ...]
    trial_seed: int
    budget: dict[str, Any]
    budget_name: str

    @property
    def trial_root(self) -> int:
        """The root seed of this household's search (:func:`~life_model_gym.oracle.records.household_trial_root`)."""
        return household_trial_root(self.trial_seed, self.seed)


def household_records(task: HouseholdTask, search: SearchFn | None = None) -> list[str]:
    """The record lines of one household (one per profile, in the order searched)."""
    from .search import SearchBudget

    if search is None:
        from .search import search_household as search
    household = draw_household(task.split, task.seed)
    result = search(
        household.spec,
        profiles=list(task.profiles),
        root_seed=task.trial_root,
        budget=SearchBudget.from_dict(task.budget),
        workers=1,
        scenario=SCENARIO,
    )
    built = build_records(
        result,
        split=task.split,
        scenario_id=household.scenario_id,
        household_seed=household.seed,
        facets=household.facets,
        spec=household.spec,
        generator_version=_generator_version(),
        economy=household.economy,
        budget_name=task.budget_name,
        run_trial_seed=task.trial_seed,
    )
    if [r["profile"]["name"] for r in built] != list(task.profiles):
        raise RecordError(f"the search returned profiles {[r['profile']['name'] for r in built]}, not {task.profiles}")
    return [dump_record(r) for r in built]


def _work(task: HouseholdTask, search: SearchFn | None) -> dict[str, Any]:
    """Worker: one household's outcome envelope (records, or the failure), with its CPU time."""
    started = time.process_time()
    with network_disabled():
        try:
            lines = household_records(task, search)
        except Exception as error:  # noqa: BLE001 - one household's failure must not stop the run
            return {
                "seed": task.seed,
                "outcome": "failed",
                "cpu_seconds": round(time.process_time() - started, 3),
                "error_type": type(error).__name__,
                "error": str(error)[:2000],
                "where": _where(error),
            }
    return {
        "seed": task.seed,
        "outcome": "ok",
        "cpu_seconds": round(time.process_time() - started, 3),
        "records": lines,
    }


def _where(error: BaseException) -> str:
    """The innermost frame of a traceback as ``module:function:line`` (no file paths)."""
    frames = traceback.extract_tb(error.__traceback__)
    if not frames:
        return ""
    frame = frames[-1]
    return f"{Path(frame.filename).stem}:{frame.name}:{frame.lineno}"


# --------------------------------------------------------------------------------------------------
# Work directory: shards and manifest
# --------------------------------------------------------------------------------------------------


def _atomic_write_bytes(path: Path, data: bytes | Iterable[bytes]) -> None:
    """Write ``data`` to ``path`` through a temporary file in the same directory and an atomic rename, so the file
    is either absent, the old one, or complete: never half written."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.writelines([data] if isinstance(data, bytes) else data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


@dataclass(frozen=True)
class RunConfig:
    """The parameters a dataset is a function of (with the code versions)."""

    split: str
    root_seed: int
    households: int
    profile_policy: str = "one"
    budget_name: str = "default"
    trial_seed: int = 0
    budget: dict[str, Any] = field(default_factory=dict)

    def identity(self) -> dict[str, Any]:
        """What a resumed run must share with the run that started the work directory (not the household count,
        which may grow or shrink: the dataset is always the first ``households`` of the split)."""
        out = asdict(self)
        out.pop("households")
        out["scenario"] = SCENARIO
        out["versions"] = versions()
        return out


def _meta(envelope: Mapping[str, Any], shard: str, offset: int) -> dict[str, Any]:
    meta = {k: v for k, v in envelope.items() if k != "records"}
    meta.update(shard=shard, offset=offset, n_records=len(envelope.get("records") or ()))
    return meta


class _WorkDir:
    def __init__(self, path: Path):
        self.path = path
        self.shards = path / "shards"
        self.shards.mkdir(parents=True, exist_ok=True)
        for stray in self.shards.glob(".*.tmp"):  # a write the run was killed in; its rename never happened
            stray.unlink()
        for stray in path.glob(".*.tmp"):
            stray.unlink()

    def check_identity(self, identity: Mapping[str, Any]) -> None:
        run_file = self.path / "run.json"
        if run_file.exists():
            stored = json.loads(run_file.read_text(encoding="utf-8"))
            if stored != json.loads(json.dumps(identity)):
                changed = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
                raise RunMismatchError(
                    f"the work directory {self.path} holds a run with different {', '.join(changed)}: use a new work "
                    "directory (or output directory) for these parameters or this code"
                )
        else:
            _atomic_write(run_file, json.dumps(identity, sort_keys=True, indent=2) + "\n")

    def shard_files(self) -> list[Path]:
        return sorted(self.shards.glob("shard-*.jsonl"))

    def load(self) -> dict[int, dict[str, Any]]:
        """Every completed household's latest envelope by seed (a later shard wins), without its record lines:
        where to find it (``shard``, ``offset``) and its outcome, so a large run's records are never all in memory."""
        done: dict[int, dict[str, Any]] = {}
        for shard in self.shard_files():
            with open(shard, "rb") as handle:
                offset = 0
                for raw in handle:
                    if raw.strip():
                        done[int(json.loads(raw)["seed"])] = _meta(json.loads(raw), shard.name, offset)
                    offset += len(raw)
        return done

    def write_shard(self, envelopes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Write ``envelopes`` as the next shard; their metadata as :meth:`load` gives it."""
        files = self.shard_files()
        number = int(files[-1].stem.split("-")[1]) + 1 if files else 1
        path = self.shards / f"shard-{number:06d}.jsonl"
        lines = [(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8") for e in envelopes]
        _atomic_write_bytes(path, b"".join(lines))
        out, offset = [], 0
        for envelope, line in zip(envelopes, lines):
            out.append(_meta(envelope, path.name, offset))
            offset += len(line)
        return out

    def read(self, meta: Mapping[str, Any]) -> dict[str, Any]:
        """The full envelope :meth:`load` or :meth:`write_shard` described."""
        with open(self.shards / meta["shard"], "rb") as handle:
            handle.seek(meta["offset"])
            return json.loads(handle.readline())

    def write_manifest(self, done: Mapping[int, Mapping[str, Any]]) -> None:
        manifest = {
            "completed": {
                str(seed): {"outcome": e["outcome"], "shard": e["shard"]} for seed, e in sorted(done.items())
            },
            "counts": dict(Counter(e["outcome"] for e in done.values())),
        }
        _atomic_write(self.path / "manifest.json", json.dumps(manifest, sort_keys=True, indent=1) + "\n")


# --------------------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------------------


@dataclass
class RunSummary:
    """What a run produced: the dataset and datasheet paths, counts and the exit status."""

    dataset: Path
    datasheet: dict[str, Any]
    households: int
    records: int
    failed: int
    skipped: int
    computed: int
    failure_share: float
    max_failure_share: float

    @property
    def ok(self) -> bool:
        return self.failure_share <= self.max_failure_share


def run_dataset(
    config: RunConfig,
    out_dir: str | os.PathLike,
    *,
    name: str | None = None,
    work_dir: str | os.PathLike | None = None,
    workers: int = 1,
    shard_size: int = 8,
    flush_seconds: float = 60.0,
    search: SearchFn | None = None,
    budget: Any = None,
    retry_failures: bool = False,
    max_failure_share: float = MAX_FAILURE_SHARE,
    log: Callable[[str], None] | None = None,
) -> RunSummary:
    """Generate (or resume) a dataset and write ``<name>.jsonl``, its datasheet and any failures to ``out_dir``.

    Args:
        config: Split, root seed, household count, profile policy, budget name and trial seed.
        out_dir: Directory of the dataset (checked by :func:`require_synthetic_source`).
        name: File stem of the dataset (default: the split).
        work_dir: Shards and manifest (default ``<out_dir>/.work-<name>``; checked like ``out_dir``).
        workers: Households searched at once (each search single-process).
        shard_size: Finished households per shard; a shard is also written every ``flush_seconds``.
        search: The search function (default :func:`~life_model_gym.oracle.search.search_household`); it must be importable by
            name in a worker process when ``workers > 1``.
        budget: A :class:`~life_model_gym.oracle.search.SearchBudget` to use instead of the named one (recorded as ``custom``).
        retry_failures: Search again the households that failed in an earlier run.
        max_failure_share: The failure share above which the summary is not ``ok``.
        log: Progress messages (default: none).
    """
    say = log or (lambda message: None)
    out = require_synthetic_source(out_dir)
    name = name or config.split
    work = require_synthetic_source(work_dir if work_dir is not None else Path(out) / f".work-{name}")
    if config.split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {config.split!r}")
    if workers < 1 or shard_size < 1:
        raise ValueError("workers and shard_size must be at least 1")
    n_profiles = len(profiles_for(0, config.profile_policy))
    if budget is None:
        budget_obj = resolve_budget(config.budget_name, n_profiles)
    else:
        budget_obj = budget
        config = RunConfig(**{**asdict(config), "budget_name": "custom"})
    budget_obj.check_profiles(n_profiles)
    config = RunConfig(**{**asdict(config), "budget": budget_obj.to_dict()})

    with network_disabled():
        Path(out).mkdir(parents=True, exist_ok=True)
        state = _WorkDir(Path(work))
        state.check_identity(config.identity())
        seeds = split_household_seeds(config.split, config.root_seed, config.households)
        done = state.load()
        state.write_manifest(done)
        todo = [s for s in seeds if s not in done or (retry_failures and done[s]["outcome"] == "failed")]
        skipped = len(seeds) - len(todo)
        say(f"{config.split}: {len(seeds)} households, {skipped} already done, {len(todo)} to search")
        tasks = [
            HouseholdTask(
                config.split,
                seed,
                profiles_for(seed, config.profile_policy),
                config.trial_seed,
                config.budget,
                config.budget_name,
            )
            for seed in todo
        ]
        _execute(tasks, state, done, workers, shard_size, flush_seconds, search, say, total=len(seeds))
        return _finalize(config, state, Path(out), name, seeds, done, skipped, len(todo), max_failure_share, say)


def _execute(tasks, state: _WorkDir, done, workers, shard_size, flush_seconds, search, say, *, total) -> None:
    buffer: list[dict[str, Any]] = []
    last_flush = time.monotonic()

    def flush() -> None:
        nonlocal last_flush
        if buffer:
            metas = state.write_shard(buffer)
            for meta in metas:
                done[int(meta["seed"])] = meta
            shard = metas[0]["shard"]
            state.write_manifest(done)
            buffer.clear()
            finished = sum(1 for e in done.values() if e["outcome"] == "ok")
            failed = sum(1 for e in done.values() if e["outcome"] == "failed")
            say(f"  {shard}: {finished} done, {failed} failed (of {total})")
        last_flush = time.monotonic()

    def take(envelope: dict[str, Any]) -> None:
        buffer.append(envelope)
        if envelope["outcome"] == "failed":
            say(f"  household {envelope['seed']} failed: {envelope['error_type']}: {envelope['error'][:200]}")
        if len(buffer) >= shard_size or time.monotonic() - last_flush >= flush_seconds:
            flush()

    try:
        if workers == 1:
            for task in tasks:
                take(_work(task, search))
        else:
            _pool(tasks, workers, search, take)
    finally:
        flush()


def _pool(tasks: Sequence[HouseholdTask], workers: int, search, take: Callable[[dict[str, Any]], None]) -> None:
    """Run ``tasks`` in a process pool with at most ``workers`` in flight. A worker that dies (not a search that
    raises, which the worker reports) breaks the pool: it is restarted and the households in flight run again; one
    in flight during two breaks is recorded as failed."""
    pending = list(reversed(tasks))
    breaks: Counter[int] = Counter()
    while pending:
        executor = ProcessPoolExecutor(max_workers=workers)
        running: dict[Future, HouseholdTask] = {}
        broken = False
        try:
            while pending or running:
                while pending and len(running) < workers:
                    task = pending.pop()
                    running[executor.submit(_work, task, search)] = task
                finished, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in finished:
                    task = running.pop(future)
                    try:
                        take(future.result())
                    except BrokenProcessPool:
                        broken = True
                        breaks[task.seed] += 1
                        if breaks[task.seed] >= 2:
                            take(_died(task))
                        else:
                            pending.append(task)
                if broken:
                    for task in running.values():
                        breaks[task.seed] += 1
                        if breaks[task.seed] >= 2:
                            take(_died(task))
                        else:
                            pending.append(task)
                    running.clear()
                    break
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            _stop_children()
            raise
        executor.shutdown(wait=not broken, cancel_futures=True)


def _died(task: HouseholdTask) -> dict[str, Any]:
    return {
        "seed": task.seed,
        "outcome": "failed",
        "cpu_seconds": None,
        "error_type": "WorkerDied",
        "error": "the worker process searching this household died twice (killed, out of memory or crashed)",
        "where": "",
    }


def _stop_children() -> None:
    import multiprocessing

    for child in multiprocessing.active_children():
        child.terminate()


def _finalize(config, state, out: Path, name, seeds, done, skipped, computed, max_failure_share, say) -> RunSummary:
    wanted = set(seeds)
    envelopes = [done[s] for s in sorted(wanted) if s in done]
    views: list[dict[str, Any]] = []

    def dataset_lines() -> Iterable[bytes]:
        for meta in envelopes:
            if meta["outcome"] != "ok":
                continue
            lines = sorted(state.read(meta)["records"], key=lambda line: record_key(json.loads(line)))
            for line in lines:
                views.append(_sheet_view(json.loads(line)))
                yield (line + "\n").encode("utf-8")

    dataset = out / f"{name}.jsonl"
    _atomic_write_bytes(dataset, dataset_lines())
    n_lines = len(views)

    failures = sorted(
        (
            {k: e[k] for k in ("seed", "error_type", "error", "where")} | {"split": config.split}
            for e in envelopes
            if e["outcome"] == "failed"
        ),
        key=lambda f: f["seed"],
    )
    failures_path = out / f"{name}.failures.jsonl"
    if failures:
        _atomic_write(failures_path, "".join(json.dumps(f, sort_keys=True) + "\n" for f in failures))
    elif failures_path.exists():
        failures_path.unlink()

    cpu = {int(e["seed"]): e.get("cpu_seconds") for e in envelopes}
    sheet = build_datasheet(views, failures, cpu, config, requested=len(seeds), done=len(envelopes))
    _atomic_write(out / f"{name}.datasheet.json", json.dumps(sheet, sort_keys=True, indent=2) + "\n")
    _atomic_write(out / f"{name}.datasheet.txt", datasheet_text(sheet))
    share = len(failures) / len(seeds) if seeds else 0.0
    missing = len(wanted - set(done))
    say(
        f"wrote {dataset.name}: {n_lines} records from {len(envelopes) - len(failures)} households, "
        f"{len(failures)} failed ({share:.1%}){f', {missing} missing' if missing else ''}"
    )
    return RunSummary(
        dataset=dataset,
        datasheet=sheet,
        households=len(seeds),
        records=n_lines,
        failed=len(failures),
        skipped=skipped,
        computed=computed,
        failure_share=share,
        max_failure_share=max_failure_share,
    )


# --------------------------------------------------------------------------------------------------
# The datasheet
# --------------------------------------------------------------------------------------------------


def _walked_ladders(result: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Every ladder a result walked, as ``(kind, ladder)``: ``headroom`` (spending, then retirement) and ``remedy``
    (each lever of the remedy walk)."""
    headroom, remedies = result["headroom"] or {}, result["remedies"] or {}
    ladders = [headroom.get("spending")] + list(headroom.get("retirement") or [])
    return [("headroom", ladder) for ladder in ladders if ladder] + [
        ("remedy", ladder) for ladder in remedies.get("levers") or []
    ]


def _sheet_view(record: Mapping[str, Any]) -> dict[str, Any]:
    """What the datasheet reads of a record: everything but the spec, the candidates, the attempts, the remedy
    options and the levels each ladder checked, so a large dataset's datasheet is built without holding the
    records. The ladders themselves stay (their value, completeness and violations)."""
    view = json.loads(json.dumps(record))
    view["household"].pop("spec", None)
    result = view["result"]
    result.pop("candidates", None)
    result.pop("attempts", None)
    for _, ladder in _walked_ladders(result):
        ladder.pop("tried", None)
        ladder.pop("order", None)
    if result["remedies"]:
        result["remedies"].pop("options", None)
    return view


def _share(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


def _counts(values: Iterable[Any]) -> dict[str, int]:
    counter = Counter("none" if v is None else str(v) for v in values)
    return dict(sorted(counter.items()))


def _summary(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None, "total": 0}
    return {
        "n": len(values),
        "median": round(statistics.median(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
        "total": round(sum(values), 2),
    }


def _family(token: str | None) -> str | None:
    return None if token is None else token.split(":", 1)[0]


def _headroom_value(ladder: Mapping[str, Any]) -> str:
    """A headroom ladder's value as a count key: ``not_evaluated`` when the budget cut it short (its value is None or
    only a bound: unknown, never zero), else the value (``0`` means the first level is already outside tolerance)."""
    value = ladder.get("value")
    if not ladder.get("complete", True) or value is None:
        return "not_evaluated"
    return f"{value:g}"


def build_datasheet(
    records: Sequence[Mapping[str, Any]],
    failures: Sequence[Mapping[str, Any]],
    cpu: Mapping[int, float | None],
    config: RunConfig,
    *,
    requested: int,
    done: int,
) -> dict[str, Any]:
    """The datasheet of a dataset: what it holds, how it was drawn, its label shares, cost and gates."""
    from life_model_gym.households import FACETS

    from .search import HEALTH

    n = len(records)
    seeds = sorted({int(r["household"]["seed"]) for r in records})
    by_household: dict[int, Mapping[str, Any]] = {}
    for r in records:
        by_household.setdefault(int(r["household"]["seed"]), r)
    results = [r["result"] for r in records]

    facets: dict[str, dict[str, dict[str, int]]] = {}
    for facet, values in FACETS.items():
        facets[facet] = {value: {"records": 0, "clear": 0} for value in values}
    for r in records:
        for facet, value in r["household"]["facets"].items():
            cell = facets.setdefault(facet, {}).setdefault(value, {"records": 0, "clear": 0})
            cell["records"] += 1
            cell["clear"] += r["result"]["basis"] == "clear"

    basis = Counter(res["basis"] for res in results)
    needed = [res for res in results if res["remedies"] is not None]
    sufficient = sum(1 for res in needed if res["remedies"]["sufficient"])
    headroom = [res["headroom"] for res in results if res["headroom"] is not None]
    retirement_values = [_headroom_value(ladder) for h in headroom for ladder in h["retirement"]]
    walked_headroom = [
        ladder for h in headroom for ladder in ([h["spending"]] if h["spending"] else []) + h["retirement"]
    ]
    left_out = Counter(name.split(":", 1)[0] for h in headroom for name in h.get("not_evaluated") or [])
    headroom_ladders = len(walked_headroom) + sum(left_out.values())
    cut_short = sum(1 for ladder in walked_headroom if _headroom_value(ladder) == "not_evaluated")

    ladders = [(kind, ladder) for res in results for kind, ladder in _walked_ladders(res)]
    broken = [(kind, ladder) for kind, ladder in ladders if int(ladder.get("violations", 0)) > 0]

    stages: dict[str, dict[str, Any]] = {}
    for stage in STAGES:
        states = Counter(r["stages"][stage] for r in records)
        applicable = n - states["not_applicable"]
        stopped_households = {int(r["household"]["seed"]) for r in records if r["stages"][stage] == "budget"}
        stages[stage] = {
            "states": {state: states[state] for state in STAGE_STATES},
            "applicable": applicable,
            "budget": states["budget"],
            "share_of_records": _share(states["budget"], n),
            "share_of_applicable": _share(states["budget"], applicable),
            "households": len(stopped_households),
            "share_of_households": _share(len(stopped_households), len(by_household)),
        }
    exhausted = sum(1 for r in by_household.values() if r["result"]["budget_exhausted"])

    labels = {kind: Counter() for kind in LABEL_KINDS}
    causes = {kind: Counter() for kind in LABEL_KINDS}
    for r in records:
        for kind, use in label_usability(r).items():
            labels[kind][use.state] += 1
            if use.cause is not None:
                causes[kind][use.cause] += 1

    trials = [int(r["result"]["trials"]) for r in by_household.values()]
    cpu_known = [float(v) for v in cpu.values() if v is not None]

    equivalent_share = _share(basis["equivalent"], n)
    no_viable_share = _share(basis["no_viable"], n)
    thin = sorted(
        f"{facet}={value} ({cell['clear']})"
        for facet, cells in facets.items()
        for value, cell in cells.items()
        if cell["clear"] < CLEAR_PER_FACET_VALUE_MIN
    )
    gates = [
        {
            "name": "equivalent_share",
            "rule": f"equivalent basis under {EQUIVALENT_MAX:.0%} of records",
            "value": equivalent_share,
            "pass": n > 0 and equivalent_share < EQUIVALENT_MAX,
        },
        {
            "name": "clear_per_facet_value",
            "rule": f"at least {CLEAR_PER_FACET_VALUE_MIN} clear-basis records for every facet value",
            "value": min((c["clear"] for cells in facets.values() for c in cells.values()), default=0),
            "short": thin,
            "pass": not thin,
        },
        {
            "name": "no_viable_share",
            "rule": f"no_viable basis under {NO_VIABLE_MAX:.0%} of records",
            "value": no_viable_share,
            "pass": n > 0 and no_viable_share < NO_VIABLE_MAX,
        },
    ]

    record_versions = sorted({int(r["record_version"]) for r in records})
    generator_versions = sorted({int(r["household"]["generator_version"]) for r in records})
    result_versions = sorted({int(r["search"]["result_version"]) for r in records})
    seeding = sorted({trial_seeding(r) for r in records}) or ["per_household"]
    return {
        "datasheet_version": 3,
        "versions": {"record": record_versions, "generator": generator_versions, "result": result_versions},
        "trial_seeding": {
            "rule": seeding[0] if len(seeding) == 1 else "mixed",
            "description": _SEEDING_TEXT[seeding[0]] if len(seeding) == 1 else "records of both rules",
        },
        "run": {
            "split": config.split,
            "root_seed": config.root_seed,
            "households": config.households,
            "profile_policy": config.profile_policy,
            "budget_name": config.budget_name,
            "budget": config.budget,
            "trial_seed": config.trial_seed,
            "scenario": SCENARIO,
        },
        "split_rule": {
            "buckets": {name: list(bounds) for name, bounds in SPLIT_BUCKETS.items()},
            "description": (
                "each household seed belongs to one split by a hash of the seed (bucket 0..999); a split's "
                "households are the seeds of household_seed(root_seed, i), i = 0, 1, ..., in its bucket"
            ),
        },
        "counts": {
            "households_requested": requested,
            "households_done": done,
            "households_with_records": len(seeds),
            "households_failed": len(failures),
            "households_missing": requested - done,
            "records": n,
        },
        "split_sizes": {config.split: {"households": len(seeds), "records": n}},
        "profiles": _counts(r["profile"]["name"] for r in records),
        "facets": facets,
        "basis": {b: {"count": basis[b], "share": _share(basis[b], n)} for b in ("clear", "equivalent", "no_viable")},
        "status_before": {
            h: _share(sum(1 for res in results if res["status_before"]["status"] == h), n) for h in HEALTH
        },
        "status_after": {h: _share(sum(1 for res in results if res["status_after"]["status"] == h), n) for h in HEALTH},
        "plan_steps": _counts(len(res["plan"]) for res in results),
        "next_step_families": _counts(_family(res["next_step"]) for res in results),
        "remedies": {
            "needed": len(needed),
            "share_needed": _share(len(needed), n),
            "sufficient": sufficient,
            "share_sufficient_of_needed": _share(sufficient, len(needed)),
            "not_evaluated": sum(1 for res in needed if not res["remedies"].get("complete", True)),
        },
        "headroom": {
            "on_track_records": len(headroom),
            "spending_pct": _counts(_headroom_value(h["spending"]) for h in headroom if h["spending"] is not None),
            "retirement_years": _counts(retirement_values),
            "ladders": headroom_ladders,
            "left_out": sum(left_out.values()),
            "share_left_out": _share(sum(left_out.values()), headroom_ladders),
            "left_out_by_lever": {lever: left_out[lever] for lever in ("spending", "retirement")},
            "cut_short": cut_short,
            "share_cut_short": _share(cut_short, headroom_ladders),
            "note": (
                "'not_evaluated' counts ladders the budget cut short (unknown, never zero); ladders the budget's "
                "headroom setting left out never ran and are counted in 'left_out', not in the value counts"
            ),
        },
        "violations": {
            "ladders": len(ladders),
            "with_violations": len(broken),
            "share_with_violations": _share(len(broken), len(ladders)),
            "trials": sum(int(ladder["violations"]) for _, ladder in broken),
            "by_kind": {
                kind: {
                    "ladders": sum(1 for k, _ in ladders if k == kind),
                    "with_violations": sum(1 for k, _ in broken if k == kind),
                }
                for kind in ("headroom", "remedy")
            },
            "note": (
                "a violation is a trial short at an earlier ladder level but not at a later one on the same seed: "
                "a break of the monotonicity the ladder walk's error bound rests on"
            ),
        },
        "budget": {
            "households_exhausted": exhausted,
            "share_households_exhausted": _share(exhausted, len(by_household)),
            "stages": stages,
        },
        "labels": {kind: dict(sorted(counter.items())) for kind, counter in labels.items()},
        "labels_not_evaluated": {
            kind: {cause: counter[cause] for cause in NOT_EVALUATED_CAUSES} for kind, counter in causes.items()
        },
        "failures": {
            "count": len(failures),
            "share": _share(len(failures), requested),
            "by_type": _counts(f["error_type"] for f in failures),
        },
        "cost": {
            "trials_per_household": _summary(trials),
            "cpu_seconds_per_household": _summary(cpu_known),
            "cpu_note": "CPU seconds of each household's search in its worker; the only machine-dependent numbers",
        },
        "gates": gates,
    }


#: What each trial-seeding rule of :func:`~life_model_gym.oracle.records.trial_seeding` means, for the datasheet.
_SEEDING_TEXT = {
    "per_household": (
        "each household's trial root seed is household_trial_root(run trial seed, household seed), a SHA-256 hash "
        "of the two: households are searched on economies of their own"
    ),
    "shared": (
        "every household's trial root seed is the run's trial seed (record version 2): all households are "
        "searched on the same simulated economies"
    ),
}


def datasheet_text(sheet: Mapping[str, Any]) -> str:
    """A short readable summary of a datasheet."""
    run, counts, versions_ = sheet["run"], sheet["counts"], sheet["versions"]
    # A datasheet without the field was written for a version-2 file, whose households shared one trial seed.
    seeding = sheet.get("trial_seeding") or {"rule": "shared", "description": _SEEDING_TEXT["shared"]}
    lines = [
        (
            f"Dataset: split {run['split']}, root seed {run['root_seed']}, {run['households']} households requested, "
            f"profiles {run['profile_policy']}, budget {run['budget_name']} ({run['budget'].get('max_trials')} "
            f"trials), trial seed {run['trial_seed']}"
        ),
        f"Trial seeds: {seeding['rule'].replace('_', '-')} ({seeding['description']})",
        f"Versions: record {versions_['record']}, generator {versions_['generator']}, result {versions_['result']}",
        (
            f"Households: {counts['households_with_records']} with records, {counts['households_failed']} failed, "
            f"{counts['households_missing']} not done; {counts['records']} records"
        ),
        "Profiles: " + ", ".join(f"{k} {v}" for k, v in sheet["profiles"].items()),
        "Basis: " + ", ".join(f"{k} {v['count']} ({v['share']:.1%})" for k, v in sheet["basis"].items()),
        "Status as written: " + ", ".join(f"{k} {v:.1%}" for k, v in sheet["status_before"].items()),
        "Status with plan:  " + ", ".join(f"{k} {v:.1%}" for k, v in sheet["status_after"].items()),
        "Plan steps: " + ", ".join(f"{k}: {v}" for k, v in sheet["plan_steps"].items()),
        "Next step: " + ", ".join(f"{k} {v}" for k, v in sheet["next_step_families"].items()),
    ]
    rem = sheet["remedies"]
    lines.append(
        f"Remedies: needed by {rem['needed']} ({rem['share_needed']:.1%}), sufficient for {rem['sufficient']} "
        f"({rem['share_sufficient_of_needed']:.1%} of those), {rem['not_evaluated']} not evaluated"
    )
    head = sheet["headroom"]
    lines.append(
        f"Headroom ({head['on_track_records']} on track): spending % "
        + ", ".join(f"{k}: {v}" for k, v in head["spending_pct"].items())
        + "; retirement years "
        + (", ".join(f"{k}: {v}" for k, v in head["retirement_years"].items()) or "none measured")
    )
    lines.append(
        f"Headroom ladders: {head['ladders']}; left out by the budget's headroom setting {head['left_out']} "
        f"({head['share_left_out']:.1%}: spending {head['left_out_by_lever']['spending']}, retirement "
        f"{head['left_out_by_lever']['retirement']}); cut short by the budget {head['cut_short']} "
        f"({head['share_cut_short']:.1%})"
    )
    vio = sheet["violations"]
    lines.append(
        f"Ladder monotonicity violations: {vio['with_violations']} of {vio['ladders']} ladders "
        f"({vio['share_with_violations']:.1%}), {vio['trials']} trials; "
        + ", ".join(f"{k} {v['with_violations']}/{v['ladders']}" for k, v in vio["by_kind"].items())
    )
    budget = sheet["budget"]
    lines.append(
        f"Budget hit: {budget['households_exhausted']} households ({budget['share_households_exhausted']:.1%}); "
        "records stopped by stage "
        + ", ".join(
            f"{k} {v['budget']} ({v['share_of_records']:.1%} of records, {v['budget']}/{v['applicable']} applicable)"
            for k, v in budget["stages"].items()
        )
    )
    lines.append(
        "Usable outputs: "
        + ", ".join(f"{kind} {c.get('usable', 0)}/{sum(c.values())}" for kind, c in sheet["labels"].items())
    )
    not_evaluated = {k: v for k, v in sheet["labels_not_evaluated"].items() if any(v.values())}
    if not_evaluated:
        lines.append(
            "Outputs not evaluated: "
            + ", ".join(
                f"{kind} " + " + ".join(f"{n} {cause.replace('_', ' ')}" for cause, n in c.items())
                for kind, c in not_evaluated.items()
            )
        )
    fail = sheet["failures"]
    lines.append(
        f"Failures: {fail['count']} ({fail['share']:.1%})"
        + (": " + ", ".join(f"{k} {v}" for k, v in fail["by_type"].items()) if fail["by_type"] else "")
    )
    cost = sheet["cost"]
    t, c = cost["trials_per_household"], cost["cpu_seconds_per_household"]
    lines.append(f"Trials per household: median {t['median']} ({t['min']} to {t['max']}), total {t['total']}")
    lines.append(f"CPU seconds per household: median {c['median']} ({c['min']} to {c['max']}), total {c['total']}")
    for gate in sheet["gates"]:
        extra = f"; short: {len(gate['short'])} values" if gate.get("short") else ""
        lines.append(
            f"Gate {gate['name']}: {'PASS' if gate['pass'] else 'FAIL'} ({gate['rule']}; {gate['value']}{extra})"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------------
# Reproducibility check
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifyResult:
    """One stored record regenerated: ``same``, ``differs`` or ``stale`` (made by other code versions, or before
    households had their own trial seeds, so this code cannot regenerate it)."""

    key: tuple[str, int, str]
    outcome: str
    detail: str = ""


def _first_difference(stored: str, fresh: str) -> str:
    at = next((i for i, (a, b) in enumerate(zip(stored, fresh)) if a != b), min(len(stored), len(fresh)))
    return f"first difference at character {at}: stored {stored[max(0, at - 30) : at + 30]!r}, regenerated {fresh[max(0, at - 30) : at + 30]!r}"


#: Why ``verify`` cannot regenerate a record of a version before per-household trial seeds.
PREDATES_PER_HOUSEHOLD_SEEDS = (
    "the file predates per-household trial seeds (record version {version}: every household was searched with the "
    "run's one trial seed {seed}); this version gives each household its own trial root and cannot regenerate it. "
    "The records still load; to check reproducibility, regenerate the dataset with `python -m life_model_gym.oracle.generate run`"
)


def regenerate_record(record: Record, search: SearchFn | None = None) -> str:
    """The record line the code now produces for a stored record's household, profiles, seeds and budget. A record
    made before per-household trial seeds raises :class:`~life_model_gym.oracle.records.RecordError` (it cannot be remade)."""
    data = record.data
    if trial_seeding(data) != "per_household":
        raise RecordError(
            PREDATES_PER_HOUSEHOLD_SEEDS.format(version=data["record_version"], seed=data["search"]["trial_root_seed"])
        )
    task = HouseholdTask(
        split=data["split"],
        seed=int(data["household"]["seed"]),
        profiles=tuple(data["search"]["profiles"]),
        trial_seed=int(data["search"]["run_trial_seed"]),
        budget=dict(data["search"]["budget"]),
        budget_name=data["search"]["budget_name"],
    )
    lines = household_records(task, search)
    name = data["profile"]["name"]
    return next(line for line in lines if json.loads(line)["profile"]["name"] == name)


def verify_dataset(
    path: str | os.PathLike, *, k: int = 3, pick_seed: int = 0, search: SearchFn | None = None
) -> list[VerifyResult]:
    """Regenerate ``k`` records chosen at random (by ``pick_seed``) from their seeds and compare bytes."""
    path = require_synthetic_source(path)
    with open(path, encoding="utf-8") as handle:
        lines = [line.rstrip("\n") for line in handle if line.strip()]
    chosen = sorted(random.Random(pick_seed).sample(range(len(lines)), min(k, len(lines))))
    now = versions()
    out = []
    with network_disabled():
        for index in chosen:
            stored = lines[index]
            try:
                record = load_record(stored)
            except RecordError as error:
                out.append(VerifyResult(("?", -1, "?"), "differs", f"line {index + 1} does not load: {error}"))
                continue
            if trial_seeding(record) != "per_household":
                seed = record.data["search"]["trial_root_seed"]
                detail = PREDATES_PER_HOUSEHOLD_SEEDS.format(version=record.data["record_version"], seed=seed)
                out.append(VerifyResult(record.key, "stale", detail))
                continue
            made = {
                "record": record.data["record_version"],
                "generator": record.data["household"]["generator_version"],
                "result": record.data["search"]["result_version"],
            }
            if made != now:
                stale = ", ".join(f"{k} {made[k]} (now {now[k]})" for k in now if made[k] != now[k])
                out.append(VerifyResult(record.key, "stale", f"made by other code versions: {stale}; regenerate"))
                continue
            household = record.data["household"]
            if spec_digest(draw_household(record.data["split"], household["seed"]).spec) != household["spec_digest"]:
                out.append(
                    VerifyResult(
                        record.key,
                        "differs",
                        "the generator now draws a different household for this seed under the same generator "
                        "version (a generator change without a GENERATOR_VERSION bump?); the search was not rerun",
                    )
                )
                continue
            fresh = regenerate_record(record, search)
            if fresh == stored:
                out.append(VerifyResult(record.key, "same"))
            else:
                out.append(VerifyResult(record.key, "differs", _first_difference(stored, fresh)))
    return out


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------


def _print(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _run_command(args: argparse.Namespace, config: RunConfig, out: Path, name: str, work: Path | None) -> int:
    def interrupted(signum, frame):  # SIGTERM flushes finished households like Ctrl-C
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupted)
    try:
        summary = run_dataset(
            config,
            out,
            name=name,
            work_dir=work,
            workers=args.workers,
            shard_size=args.shard_size,
            retry_failures=getattr(args, "retry_failures", False),
            max_failure_share=args.max_failure_share,
            log=None if args.quiet else _print,
        )
    except KeyboardInterrupt:
        _print("interrupted: finished households are saved; run the same command again to resume")
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(datasheet_text(summary.datasheet), end="")
    if not summary.ok:
        _print(
            f"failure share {summary.failure_share:.1%} is above {summary.max_failure_share:.1%}: "
            f"see {summary.dataset.name.removesuffix('.jsonl')}.failures.jsonl"
        )
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m life_model_gym.oracle.generate``: generate, resume or check a dataset of generated households."""
    parser = argparse.ArgumentParser(prog="python -m life_model_gym.oracle.generate", description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def run_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--workers", type=int, default=1, help="households searched at once (default 1)")
        p.add_argument("--work-dir", help="shards and manifest (default <out>/.work-<name>)")
        p.add_argument("--shard-size", type=int, default=8, help="finished households per shard (default 8)")
        p.add_argument(
            "--max-failure-share",
            type=float,
            default=MAX_FAILURE_SHARE,
            help=f"exit 1 when more households than this share fail (default {MAX_FAILURE_SHARE})",
        )
        p.add_argument("--quiet", action="store_true", help="no progress messages")

    run = commands.add_parser("run", help="generate or resume a dataset")
    run.add_argument("--split", required=True, choices=SPLITS)
    run.add_argument("--root-seed", type=int, required=True, help="root seed of the household seeds")
    run.add_argument("--households", type=int, required=True, help="number of households")
    run.add_argument("--profiles", choices=PROFILE_POLICIES, default="one", help="one per household (default) or all")
    run.add_argument(
        "--budget",
        default=default_budget_name(),
        choices=budget_names(),
        help=f"named search budget (default {default_budget_name()})",
    )
    run.add_argument(
        "--trial-seed",
        type=int,
        default=0,
        help="seed each household's own trial root is derived from (default 0)",
    )
    run.add_argument("--out", required=True, help="output directory")
    run.add_argument("--name", help="dataset file stem (default: the split)")
    run.add_argument("--retry-failures", action="store_true", help="search failed households again")
    run_options(run)

    sample = commands.add_parser(
        "sample", help=f"regenerate the checked-in sample ({DATA_DIR.name}/sample_train.jsonl)"
    )
    run_options(sample)

    verify = commands.add_parser("verify", help="regenerate k stored records from their seeds and compare bytes")
    verify.add_argument("dataset", help="a dataset .jsonl file")
    verify.add_argument("-k", type=int, default=3, help="records to regenerate (default 3)")
    verify.add_argument("--pick-seed", type=int, default=0, help="seed of the random choice (default 0)")

    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            results = verify_dataset(args.dataset, k=args.k, pick_seed=args.pick_seed)
            for result in results:
                split, seed, profile = result.key
                print(f"{result.outcome:8s} {split} household {seed} {profile} {result.detail}".rstrip())
            return 0 if results and all(r.outcome == "same" for r in results) else 1
        if args.command == "sample":
            config = RunConfig(
                split=SAMPLE["split"],
                root_seed=SAMPLE["root_seed"],
                households=SAMPLE["households"],
                profile_policy=SAMPLE["profile_policy"],
                budget_name=SAMPLE["budget"] or default_budget_name(),
                trial_seed=SAMPLE["trial_seed"],
            )
            if args.work_dir:
                return _run_command(args, config, DATA_DIR, SAMPLE["name"], Path(args.work_dir))
            work = Path(tempfile.mkdtemp(prefix="life-model-sample-"))
            code = _run_command(args, config, DATA_DIR, SAMPLE["name"], work)
            if code != 130:
                shutil.rmtree(work, ignore_errors=True)
            else:
                _print(f"the work directory {work} is kept; pass --work-dir {work} to resume")
            return code
        config = RunConfig(
            split=args.split,
            root_seed=args.root_seed,
            households=args.households,
            profile_policy=args.profiles,
            budget_name=args.budget,
            trial_seed=args.trial_seed,
        )
        return _run_command(
            args, config, Path(args.out), args.name or args.split, Path(args.work_dir) if args.work_dir else None
        )
    except (RunMismatchError, ValueError) as error:
        _print(f"error: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
