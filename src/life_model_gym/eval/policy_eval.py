# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Score decision policies on a named split of generated households, on common random numbers.

``python -m life_model_gym.eval.policy_eval POLICY [POLICY ...] [--compare POLICY ...] --split validation|test|heldout_combo|
heldout_economy [--households 60] [--trials-per-household 4] [--profile balanced|mixed|NAME] [--root-seed 0]
[--trial-root-seed 1] [--status-trials 0] [--cadence year|month] [--workers 1] [--out FILE] [--json]``

A ``POLICY`` is a built-in name (:data:`BUILTIN_POLICIES`), a rule-policy JSON written by
:mod:`life_model_gym.train.tune_rules`, or a neural policy (a model directory, or its ``model.zip``) written by
:mod:`life_model_gym.train.train_policy`. Every path goes through :func:`life_model_gym.guards.require_synthetic_source`.

**The cadence.** ``--cadence month`` plays every policy in the monthly environment (an edit loop before every
simulated month, :mod:`life_model_gym.envs.spec_env`). A built-in policy then decides every month. A saved policy records the
cadence it was made for (a file without one is yearly) and is refused for another: ``yearly:POLICY`` plays a
yearly rule-like policy in the monthly environment as the yearly environment plays it
(:class:`~life_model_gym.baselines.policies.YearlyReplay`), so the two cadences can be compared on the same futures.

**The episodes.** The households are the first ``--households`` seeds of the split drawn from ``--root-seed`` by the
dataset generator's rule (:func:`life_model_gym.households.splits.split_household_seeds`, :func:`~life_model_gym.households.splits.draw_household`:
the environment's own rule, so ``heldout_economy`` households run under the held-out economy exactly as the dataset
gives it them, and ``heldout_combo`` households are held-out facet combinations). Each household gets its own
``--trials-per-household`` trial seeds (:func:`episode_trial_seeds`, from ``--trial-root-seed`` and the household
seed, never a reference seed) and one profile: the named one, or with ``mixed`` the one the dataset assigns the
household (:func:`life_model_gym.households.splits.profiles_for`). Every policy plays every one of these (household, trial seed,
profile) episodes, so all policies meet the same futures (common random numbers).

**What is reported**, all in utility units (about one year of reference consumption):

* each policy's mean paired difference against the household as written (its utility minus the as-written utility
  on the same future), the standard error over households and a household-bootstrap 95% interval;
* each policy against each ``--compare`` policy, paired on identical futures (the as-written utility cancels: the
  difference is the two policies' utilities);
* the share of futures with any shortfall year under the household as written and under each policy;
* the mean change of real lifetime living spending against the household as written on the same future;
* the same differences by the household's status as written (``on_track``, ``at_risk``, ``failing``): the search's
  status rule (:func:`life_model_gym.oracle.search.shortfall_status`, the share of futures with a shortfall and its exact 90%
  interval against the profile's tolerance) applied to the household as written on these futures, or on
  ``--status-trials`` further as-written futures when given. A count of futures has a resolution (the smallest
  share it can show); with 4 futures no household can be shown ``on_track``, and the report says so.

**Minimum sizes.** A difference is called ``better`` or ``worse`` only when its interval excludes 0 *and* it rests on
at least :data:`MIN_VERDICT_EPISODES` paired episodes from at least :data:`MIN_VERDICT_HOUSEHOLDS` households;
below that the report prints the numbers and says that no verdict is given and why.

Episodes run in this process, or with ``--workers N`` in ``N`` spawned processes, one household per task (each worker
loads the policies and owns its environment and cache). Results do not depend on the number of workers.
"""

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from life_model_gym.envs.episodes import episode_trial_seeds, evaluation_episodes, reserved_seeds
from life_model_gym.paths import REPORTS

__all__ = [
    "BUILTIN_POLICIES",
    "EVAL_SPLITS",
    "MIN_VERDICT_EPISODES",
    "MIN_VERDICT_HOUSEHOLDS",
    "LoadedPolicy",
    "evaluate_policies",
    "fixed_policies",
    "format_report",
    "load_policy",
    "main",
    "verdict",
]

#: The splits a policy is scored on (training households are never an evaluation set).
EVAL_SPLITS = ("validation", "test", "heldout_combo", "heldout_economy")
#: The fewest paired episodes a better/worse verdict rests on.
MIN_VERDICT_EPISODES = 200
#: The fewest households a better/worse verdict rests on.
MIN_VERDICT_HOUSEHOLDS = 40
#: Mixed into the trial root of the futures ``--status-trials`` adds, so they never repeat an episode's.
_STATUS_STREAM = "status"
#: Built-in policies by name: the ones of :func:`fixed_policies` and a uniformly random one.
BUILTIN_POLICIES = (
    "as_written",
    "spend-10_always",
    "spend+10_if_fundge15",
    "spend-10_if_fundlt15",
    "equity60_always",
    "threshold_default",
    "random",
)


# --------------------------------------------------------------------------------------------------
# Episodes
# --------------------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------------------


@dataclass
class LoadedPolicy:
    """A policy ready to play: the :class:`~life_model_gym.baselines.policies.Policy`, the lever set its actions are laid out for
    (``"all"`` for a rule-like policy, which acts by slot name), a label and what its file said about it."""

    policy: Any
    levers: str
    label: str
    source: str
    meta: dict[str, Any] = field(default_factory=dict)
    #: The lever catalogue it was trained on (:mod:`life_model_gym.envs.layout`).
    catalogue: str = "none"


#: The prefix that replays a yearly policy in the monthly environment (:class:`~life_model_gym.baselines.policies.YearlyReplay`).
YEARLY_PREFIX = "yearly:"


def fixed_policies() -> dict[str, Any]:
    """The built-in rules, by name."""
    from life_model_gym.baselines.policies import AsWritten, Constant, FixedRule, ThresholdPolicy

    return {
        "as_written": AsWritten(),
        "spend-10_always": Constant(spend=-10),
        "spend+10_if_fundge15": FixedRule("spend:hh:10@if-fundge15"),
        "spend-10_if_fundlt15": FixedRule("spend:hh:-10@if-fundlt15"),
        "equity60_always": Constant(equity=60),
        "threshold_default": ThresholdPolicy(),
    }


def load_policy(descriptor: str, cadence: str = "year") -> LoadedPolicy:
    """A built-in name, a rule-policy JSON or a neural-policy directory (or its ``model.zip``), for ``cadence``; with
    ``cadence="month"``, ``yearly:<descriptor>`` replays a yearly rule-like policy monthly. A saved policy made for
    another cadence is refused."""
    if descriptor.startswith(YEARLY_PREFIX):
        if cadence != "month":
            raise ValueError(f"{descriptor!r}: the {YEARLY_PREFIX!r} prefix replays a yearly policy with cadence month")
        from life_model_gym.baselines.policies import YearlyReplay

        inner = load_policy(descriptor[len(YEARLY_PREFIX) :], "year")
        replay = YearlyReplay(inner.policy, name=f"{inner.label}_yearly")
        return LoadedPolicy(replay, "all", replay.name, descriptor, inner.meta)
    if descriptor in BUILTIN_POLICIES:
        from life_model_gym.baselines.policies import RandomPolicy

        policy = RandomPolicy(seed=0) if descriptor == "random" else fixed_policies()[descriptor]
        return LoadedPolicy(policy, "all", descriptor, descriptor)
    from life_model_gym.guards import require_synthetic_source

    path = Path(require_synthetic_source(descriptor))
    if path.suffix == ".json" and path.is_file():
        from life_model_gym.train.wide_rule import is_wide_rule_file, load_wide_rule

        if is_wide_rule_file(path):
            policy, data = load_wide_rule(path, cadence=cadence)
            return LoadedPolicy(policy, "all", path.stem, str(path), data)
        from life_model_gym.train.tune_rules import load_rule_policy

        policy, data = load_rule_policy(path, cadence=cadence)
        return LoadedPolicy(policy, "all", path.stem, str(path), data)
    if path.is_dir() or path.suffix == ".zip":
        from life_model_gym.train.train_policy import load_neural_policy

        policy, manifest = load_neural_policy(path, cadence=cadence)
        label = (path if path.is_dir() else path.parent).name
        return LoadedPolicy(
            policy,
            manifest["config"]["levers"],
            label,
            str(path),
            manifest,
            manifest["config"].get("catalogue", "none"),
        )
    raise ValueError(
        f"{descriptor!r} is not a built-in policy ({', '.join(BUILTIN_POLICIES)}), a rule-policy .json or a neural "
        "policy directory"
    )


# --------------------------------------------------------------------------------------------------
# Playing (one household per task)
# --------------------------------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _cache(reference_trials: int):
    from life_model_gym.envs.spec_env import SimulationCache

    key = ("cache", reference_trials)
    if key not in _WORKER:
        _WORKER[key] = SimulationCache(reference_trials=reference_trials)
    return _WORKER[key]


def _env(split: str, levers: str, reference_trials: int, cadence: str = "year", catalogue: str = "none"):
    from life_model_gym.envs.layout import policy_env_config
    from life_model_gym.envs.sampled_env import SampledEnv

    key = ("env", split, levers, reference_trials, cadence, catalogue)
    if key not in _WORKER:
        config = policy_env_config(
            levers=levers,
            cadence=cadence,
            catalogue=catalogue,
            split=split,
            reward="paired",
            reference_trials=reference_trials,
        )
        _WORKER[key] = SampledEnv(config, cache=_cache(reference_trials))
    return _WORKER[key]


def _loaded(descriptor: str, cadence: str = "year") -> LoadedPolicy:
    key = ("policy", descriptor, cadence)
    if key not in _WORKER:
        _WORKER[key] = load_policy(descriptor, cadence)
    return _WORKER[key]


def _living(record: Any) -> float:
    return float(sum(record.living_or_total))


def _play_household(task: Mapping[str, Any]) -> dict[str, Any]:
    """Every policy of the task on one household's episodes: per policy and episode the paired difference, whether
    the future had a shortfall and the lifetime living spending; the same for the household as written."""
    from life_model_gym.baselines.policies import play_episode
    from life_model_gym.guards import network_disabled
    from life_model_gym.households.splits import draw_household

    split, household_seed, rt = task["split"], int(task["household_seed"]), int(task["reference_trials"])
    cadence = task.get("cadence", "year")
    with network_disabled():
        cache = _cache(rt)
        out: dict[str, Any] = {"household_seed": household_seed, "policies": {}, "as_written": [], "status": None}
        for descriptor in task["policies"]:
            loaded = _loaded(descriptor, cadence)
            policy = loaded.policy
            if descriptor == "random":  # its own stream per household, whatever ran before in the worker
                from life_model_gym.baselines.policies import RandomPolicy

                policy = RandomPolicy(seed=household_seed)
            env = _env(split, loaded.levers, rt, cadence, loaded.catalogue)
            rows = []
            for trial_seed, profile in task["episodes"]:
                episode, info = play_episode(
                    env,
                    policy,
                    {"household_seed": household_seed, "trial_seed": int(trial_seed), "profile": profile},
                )
                rows.append(
                    {
                        "paired": episode.paired,
                        "utility": episode.utility,
                        "shortfall": bool(info["record"].shortfall_years),
                        "living": _living(info["record"]),
                    }
                )
            out["policies"][descriptor] = rows
        household = cache.household(draw_household(split, household_seed).spec)
        for trial_seed, _ in task["episodes"]:
            record = cache.as_written(household, int(trial_seed))
            out["as_written"].append({"shortfall": bool(record.shortfall_years), "living": _living(record)})
        status_seeds = task.get("status_seeds") or []
        if status_seeds:
            out["status"] = sum(bool(cache.as_written(household, int(s)).shortfall_years) for s in status_seeds)
            out["status_trials"] = len(status_seeds)
    return out


def _run_tasks(tasks: Sequence[Mapping[str, Any]], workers: int) -> list[dict[str, Any]]:
    if workers <= 1 or len(tasks) <= 1:
        return [_play_household(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=get_context("spawn")) as pool:
        return list(pool.map(_play_household, tasks))


# --------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------


def verdict(summary: Mapping[str, Any]) -> tuple[str | None, str]:
    """``(verdict, reason)``: ``better`` / ``worse`` / ``no clear difference``, or None with the reason when the
    summary rests on fewer than the minimum episodes or households."""
    episodes, households = int(summary["episodes"]), int(summary["households"])
    if episodes < MIN_VERDICT_EPISODES or households < MIN_VERDICT_HOUSEHOLDS:
        return None, (
            f"no verdict: {episodes} paired episodes on {households} households; a verdict needs at least "
            f"{MIN_VERDICT_EPISODES} episodes and {MIN_VERDICT_HOUSEHOLDS} households"
        )
    lo, hi = summary.get("lo"), summary.get("hi")
    if lo is None or hi is None:
        return None, "no verdict: no interval"
    if lo > 0:
        return "better", "the 95% interval is above 0"
    if hi < 0:
        return "worse", "the 95% interval is below 0"
    return "no clear difference", "the 95% interval contains 0"


def _summarize(pairs: Sequence[tuple[Any, float]], *, bootstrap: int, seed: int) -> dict[str, Any]:
    """Mean, standard errors over episodes and households, and the household-bootstrap interval of
    ``(household, value)`` pairs."""
    from life_model_gym.reward.bootstrap import household_interval

    values = np.array([v for _, v in pairs], dtype=float)
    groups: dict[Any, list[float]] = {}
    for household, value in pairs:
        groups.setdefault(household, []).append(float(value))
    means = np.array([np.mean(v) for v in groups.values()], dtype=float)
    n, h = len(values), len(means)
    interval = household_interval(list(pairs), bootstrap=bootstrap, seed=seed) if n else {"lo": None, "hi": None}
    return {
        "episodes": n,
        "households": h,
        "mean": float(values.mean()) if n else math.nan,
        "se_episode": float(values.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan,
        "se_household": float(means.std(ddof=1) / math.sqrt(h)) if h > 1 else math.nan,
        "lo": interval["lo"],
        "hi": interval["hi"],
    }


def _with_verdict(summary: dict[str, Any]) -> dict[str, Any]:
    summary["verdict"], summary["verdict_reason"] = verdict(summary)
    return summary


def evaluate_policies(
    policies: Sequence[str],
    *,
    split: str,
    households: int,
    trials_per_household: int,
    profile: str = "balanced",
    compare: Sequence[str] = (),
    root_seed: int = 0,
    trial_root_seed: int = 1,
    status_trials: int = 0,
    workers: int = 1,
    reference_trials: int | None = None,
    bootstrap: int = 2000,
    cadence: str = "year",
) -> dict[str, Any]:
    """Score ``policies`` (and the ``compare`` policies) on one split (see the module docstring); returns the
    numbers :func:`format_report` prints. ``cadence="month"`` plays them in the monthly environment (the report
    then carries ``"cadence": "month"``)."""
    from life_model_gym.envs.spec_env import REFERENCE_TRIALS
    from life_model_gym.oracle.search import shortfall_status
    from life_model_gym.reward.objective import get_profile
    from life_model_gym.reward.stats import proportion_interval

    if split not in EVAL_SPLITS:
        raise ValueError(f"split must be one of {EVAL_SPLITS}, got {split!r} (training households are never scored)")
    if households < 1 or trials_per_household < 1:
        raise ValueError("households and trials per household must be at least 1")
    rt = int(reference_trials or REFERENCE_TRIALS)
    reserved = reserved_seeds(rt)
    descriptors = list(dict.fromkeys([*policies, *compare]))
    labels = {d: load_policy(d, cadence).label for d in descriptors}
    episodes = evaluation_episodes(
        split,
        households,
        trials_per_household,
        profile,
        root_seed=root_seed,
        trial_root_seed=trial_root_seed,
        reserved=reserved,
    )
    tasks = []
    for household, eps in episodes:
        status_seeds = []
        if status_trials:
            used = set(reserved) | {s for s, _ in eps}
            status_seeds = episode_trial_seeds(
                f"{int(trial_root_seed)}:{_STATUS_STREAM}", household, status_trials, sorted(used)
            )
        tasks.append(
            {
                "split": split,
                "household_seed": household,
                "episodes": eps,
                "policies": descriptors,
                "reference_trials": rt,
                "status_seeds": status_seeds,
                "cadence": cadence,
            }
        )
    results = _run_tasks(tasks, workers)

    statuses: dict[int, Any] = {}
    for (household, eps), result in zip(episodes, results):
        prof = get_profile(eps[0][1])
        if status_trials:
            k, n = int(result["status"]), int(result["status_trials"])
        else:
            k, n = sum(row["shortfall"] for row in result["as_written"]), len(eps)
        statuses[household] = shortfall_status(k, n, prof)

    def pairs(descriptor: str, of: str = "paired", minus: str | None = None, by: str | None = None):
        out = []
        for (household, _), result in zip(episodes, results):
            if by is not None and statuses[household].status != by:
                continue
            for i, row in enumerate(result["policies"][descriptor]):
                value = row[of]
                if minus is not None:
                    value -= result["policies"][minus][i][of]
                out.append((household, float(value)))
        return out

    def spending(descriptor: str):
        out = []
        for (household, _), result in zip(episodes, results):
            for row, written in zip(result["policies"][descriptor], result["as_written"]):
                change = row["living"] / written["living"] - 1.0 if written["living"] > 0 else 0.0
                out.append((household, change))
        return out

    n_episodes = sum(len(eps) for _, eps in episodes)
    written_short = sum(row["shortfall"] for r in results for row in r["as_written"])
    report: dict[str, Any] = {
        "split": split,
        "households": len(episodes),
        "trials_per_household": int(trials_per_household),
        "episodes": n_episodes,
        "profile": profile,
        "root_seed": int(root_seed),
        "trial_root_seed": int(trial_root_seed),
        "reference_trials": rt,
        "status_trials": int(status_trials),
        "household_seeds": [h for h, _ in episodes],
        "policies": {},
        "comparisons": [],
        "as_written": {
            "shortfall_share": written_short / n_episodes if n_episodes else math.nan,
            "shortfall_interval": list(_share_interval(written_short, n_episodes, proportion_interval)),
        },
        "status": {},
    }
    if cadence != "year":
        report["cadence"] = cadence
    for descriptor in descriptors:
        short = sum(row["shortfall"] for r in results for row in r["policies"][descriptor])
        summary = _with_verdict(_summarize(pairs(descriptor), bootstrap=bootstrap, seed=0))
        summary.update(
            label=labels[descriptor],
            source=descriptor,
            shortfall_share=short / n_episodes if n_episodes else math.nan,
            shortfall_interval=list(_share_interval(short, n_episodes, proportion_interval)),
            spending_change=_summarize(spending(descriptor), bootstrap=bootstrap, seed=0),
            mean_utility=float(np.mean([v for _, v in pairs(descriptor, of="utility")])),
        )
        report["policies"][descriptor] = summary
    for descriptor in policies:
        for other in compare:
            if other == descriptor:
                continue
            summary = _with_verdict(_summarize(pairs(descriptor, minus=other), bootstrap=bootstrap, seed=0))
            summary.update(policy=labels[descriptor], against=labels[other], source=descriptor, other=other)
            report["comparisons"].append(summary)
    resolution = None
    for status in ("on_track", "at_risk", "failing"):
        members = [h for h in statuses if statuses[h].status == status]
        block: dict[str, Any] = {"households": len(members), "policies": {}}
        for descriptor in descriptors:
            block["policies"][descriptor] = _with_verdict(
                _summarize(pairs(descriptor, by=status), bootstrap=bootstrap, seed=0)
            )
        report["status"][status] = block
    if statuses:
        any_status = next(iter(statuses.values()))
        resolution = any_status.resolution
        report["status_resolution"] = resolution
        report["status_trials_used"] = any_status.trials
        report["on_track_reachable"] = any(s.resolution <= s.tolerance for s in statuses.values())
    return report


def _share_interval(k: int, n: int, proportion_interval) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = proportion_interval(int(k), int(n), 0.95)
    return (float(p.low), float(p.high))


# --------------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------------


def _f(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "-"
    return f"{value:.{digits}f}"


def _interval(summary: Mapping[str, Any]) -> str:
    if summary.get("lo") is None:
        return "-"
    return f"[{_f(summary['lo'])}, {_f(summary['hi'])}]"


def format_report(report: Mapping[str, Any]) -> str:
    """The numbers of :func:`evaluate_policies` as text."""
    lines = [
        "Policy evaluation on common random numbers"
        + (" (monthly decisions)" if report.get("cadence") == "month" else ""),
        "",
        (
            f"Split {report['split']}: the first {report['households']} households from root seed "
            f"{report['root_seed']}, {report['trials_per_household']} futures each (trial root "
            f"{report['trial_root_seed']}), profile {report['profile']}: {report['episodes']} paired episodes."
        ),
        "Utility units: about one year of reference consumption. Intervals: household bootstrap, 95%.",
        "",
        "Against the household as written (policy utility minus as-written utility on the same future)",
        f"  {'policy':<28}{'mean':>9}{'SE(hh)':>9}  {'95% interval':<20} verdict",
    ]
    reasons = set()
    for summary in report["policies"].values():
        word = summary["verdict"] or "-"
        if summary["verdict"] is None:
            reasons.add(summary["verdict_reason"])
        lines.append(
            f"  {summary['label']:<28}{_f(summary['mean']):>9}{_f(summary['se_household']):>9}  "
            f"{_interval(summary):<20} {word}"
        )
    if report["comparisons"]:
        lines += ["", "Policy against policy (paired on identical futures)"]
        lines.append(f"  {'policy - comparison':<44}{'mean':>9}{'SE(hh)':>9}  {'95% interval':<20} verdict")
        for summary in report["comparisons"]:
            word = summary["verdict"] or "-"
            if summary["verdict"] is None:
                reasons.add(summary["verdict_reason"])
            name = f"{summary['policy']} - {summary['against']}"
            lines.append(
                f"  {name:<44}{_f(summary['mean']):>9}{_f(summary['se_household']):>9}  {_interval(summary):<20} {word}"
            )
    written = report["as_written"]
    lines += [
        "",
        "Futures with any shortfall year (95% exact interval)",
        (
            f"  {'as written':<28}{_f(written['shortfall_share'] * 100, 1):>7}%  "
            f"[{_f(written['shortfall_interval'][0] * 100, 1)}, {_f(written['shortfall_interval'][1] * 100, 1)}]"
        ),
    ]
    for summary in report["policies"].values():
        lo, hi = summary["shortfall_interval"]
        lines.append(
            f"  {summary['label']:<28}{_f(summary['shortfall_share'] * 100, 1):>7}%  "
            f"[{_f(lo * 100, 1)}, {_f(hi * 100, 1)}]"
        )
    lines += ["", "Change of real lifetime living spending against as written (mean over futures)"]
    for summary in report["policies"].values():
        change = summary["spending_change"]
        lines.append(
            f"  {summary['label']:<28}{_f(change['mean'] * 100, 2):>8}%  "
            f"[{_f(change['lo'] * 100 if change['lo'] is not None else None, 2)}, "
            f"{_f(change['hi'] * 100 if change['hi'] is not None else None, 2)}]"
        )
    trials = report.get("status_trials_used")
    source = f"{trials} further as-written futures" if report["status_trials"] else f"these {trials} futures"
    lines += [
        "",
        (
            f"By status as written (the search's rule on {source} per household; resolution "
            f"{_f((report.get('status_resolution') or 0) * 100, 1)}%)"
        ),
    ]
    if not report.get("on_track_reachable", True):
        lines.append(
            "  note: at this many futures no household can be shown on_track (the resolution is above every "
            "tolerance); use --status-trials 64 for the search's status"
        )
    for status, block in report["status"].items():
        lines.append(f"  {status}: {block['households']} households")
        for descriptor, summary in block["policies"].items():
            if not summary["episodes"]:
                continue
            label = report["policies"][descriptor]["label"]
            lines.append(
                f"    {label:<26}{_f(summary['mean']):>9}{_f(summary['se_household']):>9}  {_interval(summary):<20} "
                f"{summary['verdict'] or '-'}"
            )
            if summary["verdict"] is None:
                reasons.add(summary["verdict_reason"])
    if reasons:
        lines += ["", "Verdicts withheld:"]
        lines += [f"  {reason}" for reason in sorted(reasons)]
    return "\n".join(lines) + "\n"


def _default_out(args: argparse.Namespace) -> Path:
    name = "_".join(Path(p).stem.replace(".", "_").replace(":", "_") for p in args.policy)[:80]
    suffix = "_month" if args.cadence == "month" else ""
    return REPORTS / (
        f"policy_eval_{name}_{args.split}_h{args.households}_t{args.trials_per_household}_r{args.root_seed}_"
        f"s{args.trial_root_seed}_{args.profile}{suffix}.txt"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.eval.policy_eval", description=__doc__.splitlines()[0]
    )
    parser.add_argument("policy", nargs="+", help="built-in name, rule-policy .json or neural-policy directory")
    parser.add_argument("--compare", action="append", default=[], help="a policy to compare against (repeatable)")
    parser.add_argument("--split", required=True, choices=EVAL_SPLITS)
    parser.add_argument("--households", type=int, default=60)
    parser.add_argument("--trials-per-household", type=int, default=4)
    parser.add_argument("--profile", default="balanced", help="a profile name, or mixed (the dataset's per household)")
    parser.add_argument("--root-seed", type=int, default=0)
    parser.add_argument("--trial-root-seed", type=int, default=1)
    parser.add_argument("--status-trials", type=int, default=0, help="as-written futures for the status (0: these)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cadence", default="year", choices=("year", "month"), help="decisions per year or per month")
    parser.add_argument(
        "--reference-trials", type=int, default=None, help="trials of each household's reference (default 16)"
    )
    parser.add_argument("--out", default=None, help="report file (default reports/tmp/policy_eval_<...>.txt)")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON instead of the text report")
    args = parser.parse_args(argv)
    from life_model_gym.guards import network_disabled, require_synthetic_source

    out = require_synthetic_source(Path(args.out) if args.out else _default_out(args))
    with network_disabled():
        report = evaluate_policies(
            args.policy,
            split=args.split,
            households=args.households,
            trials_per_household=args.trials_per_household,
            profile=args.profile,
            compare=args.compare,
            root_seed=args.root_seed,
            trial_root_seed=args.trial_root_seed,
            status_trials=args.status_trials,
            workers=args.workers,
            reference_trials=args.reference_trials,
            cadence=args.cadence,
        )
    text = format_report(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n" if args.json else text)
    if not args.json:
        sys.stdout.write(f"written to {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
