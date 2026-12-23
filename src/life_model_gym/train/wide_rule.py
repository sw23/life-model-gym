# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The wide rule: its parameter space, its tuning on generated households and its plain-JSON file. The adviser's trade-off
remedies are parts of the rule tuned here (:mod:`life_model_gym.baselines.adviser.tradeoffs`).

``python -m life_model_gym.train.wide_rule [--seed 0] [--generations 12] [--candidates 24] [--households 32] [--futures 4]
[--val-households 150] [--val-futures 4] [--profile balanced] [--workers 4] [--name NAME] [--checkpoints DIR]
[--reports DIR]``

**The rule** (:class:`~life_model_gym.baselines.policies.WideRule`, decided yearly) is
:class:`~life_model_gym.baselines.policies.ThresholdPolicy`'s 11 parameters (spending by funding band, stock share by age and
funding) and five more: a due retirement is delayed while funding is below ``retire_below`` years, at most ``retire_max``
times per adult; Social Security is claimed from ``claim_age``, or while funding is below ``claim_below`` years; a
scheduled Roth conversion is skipped while funding is below ``roth_below`` years. At :func:`default_params` the five never
act and the rule is ``ThresholdPolicy``'s defaults. A value the masks forbid is left as written.

**Tuning** (:func:`tune_wide_rule`) is :mod:`life_model_gym.train.tune_rules`'s: the same cross-entropy loop and settings,
training batches (a function of the seed and the generation) and validation set. The returned vector is the validated one
with the best validation mean.

**Files** (:func:`save_wide_rule`, :func:`load_wide_rule`): plain JSON with :data:`WIDE_FORMAT`, the parameters by name, the
bounds, the code versions, the run's settings and seeds, and a SHA-256 checksum of the rest; a file whose checksum does not
match is refused, nothing is pickled. :func:`life_model_gym.eval.policy_eval.load_policy` loads them by their format.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from life_model_gym.baselines.policies import WideRule
from life_model_gym.paths import CHECKPOINTS as ALL_CHECKPOINTS
from life_model_gym.paths import REPORTS

__all__ = [
    "WIDE_FORMAT",
    "WideRuleError",
    "default_params",
    "is_wide_rule_file",
    "load_wide_rule",
    "make_rule",
    "save_wide_rule",
    "space",
    "tune_wide_rule",
]

WIDE_FORMAT = "life-model-wide-rule"
WIDE_FORMAT_VERSION = 1


CHECKPOINTS = ALL_CHECKPOINTS / "wide"


class WideRuleError(ValueError):
    """A wide-rule file this code cannot use as it is."""


# --------------------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------------------


def _table() -> list[tuple[str, float, float, float]]:
    """``(name, default, low, high)`` of every parameter."""
    from life_model_gym.baselines.policies import _THRESHOLD_PARAMS

    return list(_THRESHOLD_PARAMS) + list(WideRule.EXTRA)


def space():
    """The rule's :class:`~life_model_gym.train.tune_rules.ParamSpace`: ``ThresholdPolicy``'s
    (:func:`~life_model_gym.train.tune_rules.threshold_space`), a categorical delay count, and everything else continuous."""
    from .tune_rules import ParamSpace, threshold_space

    base = threshold_space()
    names, _, low, high = zip(*_table())
    categorical = (*base.categorical, ("retire_max", (1.0, 2.0, 3.0)))
    return ParamSpace(
        tuple(names),
        tuple(map(float, low)),
        tuple(map(float, high)),
        categorical=categorical,
        ordered=base.ordered,
        bands=base.bands,
    )


def default_params() -> np.ndarray:
    """The starting vector: ``ThresholdPolicy``'s defaults with every added rule off."""
    return np.array([d for _, d, _, _ in _table()], dtype=float)


def make_rule(params: Sequence[float], name: str = "wide") -> WideRule:
    """The rule of a flat parameter vector (:func:`space` order), clipped to the bounds."""
    table = _table()
    values = np.asarray(params, dtype=float).reshape(-1)
    if values.shape[0] != len(table):
        raise ValueError(f"expected {len(table)} parameters, got {values.shape[0]}")
    if not np.all(np.isfinite(values)):
        raise ValueError("parameters must be finite")
    return WideRule({n: float(np.clip(v, lo, hi)) for (n, _, lo, hi), v in zip(table, values)}, name=name)


# --------------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------------


def save_wide_rule(path: str | Path, params: Sequence[float], fields: Mapping[str, Any]) -> Path:
    """Write the rule as plain JSON with ``fields`` and a checksum of the rest. Returns the path."""
    from life_model_gym.envs.spec_env import REFERENCE_ROOT_SEED, REFERENCE_TRIALS
    from life_model_gym.oracle.generate import versions

    from .tune_rules import _atomic_write, _checksum

    sp = space()
    values = sp.repair(np.asarray(params, dtype=float))
    data = {
        **dict(fields),
        "format": WIDE_FORMAT,
        "format_version": WIDE_FORMAT_VERSION,
        "cadence": "year",
        "params": {n: float(v) for n, v in zip(sp.names, values)},
        "bounds": {n: [lo, hi] for n, lo, hi in zip(sp.names, sp.low, sp.high)},
        "versions": versions(),
        "environment": {
            "reference_trials": fields.get("reference_trials", REFERENCE_TRIALS),
            "reference_root_seed": REFERENCE_ROOT_SEED,
            "scenario": "stochastic",
        },
    }
    data["checksum"] = _checksum(data)
    out = Path(path)
    _atomic_write(out, json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return out


def is_wide_rule_file(path: str | Path) -> bool:
    """Whether ``path`` is a JSON file of :data:`WIDE_FORMAT` (any other content, or no JSON, is not)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("format") == WIDE_FORMAT


def load_wide_rule(path: str | Path, cadence: str = "year") -> tuple[WideRule, dict[str, Any]]:
    """``(policy, the file's data)``; refuses a path in a private directory, another format, a checksum that does not
    match, parameters that are not the rule's or outside their bounds, and any cadence but yearly.
    Other code versions only warn."""
    import warnings

    from life_model_gym.guards import require_synthetic_source
    from life_model_gym.oracle.generate import versions

    from .tune_rules import _checksum

    file = Path(require_synthetic_source(path))

    def bad_constant(value: str) -> Any:
        raise WideRuleError(f"{file}: non-finite number {value}")

    try:
        data = json.loads(file.read_text(encoding="utf-8"), parse_constant=bad_constant)
    except json.JSONDecodeError as error:
        raise WideRuleError(f"{file} is not JSON: {error}") from None
    if not isinstance(data, dict) or data.get("format") != WIDE_FORMAT:
        raise WideRuleError(f"{file} is not a {WIDE_FORMAT} file")
    if data.get("format_version") != WIDE_FORMAT_VERSION:
        raise WideRuleError(f"{file}: format version {data.get('format_version')!r}")
    if data.get("checksum") != _checksum(data):
        raise WideRuleError(f"{file} does not match its checksum; the file was changed")
    if data.get("cadence", "year") != cadence or cadence != "year":
        raise WideRuleError(f"{file}: the wide rule decides yearly; it cannot be used for {cadence}ly decisions")
    sp = space()
    params = data.get("params") or {}
    if sorted(params) != sorted(sp.names):
        raise WideRuleError(f"{file}: the parameters are not the wide rule's")
    vector = np.array([float(params[n]) for n in sp.names], dtype=float)
    low, high = sp.bounds()
    if np.any(vector < low) or np.any(vector > high):
        raise WideRuleError(f"{file}: a parameter is outside its bounds")
    if data.get("versions") != versions():
        warnings.warn(
            f"{file} was tuned with code versions {data.get('versions')}, this code is {versions()}", stacklevel=2
        )
    return make_rule(vector, name=file.stem), data


# --------------------------------------------------------------------------------------------------
# Tuning
# --------------------------------------------------------------------------------------------------

_WORKER: dict[Any, Any] = {}


def _score_household(task: Mapping[str, Any]) -> dict[str, Any]:
    """Every candidate of a task on one household's episodes, as :mod:`life_model_gym.train.tune_rules` scores them."""
    from life_model_gym.baselines.policies import play_episode
    from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
    from life_model_gym.envs.spec_env import SimulationCache
    from life_model_gym.guards import network_disabled
    from life_model_gym.households.splits import draw_household

    split, household_seed, rt = task["split"], int(task["household_seed"]), int(task["reference_trials"])
    with network_disabled():
        if ("cache", rt) not in _WORKER:
            _WORKER[("cache", rt)] = SimulationCache(reference_trials=rt)
        cache = _WORKER[("cache", rt)]
        key = ("env", split, task["levers"], rt)
        if key not in _WORKER:
            config = SampledConfig(split=split, levers=task["levers"], reward="paired", reference_trials=rt)
            _WORKER[key] = SampledEnv(config, cache=cache)
        env = _WORKER[key]
        if task.get("snapshot"):
            cache.preload(task["snapshot"])
        before = cache.trials
        values = []
        for params in task["candidates"]:
            policy = make_rule(params)
            row = []
            for trial_seed, profile in task["episodes"]:
                episode, _ = play_episode(
                    env, policy, {"household_seed": household_seed, "trial_seed": int(trial_seed), "profile": profile}
                )
                row.append(episode.paired)
            values.append(row)
        household = cache.household(draw_household(split, household_seed).spec)
        snapshot = cache.snapshot(household, [s for s, _ in task["episodes"]])
    return {
        "household_seed": household_seed,
        "values": values,
        "snapshot": snapshot,
        "simulated": cache.trials - before,
    }


class _Scorer:
    """:mod:`life_model_gym.train.tune_rules`'s scorer (households in a pool, their cache entries kept in the parent) for the
    wide rule."""

    def __init__(self, config: Any):
        from .tune_rules import _Scorer as RuleScorer

        self._rules = RuleScorer(config)

    @property
    def simulated(self) -> int:
        return self._rules.simulated

    def close(self) -> None:
        self._rules.close()

    def values(self, candidates: np.ndarray, episodes: Any) -> np.ndarray:
        rules, config = self._rules, self._rules.config
        tasks = [
            {
                "split": episodes.split,
                "household_seed": household,
                "episodes": eps,
                "candidates": [list(map(float, c)) for c in candidates],
                "levers": config.levers,
                "reference_trials": config.reference_trials,
                "snapshot": rules._snapshot(household, [s for s, _ in eps]),
            }
            for household, eps in episodes.households
        ]
        if rules.pool is None:
            results = [_score_household(task) for task in tasks]
        else:
            results = list(rules.pool.map(_score_household, tasks))
        columns = []
        for (household, _), result in zip(episodes.households, results):
            rules._keep(household, result["snapshot"])
            rules.simulated += int(result["simulated"])
            columns.append(np.asarray(result["values"], dtype=float))
        return np.concatenate(columns, axis=1)


def tune_wide_rule(
    config: Any,
    *,
    name: str | None = None,
    checkpoints: str | Path = CHECKPOINTS,
    reports: str | Path = REPORTS,
    say: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run (or resume) one tuning run with a :class:`life_model_gym.train.tune_rules.TuneConfig` (yearly decisions;
    ``config.levers`` should be ``"all"``, or the retirement, claim and Roth rules never act) and write the rule's
    file, the resumable state and a report; returns ``{"policy_path", "report_path", "state", "report"}``."""
    from life_model_gym.envs.episodes import reserved_seeds
    from life_model_gym.guards import require_synthetic_source
    from life_model_gym.reward.bootstrap import household_interval

    from .tune_rules import (
        CEMSettings,
        _atomic_write,
        _household_ids,
        _household_means,
        derived_seeds,
        run_cem,
        train_batch,
        validation_set,
    )

    if config.cadence != "year":
        raise ValueError("the wide rule decides yearly")
    say = say or (lambda message: None)
    name = name or f"wide_s{config.seed}"
    checkpoints = Path(require_synthetic_source(checkpoints))
    reports = Path(require_synthetic_source(reports))
    seeds = derived_seeds(config.seed)
    reserved = sorted(reserved_seeds(config.reference_trials))
    validation = validation_set(config, seeds, reserved)
    val_ids = _household_ids(validation)
    sp = space()
    scorer = _Scorer(config)
    started = time.perf_counter()

    def train(candidates: np.ndarray, generation: int) -> np.ndarray:
        return scorer.values(candidates, train_batch(config, generation, seeds, reserved)).mean(axis=1)

    def validate(vector: np.ndarray, generation: int) -> dict[str, Any]:
        values = scorer.values(vector[None, :], validation)[0]
        means = _household_means(val_ids, values)
        se = float(np.std(means, ddof=1) / math.sqrt(len(means))) if len(means) > 1 else math.nan
        return {"mean": float(values.mean()), "se": se, "values": values.tolist()}

    identity = {**config.identity(), "kind": "wide"}
    try:
        state = run_cem(
            sp,
            train,
            validate,
            generations=config.generations,
            settings=CEMSettings(
                candidates=config.candidates,
                elite_frac=config.elite_frac,
                min_std_frac=config.min_std,
                smoothing=config.smoothing,
            ),
            seed=config.seed,
            init_mean=default_params(),
            state_path=checkpoints / f"{name}.state.json",
            identity=identity,
            patience=config.patience,
            say=say,
        )
    finally:
        scorer.close()
    best = state["best"]
    best_values = np.asarray(state["validation_values"][best["key"]], dtype=float)
    start_values = np.asarray(state["validation_values"]["0"], dtype=float)
    train_households = sorted(
        {h for g in range(1, state["generation"] + 1) for h, _ in train_batch(config, g, seeds, reserved).households}
    )
    fields = {
        "name": name,
        "config": asdict(config),
        "seeds": {"seed": config.seed, **seeds},
        "levers": config.levers,
        "reference_trials": config.reference_trials,
        "tuning": {
            "best_generation": best["generation"],
            "best_source": best["source"],
            "generations_run": state["generation"],
            "stopped": state["stopped"],
            "validation": {
                "episodes": len(best_values),
                "households": len(validation.households),
                "mean": float(best_values.mean()),
                "se_household": best["validation_se"] if math.isfinite(best["validation_se"]) else None,
                "against_as_written": household_interval(list(zip(val_ids, best_values.tolist()))),
                "against_start": household_interval(list(zip(val_ids, (best_values - start_values).tolist()))),
            },
        },
        "train_households": train_households,
        "validation_households": [h for h, _ in validation.households],
    }
    policy_path = save_wide_rule(checkpoints / f"{name}.json", best["params"], fields)
    report = _report(state, fields, sp, time.perf_counter() - started, scorer.simulated)
    report_path = reports / f"{name}.txt"
    _atomic_write(report_path, report)
    return {"policy_path": policy_path, "report_path": report_path, "state": state, "report": report}


def _report(state: Mapping[str, Any], fields: Mapping[str, Any], sp: Any, elapsed: float, simulated: int) -> str:
    config, validation = fields["config"], fields["tuning"]["validation"]
    lines = [
        f"Cross-entropy tuning of the wide rule: {fields['name']}",
        "",
        (
            f"Seed {config['seed']}; {config['generations']} generations x {config['candidates']} candidates; "
            f"{config['households']} training households x {config['futures']} futures per generation; validation "
            f"{validation['households']} households x {config['val_futures']} futures; profile {config['profile']}; "
            f"levers {config['levers']}."
        ),
        "",
        f"  {'gen':>4}{'train best':>12}{'train elite':>13}{'train mean':>12}{'val mean':>11}{'val SE':>9}{'val top':>10}{'s':>7}",
    ]
    for entry in state["history"]:
        train = entry["train"] or {}
        cells = [f"{train[k]:+.3f}" if k in train else "-" for k in ("best", "elite_mean", "mean")]
        elite = entry.get("elite")
        top = f"{elite['validation_mean']:+.3f}" if elite else "-"
        lines.append(
            f"  {entry['generation']:>4}{cells[0]:>12}{cells[1]:>13}{cells[2]:>12}"
            f"{entry['validation_mean']:>+11.3f}{entry['validation_se']:>9.3f}{top:>10}{entry['seconds']:>7.0f}"
        )
    best = state["best"]
    written, start = validation["against_as_written"], validation["against_start"]
    lines += [
        "",
        f"Stopped: {state['stopped']}. Returned: the {best['source']} of generation {best['generation']}.",
        (
            f"Validation against as written: {written['mean']:+.3f} [{written['lo']}, {written['hi']}]; "
            f"against the start: {start['mean']:+.3f} [{start['lo']}, {start['hi']}] (a maximum over "
            "generations: biased upward)."
        ),
        "",
        "Parameters (returned / start):",
    ]
    for n, value, default in zip(sp.names, best["params"], default_params()):
        lines.append(f"  {n:<26}{value:>10.3f}{default:>10.3f}")
    lines += ["", f"Wall time {elapsed:.0f} s in this invocation; {simulated} trials simulated to fill caches."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    from .tune_rules import TuneConfig

    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.train.wide_rule", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--candidates", type=int, default=24)
    parser.add_argument("--households", type=int, default=32)
    parser.add_argument("--futures", type=int, default=4)
    parser.add_argument("--train-pool", type=int, default=500)
    parser.add_argument("--val-households", type=int, default=150)
    parser.add_argument("--val-futures", type=int, default=4)
    parser.add_argument("--profile", default="balanced")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--allow-small", action="store_true")
    parser.add_argument("--name", default=None)
    parser.add_argument("--checkpoints", default=str(CHECKPOINTS))
    parser.add_argument("--reports", default=str(REPORTS))
    args = parser.parse_args(argv)
    config = TuneConfig(
        seed=args.seed,
        generations=args.generations,
        candidates=args.candidates,
        households=args.households,
        futures=args.futures,
        train_pool=args.train_pool,
        val_households=args.val_households,
        val_futures=args.val_futures,
        profile=args.profile,
        levers="all",
        workers=args.workers,
        allow_small=args.allow_small,
    )
    from life_model_gym.guards import network_disabled

    def say(message: str) -> None:
        sys.stdout.write(message + "\n")
        sys.stdout.flush()

    with network_disabled():
        result = tune_wide_rule(config, name=args.name, checkpoints=args.checkpoints, reports=args.reports, say=say)
    sys.stdout.write(result["report"])
    sys.stdout.write(f"policy: {result['policy_path']}\nreport: {result['report_path']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
