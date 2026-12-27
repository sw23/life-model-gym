# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tune :class:`life_model_gym.baselines.policies.ThresholdPolicy` by the cross-entropy method, on common random numbers.

``python -m life_model_gym.train.tune_rules [--seed 0] [--generations 30] [--candidates 24] [--households 48] [--futures 4]
[--val-households 60] [--val-futures 4] [--profile balanced|mixed|NAME] [--cadence year|month] [--workers 2]
[--name NAME]``

**The cadence.** ``--cadence month`` tunes the same policy deciding every month in the monthly environment
(:mod:`life_model_gym.envs.spec_env`; the bands and the equity rule are re-evaluated on each month's observation). The rule file
records its cadence (``"cadence"``; a file without one is yearly) and :func:`load_rule_policy` refuses it for
another.

**The method** (:class:`CrossEntropy`, :func:`run_cem`, numpy only). The search distribution is an independent
normal per continuous parameter, clipped to the parameter's bounds, and a probability vector over the values of each
categorical one. The four spending levels are categorical over the environment's grid (-25 to +100%): the
policy rounds them to it anyway, and a normal whose spread has shrunk inside one rounding cell would give every
candidate the same level and could never move to the next one. ``alloc_on`` is categorical over off and on. The
three funding thresholds are sorted after sampling, so every candidate and every mean has ``t1 <= t2 <= t3`` (a mean
of sorted vectors is sorted). The equity parameters stay continuous (they enter a formula that is rounded to the
grid after). Each generation:

1. draws ``--candidates`` parameter vectors;
2. scores every candidate on the *same* episodes (common random numbers): ``--households`` households drawn without
   replacement from the first ``--train-pool`` households of the ``train`` split, each with ``--futures`` trial
   seeds of its own; the episodes are drawn afresh each generation, so the elites are not fitted to one batch;
3. keeps the best ``--elite-frac`` by mean paired return and moves the distribution towards them (smoothed by
   ``--smoothing``; each standard deviation kept above ``--min-std`` of its range, each categorical value's
   probability at least 0.1 / its number of values, so no value is ever ruled out);
4. scores the distribution's mean (the continuous means, each categorical parameter at its most likely value) and
   the generation's top elite on a fixed validation set: ``--val-households`` households of the ``validation``
   split with ``--val-futures`` futures each (at least 60 x 4), never used to pick elites.

From the second generation on, a quarter of each population is the last generation's elites again (scored afresh
on the new episodes) and a quarter is *band moves* of random elites (:func:`merge_split`): two adjacent spending
bands are merged (two with the same level first, which are redundant) and another band is split at a random point
with a new level on one side. That is a coordinated move of two thresholds and two levels at once, the change a
better rule often needs (a deep cut inserted below the other bands) and one that independent draws of each
parameter almost never make; the rest are drawn from the distribution.

Generation 0 is the starting mean, the untuned defaults. **The returned policy** is the validated vector (a
generation's mean or its top elite) with the best validation score (the earliest at a tie), which may be generation
0. There is no early stop before half the
generations; ``--patience K`` stops after that once ``K`` generations pass without a better validation score (off by
default). The best validation score is a maximum over generations and so biased upward: score the policy on the
``test`` split with :mod:`life_model_gym.eval.policy_eval` for an unbiased number.

**Seeds.** Everything derives from ``--seed``: the training and validation household streams' root seeds, the
validation futures, and per generation the candidates and the training episodes (each a function of the seed and
the generation number alone, so a resumed run continues exactly as an uninterrupted one would).

**Workers and the cache.** Candidate evaluations run one household per task in a pool of ``--workers`` spawned
processes (each with its own environment and :class:`~life_model_gym.envs.spec_env.SimulationCache`). The parent keeps every
household's reference and as-written records once computed (plain data, :meth:`~life_model_gym.envs.spec_env.SimulationCache.snapshot`)
and sends them with the household's next task, so no worker recomputes what another computed; a task evaluates every
candidate of the generation on its household, so the cache is filled once per household per generation at most.
Results do not depend on the number of workers.

**Outputs.** ``checkpoints/rules/<name>.json``, the tuned policy as plain JSON (parameters, bounds, lever set,
code versions, seeds, the households it was tuned and validated on, the validation score, and a SHA-256 checksum of
the rest; :func:`load_rule_policy` refuses a file whose checksum does not match), ``<name>.state.json`` (the
resumable state: rerun the same command to continue) and ``reports/tmp/<name>.txt`` (the per-generation
training and validation curves and the final validation score against the household as written and against the
untuned defaults, with household-bootstrap intervals).
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from life_model_gym.paths import CHECKPOINTS as ALL_CHECKPOINTS
from life_model_gym.paths import REPORTS

__all__ = [
    "RULE_FORMAT",
    "RULE_FORMAT_VERSION",
    "CEMSettings",
    "CrossEntropy",
    "ParamSpace",
    "RulePolicyError",
    "TuneConfig",
    "derived_seeds",
    "load_rule_policy",
    "main",
    "merge_split",
    "run_cem",
    "save_rule_policy",
    "threshold_space",
    "tune",
]

RULE_FORMAT = "life-model-rule-policy"
RULE_FORMAT_VERSION = 1
STATE_FORMAT = "life-model-cem-state"
#: The fewest validation households and futures per household of a real run (``--allow-small`` lifts it).
MIN_VAL_HOUSEHOLDS = 60
MIN_VAL_FUTURES = 4

CHECKPOINTS = ALL_CHECKPOINTS / "rules"


class RulePolicyError(ValueError):
    """A rule-policy file this code cannot use as it is."""


# --------------------------------------------------------------------------------------------------
# The parameter space and the method
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpace:
    """Named parameters with bounds. A ``categorical`` parameter takes one of its listed values (a parameter that
    is rounded to a grid where it acts, or an on/off switch); every other one is continuous. Each ``ordered`` group
    of continuous parameters is kept sorted. ``bands`` names a piecewise-constant rule, ``(thresholds, levels)``:
    ``k`` ordered thresholds split a measure into ``k + 1`` bands, band ``j`` taking categorical level ``j``; the
    method's band moves (:func:`merge_split`) act on it."""

    names: tuple[str, ...]
    low: tuple[float, ...]
    high: tuple[float, ...]
    categorical: tuple[tuple[str, tuple[float, ...]], ...] = ()
    ordered: tuple[tuple[str, ...], ...] = ()
    bands: tuple[tuple[str, ...], tuple[str, ...]] | None = None

    def __post_init__(self):
        if not (len(self.names) == len(self.low) == len(self.high)):
            raise ValueError("names, low and high differ in length")
        if any(lo >= hi for lo, hi in zip(self.low, self.high)):
            raise ValueError("every low bound must be below its high bound")
        named = {n for n, _ in self.categorical} | {n for group in self.ordered for n in group}
        if named - set(self.names):
            raise ValueError(f"unknown parameters {sorted(named - set(self.names))}")
        for name, values in self.categorical:
            i = self.names.index(name)
            if len(values) < 2 or list(values) != sorted(set(values)):
                raise ValueError(f"{name}: categorical values must be at least two, distinct and ascending")
            if values[0] < self.low[i] or values[-1] > self.high[i]:
                raise ValueError(f"{name}: categorical values outside the bounds")
        if {n for group in self.ordered for n in group} & {n for n, _ in self.categorical}:
            raise ValueError("an ordered group holds continuous parameters only")
        if self.bands is not None:
            thresholds, levels = self.bands
            categorical = dict(self.categorical)
            if tuple(thresholds) not in self.ordered or len(levels) != len(thresholds) + 1:
                raise ValueError("bands: the thresholds must be an ordered group, with one more level than thresholds")
            if any(n not in categorical for n in levels) or len({categorical[n] for n in levels}) != 1:
                raise ValueError("bands: the levels must be categorical over the same values")

    @property
    def dim(self) -> int:
        return len(self.names)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.low, dtype=float), np.array(self.high, dtype=float)

    @property
    def categories(self) -> list[tuple[int, np.ndarray]]:
        """``(index, values)`` of every categorical parameter, in :attr:`categorical` order."""
        return [(self.names.index(n), np.asarray(v, dtype=float)) for n, v in self.categorical]

    @property
    def continuous_mask(self) -> np.ndarray:
        mask = np.ones(self.dim, dtype=bool)
        for i, _ in self.categories:
            mask[i] = False
        return mask

    def repair(self, x: np.ndarray) -> np.ndarray:
        """``x`` (a vector or rows of vectors) clipped to the bounds, each categorical parameter at its nearest value
        (the lower at a tie), each ordered group sorted."""
        out = np.array(x, dtype=float, copy=True)
        rows = out.reshape(-1, self.dim)
        low, high = self.bounds()
        np.clip(rows, low, high, out=rows)
        for i, values in self.categories:
            rows[:, i] = values[np.argmin(np.abs(rows[:, i][:, None] - values[None, :]), axis=1)]
        for group in self.ordered:
            index = [self.names.index(n) for n in group]
            rows[:, index] = np.sort(rows[:, index], axis=1)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "low": list(self.low),
            "high": list(self.high),
            "categorical": [[n, list(v)] for n, v in self.categorical],
            "ordered": [list(g) for g in self.ordered],
            "bands": None if self.bands is None else [list(self.bands[0]), list(self.bands[1])],
        }


def threshold_space() -> ParamSpace:
    """:class:`~life_model_gym.baselines.policies.ThresholdPolicy`'s parameters with its bounds: the four spending levels categorical
    over the environment's grid (the policy rounds them to it), ``alloc_on`` categorical over off and on, the
    thresholds ordered, the equity parameters continuous (they enter a formula that is rounded after)."""
    from life_model_gym.baselines.policies import ThresholdPolicy
    from life_model_gym.envs.spec_env import SPEND_LEVELS

    low, high = ThresholdPolicy.bounds()
    levels = tuple(float(v) for v in sorted(SPEND_LEVELS))
    spend = ("spend_below_t1", "spend_t1_t2", "spend_t2_t3", "spend_above_t3")
    return ParamSpace(
        tuple(ThresholdPolicy.PARAM_NAMES),
        tuple(float(v) for v in low),
        tuple(float(v) for v in high),
        categorical=tuple((n, levels) for n in spend) + (("alloc_on", (0.0, 1.0)),),
        ordered=(("t1", "t2", "t3"),),
        bands=(("t1", "t2", "t3"), spend),
    )


#: The lower end of a split point in the first band, as a share of the thresholds' range above their low bound.
_SPLIT_FLOOR = 0.005


def merge_split(space: ParamSpace, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A coordinated move on the space's band rule (:attr:`ParamSpace.bands`): merge two adjacent bands (two with
    the same level, which are redundant, when there are any; else the two closest levels), then split one of the
    remaining bands at a point drawn log-uniformly inside it and give one side a new level. The number of bands is
    kept, and the rule changes in one place: what a single-parameter change cannot do when the better rule needs a
    band inserted below the others."""
    thresholds, levels = space.bands
    t_index = [space.names.index(n) for n in thresholds]
    l_index = [space.names.index(n) for n in levels]
    values = dict(space.categorical)[levels[0]]
    y = np.array(x, dtype=float, copy=True)
    t = sorted(float(v) for v in y[t_index])
    lv = [float(v) for v in y[l_index]]
    same = [k for k in range(len(t)) if lv[k] == lv[k + 1]]
    if same:
        k = same[int(rng.integers(len(same)))]
    else:
        gaps = [abs(lv[k] - lv[k + 1]) for k in range(len(t))]
        closest = [k for k, g in enumerate(gaps) if g == min(gaps)]
        k = closest[int(rng.integers(len(closest)))]
    kept = lv[k] if rng.random() < 0.5 else lv[k + 1]
    lv = lv[:k] + [kept] + lv[k + 2 :]
    del t[k]
    low = space.low[t_index[0]]
    high = space.high[t_index[0]]
    floor = low + _SPLIT_FLOOR * (high - low)
    edges = [low, *t, high]
    j = int(rng.integers(len(lv)))
    a, b = max(edges[j], floor), max(edges[j + 1], floor)
    point = a if b <= a else float(np.exp(rng.uniform(np.log(a - low + 1e-12), np.log(b - low))) + low)
    new = float(rng.choice([v for v in values if v != lv[j]]))
    lv = lv[:j] + ([new, lv[j]] if rng.random() < 0.5 else [lv[j], new]) + lv[j + 1 :]
    y[t_index] = sorted([*t, point])
    y[l_index] = lv
    return space.repair(y)


@dataclass(frozen=True)
class CEMSettings:
    """The method's settings (see the module docstring)."""

    candidates: int = 24
    elite_frac: float = 0.25
    init_std_frac: float = 0.3
    min_std_frac: float = 0.02
    smoothing: float = 0.7
    prob_floor: float = 0.1
    carry_frac: float = 0.25
    split_frac: float = 0.25

    def __post_init__(self):
        if self.candidates < 2:
            raise ValueError("at least 2 candidates")
        if not 0 < self.elite_frac <= 1:
            raise ValueError("elite_frac must be in (0, 1]")
        if not 0 < self.smoothing <= 1:
            raise ValueError("smoothing must be in (0, 1]")
        if not 0 <= self.prob_floor < 1:
            raise ValueError("prob_floor must be in [0, 1)")
        if self.carry_frac < 0 or self.split_frac < 0 or self.carry_frac + self.split_frac >= 1:
            raise ValueError("carry_frac and split_frac must be non-negative and leave room for new draws")

    @property
    def elites(self) -> int:
        return max(1, round(self.candidates * self.elite_frac))


class CrossEntropy:
    """The search distribution: a clipped normal per continuous parameter and a probability vector over the values
    of each categorical one. Its *mean* is the continuous means with each categorical parameter at its most likely
    value. It also keeps the last generation's elites (best first): a share of each new population is those elites
    again (scored afresh on the new episodes) and a share is their band moves (:func:`merge_split`)."""

    def __init__(
        self,
        space: ParamSpace,
        settings: CEMSettings,
        mean: Sequence[float],
        std: Sequence[float] | None = None,
        probs: Sequence[Sequence[float]] | None = None,
        elites: Sequence[Sequence[float]] | None = None,
    ):
        self.space, self.settings = space, settings
        low, high = space.bounds()
        self.range = high - low
        self.mean = space.repair(np.asarray(mean, dtype=float))
        self.std = (
            np.array(std, dtype=float, copy=True) if std is not None else settings.init_std_frac * self.range.copy()
        )
        self.std[~space.continuous_mask] = 0.0
        if probs is None:
            # Half the mass on the starting value, half spread evenly: the start is the most likely value.
            probs = []
            for i, values in space.categories:
                start = np.isclose(values, self.mean[i]).astype(float)
                probs.append(0.5 * start + 0.5 / len(values))
        self.probs = [np.array(p, dtype=float, copy=True) for p in probs]
        self.elites = None if elites is None else np.array(elites, dtype=float)
        self._modes()

    def _modes(self) -> None:
        for (i, values), p in zip(self.space.categories, self.probs):
            self.mean[i] = values[int(np.argmax(p))]

    def ask(self, rng: np.random.Generator) -> np.ndarray:
        """``settings.candidates`` repaired parameter vectors (rows): draws from the distribution, then (after the
        first generation) the carried elites and the band moves of random elites in the last rows."""
        n, d = self.settings.candidates, self.space.dim
        draws = self.mean + self.std * rng.standard_normal((n, d))
        for (i, values), p in zip(self.space.categories, self.probs):
            draws[:, i] = values[rng.choice(len(values), size=n, p=p)]
        draws = self.space.repair(draws)
        if self.elites is not None and len(self.elites):
            carried = list(self.elites[: round(n * self.settings.carry_frac)])
            moves = []
            if self.space.bands is not None:
                for _ in range(round(n * self.settings.split_frac)):
                    parent = self.elites[int(rng.integers(len(self.elites)))]
                    moves.append(merge_split(self.space, parent, rng))
            rows = carried + moves
            if rows:
                draws[n - len(rows) :] = np.asarray(rows)
        return draws

    def tell(self, candidates: np.ndarray, scores: Sequence[float]) -> np.ndarray:
        """Move towards the elites of ``candidates`` by ``scores`` (higher is better); returns their indexes. Ties go
        to the earlier candidate."""
        scores = np.asarray(scores, dtype=float)
        if not np.all(np.isfinite(scores)):
            raise ValueError("every score must be finite")
        order = np.argsort(-scores, kind="stable")
        elites = order[: self.settings.elites]
        chosen = candidates[elites]
        a = self.settings.smoothing
        cont = self.space.continuous_mask
        spread = chosen.std(axis=0) if len(chosen) > 1 else np.zeros(self.space.dim)
        self.mean[cont] = a * chosen[:, cont].mean(axis=0) + (1 - a) * self.mean[cont]
        self.std[cont] = np.maximum(
            a * spread[cont] + (1 - a) * self.std[cont], self.settings.min_std_frac * self.range[cont]
        )
        for k, (i, values) in enumerate(self.space.categories):
            frequency = np.array([np.mean(np.isclose(chosen[:, i], v)) for v in values])
            p = np.maximum(a * frequency + (1 - a) * self.probs[k], self.settings.prob_floor / len(values))
            self.probs[k] = p / p.sum()
        self._modes()
        self.mean = self.space.repair(self.mean)
        self.elites = np.array(chosen, dtype=float, copy=True)
        return elites

    def policy_vector(self) -> np.ndarray:
        """The distribution's mean as a parameter vector."""
        return self.space.repair(self.mean)

    def state(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "probs": [p.tolist() for p in self.probs],
            "elites": None if self.elites is None else self.elites.tolist(),
        }

    @classmethod
    def from_state(cls, space: ParamSpace, settings: CEMSettings, state: Mapping[str, Any]) -> "CrossEntropy":
        return cls(space, settings, state["mean"], state["std"], state["probs"], state.get("elites"))


def generation_rng(seed: int, generation: int, purpose: int) -> np.random.Generator:
    """The generator of one generation's draws for one purpose (0: candidates, 1: training episodes)."""
    return np.random.default_rng([int(seed), 1_000 + int(purpose), int(generation)])


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_cem(
    space: ParamSpace,
    train: Callable[[np.ndarray, int], Sequence[float]],
    validate: Callable[[np.ndarray, int], Mapping[str, Any]],
    *,
    generations: int,
    settings: CEMSettings,
    seed: int,
    init_mean: Sequence[float],
    state_path: str | Path | None = None,
    identity: Mapping[str, Any] | None = None,
    patience: int | None = None,
    say: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """The cross-entropy loop (see the module docstring).

    ``train(candidates, generation)`` returns one score per candidate row (the mean over the generation's common
    episodes); ``validate(vector, generation)`` returns at least ``{"mean", "se", "values"}`` for one parameter
    vector on the fixed validation set. Generation 0 validates ``init_mean``; every later generation validates the
    distribution's mean and the generation's top elite (the candidate with the best training score), when they
    differ. With ``state_path`` the state is written after every generation and a run with the same ``identity``
    resumes from it. Returns the state: ``history`` (one entry per generation), ``best`` (the validated vector with
    the best validation mean: its generation, ``source`` ``mean`` or ``elite``, and the ``key`` of its values in
    ``validation_values``), the final distribution and ``stopped`` (why the loop ended)."""
    if generations < 1:
        raise ValueError("generations must be at least 1")
    say = say or (lambda message: None)
    identity = json.loads(json.dumps(dict(identity or {}), sort_keys=True))
    path = Path(state_path) if state_path is not None else None
    if path is not None and path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("format") != STATE_FORMAT or state.get("identity") != identity:
            raise ValueError(f"{path} holds another run (different settings or seeds); use another --name")
        if [len(p) for p in state["cem"]["probs"]] != [len(values) for _, values in space.categories]:
            raise ValueError(f"{path} holds a run over other parameter values; use another --name")
        cem = CrossEntropy.from_state(space, settings, state["cem"])
        say(f"resuming {path} after generation {state['generation']}")
    else:
        cem = CrossEntropy(space, settings, init_mean)
        start = time.perf_counter()
        vector = cem.policy_vector()
        scored = dict(validate(vector, 0))
        state = {
            "format": STATE_FORMAT,
            "identity": identity,
            "generation": 0,
            "cem": cem.state(),
            "history": [_entry(0, vector, cem, None, scored, time.perf_counter() - start)],
            "validation_values": {"0": list(map(float, scored.get("values", [])))},
            "stopped": None,
        }
        say(_progress(state["history"][-1]))
        _save_state(path, state)
    half = math.ceil(generations / 2)
    while state["generation"] < generations and state["stopped"] is None:
        generation = state["generation"] + 1
        start = time.perf_counter()
        candidates = cem.ask(generation_rng(seed, generation, 0))
        scores = np.asarray(train(candidates, generation), dtype=float)
        if scores.shape != (len(candidates),):
            raise ValueError(f"train returned {scores.shape} scores for {len(candidates)} candidates")
        elites = cem.tell(candidates, scores)
        vector = cem.policy_vector()
        scored = dict(validate(vector, generation))
        top = candidates[elites[0]]
        top_scored = None if np.allclose(top, vector, rtol=0, atol=1e-12) else dict(validate(top, generation))
        train_stats = {
            "best": float(scores.max()),
            "elite_mean": float(scores[elites].mean()),
            "mean": float(scores.mean()),
        }
        entry = _entry(generation, vector, cem, train_stats, scored, 0.0)
        entry["elite"] = None
        if top_scored is not None:
            entry["elite"] = {
                "params": [float(v) for v in top],
                "validation_mean": float(top_scored["mean"]),
                "validation_se": float(top_scored.get("se", math.nan)),
            }
            state["validation_values"][f"{generation}e"] = list(map(float, top_scored.get("values", [])))
        entry["seconds"] = time.perf_counter() - start
        state["history"].append(entry)
        state["validation_values"][str(generation)] = list(map(float, scored.get("values", [])))
        state["generation"] = generation
        state["cem"] = cem.state()
        best = _best(state["history"])
        if patience is not None and generation >= half and generation - best["generation"] >= patience:
            state["stopped"] = f"no better validation score in {patience} generations after generation {half}"
        say(_progress(state["history"][-1]))
        _save_state(path, state)
    if state["stopped"] is None:
        state["stopped"] = f"all {generations} generations"
    state["best"] = _best(state["history"])
    _save_state(path, state)
    return state


def _entry(generation, vector, cem, train_stats, scored, seconds) -> dict[str, Any]:
    return {
        "generation": int(generation),
        "params": [float(v) for v in vector],
        "std": [float(v) for v in cem.std],
        "probs": [[float(v) for v in p] for p in cem.probs],
        "train": train_stats,
        "validation_mean": float(scored["mean"]),
        "validation_se": float(scored.get("se", math.nan)),
        "seconds": float(seconds),
    }


def _validated(history: Sequence[Mapping[str, Any]]):
    """Every validated vector of ``history``, in order: per generation its mean, then its top elite."""
    for entry in history:
        yield {
            "generation": entry["generation"],
            "source": "mean",
            "key": str(entry["generation"]),
            "params": entry["params"],
            "validation_mean": entry["validation_mean"],
            "validation_se": entry["validation_se"],
        }
        elite = entry.get("elite")
        if elite:
            yield {
                "generation": entry["generation"],
                "source": "elite",
                "key": f"{entry['generation']}e",
                "params": elite["params"],
                "validation_mean": elite["validation_mean"],
                "validation_se": elite["validation_se"],
            }


def _best(history: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The validated vector with the best validation mean (the earliest at a tie)."""
    best = None
    for item in _validated(history):
        if best is None or item["validation_mean"] > best["validation_mean"]:
            best = item
    return dict(best)


def _progress(entry: Mapping[str, Any]) -> str:
    train = entry["train"]
    head = f"generation {entry['generation']:>3}"
    if train:
        head += f"  train best {train['best']:+.3f} elite {train['elite_mean']:+.3f} mean {train['mean']:+.3f}"
    elite = entry.get("elite")
    top = f", top elite {elite['validation_mean']:+.3f}" if elite else ""
    return (
        f"{head}  validation {entry['validation_mean']:+.3f} (SE {entry['validation_se']:.3f}){top}  "
        f"{entry['seconds']:.0f} s"
    )


def _save_state(path: Path | None, state: Mapping[str, Any]) -> None:
    if path is not None:
        _atomic_write(path, json.dumps(state, sort_keys=True, allow_nan=True) + "\n")


# --------------------------------------------------------------------------------------------------
# The rule-policy file
# --------------------------------------------------------------------------------------------------


def _canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _checksum(data: Mapping[str, Any]) -> str:
    body = {k: v for k, v in data.items() if k != "checksum"}
    return "sha256:" + hashlib.sha256(_canonical(body)).hexdigest()


def save_rule_policy(path: str | Path, params: Sequence[float], fields: Mapping[str, Any]) -> Path:
    """Write a :class:`~life_model_gym.baselines.policies.ThresholdPolicy` as plain JSON with ``fields`` (seeds, settings, scores)
    and a checksum of the rest. Returns the path."""
    from life_model_gym.baselines.policies import ThresholdPolicy
    from life_model_gym.envs.spec_env import REFERENCE_ROOT_SEED, REFERENCE_TRIALS
    from life_model_gym.oracle.generate import versions

    space = threshold_space()
    values = space.repair(np.asarray(params, dtype=float))
    data = {
        **dict(fields),
        "format": RULE_FORMAT,
        "format_version": RULE_FORMAT_VERSION,
        "policy": "ThresholdPolicy",
        "params": {name: float(v) for name, v in zip(ThresholdPolicy.PARAM_NAMES, values)},
        "bounds": {name: [lo, hi] for name, lo, hi in zip(space.names, space.low, space.high)},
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


def load_rule_policy(path: str | Path, cadence: str = "year") -> tuple[Any, dict[str, Any]]:
    """``(ThresholdPolicy, the file's data)``; refuses a path in a private directory, another format, a checksum
    that does not match (the file was changed), parameters outside their bounds, or a rule tuned for another
    decision cadence than ``cadence`` (a file without ``"cadence"`` is yearly). Other code versions only warn."""
    import warnings

    from life_model_gym.baselines.policies import ThresholdPolicy
    from life_model_gym.guards import require_synthetic_source
    from life_model_gym.oracle.generate import versions

    file = Path(require_synthetic_source(path))

    def bad_constant(value: str) -> Any:
        raise RulePolicyError(f"{file}: non-finite number {value}")

    try:
        data = json.loads(file.read_text(encoding="utf-8"), parse_constant=bad_constant)
    except json.JSONDecodeError as error:
        raise RulePolicyError(f"{file} is not JSON: {error}") from None
    if not isinstance(data, dict) or data.get("format") != RULE_FORMAT:
        raise RulePolicyError(f"{file} is not a {RULE_FORMAT} file")
    if data.get("format_version") != RULE_FORMAT_VERSION:
        raise RulePolicyError(
            f"{file}: format version {data.get('format_version')!r}, this code reads {RULE_FORMAT_VERSION}"
        )
    if data.get("checksum") != _checksum(data):
        raise RulePolicyError(f"{file} does not match its checksum; the file was changed")
    if data.get("policy") != "ThresholdPolicy":
        raise RulePolicyError(f"{file}: unknown policy {data.get('policy')!r}")
    made_for = data.get("cadence", "year")
    if made_for != cadence:
        raise RulePolicyError(
            f"{file} was tuned for {made_for}ly decisions and cannot be used for {cadence}ly ones"
            + (
                " (life_model_gym.eval.policy_eval's yearly:<file> replays a yearly rule monthly)"
                if made_for == "year"
                else ""
            )
        )
    params = data["params"]
    space = threshold_space()
    if sorted(params) != sorted(space.names):
        raise RulePolicyError(f"{file}: parameters {sorted(params)} are not ThresholdPolicy's")
    vector = np.array([float(params[n]) for n in ThresholdPolicy.PARAM_NAMES], dtype=float)
    low, high = space.bounds()
    if np.any(vector < low) or np.any(vector > high):
        raise RulePolicyError(f"{file}: a parameter is outside its bounds")
    if data.get("versions") != versions():
        warnings.warn(
            f"{file} was tuned with code versions {data.get('versions')}, this code is {versions()}", stacklevel=2
        )
    policy = ThresholdPolicy.from_params(vector)
    policy.name = file.stem
    return policy, data


# --------------------------------------------------------------------------------------------------
# Tuning on the environment
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TuneConfig:
    """One tuning run (see the module docstring for each)."""

    seed: int = 0
    generations: int = 30
    candidates: int = 24
    elite_frac: float = 0.25
    households: int = 48
    futures: int = 4
    train_pool: int = 500
    val_households: int = 60
    val_futures: int = 4
    profile: str = "balanced"
    levers: str = "spend_alloc"
    cadence: str = "year"
    workers: int = 2
    reference_trials: int = 16
    patience: int | None = None
    min_std: float = 0.02
    smoothing: float = 0.7
    allow_small: bool = False

    def __post_init__(self):
        if self.cadence not in ("year", "month"):
            raise ValueError(f"cadence must be year or month, got {self.cadence!r}")
        if self.households > self.train_pool:
            raise ValueError("households per generation cannot exceed the training pool")
        if not self.allow_small and (self.val_households < MIN_VAL_HOUSEHOLDS or self.val_futures < MIN_VAL_FUTURES):
            raise ValueError(
                f"the validation set needs at least {MIN_VAL_HOUSEHOLDS} households x {MIN_VAL_FUTURES} futures "
                "(--allow-small for a smoke run)"
            )

    def identity(self) -> dict[str, Any]:
        """What a resumed run must share (everything but the worker count and the early stop)."""
        out = asdict(self)
        for key in ("workers", "patience", "allow_small"):
            out.pop(key)
        if out["cadence"] == "year":  # a yearly run resumes the state files written before the cadence existed
            out.pop("cadence")
        return out


#: The root seeds every run derives from its one seed (:func:`derived_seeds`), in derivation order.
DERIVED_SEEDS = ("train_root", "validation_root", "validation_trial_root")


def derived_seeds(seed: int, names: Sequence[str] = DERIVED_SEEDS) -> dict[str, int]:
    """The root seeds of a run, from its one seed: the training and validation household streams and the
    validation futures (and any further ``names``, derived after them, which leave the first ones unchanged)."""
    if tuple(names[: len(DERIVED_SEEDS)]) != DERIVED_SEEDS:
        raise ValueError(f"names must start with {DERIVED_SEEDS}")
    children = np.random.SeedSequence(int(seed)).spawn(len(names))
    return {name: int(child.generate_state(1, dtype=np.uint32)[0]) for name, child in zip(names, children)}


@dataclass
class _Episodes:
    """A fixed set of episodes: per household seed, its (trial seed, profile) pairs."""

    split: str
    households: list[tuple[int, list[tuple[int, str]]]] = field(default_factory=list)

    @property
    def count(self) -> int:
        return sum(len(eps) for _, eps in self.households)


def train_batch(config: TuneConfig, generation: int, seeds: Mapping[str, int], reserved) -> _Episodes:
    """The training episodes of one generation (a function of the seed and the generation alone)."""
    from life_model_gym.envs.episodes import episode_profile, episode_trial_seeds
    from life_model_gym.households.splits import split_household_seeds

    pool = split_household_seeds("train", seeds["train_root"], config.train_pool)
    rng = generation_rng(config.seed, generation, 1)
    chosen = rng.choice(len(pool), size=config.households, replace=False)
    trial_root = int(rng.integers(0, 2**32))
    out = _Episodes("train")
    for index in sorted(int(i) for i in chosen):
        household = pool[index]
        name = episode_profile(config.profile, household)
        out.households.append(
            (household, [(s, name) for s in episode_trial_seeds(trial_root, household, config.futures, reserved)])
        )
    return out


def validation_set(config: TuneConfig, seeds: Mapping[str, int], reserved) -> _Episodes:
    """The fixed validation episodes of a run."""
    from life_model_gym.envs.episodes import evaluation_episodes

    return _Episodes(
        "validation",
        evaluation_episodes(
            "validation",
            config.val_households,
            config.val_futures,
            config.profile,
            root_seed=seeds["validation_root"],
            trial_root_seed=seeds["validation_trial_root"],
            reserved=reserved,
        ),
    )


_WORKER: dict[str, Any] = {}


def _score_household(task: Mapping[str, Any]) -> dict[str, Any]:
    """Every candidate of a task on one household's episodes: ``values[c][e]`` the paired return of candidate ``c``
    on episode ``e``, and the household's cache entries for the parent's store."""
    from life_model_gym.baselines.policies import ThresholdPolicy, play_episode
    from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
    from life_model_gym.envs.spec_env import SimulationCache
    from life_model_gym.guards import network_disabled
    from life_model_gym.households.splits import draw_household

    split, household_seed, rt = task["split"], int(task["household_seed"]), int(task["reference_trials"])
    cadence = task.get("cadence", "year")
    with network_disabled():
        if ("cache", rt) not in _WORKER:
            _WORKER[("cache", rt)] = SimulationCache(reference_trials=rt)
        cache = _WORKER[("cache", rt)]
        key = ("env", split, task["levers"], rt, cadence)
        if key not in _WORKER:
            config = SampledConfig(
                split=split, levers=task["levers"], reward="paired", reference_trials=rt, cadence=cadence
            )
            _WORKER[key] = SampledEnv(config, cache=cache)
        env = _WORKER[key]
        if task.get("snapshot"):
            cache.preload(task["snapshot"])
        before = cache.trials
        values = []
        for params in task["candidates"]:
            policy = ThresholdPolicy.from_params(params)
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
    """Scores parameter vectors on a set of episodes, in this process or a pool, keeping every household's cache
    entries in the parent (see the module docstring)."""

    def __init__(self, config: TuneConfig):
        self.config = config
        self.store: dict[int, dict[str, Any]] = {}
        self.simulated = 0
        self.pool = None
        if config.workers > 1:
            self.pool = ProcessPoolExecutor(max_workers=int(config.workers), mp_context=get_context("spawn"))

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    def _snapshot(self, household: int, seeds: Sequence[int]) -> dict[str, Any] | None:
        held = self.store.get(household)
        if held is None:
            return None
        wanted = {int(s) for s in seeds}
        return {
            "key": held["key"],
            "reference": held["reference"],
            "records": {s: r for s, r in held["records"].items() if s in wanted},
        }

    def _keep(self, household: int, snapshot: Mapping[str, Any]) -> None:
        held = self.store.setdefault(household, {"key": snapshot["key"], "reference": None, "records": {}})
        if snapshot.get("reference") is not None:
            held["reference"] = snapshot["reference"]
        held["records"].update({int(s): r for s, r in snapshot["records"].items()})

    def values(self, candidates: np.ndarray, episodes: _Episodes) -> np.ndarray:
        """``values[c, e]``: candidate ``c``'s paired return on episode ``e`` (households in order)."""
        tasks = [
            {
                "split": episodes.split,
                "household_seed": household,
                "episodes": eps,
                "candidates": [list(map(float, c)) for c in candidates],
                "levers": self.config.levers,
                "cadence": self.config.cadence,
                "reference_trials": self.config.reference_trials,
                "snapshot": self._snapshot(household, [s for s, _ in eps]),
            }
            for household, eps in episodes.households
        ]
        if self.pool is None:
            results = [_score_household(task) for task in tasks]
        else:
            results = list(self.pool.map(_score_household, tasks))
        columns = []
        for (household, _), result in zip(episodes.households, results):
            self._keep(household, result["snapshot"])
            self.simulated += int(result["simulated"])
            columns.append(np.asarray(result["values"], dtype=float))
        return np.concatenate(columns, axis=1)


def _household_ids(episodes: _Episodes) -> list[int]:
    return [household for household, eps in episodes.households for _ in eps]


def tune(
    config: TuneConfig,
    *,
    name: str | None = None,
    checkpoints: str | Path = CHECKPOINTS,
    reports: str | Path = REPORTS,
    say: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run (or resume) one tuning run and write its outputs; returns ``{"policy_path", "report_path", "state"}``."""
    from life_model_gym.baselines.policies import ThresholdPolicy
    from life_model_gym.envs.episodes import reserved_seeds
    from life_model_gym.guards import require_synthetic_source
    from life_model_gym.reward.bootstrap import household_interval

    say = say or (lambda message: None)
    name = name or f"threshold_s{config.seed}"
    checkpoints = Path(require_synthetic_source(checkpoints))
    reports = Path(require_synthetic_source(reports))
    seeds = derived_seeds(config.seed)
    reserved = sorted(reserved_seeds(config.reference_trials))
    validation = validation_set(config, seeds, reserved)
    val_ids = _household_ids(validation)
    space = threshold_space()
    defaults = ThresholdPolicy.default_params()
    scorer = _Scorer(config)
    used_train: set[int] = set()
    started = time.perf_counter()

    def train(candidates: np.ndarray, generation: int) -> np.ndarray:
        batch = train_batch(config, generation, seeds, reserved)
        used_train.update(h for h, _ in batch.households)
        return scorer.values(candidates, batch).mean(axis=1)

    def validate(vector: np.ndarray, generation: int) -> dict[str, Any]:
        values = scorer.values(vector[None, :], validation)[0]
        means = _household_means(val_ids, values)
        se = float(np.std(means, ddof=1) / math.sqrt(len(means))) if len(means) > 1 else math.nan
        return {"mean": float(values.mean()), "se": se, "values": values.tolist()}

    try:
        state = run_cem(
            space,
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
            init_mean=defaults,
            state_path=checkpoints / f"{name}.state.json",
            identity=config.identity(),
            patience=config.patience,
            say=say,
        )
    finally:
        scorer.close()
    best = state["best"]
    best_values = np.asarray(state["validation_values"][best["key"]], dtype=float)
    default_values = np.asarray(state["validation_values"]["0"], dtype=float)
    against_written = household_interval(list(zip(val_ids, best_values.tolist())))
    against_defaults = household_interval(list(zip(val_ids, (best_values - default_values).tolist())))
    train_households = sorted(
        {h for g in range(1, state["generation"] + 1) for h, _ in train_batch(config, g, seeds, reserved).households}
    )
    fields = {
        "name": name,
        "config": asdict(config),
        "seeds": {"seed": config.seed, **seeds},
        "levers": config.levers,
        "cadence": config.cadence,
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
                "against_as_written": against_written,
                "against_defaults": against_defaults,
            },
        },
        "train_households": train_households,
        "validation_households": [h for h, _ in validation.households],
    }
    policy_path = save_rule_policy(checkpoints / f"{name}.json", best["params"], fields)
    report = format_tuning_report(
        state, fields, space, elapsed=time.perf_counter() - started, simulated=scorer.simulated
    )
    report_path = reports / f"{name}.txt"
    _atomic_write(report_path, report)
    return {"policy_path": policy_path, "report_path": report_path, "state": state, "report": report}


def _household_means(ids: Sequence[int], values: np.ndarray) -> np.ndarray:
    groups: dict[int, list[float]] = {}
    for household, value in zip(ids, values):
        groups.setdefault(household, []).append(float(value))
    return np.array([np.mean(v) for v in groups.values()], dtype=float)


def format_tuning_report(
    state: Mapping[str, Any], fields: Mapping[str, Any], space: ParamSpace, *, elapsed: float, simulated: int
) -> str:
    """The per-generation curves and the final validation score, as text."""
    config, tuning = fields["config"], fields["tuning"]
    validation = tuning["validation"]
    lines = [
        f"Cross-entropy tuning of ThresholdPolicy: {fields['name']}",
        "",
        (
            f"Seed {config['seed']}; {config['generations']} generations x {config['candidates']} candidates; "
            f"training episodes per generation: {config['households']} households (of the first "
            f"{config['train_pool']} of the train split) x {config['futures']} futures, drawn afresh each generation; "
            f"validation: {validation['households']} households of the validation split x {config['val_futures']} "
            f"futures, fixed; profile {config['profile']}; levers {config['levers']}"
            f"{'; monthly decisions' if config.get('cadence') == 'month' else ''}."
        ),
        "Paired return: utility minus the household as written on the same future (years of reference consumption).",
        "",
        (
            f"  {'gen':>4}{'train best':>12}{'train elite':>13}{'train mean':>12}{'val mean':>11}{'val SE':>9}"
            f"{'val top':>10}{'s':>7}"
        ),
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
    written, defaults = validation["against_as_written"], validation["against_defaults"]
    lines += [
        "",
        f"Stopped: {state['stopped']}. Generation 0 is the untuned defaults.",
        (
            f"Returned: the {'distribution mean' if best['source'] == 'mean' else 'top elite'} of generation "
            f"{best['generation']} (the best validation mean; 'val top' is each generation's top elite)."
        ),
        "",
        "Parameters (returned / untuned default):",
    ]
    from life_model_gym.baselines.policies import ThresholdPolicy

    for name, value, default in zip(space.names, best["params"], ThresholdPolicy.default_params()):
        lines.append(f"  {name:<22}{value:>10.3f}{default:>10.3f}")

    def interval(block: Mapping[str, Any]) -> str:
        return "-" if block.get("lo") is None else f"[{block['lo']:.3f}, {block['hi']:.3f}]"

    lines += [
        "",
        f"Final validation score ({validation['episodes']} episodes, {validation['households']} households):",
        f"  against as written:      {written['mean']:+.3f}  95% household bootstrap {interval(written)}",
        f"  against untuned defaults: {defaults['mean']:+.3f}  95% household bootstrap {interval(defaults)}",
        "  (the maximum over generations, so biased upward: score it on the test split with life_model_gym.eval.policy_eval)",
        "",
        f"Wall time {elapsed:.0f} s in this invocation; {simulated} trials simulated to fill caches.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.train.tune_rules", description=__doc__.splitlines()[0]
    )
    defaults = TuneConfig(allow_small=True)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--generations", type=int, default=defaults.generations)
    parser.add_argument("--candidates", type=int, default=defaults.candidates)
    parser.add_argument("--elite-frac", type=float, default=defaults.elite_frac)
    parser.add_argument("--households", type=int, default=defaults.households, help="training households/generation")
    parser.add_argument("--futures", type=int, default=defaults.futures, help="futures per training household")
    parser.add_argument("--train-pool", type=int, default=defaults.train_pool)
    parser.add_argument("--val-households", type=int, default=defaults.val_households)
    parser.add_argument("--val-futures", type=int, default=defaults.val_futures)
    parser.add_argument("--profile", default=defaults.profile, help="a profile name, or mixed")
    parser.add_argument("--levers", default=defaults.levers, choices=("spend", "spend_alloc", "all"))
    parser.add_argument("--cadence", default=defaults.cadence, choices=("year", "month"))
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--min-std", type=float, default=defaults.min_std)
    parser.add_argument("--smoothing", type=float, default=defaults.smoothing)
    parser.add_argument("--allow-small", action="store_true", help="allow a validation set below 60 x 4 (smoke runs)")
    parser.add_argument("--name", default=None, help="run name (default threshold_s<seed>)")
    args = parser.parse_args(argv)
    config = TuneConfig(
        seed=args.seed,
        generations=args.generations,
        candidates=args.candidates,
        elite_frac=args.elite_frac,
        households=args.households,
        futures=args.futures,
        train_pool=args.train_pool,
        val_households=args.val_households,
        val_futures=args.val_futures,
        profile=args.profile,
        levers=args.levers,
        cadence=args.cadence,
        workers=args.workers,
        patience=args.patience,
        min_std=args.min_std,
        smoothing=args.smoothing,
        allow_small=args.allow_small,
    )
    from life_model_gym.guards import network_disabled

    def say(message: str) -> None:
        sys.stdout.write(message + "\n")
        sys.stdout.flush()

    with network_disabled():
        result = tune(config, name=args.name, say=say)
    sys.stdout.write(result["report"])
    sys.stdout.write(f"policy: {result['policy_path']}\nreport: {result['report_path']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
