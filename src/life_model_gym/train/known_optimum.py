# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""A consume/save problem with a known optimum, to check that the policy learners find it.

``python -m life_model_gym.train.known_optimum [--method cem|ppo|both] [--seed 0] [--ppo-steps 4000000]``

**The problem** (:class:`ConsumeSaveProblem`) has the decision environment's shape: one decision a year, a
``MultiDiscrete([5])`` action whose values are some of the environment's spending changes (as written, -20, -10, +10, +20%
of the written spending, index 0 as written), stochastic returns, a finite horizon. A retiree holds wealth ``w`` on a
grid (0 to ``wealth_max`` in steps of ``wealth_step``), receives a pension ``y`` and spends ``c = min(s (1 + pct/100),
w + y)`` of a written spending ``s``; the rest earns a return drawn from a small discrete distribution and the new
wealth is rounded to the nearest grid point (capped at the top), so the problem is a finite Markov decision process
on the grid. After each year the retiree dies with a fixed probability, and at ``horizon`` years at the latest. The
value of a life is ``sum_t beta^t u(c_t) + beta^D b u(k + w_D)`` (``D`` the year of death, ``u`` CRRA), and the
environment pays it as it accrues (``beta^t u(c_t)`` each year, the bequest at the end), so its undiscounted return
is the value. The starting wealth is one of a few values, equally likely.

**The optimum** (:func:`solve`) is exact: backward induction over the grid, ``V_T = B`` and ``V_t(w) = max_a u(c) +
beta E[(1 - q) V_{t+1}(w') + q B(w')]``, ties to the lowest action index (as written first). Any policy that is a
function of the year and the wealth is evaluated exactly the same way (:func:`policy_values`) and by Monte Carlo on
common random numbers (:func:`draw_episodes`, :func:`simulate`: the same starting wealths, returns and deaths for
every policy).

**The checks.** A policy's *gap share* is ``(V* - V_pi) / (V* - V_0)``, ``V_0`` the do-nothing policy (as written
every year): 0 at the optimum, 1 at doing nothing. Each check reports it exactly and on ``--eval-episodes`` (at least
2,000) fresh Monte Carlo episodes, with its standard error:

* :func:`cem_check`: :func:`life_model_gym.train.tune_rules.run_cem` tunes the spending part of
  :class:`~life_model_gym.baselines.policies.ThresholdPolicy` (three funding thresholds in years of written spending, four band
  levels, the same bounds and rounding) with fresh common episodes each generation and a fixed validation set,
  returning the best validated generation mean.
* :func:`ppo_check`: :func:`life_model_gym.train.train_policy.train_ppo` (the same PPO set-up, observation normalisation and
  checkpoint selection on a fixed validation set as for the decision environment) learns from the observation
  ``(funding, log funding, years elapsed, years remaining)``.

The default problem is sized so that the threshold form can come within 2% (its best member is about 0.5% of the gap
from the optimum, found by search on the exact values) and the optimum is close to stationary (10% yearly mortality),
as the decision environment's thresholds are on funding alone.
"""

import argparse
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

from life_model_gym.paths import CHECKPOINTS

__all__ = [
    "LEVELS",
    "ConsumeSaveEnv",
    "ConsumeSaveProblem",
    "EditLoopEnv",
    "Episodes",
    "cem_check",
    "draw_episodes",
    "edit_loop_check",
    "gap_share",
    "main",
    "observation",
    "policy_values",
    "ppo_check",
    "simulate",
    "solve",
    "tabulate",
    "threshold_table",
]

#: The spending changes of the action, index order: the first of the decision environment's ``SPEND_LEVELS``.
LEVELS: tuple[int, ...] = (0, -20, -10, 10, 20)


@dataclass(frozen=True)
class ConsumeSaveProblem:
    """The problem's parameters (see the module docstring); money is in years of written spending."""

    horizon: int = 60
    wealth_step: float = 0.25
    wealth_max: float = 60.0
    written_spending: float = 1.0
    pension: float = 0.5
    returns: tuple[float, ...] = (-0.15, 0.03, 0.20)
    probabilities: tuple[float, ...] = (0.25, 0.45, 0.30)
    mortality: float = 0.10
    risk_aversion: float = 2.0
    discount: float = 0.97
    bequest_weight: float = 2.0
    bequest_shift: float = 1.0
    start_wealth: tuple[float, ...] = (3.0, 6.0, 12.0, 20.0)
    levels: tuple[int, ...] = LEVELS

    def __post_init__(self):
        if abs(sum(self.probabilities) - 1.0) > 1e-12 or len(self.probabilities) != len(self.returns):
            raise ValueError("the return probabilities must sum to 1, one per return")
        if not 0.0 <= self.mortality <= 1.0 or self.horizon < 1:
            raise ValueError("mortality must be in [0, 1] and the horizon at least 1 year")
        for w in self.start_wealth:
            if abs(w / self.wealth_step - round(w / self.wealth_step)) > 1e-9 or not 0 <= w <= self.wealth_max:
                raise ValueError(f"starting wealth {w} is not a grid point")

    @property
    def grid(self) -> np.ndarray:
        return np.arange(0, round(self.wealth_max / self.wealth_step) + 1) * self.wealth_step

    @property
    def start_index(self) -> np.ndarray:
        return np.array([round(w / self.wealth_step) for w in self.start_wealth], dtype=np.int64)

    def u(self, c: Any) -> Any:
        """CRRA utility ``(c^(1-g) - 1) / (1 - g)`` (``log c`` at ``g`` = 1)."""
        c = np.asarray(c, dtype=float)
        g = self.risk_aversion
        return np.log(c) if g == 1 else (np.power(c, 1.0 - g) - 1.0) / (1.0 - g)

    def bequest(self, w: Any) -> Any:
        return self.bequest_weight * self.u(self.bequest_shift + np.asarray(w, dtype=float))

    def tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(consumption[g, a], utility[g, a], next index[g, a, r])`` over the grid and the actions."""
        grid = self.grid
        desired = self.written_spending * (1.0 + np.asarray(self.levels, dtype=float) / 100.0)
        consumption = np.minimum(desired[None, :], grid[:, None] + self.pension)
        after = grid[:, None] + self.pension - consumption
        top = len(grid) - 1
        nxt = np.stack(
            [np.clip(np.rint(after * (1.0 + r) / self.wealth_step).astype(np.int64), 0, top) for r in self.returns],
            axis=-1,
        )
        return consumption, self.u(consumption), nxt


@dataclass(frozen=True)
class Solution:
    """The optimal policy ``policy[t, g]`` (an action index) and values ``values[t, g]`` (``t`` = 0..horizon)."""

    policy: np.ndarray
    values: np.ndarray

    def expected(self, problem: ConsumeSaveProblem) -> float:
        return float(self.values[0][problem.start_index].mean())


def solve(problem: ConsumeSaveProblem) -> Solution:
    """The exact optimum by backward induction (see the module docstring)."""
    _, utility, nxt = problem.tables()
    probs = np.asarray(problem.probabilities)
    bequest = problem.bequest(problem.grid)
    q, beta = problem.mortality, problem.discount
    values = np.zeros((problem.horizon + 1, len(problem.grid)))
    values[-1] = bequest
    policy = np.zeros((problem.horizon, len(problem.grid)), dtype=np.int64)
    for t in range(problem.horizon - 1, -1, -1):
        cont = (1.0 - q) * values[t + 1] + q * bequest
        q_values = utility + beta * (cont[nxt] * probs).sum(axis=-1)
        policy[t] = np.argmax(q_values, axis=1)
        values[t] = q_values[np.arange(len(problem.grid)), policy[t]]
    return Solution(policy, values)


def policy_values(problem: ConsumeSaveProblem, table: np.ndarray) -> np.ndarray:
    """The exact values ``[t, g]`` of the policy ``table[t, g]`` (action indexes)."""
    _, utility, nxt = problem.tables()
    probs = np.asarray(problem.probabilities)
    bequest = problem.bequest(problem.grid)
    q, beta = problem.mortality, problem.discount
    table = np.asarray(table, dtype=np.int64)
    rows = np.arange(len(problem.grid))
    values = np.zeros((problem.horizon + 1, len(problem.grid)))
    values[-1] = bequest
    for t in range(problem.horizon - 1, -1, -1):
        cont = (1.0 - q) * values[t + 1] + q * bequest
        a = table[t]
        values[t] = utility[rows, a] + beta * (cont[nxt[rows, a]] * probs).sum(axis=-1)
    return values


def expected_value(problem: ConsumeSaveProblem, table: np.ndarray) -> float:
    """A policy's exact expected value over the starting wealths."""
    return float(policy_values(problem, table)[0][problem.start_index].mean())


# --------------------------------------------------------------------------------------------------
# Monte Carlo on common random numbers
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Episodes:
    """Pre-drawn randomness of ``n`` episodes: the starting grid index, each year's return index and death."""

    start: np.ndarray
    returns: np.ndarray
    deaths: np.ndarray

    def __len__(self) -> int:
        return len(self.start)


def draw_episodes(problem: ConsumeSaveProblem, n: int, seed: Any) -> Episodes:
    rng = np.random.default_rng(seed)
    start = problem.start_index[rng.integers(len(problem.start_wealth), size=n)]
    returns = rng.choice(len(problem.returns), size=(n, problem.horizon), p=np.asarray(problem.probabilities))
    deaths = rng.random((n, problem.horizon)) < problem.mortality
    return Episodes(start.astype(np.int64), returns.astype(np.int64), deaths)


def simulate(problem: ConsumeSaveProblem, table: np.ndarray, episodes: Episodes) -> np.ndarray:
    """Each episode's realised value under the policy ``table[t, g]``."""
    _, utility, nxt = problem.tables()
    table = np.asarray(table, dtype=np.int64)
    n = len(episodes)
    index = episodes.start.copy()
    alive = np.ones(n, dtype=bool)
    total = np.zeros(n)
    beta = problem.discount
    for t in range(problem.horizon):
        a = table[t, index]
        total += np.where(alive, beta**t * utility[index, a], 0.0)
        index = np.where(alive, nxt[index, a, episodes.returns[:, t]], index)
        ending = alive & (episodes.deaths[:, t] | (t == problem.horizon - 1))
        total += np.where(ending, beta ** (t + 1) * problem.bequest(problem.grid[index]), 0.0)
        alive &= ~ending
    return total


def gap_share(optimum: float, policy: float, nothing: float) -> float:
    """``(V* - V_pi) / (V* - V_0)``."""
    return (optimum - policy) / (optimum - nothing)


def _mc_gap(problem: ConsumeSaveProblem, table: np.ndarray, optimal: np.ndarray, episodes: Episodes) -> dict:
    """The gap share on ``episodes`` (common random numbers) and its standard error by the delta method."""
    best = simulate(problem, optimal, episodes)
    nothing = simulate(problem, np.zeros_like(optimal), episodes)
    mine = simulate(problem, table, episodes)
    lost, gap = best - mine, best - nothing
    share = float(lost.mean() / gap.mean())
    n = len(episodes)
    # Var of a ratio of means: (var(lost) - 2 r cov + r^2 var(gap)) / (n mean(gap)^2)
    cov = np.cov(lost, gap)
    var = (cov[0, 0] - 2 * share * cov[0, 1] + share**2 * cov[1, 1]) / (n * gap.mean() ** 2)
    return {
        "episodes": n,
        "optimum": float(best.mean()),
        "policy": float(mine.mean()),
        "nothing": float(nothing.mean()),
        "gap_share": share,
        "gap_share_se": float(math.sqrt(max(var, 0.0))),
    }


# --------------------------------------------------------------------------------------------------
# The environment and policy tables
# --------------------------------------------------------------------------------------------------

_FUNDING_CAP = 50.0
_FUNDING_LOG_CAP = 1000.0


def observation(problem: ConsumeSaveProblem, t: Any, index: Any) -> np.ndarray:
    """The observation of year ``t`` at grid index ``index`` (arrays broadcast): funding (wealth in years of written
    spending, capped at 50, / 50), its log scaled as the decision environment's, years elapsed and years remaining
    over the horizon."""
    funding = problem.grid[np.asarray(index)] / problem.written_spending
    t = np.asarray(t, dtype=float)
    funding, t = np.broadcast_arrays(funding, t)
    return np.stack(
        [
            np.minimum(funding, _FUNDING_CAP) / _FUNDING_CAP,
            np.log1p(np.minimum(funding, _FUNDING_LOG_CAP)) / math.log1p(_FUNDING_LOG_CAP),
            t / problem.horizon,
            (problem.horizon - t) / problem.horizon,
        ],
        axis=-1,
    ).astype(np.float32)


class ConsumeSaveEnv(gym.Env):
    """The problem as a gymnasium environment (see the module docstring). ``info["funding"]`` is the wealth in years
    of written spending (what a threshold policy reads). ``reset(options={"episode": (start, returns, deaths)})``
    replays pre-drawn randomness; otherwise it is drawn from the environment's generator."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(self, problem: ConsumeSaveProblem | None = None):
        super().__init__()
        self.problem = problem or ConsumeSaveProblem()
        _, self._utility, self._next = self.problem.tables()
        self.action_space = gym.spaces.MultiDiscrete([len(self.problem.levels)])
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(4,), dtype=np.float32)

    def _info(self) -> dict[str, Any]:
        return {"funding": float(self.problem.grid[self.index] / self.problem.written_spending), "t": self.t}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        p = self.problem
        if options and "episode" in options:
            start, returns, deaths = options["episode"]
            self.index = int(start)
            self.returns, self.deaths = np.asarray(returns, dtype=np.int64), np.asarray(deaths, dtype=bool)
        else:
            rng = self.np_random
            self.index = int(p.start_index[int(rng.integers(len(p.start_wealth)))])
            self.returns = rng.choice(len(p.returns), size=p.horizon, p=np.asarray(p.probabilities))
            self.deaths = rng.random(p.horizon) < p.mortality
        self.t = 0
        return observation(p, self.t, self.index), self._info()

    def step(self, action: Any):
        p = self.problem
        a = int(np.asarray(action).reshape(-1)[0])
        if not 0 <= a < len(p.levels):
            a = 0
        reward = p.discount**self.t * float(self._utility[self.index, a])
        self.index = int(self._next[self.index, a, self.returns[self.t]])
        done = bool(self.deaths[self.t]) or self.t == p.horizon - 1
        if done:
            reward += p.discount ** (self.t + 1) * float(p.bequest(p.grid[self.index]))
        self.t += 1
        obs = observation(p, min(self.t, p.horizon), self.index)
        return obs, float(reward), done, False, self._info()


def tabulate(problem: ConsumeSaveProblem, act_batch: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """A policy that maps observations to actions (rows to rows) as a table ``[t, g]`` of action indexes."""
    t, g = np.meshgrid(np.arange(problem.horizon), np.arange(len(problem.grid)), indexing="ij")
    obs = observation(problem, t.reshape(-1), g.reshape(-1))
    actions = np.asarray(act_batch(obs)).reshape(len(obs), -1)[:, 0]
    actions = np.where((actions >= 0) & (actions < len(problem.levels)), actions, 0)
    return actions.reshape(problem.horizon, len(problem.grid)).astype(np.int64)


#: The spending part of ThresholdPolicy (its names, bounds and rounding).
THRESHOLD_NAMES = ("t1", "t2", "t3", "spend_below_t1", "spend_t1_t2", "spend_t2_t3", "spend_above_t3")


def threshold_table(problem: ConsumeSaveProblem, params: Sequence[float]) -> np.ndarray:
    """:class:`~life_model_gym.baselines.policies.ThresholdPolicy`'s spending rule with ``params`` (:data:`THRESHOLD_NAMES`) as a
    table ``[t, g]``: the band of the funding (wealth / written spending) picks the change, rounded to the grid."""
    from life_model_gym.baselines.policies import ThresholdPolicy, _nearest

    policy = ThresholdPolicy(**dict(zip(THRESHOLD_NAMES, map(float, params))))
    funding = problem.grid / problem.written_spending
    row = np.array(
        [problem.levels.index(_nearest(policy.spend_pct(float(f)), problem.levels)) for f in funding], dtype=np.int64
    )
    return np.tile(row, (problem.horizon, 1))


def threshold_space():
    """The CEM's parameter space for :func:`threshold_table`: the spending part of
    :func:`life_model_gym.train.tune_rules.threshold_space` (the same thresholds, bands and order) with this problem's levels."""
    from .tune_rules import ParamSpace
    from .tune_rules import threshold_space as full

    space = full()
    levels = tuple(sorted(map(float, LEVELS)))
    bounds = {n: (lo, hi) for n, lo, hi in zip(space.names, space.low, space.high)}
    bounds.update({n: (levels[0], levels[-1]) for n in THRESHOLD_NAMES if n.startswith("spend_")})
    return ParamSpace(
        THRESHOLD_NAMES,
        tuple(bounds[n][0] for n in THRESHOLD_NAMES),
        tuple(bounds[n][1] for n in THRESHOLD_NAMES),
        categorical=tuple((n, levels) for n in THRESHOLD_NAMES if n.startswith("spend_")),
        ordered=space.ordered,
        bands=space.bands,
    )


# --------------------------------------------------------------------------------------------------
# The checks
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckResult:
    """A learner's result: the gap share exactly and on fresh Monte Carlo episodes, the budget and the time."""

    method: str
    exact: dict[str, float]
    monte_carlo: dict[str, float]
    budget: dict[str, Any]
    seconds: float
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def gap_share(self) -> float:
        return self.exact["gap_share"]


def _exact(problem: ConsumeSaveProblem, table: np.ndarray) -> dict[str, float]:
    optimum = solve(problem).expected(problem)
    nothing = expected_value(problem, np.zeros((problem.horizon, len(problem.grid)), dtype=np.int64))
    value = expected_value(problem, table)
    return {"optimum": optimum, "nothing": nothing, "policy": value, "gap_share": gap_share(optimum, value, nothing)}


def cem_check(
    problem: ConsumeSaveProblem | None = None,
    *,
    seed: int = 0,
    generations: int = 30,
    candidates: int = 24,
    train_episodes: int = 1000,
    val_episodes: int = 2000,
    eval_episodes: int = 4000,
) -> CheckResult:
    """Tune the threshold rule with :func:`life_model_gym.train.tune_rules.run_cem` and measure its gap share."""
    from .tune_rules import CEMSettings, run_cem

    problem = problem or ConsumeSaveProblem()
    if eval_episodes < 2000:
        raise ValueError("the check measures on at least 2,000 episodes")
    start = time.perf_counter()
    space = threshold_space()
    validation = draw_episodes(problem, val_episodes, [seed, 2])

    def train(rows: np.ndarray, generation: int) -> np.ndarray:
        batch = draw_episodes(problem, train_episodes, [seed, 1, generation])
        return np.array([simulate(problem, threshold_table(problem, r), batch).mean() for r in rows])

    def validate(vector: np.ndarray, generation: int) -> dict[str, Any]:
        values = simulate(problem, threshold_table(problem, vector), validation)
        return {"mean": float(values.mean()), "se": float(values.std(ddof=1) / math.sqrt(len(values)))}

    from life_model_gym.baselines.policies import ThresholdPolicy

    defaults = ThresholdPolicy.default_params()[[ThresholdPolicy.PARAM_NAMES.index(n) for n in THRESHOLD_NAMES]]
    state = run_cem(
        space,
        train,
        validate,
        generations=generations,
        settings=CEMSettings(candidates=candidates),
        seed=seed,
        init_mean=defaults,
    )
    table = threshold_table(problem, state["best"]["params"])
    optimal = solve(problem).policy
    mc = _mc_gap(problem, table, optimal, draw_episodes(problem, eval_episodes, [seed, 3]))
    return CheckResult(
        "cem",
        _exact(problem, table),
        mc,
        {
            "generations": generations,
            "candidates": candidates,
            "train_episodes_per_generation": train_episodes,
            "validation_episodes": val_episodes,
            "episode_evaluations": generations * candidates * train_episodes + (generations + 1) * val_episodes,
        },
        time.perf_counter() - start,
        {
            "params": dict(zip(THRESHOLD_NAMES, state["best"]["params"])),
            "best_generation": state["best"]["generation"],
            "source": state["best"]["source"],
        },
    )


class EditLoopEnv(gym.Env):
    """The same problem played the way the monthly decision environment is: a year is ``months`` ``advance`` actions, the
    spending level is a setting that stays until an edit changes it, edits take no time and are legal in the year's
    first month (one a year), and the year's reward is paid by the ``advance`` that ends it. A level can be set for
    every year, so the optimum is the yearly problem's, while a decision now lies ``months`` steps and more from its
    first reward. The observation is the yearly one, the month, the level in force (one-hot) and the action mask."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(self, problem: ConsumeSaveProblem | None = None, months: int = 12):
        super().__init__()
        self.yearly = ConsumeSaveEnv(problem)
        self.problem = self.yearly.problem
        self.months = int(months)
        n = len(self.problem.levels)
        self.action_space = gym.spaces.Discrete(1 + n)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(4 + 1 + n + 1 + n,), dtype=np.float32)

    def _observed(self) -> np.ndarray:
        n = len(self.problem.levels)
        level = np.zeros(n)
        level[self.level] = 1.0
        mask = np.ones(1 + n)
        mask[1:] = 0.0 if self.month or self.edited else 1.0 - level
        return np.concatenate([self.base, [self.month / self.months], level, mask]).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self.base, info = self.yearly.reset(seed=seed, options=options)
        self.level, self.month, self.edited = 0, 0, False
        return self._observed(), info

    def step(self, action: Any):
        action = int(np.asarray(action).reshape(-1)[0])
        if action and not self.month and not self.edited:
            self.level, self.edited = action - 1, True
            return self._observed(), 0.0, False, False, {}
        self.month += 1
        if self.month < self.months:
            return self._observed(), 0.0, False, False, {}
        self.month, self.edited = 0, False
        self.base, reward, done, _, info = self.yearly.step([self.level])
        return self._observed(), reward, done, False, info


def _play_edit_loop(problem: ConsumeSaveProblem, months: int, act_batch: Any, episodes: Episodes) -> np.ndarray:
    """The value of each of ``episodes`` under a policy of :class:`EditLoopEnv`, played side by side."""
    n = len(episodes)
    envs = [EditLoopEnv(problem, months) for _ in range(n)]
    obs = np.stack(
        [
            e.reset(options={"episode": ep})[0]
            for e, ep in zip(envs, zip(episodes.start, episodes.returns, episodes.deaths))
        ]
    )
    values, running = np.zeros(n), np.arange(n)
    while len(running):
        actions = act_batch(obs[running])
        left = []
        for i, action in zip(running, actions):
            obs[i], reward, done, _, _ = envs[i].step(action)
            values[i] += reward
            if not done:
                left.append(i)
        running = np.asarray(left, dtype=int)
    return values


def edit_loop_check(
    problem: ConsumeSaveProblem | None = None,
    *,
    seed: int = 0,
    months: int = 12,
    gae_time: str = "year",
    total_steps: int = 1_000_000,
    eval_every: int = 100_000,
    val_episodes: int = 500,
    eval_episodes: int = 2000,
    out_dir: str | Path,
    say: Callable[[str], None] | None = None,
    **overrides: Any,
) -> dict[str, float]:
    """PPO as :func:`life_model_gym.train.train_policy.train_ppo` sets it up for monthly decisions, on :class:`EditLoopEnv`: the
    chosen checkpoint's share of the gap between doing nothing (1) and the exact optimum (0) left open, with its
    standard error, on common Monte Carlo episodes."""
    import json

    from stable_baselines3 import PPO

    from life_model_gym.guards import require_synthetic_source

    from .train_policy import NeuralPolicy, ObsNormalizer, TrainConfig, train_ppo

    problem = problem or ConsumeSaveProblem()
    out = Path(require_synthetic_source(out_dir))
    config = TrainConfig(
        seed=seed, total_steps=total_steps, eval_every=eval_every, allow_small=True, cadence="month",
        gae_time=gae_time, **{"envs": 4, "n_steps": 1024, **overrides},
    )  # fmt: skip
    validation = draw_episodes(problem, val_episodes, [seed, 2])

    def evaluate(policy: NeuralPolicy) -> dict[str, Any]:
        values = _play_edit_loop(problem, months, policy.act_batch, validation)
        return {"mean": float(values.mean()), "se": float(values.std(ddof=1) / math.sqrt(len(values)))}

    result = train_ppo(lambda i: EditLoopEnv(problem, months), evaluate, config, out, say=say)
    normalizer = ObsNormalizer.from_dict(json.loads((out / "obs_norm.json").read_text(encoding="utf-8")))
    best = NeuralPolicy(PPO.load(out / "model.zip", device="cpu"), normalizer, levers="spend", cadence="month")
    episodes = draw_episodes(problem, eval_episodes, [seed, 3])
    mine = _play_edit_loop(problem, months, best.act_batch, episodes)
    solved = solve(problem).policy
    optimal, nothing = simulate(problem, solved, episodes), simulate(problem, np.zeros_like(solved), episodes)
    gap = float((optimal - nothing).mean())
    return {
        "gap_share": float((optimal - mine).mean()) / gap,
        "se": float((optimal - mine).std(ddof=1)) / math.sqrt(len(mine)) / gap,
        "best_steps": int(result["best"]["steps"]),
        "seconds": float(result["seconds"]),
    }


def ppo_check(
    problem: ConsumeSaveProblem | None = None,
    *,
    seed: int = 0,
    total_steps: int = 4_000_000,
    eval_every: int = 200_000,
    envs: int = 4,
    val_episodes: int = 2000,
    eval_episodes: int = 4000,
    out_dir: str | Path | None = None,
    say: Callable[[str], None] | None = None,
    **overrides: Any,
) -> CheckResult:
    """Train with :func:`life_model_gym.train.train_policy.train_ppo` on :class:`ConsumeSaveEnv` and measure the chosen
    checkpoint's gap share."""
    from stable_baselines3 import PPO

    from life_model_gym.guards import require_synthetic_source

    from .train_policy import NeuralPolicy, ObsNormalizer, TrainConfig, train_ppo

    problem = problem or ConsumeSaveProblem()
    if eval_episodes < 2000:
        raise ValueError("the check measures on at least 2,000 episodes")
    out = Path(require_synthetic_source(out_dir or CHECKPOINTS / "known_optimum" / f"ppo_s{seed}"))
    config = TrainConfig(
        seed=seed,
        envs=envs,
        total_steps=total_steps,
        eval_every=eval_every,
        allow_small=True,
        n_steps=overrides.pop("n_steps", 512),
        batch_size=overrides.pop("batch_size", 256),
        **overrides,
    )
    validation = draw_episodes(problem, val_episodes, [seed, 2])

    def evaluate(policy: NeuralPolicy) -> dict[str, Any]:
        values = simulate(problem, tabulate(problem, policy.act_batch), validation)
        return {"mean": float(values.mean()), "se": float(values.std(ddof=1) / math.sqrt(len(values)))}

    start = time.perf_counter()
    result = train_ppo(lambda i: ConsumeSaveEnv(problem), evaluate, config, out, say=say)
    import json

    normalizer = ObsNormalizer.from_dict(json.loads((out / "obs_norm.json").read_text(encoding="utf-8")))
    best = NeuralPolicy(PPO.load(out / "model.zip", device="cpu"), normalizer, levers="spend")
    table = tabulate(problem, best.act_batch)
    optimal = solve(problem).policy
    mc = _mc_gap(problem, table, optimal, draw_episodes(problem, eval_episodes, [seed, 3]))
    return CheckResult(
        "ppo",
        _exact(problem, table),
        mc,
        {
            "total_steps": total_steps,
            "steps_run": result["steps"],
            "envs": envs,
            "eval_every": eval_every,
            "net": list(config.net),
            "validation_episodes": val_episodes,
        },
        time.perf_counter() - start,
        {"best_steps": result["best"]["steps"], "curve": result["curve"]},
    )


def format_result(result: CheckResult) -> str:
    exact, mc = result.exact, result.monte_carlo
    return (
        f"{result.method}: gap share {exact['gap_share'] * 100:.2f}% exact, {mc['gap_share'] * 100:.2f}% "
        f"(SE {mc['gap_share_se'] * 100:.2f}) on {mc['episodes']} episodes; optimum {exact['optimum']:.4f}, "
        f"do nothing {exact['nothing']:.4f}, policy {exact['policy']:.4f}; budget {result.budget}; "
        f"{result.seconds:.0f} s\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.train.known_optimum", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--method", choices=("cem", "ppo", "both"), default="both")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--ppo-steps", type=int, default=4_000_000)
    parser.add_argument("--eval-every", type=int, default=200_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--eval-episodes", type=int, default=4000)
    args = parser.parse_args(argv)
    problem = ConsumeSaveProblem()
    solution = solve(problem)
    nothing = expected_value(problem, np.zeros_like(solution.policy))
    lines = [
        f"problem: {asdict(problem)}",
        f"optimum {solution.expected(problem):.4f}, do nothing {nothing:.4f}",
    ]
    sys.stdout.write("\n".join(lines) + "\n")

    def say(message: str) -> None:
        sys.stdout.write(message + "\n")
        sys.stdout.flush()

    if args.method in ("cem", "both"):
        result = cem_check(problem, seed=args.seed, generations=args.generations, eval_episodes=args.eval_episodes)
        sys.stdout.write(format_result(result))
        sys.stdout.write(f"  params {result.detail['params']}\n")
    if args.method in ("ppo", "both"):
        result = ppo_check(
            problem,
            seed=args.seed,
            total_steps=args.ppo_steps,
            eval_every=args.eval_every,
            envs=args.envs,
            eval_episodes=args.eval_episodes,
            say=say,
        )
        sys.stdout.write(format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
