# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Decision policies for :class:`life_model_gym.envs.spec_env.SpecEnv`.

A policy maps the environment's observation and ``info`` to an action (:meth:`Policy.act`). Rule-like policies read
the unscaled state the environment puts in ``info`` (the rule executor's :class:`~life_model_gym.actions.rules.Observation`, the
adults' ages, the masks, the slot names), which is the same observable state the vector holds. Every policy
respects the masks: a value it would choose but may not is left as written.

* :class:`AsWritten`: every slot as written. Its paired return is 0 by construction.
* :class:`FixedRule`: one or more conditional-step tokens (``spend:hh:-10@if-fundlt15``) played through the
  environment: in each year the step's condition holds, its slot takes the step's level. Its episode is exactly the
  trial :func:`life_model_gym.reward.trials.run_paired` runs with that step (``tests/envs/test_spec_env.py``).
* :class:`Constant`: fixed levels every year (``Constant(spend=-10)``, ``Constant(equity=60)``).
* :class:`RandomPolicy`: a uniformly random legal value in every slot, from its own seeded generator.
* :class:`ThresholdPolicy`: a small parameterised rule for a derivative-free tuner, with a flat parameter vector,
  bounds and :meth:`~ThresholdPolicy.from_params` / :meth:`~ThresholdPolicy.to_params`:

  - *spending*: three funding thresholds ``t1 <= t2 <= t3`` (years of written spending; sorted when used) split
    funding into four bands, and each band has a spending change in percent, rounded to the nearest level of the
    environment's grid (-25 to +100);
  - *equity share*, per adult with economy accounts: ``e = base + age_slope * (age - 60) / 10 + funding_slope *
    ln(funding / 20)`` percent (funding at least 0.5 years in the log), rounded to the nearest of 40, 60, 80 and
    100, when ``alloc_on >= 0.5``; otherwise as written.

  The defaults are a starting point for tuning, not a recommendation.

**Monthly decisions** (the environment's ``cadence="month"``). ``AsWritten``, ``FixedRule``, ``Constant`` and
``ThresholdPolicy`` also define ``month_edits``: each month they compute the same targets from the month's
``info`` (the conditions and the bands decided afresh every month) and return the edits that bring the settings in
force to them (:func:`edits_toward`; a slot already at its target is not edited, so a setting persists while the
target does). ``RandomPolicy`` takes a uniformly random legal action at every step. :class:`YearlyReplay` plays a
yearly rule-like policy monthly exactly as the yearly environment plays it (a test holds the two to the same record).
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from life_model_gym.actions.rules import check_shared_levers
from life_model_gym.actions.steps import (
    CONDITIONAL_FAMILIES,
    ConditionalStepUnsupported,
    Plan,
    Step,
    parse_condition,
)
from life_model_gym.envs.spec_env import ALLOC_LEVELS, SPEND_LEVELS, SpecEnv

__all__ = [
    "LEVERS",
    "AsWritten",
    "Constant",
    "Episode",
    "FixedRule",
    "Policy",
    "RandomPolicy",
    "SlotSubset",
    "ThresholdPolicy",
    "WideRule",
    "YearlyReplay",
    "edits_toward",
    "play_episode",
]


def _masks(info: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """``{slot name: boolean mask}`` from ``info``'s flattened mask and slot names."""
    sizes = [_slot_size(name) for name in info["slots"]]
    flat = np.asarray(info["action_mask"], dtype=bool)
    out, start = {}, 0
    for name, size in zip(info["slots"], sizes):
        out[name] = flat[start : start + size]
        start += size
    return out


def _slot_size(name: str) -> int:
    lever = name.split(":")[0]
    return {"spend": len(SPEND_LEVELS), "alloc": len(ALLOC_LEVELS)}.get(lever, 2)


class Policy:
    """A decision policy: :meth:`reset` at the start of an episode, then :meth:`act` every year. In the monthly
    environment a policy either returns one action index per :meth:`act` (an edit, or ``advance``) or, when it
    defines ``month_edits(observation, info)``, the month's edits at once (:meth:`SpecEnv.step_month
    <life_model_gym.envs.spec_env.SpecEnv.step_month>`)."""

    name = "policy"

    def reset(self, info: Mapping[str, Any]) -> None:
        """Called with the episode's first ``info``."""

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        return self.act(observation, info)


def edits_toward(info: Mapping[str, Any], targets: Mapping[str, int]) -> list[str]:
    """Monthly: the legal edits (tokens) that bring the settings in force to ``targets`` (slot name -> value index;
    a slot not named is meant as written). A setting slot (``spend``, ``alloc:<k>``) is edited when its target
    differs from the value in force; a one-way slot (``claim``, ``retire``, ``roth``) when its target is a value
    other than 0. Edits the masks forbid now are left out."""
    mask, ids, settings = info["action_mask"], info["edit_ids"], info["settings"]
    out = []
    for name in info["edit_slots"]:
        value = int(targets.get(name, 0))
        if value == settings[name]:
            continue
        index = ids.get((name, value))
        if index is not None and mask[index]:
            out.append(info["edits"][index - 1])
    return out


def _choose(info: Mapping[str, Any], values: Mapping[str, int]) -> np.ndarray:
    """The action with ``values`` (slot name -> index) where legal, as written elsewhere."""
    masks = _masks(info)
    action = np.zeros(len(info["slots"]), dtype=np.int64)
    for i, name in enumerate(info["slots"]):
        index = int(values.get(name, 0))
        if index and masks[name][index]:
            action[i] = index
    return action


class AsWritten(Policy):
    """Every slot as written: the reference policy (monthly: no edit, ever)."""

    name = "as_written"

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        return np.zeros(len(info["slots"]), dtype=np.int64)

    def month_edits(self, observation: np.ndarray, info: Mapping[str, Any]) -> list[str]:
        return []


def _spend_index(pct: int) -> int:
    if pct not in SPEND_LEVELS:
        raise ValueError(f"spending change {pct}% is not on the environment's grid {SPEND_LEVELS}")
    return SPEND_LEVELS.index(pct)


def _alloc_index(equity: int) -> int:
    if equity not in ALLOC_LEVELS:
        raise ValueError(f"equity {equity}% is not on the environment's grid {ALLOC_LEVELS[1:]}")
    return ALLOC_LEVELS.index(equity)


def _adult_slot(lever: str, person_id: str, info: Mapping[str, Any]) -> str:
    adults = tuple(info["adults"])
    if person_id not in adults:
        raise ValueError(f"no adult {person_id!r} in the household (adults: {', '.join(adults)})")
    return f"{lever}:{adults.index(person_id)}"


class FixedRule(Policy):
    """Conditional steps (``family:target[:params]@if-<cond>``, families ``spend``, ``alloc``, ``claim``,
    ``retire`` and ``roth``) played through the environment: in a year a step's condition holds on
    ``info["observation"]``, its slot takes the step's level (``spend`` and ``alloc``) or ``yes`` (the others), where
    legal; otherwise as written. Steps share a slot only as bands (:mod:`life_model_gym.actions.rules`)."""

    def __init__(self, steps: "str | Step | Plan | Iterable[str | Step]"):
        if isinstance(steps, Plan):
            parsed = list(steps.steps)
        elif isinstance(steps, (str, Step)):
            parsed = list(Plan.parse(steps).steps) if isinstance(steps, str) else [steps]
        else:
            parsed = [s if isinstance(s, Step) else Step.parse(s) for s in steps]
        if not parsed:
            raise ValueError("a FixedRule needs at least one conditional step")
        self.steps = tuple(parsed)
        self._rules = []
        for step in self.steps:
            if step.timing.kind != "condition":
                raise ConditionalStepUnsupported(f"{step.token()}: a FixedRule plays conditional steps only")
            if step.family not in CONDITIONAL_FAMILIES:
                raise ConditionalStepUnsupported(f"{step.token()}: no environment slot plays {step.family}")
            condition = parse_condition(str(step.timing.value))
            if step.family == "spend":
                level = _spend_index(int(step.params[0]))
            elif step.family == "alloc":
                level = _alloc_index(int(step.params[0]))
            else:
                level = 1
            self._rules.append((step, condition, level))
        check_shared_levers([(step, condition) for step, condition, _ in self._rules])
        self.name = "+".join(step.token() for step in self.steps)

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        return _choose(info, self._targets(info))

    def month_edits(self, observation: np.ndarray, info: Mapping[str, Any]) -> list[str]:
        """Monthly: each step's condition decided afresh every month on the month's observation."""
        return edits_toward(info, self._targets(info))

    def _targets(self, info: Mapping[str, Any]) -> dict[str, int]:
        measured = info["observation"]
        values: dict[str, int] = {}
        for step, condition, level in self._rules:
            slot = "spend" if step.family == "spend" else _adult_slot(step.family, step.target, info)
            if slot not in info["slots"]:
                raise ValueError(f"{step.token()}: the environment has no {slot} slot (its levers leave it out)")
            if condition.holds(measured.measure(condition)):
                values[slot] = level
        return values


class Constant(Policy):
    """Fixed levels in every year: ``spend`` (percent change) and ``equity`` (percent, every adult with economy
    accounts)."""

    def __init__(self, *, spend: int = 0, equity: int | None = None):
        self.spend = _spend_index(int(spend))
        self.equity = 0 if equity is None else _alloc_index(int(equity))
        parts = []
        if spend:
            parts.append(f"spend{int(spend):+d}")
        if equity is not None:
            parts.append(f"equity{int(equity)}")
        self.name = "constant_" + ("_".join(parts) or "as_written")

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        return _choose(info, self._targets(info))

    def month_edits(self, observation: np.ndarray, info: Mapping[str, Any]) -> list[str]:
        return edits_toward(info, self._targets(info))

    def _targets(self, info: Mapping[str, Any]) -> dict[str, int]:
        values = {"spend": self.spend}
        for k in range(len(info["adults"])):
            values[f"alloc:{k}"] = self.equity
        return values


class RandomPolicy(Policy):
    """A uniformly random legal value in every slot, from a generator seeded once at construction (so a fixed
    sequence of episodes is reproducible). Monthly: a uniformly random legal action at every step (``advance``
    included), so a month sees a geometric number of edits."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> Any:
        if info.get("cadence") == "month":
            return int(self.rng.choice(np.flatnonzero(info["action_mask"])))
        masks = _masks(info)
        return np.array(
            [int(self.rng.choice(np.flatnonzero(masks[name]))) for name in info["slots"]],
            dtype=np.int64,
        )


_SPEND_RANGE = (float(min(SPEND_LEVELS)), float(max(SPEND_LEVELS)))
#: ThresholdPolicy parameters: (name, default, low, high).
_THRESHOLD_PARAMS: tuple[tuple[str, float, float, float], ...] = (
    ("t1", 10.0, 0.0, 60.0),
    ("t2", 15.0, 0.0, 60.0),
    ("t3", 25.0, 0.0, 60.0),
    ("spend_below_t1", -10.0, *_SPEND_RANGE),
    ("spend_t1_t2", 0.0, *_SPEND_RANGE),
    ("spend_t2_t3", 0.0, *_SPEND_RANGE),
    ("spend_above_t3", 10.0, *_SPEND_RANGE),
    ("equity_base", 80.0, 40.0, 100.0),
    ("equity_age_slope", -5.0, -30.0, 30.0),
    ("equity_funding_slope", 5.0, -30.0, 30.0),
    ("alloc_on", 1.0, 0.0, 1.0),
)


def _nearest(value: float, grid: Sequence[int]) -> int:
    """The grid value nearest ``value`` (the lower one at a tie)."""
    return min(sorted(grid), key=lambda g: (abs(g - value), g))


@dataclass
class ThresholdPolicy(Policy):
    """Spending by funding band and an equity share by age and funding (see the module docstring)."""

    t1: float = 10.0
    t2: float = 15.0
    t3: float = 25.0
    spend_below_t1: float = -10.0
    spend_t1_t2: float = 0.0
    spend_t2_t3: float = 0.0
    spend_above_t3: float = 10.0
    equity_base: float = 80.0
    equity_age_slope: float = -5.0
    equity_funding_slope: float = 5.0
    alloc_on: float = 1.0
    name: str = field(default="threshold", compare=False)

    PARAM_NAMES = tuple(name for name, _, _, _ in _THRESHOLD_PARAMS)

    @classmethod
    def bounds(cls) -> tuple[np.ndarray, np.ndarray]:
        """``(low, high)`` of the flat parameter vector."""
        return (
            np.array([lo for _, _, lo, _ in _THRESHOLD_PARAMS], dtype=float),
            np.array([hi for _, _, _, hi in _THRESHOLD_PARAMS], dtype=float),
        )

    @classmethod
    def default_params(cls) -> np.ndarray:
        return np.array([d for _, d, _, _ in _THRESHOLD_PARAMS], dtype=float)

    @classmethod
    def from_params(cls, params: Sequence[float]) -> "ThresholdPolicy":
        """The policy of a flat parameter vector (:attr:`PARAM_NAMES` order), clipped to :meth:`bounds`."""
        values = np.asarray(params, dtype=float).reshape(-1)
        if values.shape[0] != len(_THRESHOLD_PARAMS):
            raise ValueError(f"expected {len(_THRESHOLD_PARAMS)} parameters, got {values.shape[0]}")
        if not np.all(np.isfinite(values)):
            raise ValueError("parameters must be finite")
        low, high = cls.bounds()
        values = np.clip(values, low, high)
        return cls(**{name: float(v) for name, v in zip(cls.PARAM_NAMES, values)})

    def to_params(self) -> np.ndarray:
        return np.array([getattr(self, name) for name in self.PARAM_NAMES], dtype=float)

    def spend_pct(self, funding: float) -> int:
        """The spending change (a grid level) at ``funding`` years."""
        t1, t2, t3 = sorted((self.t1, self.t2, self.t3))
        if funding < t1:
            pct = self.spend_below_t1
        elif funding < t2:
            pct = self.spend_t1_t2
        elif funding < t3:
            pct = self.spend_t2_t3
        else:
            pct = self.spend_above_t3
        return _nearest(pct, SPEND_LEVELS)

    def equity_pct(self, age: float, funding: float) -> int:
        """The equity share (a grid level) at ``age`` and ``funding`` years."""
        years = min(max(funding, 0.5), 1000.0)
        value = (
            self.equity_base
            + self.equity_age_slope * (age - 60.0) / 10.0
            + self.equity_funding_slope * math.log(years / 20.0)
        )
        return _nearest(value, [level for level in ALLOC_LEVELS if level is not None])

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        return _choose(info, self._targets(info))

    def month_edits(self, observation: np.ndarray, info: Mapping[str, Any]) -> list[str]:
        """Monthly: the bands and the equity rule re-evaluated every month on the month's observation."""
        return edits_toward(info, self._targets(info))

    def _targets(self, info: Mapping[str, Any]) -> dict[str, int]:
        funding = float(info["observation"].funding)
        values = {"spend": SPEND_LEVELS.index(self.spend_pct(funding))}
        if self.alloc_on >= 0.5:
            for k, age in enumerate(info["ages"]):
                if age is not None:
                    values[f"alloc:{k}"] = ALLOC_LEVELS.index(self.equity_pct(float(age), funding))
        return values


class YearlyReplay(Policy):
    """A yearly rule-like policy played in the monthly environment exactly as the yearly environment plays it: at
    each year's first simulated month it is asked for the year's action on what the yearly environment would show
    there (``info["year_observation"]``, whose high-water marks count year starts only, and the yearly masks
    ``info["year_masks"]``), every slot is set to its choice, and no other edit is made that year, but for a claim:
    the yearly ``claim`` lever claims at the age reached that year, from the birth month (at 62, from the first month
    benefits can be paid for, ``info["earliest_claims"]``, which can be the next January), so the claim edit is made in
    that month (or at once, when it has passed). It reads ``info``, never the observation vector, so a policy that
    reads the vector cannot be replayed."""

    def __init__(self, policy: Policy, name: str | None = None):
        if getattr(policy, "reads_vector", False):
            raise ValueError("a policy that reads the observation vector cannot be replayed on another cadence")
        self.policy = policy
        self.name = name or f"{getattr(policy, 'name', type(policy).__name__)}_yearly"
        self._claims: dict[int, tuple[int, int]] = {}

    def reset(self, info: Mapping[str, Any]) -> None:
        self._claims = {}
        self.policy.reset(info)

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        return self.policy.act(observation, info)

    def month_edits(self, observation: np.ndarray, info: Mapping[str, Any]) -> list[str]:
        targets = dict(info["settings"])
        if info["first_month_of_year"]:
            view = dict(info)
            view.update(action_mask=info["year_masks"], observation=info["year_observation"])
            view.pop("cadence", None)
            action = np.asarray(self.policy.act(observation, view)).reshape(-1)
            now = (int(info["year"]), int(info["month"]))
            self._claims = {k: when for k, when in self._claims.items() if when > now}
            for name, value in zip(info["slots"], action):
                lever, _, k = name.partition(":")
                if lever == "claim":
                    if value:
                        when = (int(info["year"]), int(info["births"][int(k)][1]))
                        earliest = (info.get("earliest_claims") or (None,) * (int(k) + 1))[int(k)]
                        self._claims[int(k)] = max(when, tuple(earliest)) if earliest is not None else when
                    targets[name] = 0
                else:
                    targets[name] = int(value)
        for k, when in list(self._claims.items()):
            if (int(info["year"]), int(info["month"])) >= when:
                targets[f"claim:{k}"] = 1
                del self._claims[k]
        return edits_toward(info, targets)


#: The lever families of the yearly environment.
LEVERS = ("spend", "alloc", "claim", "retire", "roth")

_ADULTS = 2


def _slot(info: Mapping[str, Any], lever: str, k: int) -> str | None:
    name = f"{lever}:{k}"
    return name if name in info["slots"] else None


class _OneWay(Policy):
    """Shared by the kinds that delay retirements: counts the delays taken per adult in the episode."""

    def reset(self, info: Mapping[str, Any]) -> None:
        self._delays = [0] * _ADULTS

    def _finish(self, info: Mapping[str, Any], values: dict[str, int]) -> np.ndarray:
        action = _choose(info, values)
        for k in range(_ADULTS):
            name = _slot(info, "retire", k)
            if name is not None and action[info["slots"].index(name)]:
                self._delays[k] += 1
        return action


class WideRule(_OneWay):
    """``ThresholdPolicy``'s spending and equity rules, and rules for the retirement, claim and Roth slots (see the
    module docstring)."""

    EXTRA = (
        ("retire_below", 0.0, 0.0, 100.0),
        ("retire_max", 3.0, 1.0, 3.0),
        ("claim_age", 71.0, 62.0, 71.0),
        ("claim_below", 0.0, 0.0, 60.0),
        ("roth_below", 0.0, 0.0, 60.0),
    )

    def __init__(self, params: Mapping[str, float], name: str = "wide"):
        self.base = ThresholdPolicy(**{n: float(params[n]) for n in ThresholdPolicy.PARAM_NAMES})
        self.p = {n: float(params[n]) for n, *_ in self.EXTRA}
        self.name = name
        self._delays = [0] * _ADULTS

    def _spend_alloc(self, observation: np.ndarray, info: Mapping[str, Any]) -> dict[str, int]:
        return self.base._targets(info)

    def _retire_ok(self, info: Mapping[str, Any], k: int, age: float) -> bool:
        return True

    def _claim_extra(self, info: Mapping[str, Any]) -> bool:
        return False

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        funding = float(info["observation"].funding)
        values = self._spend_alloc(observation, info)
        p = self.p
        for k, age in enumerate(info["ages"]):
            if age is None:
                continue
            if (
                funding < p["retire_below"]
                and self._delays[k] < round(p["retire_max"])
                and self._retire_ok(info, k, age)
            ):
                values[f"retire:{k}"] = 1
            by_age = p["claim_age"] < 71.0 and age >= p["claim_age"]
            if by_age or funding < p["claim_below"] or self._claim_extra(info):
                values[f"claim:{k}"] = 1
            if funding < p["roth_below"]:
                values[f"roth:{k}"] = 1
        return self._finish(info, values)


class SlotSubset(Policy):
    """``policy`` with every slot whose lever is not in ``levers`` kept as written."""

    def __init__(self, policy: Any, levers: Sequence[str], name: str | None = None):
        unknown = sorted(set(levers) - set(LEVERS))
        if unknown:
            raise ValueError(f"unknown levers {unknown}; expected some of {', '.join(LEVERS)}")
        if not levers:
            raise ValueError("a slot subset needs at least one lever")
        self.policy = policy
        self.levers = tuple(lever for lever in LEVERS if lever in set(levers))
        self.reads_vector = getattr(policy, "reads_vector", False)
        inner = getattr(policy, "name", type(policy).__name__)
        self.name = name or f"{inner}[{'+'.join(self.levers)}]"

    def reset(self, info: Mapping[str, Any]) -> None:
        self.policy.reset(info)

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        action = np.array(self.policy.act(observation, info), dtype=np.int64).reshape(-1)
        for i, slot in enumerate(info["slots"]):
            if slot.split(":")[0] not in self.levers:
                action[i] = 0
        return action


# --------------------------------------------------------------------------------------------------
# Playing and evaluating
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Episode:
    """One played episode: the household (its spec digest and, when drawn through a split, its seed), the trial
    seed, the profile, the episode's utility, the household-as-written utility on the same future and their
    difference, the years decided, and the record's shortfall years and terminal wealth."""

    household: str
    household_seed: int | None
    trial_seed: int
    profile: str
    utility: float
    reference_utility: float
    paired: float
    years: int
    shortfall_years: int
    terminal_wealth: float
    absolute_return: float
    steps_return: float


def play_episode(env: SpecEnv, policy: Policy, options: Mapping[str, Any]) -> tuple[Episode, dict[str, Any]]:
    """Play one episode of ``policy`` on ``env`` from ``reset(options=options)``: the :class:`Episode` and the final
    ``info``. ``steps_return`` is the sum of the rewards the environment paid (its reward mode). In the monthly
    environment a policy with ``month_edits`` plays through :meth:`~life_model_gym.envs.spec_env.SpecEnv.step_month`, any other
    one action index at a time."""
    observation, info = env.reset(options=dict(options))
    policy.reset(info)
    total = 0.0
    by_month = info.get("cadence") == "month" and hasattr(policy, "month_edits")
    while True:
        if by_month:
            step = env.step_month(policy.month_edits(observation, info))
        else:
            step = env.step(policy.act(observation, info))
        observation, reward, terminated, truncated, info = step
        total += reward
        if terminated or truncated:
            break
    episode = Episode(
        household=info["household"],
        household_seed=info["household_seed"],
        trial_seed=int(info["trial_seed"]),
        profile=info["profile"],
        utility=float(info["utility"]),
        reference_utility=float(info["reference_utility"]),
        paired=float(info["paired"]),
        years=int(info["years"]),
        shortfall_years=int(info["summary"]["shortfall_years"]),
        terminal_wealth=float(info["summary"]["terminal_wealth"]),
        absolute_return=float(info["utility"]),
        steps_return=float(total),
    )
    return episode, info
