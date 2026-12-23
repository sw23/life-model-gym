# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Trade-off remedies for a household that is not on track: the spending bands and the retirement delay of a
decision rule tuned on generated households, played on one household's plan so the reactive-rules stage can
confirm them for that household (:func:`life_model_gym.baselines.adviser.reactive.reactive_rules` with ``tradeoffs=True``).

**The rule.** :data:`TUNED_RULE_PARAMS` are the parameters of ``wide_s1``, a :class:`~life_model_gym.baselines.policies.WideRule`
tuned by :func:`life_model_gym.train.wide_rule.tune_wide_rule` (seed 1, the ``balanced`` profile, the ``train`` split) and
chosen on the ``validation`` split among three tuned wide rules and five threshold rules. They are copied here so
the adviser never reads a checkpoint; nothing is tuned per household. Its two parts used here:

* *spending bands*: living spending 20% lower in any year that starts with savings covering fewer than
  :func:`band_threshold` years (about 8.2) of written living spending, and 20% higher in a year that starts with at
  least :func:`raise_threshold` years (20: the rule as tuned raises in every year it does not cut, which made futures
  run short; see :data:`RAISE_FROM_YEARS`);
* *retirement delay*: in the January a working adult's retirement is due, while savings cover fewer than
  :func:`delay_threshold` years (about 47) of written living spending, the retirement moves a year later, at most
  three times per adult (the environment's ``retire`` lever).

**The remedies** (:data:`TRADEOFF_KINDS`): ``delay`` (the retirement delay alone), ``bands`` (the spending bands
alone) and ``both``, each also with a spending guardrail the adviser offers (:class:`WithGuardrail`). Each is the
rule with every other slot kept as written (:class:`life_model_gym.baselines.policies.SlotSubset`)
on the household with its plan compiled in. Neither is an efficiency step: one asks for more years of work, the
other for lower spending while savings are short (and higher spending otherwise), so the adviser presents each as a
trade-off the person chooses.

**How they run.** The thresholds lie off the conditional-step grid (:data:`life_model_gym.actions.steps.CONDITIONS`).

* ``delay`` (alone or with a guardrail) runs in the trials' own rule executor (:mod:`life_model_gym.actions.rules`): the plan,
  the guardrail when there is one, and one conditional ``retire`` step per working adult are split by
  :func:`~life_model_gym.actions.rules.compile_with_rules` as :func:`life_model_gym.reward.trials.run_paired` splits any plan, and each
  ``retire`` rule's condition is then set to funding below :func:`delay_threshold` years. That is the executor's
  own delay (at most :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS` per person, ended by the first January the
  condition fails), the lever the environment's ``retire`` slot plays, so the record is the one the environment
  gives (the test checks it); its ``rules_active`` names the rules by their tokens (``retire:<person>@if-fundlt20``
  for the delay, whatever its threshold).
* ``bands`` and ``both`` run in the decision environment (:class:`life_model_gym.envs.spec_env.SpecEnv`), whose levers are the
  conditional steps' own: a plan played there with every slot as written gives exactly ``run_paired``'s record
  (``tests/envs/test_spec_env.py``; :func:`run_tradeoff`'s test checks it again), with the years each lever acted in as the
  record's ``rules_active`` (``spend:hh:-20``, ``spend:hh:20``, ``retire:<person>``) and the plan's own records (when
  given) standing in for the environment's as-written runs. With a guardrail they need its cut on the
  environment's spending grid (:data:`life_model_gym.envs.spec_env.SPEND_LEVELS`; :func:`guardrail_playable`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from typing import Any

__all__ = [
    "BAND_CUT",
    "BAND_RAISE",
    "PROFILE_TRADEOFFS",
    "TRADEOFF_KINDS",
    "TRADEOFF_LEVERS",
    "TRADEOFF_MARK",
    "TUNED_RULE",
    "TUNED_RULE_PARAMS",
    "FundingBelow",
    "WithGuardrail",
    "allowed_tradeoffs",
    "band_threshold",
    "delay_rules",
    "delay_threshold",
    "guardrail_playable",
    "is_tradeoff_key",
    "run_tradeoff",
    "split_tradeoff_key",
    "tradeoff_key",
    "tradeoff_policy",
]

#: The tuned rule the remedies come from.
TUNED_RULE = "wide_s1"
#: Its parameters (:class:`~life_model_gym.baselines.policies.WideRule`), as tuned.
TUNED_RULE_PARAMS: dict[str, float] = {
    "alloc_on": 1.0,
    "claim_age": 70.83621095462496,
    "claim_below": 0.4571980588382011,
    "equity_age_slope": 11.31987983075227,
    "equity_base": 99.28744245469268,
    "equity_funding_slope": -24.460467611627223,
    "retire_below": 47.13142285381865,
    "retire_max": 3.0,
    "roth_below": 0.38161133487927046,
    "spend_above_t3": 20.0,
    "spend_below_t1": -20.0,
    "spend_t1_t2": 20.0,
    "spend_t2_t3": 20.0,
    "t1": 8.18377506161102,
    "t2": 15.346794054189331,
    "t3": 17.37829015505831,
}
#: The remedies, in the order they are listed.
TRADEOFF_KINDS = ("delay", "bands", "both")
#: The change of living spending in a year below, and from, the bands' level (percent).
BAND_CUT = int(TUNED_RULE_PARAMS["spend_below_t1"])
BAND_RAISE = int(TUNED_RULE_PARAMS["spend_above_t3"])
#: The years of written living spending from which the bands raise spending, or None for the tuned level (the cut's own,
#: about 8.2: every year is then a cut or a raise). 20 was chosen on 107 ``validation`` households not on track, 16
#: futures each, by a rule fixed first (the fewest futures made short that the plan keeps clear, of 8.2, 15 and 20
#: years): the bands made 49, 31 and 12 of 1,712 futures short, with the delay 12, 4 and 2.
RAISE_FROM_YEARS: float | None = 20.0
#: The remedies tried for a profile that does not take all of them. The rule was tuned for ``balanced``. Under
#: ``legacy`` its spending bands alone were worth +0.83 [-0.42, +2.50] on 150 generated households (a raise spends the
#: estate that profile weighs most), while the retirement delay alone was worth +3.37 [+2.53, +4.37].
PROFILE_TRADEOFFS: dict[str, tuple[str, ...]] = {"legacy": ("delay",)}
#: The environment levers each remedy uses (the others are kept as written).
TRADEOFF_LEVERS: dict[str, tuple[str, ...]] = {"delay": ("retire",), "bands": ("spend",), "both": ("spend", "retire")}
#: Joins a plan token and a remedy in the key the reactive stage caches a remedy's trials under.
TRADEOFF_MARK = "|tradeoff:"


def allowed_tradeoffs(profile: str) -> tuple[str, ...]:
    """The remedies tried under ``profile`` (:data:`PROFILE_TRADEOFFS`, else all of :data:`TRADEOFF_KINDS`)."""
    return PROFILE_TRADEOFFS.get(profile, TRADEOFF_KINDS)


def band_threshold() -> float:
    """Years of written living spending below which the bands cut spending (and from which they raise it)."""
    return float(TUNED_RULE_PARAMS["t1"])


def delay_threshold() -> float:
    """Years of written living spending below which a due retirement is delayed."""
    return float(TUNED_RULE_PARAMS["retire_below"])


def raise_threshold() -> float:
    """Years of written living spending from which the bands raise spending (:data:`RAISE_FROM_YEARS`)."""
    return band_threshold() if RAISE_FROM_YEARS is None else float(RAISE_FROM_YEARS)


def rule_params(raise_from: float | None = None) -> dict[str, float]:
    """The tuned rule's parameters with spending raised only from ``raise_from`` years (None:
    :func:`raise_threshold`) and kept as written between that level and the cut's."""
    level = raise_threshold() if raise_from is None else float(raise_from)
    if level <= band_threshold():
        return dict(TUNED_RULE_PARAMS)
    return {**TUNED_RULE_PARAMS, "spend_t1_t2": 0.0, "t2": level, "t3": level}


def tradeoff_policy(kind: str, guardrail: str | None = None, raise_from: float | None = None) -> Any:
    """The remedy ``kind`` as a yearly policy (it reads ``info`` only, never the observation vector); with
    ``guardrail`` (a conditional ``spend`` step token), the remedy together with that spending guardrail
    (:class:`WithGuardrail`)."""
    from life_model_gym.baselines.policies import SlotSubset, WideRule

    if kind not in TRADEOFF_LEVERS:
        raise ValueError(f"unknown trade-off {kind!r}; expected one of {', '.join(TRADEOFF_KINDS)}")
    rule = WideRule(rule_params(raise_from), name=TUNED_RULE)
    policy = SlotSubset(rule, TRADEOFF_LEVERS[kind], name=f"tradeoff:{kind}")
    return policy if guardrail is None else WithGuardrail(policy, guardrail)


class WithGuardrail:
    """A remedy played together with a spending guardrail (a conditional ``spend`` step): in a year the
    guardrail's condition holds its cut sets living spending; in every other year the remedy decides every slot
    as alone. So ``delay`` with a guardrail is the plan with the guardrail and the delay, and ``bands`` with a
    guardrail cuts by the guardrail's size while its condition holds and follows the bands otherwise."""

    reads_vector = False

    def __init__(self, policy: Any, guardrail: str):
        from life_model_gym.actions.steps import Step
        from life_model_gym.baselines.policies import FixedRule

        step = Step.parse(guardrail)
        if step.family != "spend" or step.timing.kind != "condition":
            raise ValueError(f"{guardrail!r} is not a conditional spending step")
        self.policy = policy
        self.guardrail = step.token()
        self.rule = FixedRule([step])
        self.name = f"{getattr(policy, 'name', type(policy).__name__)}+{self.guardrail}"

    def reset(self, info: Mapping[str, Any]) -> None:
        self.policy.reset(info)
        self.rule.reset(info)

    def act(self, observation: Any, info: Mapping[str, Any]) -> Any:
        import numpy as np

        action = np.array(self.policy.act(observation, info), dtype=np.int64).reshape(-1)
        cut = np.asarray(self.rule.act(observation, info)).reshape(-1)
        i = list(info["slots"]).index("spend")
        if cut[i]:
            action[i] = cut[i]
        return action


#: Joins a remedy and the guardrail it is played with in a :func:`tradeoff_key`.
GUARDRAIL_MARK = "|with:"


def tradeoff_key(plan: str, kind: str, guardrail: str | None = None) -> str:
    """The key of remedy ``kind`` on ``plan`` (a plan token), alone or with ``guardrail`` (a step token)."""
    if kind not in TRADEOFF_LEVERS:
        raise ValueError(f"unknown trade-off {kind!r}")
    key = f"{plan}{TRADEOFF_MARK}{kind}"
    return key if guardrail is None else f"{key}{GUARDRAIL_MARK}{guardrail}"


def is_tradeoff_key(key: str) -> bool:
    return TRADEOFF_MARK in key


def split_tradeoff_key(key: str) -> tuple[str, str, str | None]:
    """``(plan token, kind, guardrail token or None)`` of a :func:`tradeoff_key`."""
    plan, sep, rest = key.partition(TRADEOFF_MARK)
    kind, _, guardrail = rest.partition(GUARDRAIL_MARK)
    if not sep or kind not in TRADEOFF_LEVERS:
        raise ValueError(f"{key!r} is not a trade-off key")
    return plan, kind, guardrail or None


@dataclass(frozen=True)
class FundingBelow:
    """A funding condition off the conditional-step grid (the rule executor reads only ``metric`` and
    :meth:`holds`): savings cover fewer than ``value`` years of written living spending."""

    value: float
    metric: str = "funding"
    op: str = "lt"

    def holds(self, measured: float) -> bool:
        return measured < self.value


def guardrail_playable(guardrail: str) -> bool:
    """Whether a spending guardrail's cut is a level of the environment's spending lever (so ``bands`` and ``both``
    can be played with it)."""
    from life_model_gym.actions.steps import Step
    from life_model_gym.envs.spec_env import SPEND_LEVELS

    return int(Step.parse(guardrail).params[0]) in SPEND_LEVELS


def delay_rules(data: Mapping[str, Any], plan: str, guardrail: str | None = None) -> tuple[Any, tuple]:
    """``(compiled spec, rules)`` of ``plan`` with the retirement delay of every working adult (and ``guardrail``
    when given), the delay's condition set to funding below :func:`delay_threshold` years (see the module
    docstring)."""
    from life_model_gym.actions.rules import compile_with_rules
    from life_model_gym.actions.steps import Plan, Step, Timing

    from .reactive import _working_adults

    workers = _working_adults(dict(data))  # none: the delay never acts, and this is the plan (with the guardrail)
    steps = list(Plan.parse(plan).steps)
    if guardrail is not None:
        steps.append(Step.parse(guardrail))
    steps += [Step("retire", p["id"], (), Timing.when("fundlt20")) for p in workers]
    split = compile_with_rules(dict(data), Plan(tuple(steps)))
    condition = FundingBelow(delay_threshold())
    rules = tuple(replace(r, condition=condition) if r.step.family == "retire" else r for r in split.rules)
    return split.spec, rules


def _run_delay(
    data: Mapping[str, Any],
    plan: str,
    seeds: Sequence[int],
    scenario: str | None,
    heir_tax_rate: float,
    guardrail: str | None,
    workers: int,
    executor: Executor | None,
) -> list[Any]:
    from life_model_gym.reward.trials import _execute, _prepared

    spec, rules = delay_rules(data, plan, guardrail)
    jobs = {"delay": (_prepared(spec, scenario, "off"), rules)}
    return list(_execute(jobs, list(seeds), max(1, int(workers)), heir_tax_rate, "off", executor)["delay"])


def _chunk(args: tuple) -> list[Any]:
    data, plan, kind, seeds, scenario, heir_tax_rate, written, reference, guardrail = args
    return _run(data, plan, kind, seeds, scenario, heir_tax_rate, written, reference, guardrail)


def _run(
    data: Mapping[str, Any],
    plan: str,
    kind: str,
    seeds: Sequence[int],
    scenario: str | None,
    heir_tax_rate: float,
    written: Mapping[int, Any],
    reference: Any,
    guardrail: str | None = None,
) -> list[Any]:
    from life_model_gym.actions.compile import compile_plan
    from life_model_gym.actions.steps import Plan
    from life_model_gym.baselines.policies import play_episode
    from life_model_gym.envs.spec_env import EnvConfig, SimulationCache, SpecEnv

    compiled = compile_plan(dict(data), Plan.parse(plan))
    cache = SimulationCache(reference_trials=1, scenario=scenario, heir_tax_rate=heir_tax_rate, households=4)
    env = SpecEnv(EnvConfig(levers="all", reward="paired", scenario=scenario, heir_tax_rate=heir_tax_rate,
                            reference_trials=1), cache=cache)  # fmt: skip
    household = cache.household(compiled)
    records = {int(s): r for s, r in (written or {}).items() if r is not None}
    if reference is not None or records:
        cache.preload({"key": household.key, "reference": reference, "records": records})
    policy = tradeoff_policy(kind, guardrail)
    out = []
    for seed in seeds:
        _, info = play_episode(env, policy, {"spec": compiled, "trial_seed": int(seed), "profile": "balanced"})
        active = tuple(sorted((token, tuple(years)) for token, years in info["lever_years"].items()))
        out.append(replace(info["record"], rules_active=active))
    return out


def run_tradeoff(
    data: Mapping[str, Any],
    plan: str,
    kind: str,
    seeds: Sequence[int],
    *,
    scenario: str | None = "stochastic",
    heir_tax_rate: float | None = None,
    written: Mapping[int, Any] | None = None,
    reference: Any = None,
    workers: int = 1,
    executor: Executor | None = None,
    guardrail: str | None = None,
) -> list[Any]:
    """Remedy ``kind`` on the household ``data`` with ``plan`` (an unconditional plan token), one record per seed
    (see the module docstring). ``written``: the plan's own records by seed, used as the environment's as-written
    runs (any seed missing is simulated); ``reference``: any :class:`~life_model_gym.reward.objective.Reference` for the
    environment's own paired value (the record does not depend on it); ``guardrail``: a conditional ``spend``
    step token played with the remedy (:class:`WithGuardrail`). With an ``executor`` the seeds are split into
    ``workers`` parts run in its processes (without one, everything runs in this process); the records do not
    depend on it."""
    from life_model_gym.reward.trials import HEIR_TAX_RATE

    rate = HEIR_TAX_RATE if heir_tax_rate is None else float(heir_tax_rate)
    seeds = [int(s) for s in seeds]
    written = dict(written or {})
    if kind == "delay":
        return _run_delay(
            data, plan, seeds, scenario, rate, guardrail, workers if executor is not None else 1, executor
        )
    if executor is None or len(seeds) < 2:
        return _run(data, plan, kind, seeds, scenario, rate, written, reference, guardrail)
    parts = max(1, min(int(workers), len(seeds)))
    chunks = [seeds[i::parts] for i in range(parts)]
    jobs = [
        executor.submit(
            _chunk, (dict(data), plan, kind, c, scenario, rate, {s: written.get(s) for s in c}, reference, guardrail)
        )
        for c in chunks
        if c
    ]
    by_seed: dict[int, Any] = {}
    for c, job in zip([c for c in chunks if c], jobs):
        for seed, record in zip(c, job.result()):
            by_seed[seed] = record
    return [by_seed[s] for s in seeds]
