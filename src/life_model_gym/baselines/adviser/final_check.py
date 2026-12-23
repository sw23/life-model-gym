# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The last check: everything the adviser is about to say, measured once on futures nothing was chosen on.

The search confirms its steps on the evaluation futures and the stage after it picks its rules and confirms its
trade-offs on the same ones, so those numbers decided what is said and are not an independent estimate of it. This
module reserves futures of its own (:func:`life_model_gym.oracle.search.final_seeds`: the household's seed stream after every seed
the search and the stage may use), runs the finished plan and every offer on them, and reports what happened.

**It only ever takes back.** An offer that does not hold here is withdrawn. Nothing replaces it: choosing a substitute
would use these futures to choose, and they would no longer be a check.

What is compared with what (:func:`offers_of`): the plan with the household as written, by the efficiency score that
chose it; the spending or retirement rule with the plan; each trade-off with the plan and, when the adviser also offers
a spending rule, with that rule, which is the real alternative. Every offer is measured, not only the first.

**When a row holds.**

* A *trade-off* or a rule to *spend more* holds when its mean gain is above zero and the share of futures that run
  short with it and not with the alternative is at most the profile's limit (:data:`ADDED_SHORTFALL_LIMIT`). One that
  does not is withdrawn.
* A *guardrail* or a *retirement delay* was offered because it brings the household on track; it holds when the
  household is on track with it here. It is flagged, not withdrawn: it may still be the closest answer there is.
* The *plan* holds when its mean gain is above zero. It too is flagged, not withdrawn.

**What a zero means.** No added shortfall in ``n`` futures does not show there is none: :attr:`FinalRow.adds_high` is
the exact one-sided 95% upper bound on the chance (2.3% after 128 clean futures, 4.6% after 64). Each bound is for one
comparison; it is not a joint guarantee over several offers. The gain of an offer that survives is slightly flattering,
because an offer whose gain was not above zero is not shown.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import asdict, dataclass
from typing import Any

from life_model_gym.actions.steps import Plan
from life_model_gym.oracle.search import Evidence, SearchResult, Status, final_seeds, shortfall_status
from life_model_gym.reward.objective import efficiency_utility, utility
from life_model_gym.reward.stats import paired_interval, proportion_interval, welch_interval
from life_model_gym.reward.trials import HEIR_TAX_RATE, TrialRecord, run_paired

from .reactive import PolicyRunner, ReactiveResult, Runner, _adds_removes, _paired
from .tradeoffs import is_tradeoff_key, run_tradeoff, split_tradeoff_key

__all__ = [
    "ADDED_SHORTFALL_LIMIT",
    "FINAL_TRIALS",
    "FinalCheck",
    "FinalRow",
    "Offer",
    "added_shortfall_bound",
    "final_check",
    "offers_of",
    "run_offers",
]

#: Reserved futures by the name of the adviser's budget (another budget: as many as its evaluation futures).
FINAL_TRIALS = {"default": 128, "quick": 64}
#: The largest share of futures an offer may make short that the alternative keeps clear, by profile. A preference,
#: stated before anything was measured with it.
ADDED_SHORTFALL_LIMIT = {"security_first": 0.0, "balanced": 0.01, "spend_more": 0.02, "legacy": 0.01}
#: The limit of a profile not in :data:`ADDED_SHORTFALL_LIMIT`.
DEFAULT_ADDED_LIMIT = 0.0
_WRITTEN = Plan.EMPTY.token()
#: Offers that are taken back when they do not hold.
WITHDRAWABLE = ("prosperity", "tradeoff")


@dataclass(frozen=True)
class Offer:
    """One thing the adviser says: ``name`` (``plan``, ``guardrail``, ``prosperity``, ``retirement`` or a trade-off's
    kind), its ``family`` (the same, with ``tradeoff`` for every trade-off), the ``key`` its trials run under (a plan
    token or a trade-off key) and the alternatives it is measured against (``(label, key)``)."""

    name: str
    family: str
    key: str
    against: tuple[tuple[str, str], ...]


def offers_of(result: SearchResult, rules: ReactiveResult | None, profile: str) -> tuple[Offer, ...]:
    """Everything said for ``profile``, in the order the report says it (see the module docstring)."""
    p = result.profiles[profile]
    plan = Plan.parse(p.plan_token).token()
    out = []
    if plan != _WRITTEN:
        out.append(Offer("plan", "plan", plan, (("written", _WRITTEN),)))
    if rules is None:
        return tuple(out)
    against = [("plan", plan)]
    if rules.chosen is not None:
        out.append(Offer(str(rules.kind), str(rules.kind), rules.chosen.plan, (("plan", plan),)))
        against.append(("guardrail", rules.chosen.plan))
    if rules.retirement is not None and rules.retirement.chosen is not None:
        out.append(Offer("retirement", "retirement", rules.retirement.chosen.plan, (("plan", plan),)))
    if rules.tradeoffs is not None:
        for kind in rules.tradeoffs.offered:
            m = rules.tradeoffs.measure(kind)
            if m is not None:
                out.append(Offer(kind, "tradeoff", m.key, tuple(against)))
    return tuple(out)


def run_offers(
    data: Mapping[str, Any],
    offers: Sequence[Offer],
    seeds: Sequence[int],
    *,
    scenario: str | None = "stochastic",
    heir_tax_rate: float = HEIR_TAX_RATE,
    reference: Any = None,
    workers: int = 1,
    executor: Executor | None = None,
    runner: Runner | None = None,
    policy_runner: PolicyRunner | None = None,
) -> dict[str, list[TrialRecord]]:
    """Every offer and every alternative on ``seeds``: ``{key: [TrialRecord per seed]}``. ``runner`` and
    ``policy_runner`` replace the simulators, as in :func:`life_model_gym.baselines.adviser.reactive.reactive_rules`."""
    seeds = [int(s) for s in seeds]
    keys = list(dict.fromkeys(k for o in offers for k in (*(key for _, key in o.against), o.key)))
    traded = [k for k in keys if is_tradeoff_key(k)]
    plain = [k for k in keys if not is_tradeoff_key(k)]
    out: dict[str, list[TrialRecord]] = {}
    if plain:
        if runner is None:
            ran = run_paired(
                dict(data), plain, seeds, scenario=scenario, workers=workers, executor=executor,
                heir_tax_rate=heir_tax_rate,
            )  # fmt: skip
        else:
            ran = runner(plain, seeds)
        out.update({k: list(ran[k]) for k in plain})
    for key in traded:
        plan, kind, guardrail = split_tradeoff_key(key)
        written = dict(zip(seeds, out[plan]))
        if policy_runner is not None:
            out[key] = list(policy_runner(plan, kind, seeds, written, guardrail))
        else:
            out[key] = run_tradeoff(
                data, plan, kind, seeds, scenario=scenario, heir_tax_rate=heir_tax_rate, written=written,
                reference=reference, workers=workers, executor=executor, guardrail=guardrail,
            )  # fmt: skip
    return out


def added_shortfall_bound(k: int, n: int) -> float:
    """The exact one-sided 95% upper bound on the chance of an added shortfall after ``k`` in ``n`` futures
    (``1 - 0.05 ** (1 / n)`` with none)."""
    return proportion_interval(k, n, 0.90).high


@dataclass(frozen=True)
class FinalRow:
    """One offer against one alternative on the reserved futures.

    Attributes:
        name, family, key: The offer (:class:`Offer`).
        versus: ``written``, ``plan`` or ``guardrail``.
        trials: Reserved futures.
        status: The household's status with the offer on them.
        gain: The profile's value of the offer over the alternative (the plan: its efficiency score), paired, with the
            plain interval.
        adds_shortfall, removes_shortfall: Futures short with the offer and not with the alternative, and the reverse.
        adds_high: :func:`added_shortfall_bound` of ``adds_shortfall``.
        holds: Whether the row holds (see the module docstring).
    """

    name: str
    family: str
    key: str
    versus: str
    trials: int
    status: Status
    gain: Evidence
    adds_shortfall: int
    removes_shortfall: int
    adds_high: float
    holds: bool

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "status": asdict(self.status), "gain": asdict(self.gain)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FinalRow:
        values = dict(data)
        values["status"] = Status.from_dict(values["status"])
        values["gain"] = Evidence.from_dict(values["gain"])
        return cls(**values)


@dataclass(frozen=True)
class FinalCheck:
    """The reserved futures' verdict: ``trials`` of them per plan, a row per offer and alternative, the names of the
    offers ``withdrawn``, the trials simulated and the profile's limit on added shortfalls."""

    trials: int
    rows: tuple[FinalRow, ...] = ()
    withdrawn: tuple[str, ...] = ()
    simulated: int = 0
    added_limit: float = 0.0

    def of(self, name: str) -> tuple[FinalRow, ...]:
        """The rows of offer ``name``."""
        return tuple(r for r in self.rows if r.name == name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trials": self.trials,
            "rows": [r.to_dict() for r in self.rows],
            "withdrawn": list(self.withdrawn),
            "simulated": self.simulated,
            "added_limit": self.added_limit,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FinalCheck:
        return cls(
            trials=int(data["trials"]),
            rows=tuple(FinalRow.from_dict(r) for r in data["rows"]),
            withdrawn=tuple(data["withdrawn"]),
            simulated=int(data["simulated"]),
            added_limit=float(data["added_limit"]),
        )


def final_check(
    data: Mapping[str, Any],
    result: SearchResult,
    rules: ReactiveResult | None,
    *,
    profile: str,
    trials: int,
    workers: int = 1,
    executor: Executor | None = None,
    heir_tax_rate: float = HEIR_TAX_RATE,
    runner: Callable[..., Any] | None = None,
    policy_runner: PolicyRunner | None = None,
) -> FinalCheck:
    """Measure the finished plan and every offer on ``trials`` reserved futures (see the module docstring). Nothing is
    simulated when there is nothing to check."""
    chosen = result.profiles[profile].profile
    limit = ADDED_SHORTFALL_LIMIT.get(chosen.name, DEFAULT_ADDED_LIMIT)
    offers = offers_of(result, rules, profile)
    if not offers or trials < 1:
        return FinalCheck(trials=int(trials), added_limit=limit)
    seeds = final_seeds(result.root_seed, result.budget, trials)
    records = run_offers(
        data,
        offers,
        seeds,
        scenario=result.scenario,
        heir_tax_rate=heir_tax_rate,
        reference=result.reference,
        workers=workers,
        executor=executor,
        runner=runner,
        policy_runner=policy_runner,
    )
    n, level = len(seeds), 1 - result.budget.alpha
    rows = []
    for offer in offers:
        mine = records[offer.key]
        score = efficiency_utility if offer.family == "plan" else utility
        a = [score(r, chosen, result.reference) for r in mine]
        status = shortfall_status(sum(1 for r in mine if r.shortfall_years), n, chosen, result.budget.status_level)
        for label, key in offer.against:
            theirs = records[key]
            b = [score(r, chosen, result.reference) for r in theirs]
            interval = (
                paired_interval([x - y for x, y in zip(a, b)], level)
                if _paired(mine, theirs)
                else welch_interval(a, b, level)
            )
            adds, removes = _adds_removes(mine, theirs)
            if offer.family in WITHDRAWABLE:
                holds = interval.mean > 0 and adds <= limit * n
            elif offer.family == "plan":
                holds = interval.mean > 0
            else:
                holds = status.within
            rows.append(
                FinalRow(
                    name=offer.name,
                    family=offer.family,
                    key=offer.key,
                    versus=label,
                    trials=n,
                    status=status,
                    gain=Evidence.of(interval),
                    adds_shortfall=adds,
                    removes_shortfall=removes,
                    adds_high=round(added_shortfall_bound(adds, n), 4),
                    holds=bool(holds),
                )
            )
    failed = {r.name for r in rows if not r.holds and r.family in WITHDRAWABLE}
    return FinalCheck(
        trials=n,
        rows=tuple(rows),
        withdrawn=tuple(o.name for o in offers if o.name in failed),
        simulated=n * len(records),
        added_limit=limit,
    )
