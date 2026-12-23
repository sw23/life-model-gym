# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Facet combinations and an economy reserved for evaluation.

Training never sees a held-out combination (``sample_households(split="train")`` excludes them) and never
runs under :data:`HELD_OUT_ECONOMY` (an economy block no training facet value produces); evaluation draws only
held-out combinations (``split="heldout"``) and may run any household under the held-out economy. Each
reserved combination leaves every single facet value in training, so a model is tested on new combinations of
values it has seen, not on values it has never seen.

The reservations were chosen from the facet definitions alone, before any household was generated.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product
from types import MappingProxyType

from .facets import FACETS, IMPOSSIBLE, Rule, _rule, feasible, matches

#: The reserved combinations, each with what it stands for.
HELD_OUT_REASONS: tuple[tuple[dict[str, frozenset[str]], str], ...] = (
    (_rule(life_stage="pre_retirement", event="job_loss"), "a layoff in the last working years"),
    (_rule(income_type="self_employed", housing="plans_to_buy"), "a self-employed household buying a home"),
    (
        _rule(household="couple_one_earner", children="young", debts="credit_card"),
        "a one-income young family carrying card debt",
    ),
    (
        _rule(life_stage="retired", health="marketplace", state="CA"),
        "an early retiree bridging to Medicare in a high-tax state",
    ),
)

#: The reserved combinations, without their descriptions.
HELD_OUT: tuple[dict[str, frozenset[str]], ...] = tuple(rule for rule, _ in HELD_OUT_REASONS)

#: The engine scenario whose economy levels the held-out economy takes (a test checks them against it).
HELD_OUT_ECONOMY_SOURCE: str = "high_inflation"

#: The held-out economy, percent a year: the levels of the engine's ``high_inflation`` scenario (sustained 8%
#: inflation with wages lagging, lower real equity returns, higher cash yields and home prices tracking
#: inflation), a regime none of the training economies (``ranges.ECONOMIES``) resembles. Like a training
#: economy facet it is written into the spec's ``economy`` block, setting the fixed rates and the stochastic
#: means alike (:func:`~life_model_gym.households.sampler.with_held_out_economy`), so trials under the ``stochastic``
#: scenario still draw a random economy around it; it is never a named scenario, which would fix the economy.
HELD_OUT_ECONOMY: Mapping[str, float] = MappingProxyType(
    {
        "inflation_pct": 8.0,
        "wage_growth_pct": 6.0,
        "equity_return_pct": 5.0,
        "cash_yield_pct": 5.0,
        "home_appreciation_pct": 8.0,
    }
)


def is_held_out(facets: Mapping[str, str]) -> bool:
    """Whether a combination is reserved for evaluation (it matches a :data:`HELD_OUT` rule)."""
    return any(matches(rule, facets) for rule in HELD_OUT)


def held_out_pairs() -> set[tuple[str, str, str, str]]:
    """The pairwise cells a two-facet reservation removes from training whole, as ``(facet_a, value_a,
    facet_b, value_b)`` with the facets in :data:`~life_model_gym.households.facets.FACETS` order."""
    order = list(FACETS)
    pairs = set()
    for rule in HELD_OUT:
        if len(rule) != 2:
            continue
        (a, a_values), (b, b_values) = sorted(rule.items(), key=lambda item: order.index(item[0]))
        for value_a in a_values:
            for value_b in b_values:
                pairs.add((a, value_a, b, value_b))
    return pairs


def check_reservations() -> list[str]:
    """Problems with the reservations: a rule no possible combination matches, or a facet value left only in
    held-out combinations. Empty when they are sound (a test asserts it)."""
    problems = []
    for rule, reason in HELD_OUT_REASONS:
        names = sorted(rule)
        cells = product(*(sorted(rule[name]) for name in names))
        if not any(feasible(dict(zip(names, cell)), IMPOSSIBLE) for cell in cells):
            problems.append(f"no possible combination is held out by {reason!r}")
    train_rules: tuple[Rule, ...] = IMPOSSIBLE + HELD_OUT
    for name, values in FACETS.items():
        for value in values:
            if not feasible({name: value}, train_rules):
                problems.append(f"{name}={value} appears only in held-out combinations")
    return problems
