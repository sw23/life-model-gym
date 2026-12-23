# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The facets a generated household is described by, and the combinations that cannot exist.

A facet is one axis of variation (household structure, life stage, housing, ...) with a small set of
named values. A household is one value per facet; the sampler turns that combination into a household
spec. The facets are derived from what the household spec can represent for a U.S. household (one
country, no moves abroad):

``household``
    ``single``, ``couple_one_earner`` or ``couple_two_earners`` (a married couple filing jointly). For a
    retired couple the earner count is the work history: a one-earner couple's second spouse has a short
    earnings record and takes the Social Security spousal benefit.
``children``
    Dependent children at the start: ``none``, ``young`` (0-5), ``school_age`` (6-12) or ``teens``
    (13-17). A single person with children is a single parent (head of household).
``life_stage``
    The (first) adult's stage: ``early_career`` (23-32), ``mid_career`` (33-45), ``late_career``
    (46-56), ``pre_retirement`` (57-64, retiring within a few years) or ``retired`` (60 and over,
    already retired).
``income_level``
    Household earnings: ``low``, ``moderate``, ``high`` or ``very_high`` (for retirees, the career
    earnings their Social Security, pension and savings were built on).
``income_type``
    The main earner's pay: ``salary``, ``bonus`` (salary plus a variable bonus), ``stock_comp`` (RSU
    grants, sometimes an ESPP), ``self_employed`` (a Schedule C business with a SEP), ``pension`` (a job
    with a defined-benefit pension, or a pension in pay for a retiree) or ``social_security`` (a retiree
    living on Social Security and savings alone).
``savings_level``
    Savings relative to age and income: ``none``, ``behind``, ``on_track`` or ``ahead``.
``account_mix``
    Which accounts hold the savings: ``cash_only`` (bank accounts), ``pretax`` (a 401k or traditional
    IRA), ``pretax_roth`` (plus Roth 401k money and a Roth IRA), ``taxable_lots`` (plus a brokerage
    account with tax lots carrying embedded gains), ``hsa`` (plus an HSA), ``fixed_income`` (plus CDs,
    Treasuries, I bonds or a bond fund) or ``all`` (every one of them, and a 529 when there are children).
``housing``
    ``renter``, ``owner_mortgage``, ``owner_free_clear`` or ``plans_to_buy`` (renting now, buying in a
    few years).
``debts``
    ``none``, ``student_loan``, ``car_loan``, ``credit_card`` or ``mixed`` (two or three of them).
``state``
    The state of residence, a code with a state tax pack in the engine: no income tax (``TX``, ``FL``,
    ``WA``), high tax (``CA``, ``NY``), flat or moderate tax (``MA``, ``IL``, ``PA``, ``NC``).
``health``
    Coverage now: ``employer`` (a payroll premium), ``employer_hdhp`` (a high-deductible plan with payroll
    HSA money when there is an HSA), ``marketplace`` (ACA coverage with the premium tax credit) or
    ``medicare``. Everyone also gets age-banded medical costs and Medicare from 65, and anyone who stops
    working before 65 gets a marketplace policy for the years in between.
``insurance``
    ``none``, ``term_life``, ``term_life_disability`` (term life plus long-term disability cover on the
    main earner), ``whole_life`` or ``long_term_care`` (an LTC policy with the care hazard modeled).
``event``
    One upcoming change: ``none``, ``job_change``, ``job_loss`` (a layoff with severance, then a new job at
    lower pay), ``home_purchase`` (an owner sells and buys another home), ``new_child`` (a planned birth),
    ``large_expense`` (a one-time or few-year cost) or ``early_retirement`` (retiring years before the
    planned age).
``allocation``
    The investment accounts' asset allocation: ``all_equity``, ``equity_heavy``, ``balanced`` or
    ``conservative``.
``economy``
    The spec's economy block: ``baseline`` (the engine's packaged economy), ``lower_returns``,
    ``higher_returns`` or ``low_inflation``. Each sets the fixed rates and the stochastic means alike, so it
    holds whether a household runs on the fixed economy or under the ``stochastic`` scenario.
``spending_pressure``
    How hard the household's living spending presses on what it can sustain: ``comfortable`` (well inside its
    means), ``balanced`` (about at them), ``stretched`` (somewhat past them) or ``overextended`` (well past
    them). It sets the spending as a share of the take-home budget and of what expected retirement income
    carries (a retiree's: of its income and lasting draw on savings); the housing and fixed-cost caps hold for
    every value, so an overextended household spends too much, not on things it cannot carry.

Choices the spec dictated:

* Couples are married (``relationships.marriages``, joint filing): the spec models one family, and two
  unmarried adults draw a validator warning and file separately in a way that is not a household plan.
* A renter's home purchase is the ``plans_to_buy`` housing value, so the ``home_purchase`` event is an
  owner's sale and purchase of another home (a move up, down or across town).
* Health coverage is not a separate insurance product for employees: the payroll premium is the job's,
  and the out-of-pocket costs are the engine's age-banded medical costs. The marketplace value is an ACA
  policy with the premium tax credit's inputs.
* A ``change_job`` event cannot name a ``self_employment`` business (the validator reports an unknown job),
  so a household whose only earner is self-employed has no job change or loss; in a two-earner household
  the event happens to the salaried spouse.
* Disability cover needs a job to replace, long-term-care cover needs the care hazard, and a retiree has
  neither a job nor a payroll plan; :data:`IMPOSSIBLE` lists these and the other combinations that cannot
  exist, so they are never sampled and are not coverage gaps.
* Canada, cross-border moves, trusts, donor-advised funds and annuities are out of scope.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache

#: Every facet and its values, in the order the sampler draws them (a later draw sees the earlier ones).
FACETS: dict[str, tuple[str, ...]] = {
    "life_stage": ("early_career", "mid_career", "late_career", "pre_retirement", "retired"),
    "household": ("single", "couple_one_earner", "couple_two_earners"),
    "health": ("employer", "employer_hdhp", "marketplace", "medicare"),
    "income_type": ("salary", "bonus", "stock_comp", "self_employed", "pension", "social_security"),
    "children": ("none", "young", "school_age", "teens"),
    "event": (
        "none",
        "job_change",
        "job_loss",
        "home_purchase",
        "new_child",
        "large_expense",
        "early_retirement",
    ),
    "housing": ("renter", "owner_mortgage", "owner_free_clear", "plans_to_buy"),
    "insurance": ("none", "term_life", "term_life_disability", "whole_life", "long_term_care"),
    "income_level": ("low", "moderate", "high", "very_high"),
    "savings_level": ("none", "behind", "on_track", "ahead"),
    "account_mix": ("cash_only", "pretax", "pretax_roth", "taxable_lots", "hsa", "fixed_income", "all"),
    "debts": ("none", "student_loan", "car_loan", "credit_card", "mixed"),
    "state": ("TX", "FL", "WA", "CA", "NY", "MA", "IL", "PA", "NC"),
    "allocation": ("all_equity", "equity_heavy", "balanced", "conservative"),
    "economy": ("baseline", "lower_returns", "higher_returns", "low_inflation"),
    "spending_pressure": ("comfortable", "balanced", "stretched", "overextended"),
}

#: The state codes without a state income tax (a test checks each against the engine's packs).
NO_INCOME_TAX_STATES = ("TX", "FL", "WA")
#: The high-tax state codes.
HIGH_TAX_STATES = ("CA", "NY")

#: A rule: a combination is matched when, for every facet the rule names, its value is in the rule's set.
Rule = Mapping[str, frozenset[str]]

_WORKING = frozenset({"early_career", "mid_career", "late_career", "pre_retirement"})
_JOB_PAY = frozenset({"salary", "bonus", "stock_comp", "self_employed"})


def _rule(**facets: Iterable[str] | str) -> dict[str, frozenset[str]]:
    rule = {}
    for name, values in facets.items():
        values = frozenset([values] if isinstance(values, str) else values)
        unknown = values - set(FACETS[name])
        if unknown:
            raise ValueError(f"rule names unknown values of {name}: {sorted(unknown)}")
        rule[name] = values
    return rule


#: The combinations that cannot exist (each rule with the reason it is impossible). A combination that no
#: rule matches must produce a valid household.
IMPOSSIBLE_REASONS: tuple[tuple[dict[str, frozenset[str]], str], ...] = (
    (_rule(life_stage="retired", income_type=_JOB_PAY), "a retiree has no current job, business or stock plan"),
    (_rule(savings_level="none", event="early_retirement"), "a household with nothing saved cannot retire early"),
    (
        _rule(life_stage="retired", savings_level="none", spending_pressure="overextended"),
        "a retiree with nothing saved has nothing to spend past its income from",
    ),
    (_rule(life_stage=_WORKING, income_type="social_security"), "a working household is not living on Social Security"),
    (_rule(life_stage="retired", health=("employer", "employer_hdhp")), "a retiree has no employer plan"),
    (_rule(life_stage=_WORKING, health="medicare"), "working stages end at 64, before Medicare"),
    (
        _rule(life_stage="retired", event=("job_change", "job_loss", "new_child", "early_retirement")),
        "a retiree has no job to change, lose or retire from, and no planned birth",
    ),
    (_rule(life_stage=("late_career", "pre_retirement"), event="new_child"), "a planned birth needs a parent under 46"),
    (_rule(life_stage="retired", children=("young", "school_age", "teens")), "retirees have no dependent children"),
    (_rule(life_stage="pre_retirement", children="young"), "a parent of a child under 6 is under 51"),
    (_rule(life_stage="early_career", children="teens"), "a parent of a teen is older than 32"),
    (
        _rule(life_stage="retired", insurance="term_life_disability"),
        "disability cover replaces pay a retiree has none of",
    ),
    (
        _rule(
            household=("single", "couple_one_earner"), income_type="self_employed", health=("employer", "employer_hdhp")
        ),
        "a household whose only earner is self-employed has no employer plan",
    ),
    (_rule(event="home_purchase", housing=("renter", "plans_to_buy")), "a renter's purchase is housing plans_to_buy"),
    (
        _rule(household=("single", "couple_one_earner"), income_type="self_employed", event=("job_change", "job_loss")),
        "the spec has no event that ends or changes a self-employment business, and the household has no other job",
    ),
)

#: The impossible combinations, without their reasons.
IMPOSSIBLE: tuple[dict[str, frozenset[str]], ...] = tuple(rule for rule, _ in IMPOSSIBLE_REASONS)


def matches(rule: Rule, facets: Mapping[str, str]) -> bool:
    """Whether ``facets`` (a full or partial combination) has every facet ``rule`` names, each with a value in
    the rule's set."""
    return all(name in facets and facets[name] in values for name, values in rule.items())


def is_possible(facets: Mapping[str, str]) -> bool:
    """Whether a full combination is not declared impossible (:data:`IMPOSSIBLE`)."""
    check_values(facets)
    return not any(matches(rule, facets) for rule in IMPOSSIBLE)


def check_values(facets: Mapping[str, str]) -> None:
    """Raise ``ValueError`` for an unknown facet or value."""
    for name, value in facets.items():
        if name not in FACETS:
            raise ValueError(f"unknown facet {name!r} (facets: {', '.join(FACETS)})")
        if value not in FACETS[name]:
            raise ValueError(f"unknown value {value!r} of facet {name!r} (values: {', '.join(FACETS[name])})")


def feasible(partial: Mapping[str, str], rules: Iterable[Rule] = IMPOSSIBLE) -> bool:
    """Whether some full combination extends ``partial`` without matching any of ``rules``.

    A backtracking search over the facets the rules name (the others never block a completion)."""
    rules_key = tuple(tuple(sorted((name, tuple(sorted(values))) for name, values in rule.items())) for rule in rules)
    return _feasible(tuple(sorted(partial.items())), rules_key)


@lru_cache(maxsize=65536)
def _feasible(partial: tuple[tuple[str, str], ...], rules_key: tuple) -> bool:
    rules = [{name: frozenset(values) for name, values in rule} for rule in rules_key]
    assignment = dict(partial)
    mentioned = [name for name in FACETS if name not in assignment and any(name in rule for rule in rules)]

    def violated(current: dict[str, str]) -> bool:
        return any(matches(rule, current) for rule in rules)

    def search(index: int, current: dict[str, str]) -> bool:
        if violated(current):
            return False
        if index == len(mentioned):
            return True
        name = mentioned[index]
        for value in FACETS[name]:
            current[name] = value
            if search(index + 1, current):
                del current[name]
                return True
            del current[name]
        return False

    return search(0, dict(assignment))


def pair_possible(facet_a: str, value_a: str, facet_b: str, value_b: str) -> bool:
    """Whether some possible combination has both values (a pairwise coverage cell that can be filled)."""
    return feasible({facet_a: value_a, facet_b: value_b}, IMPOSSIBLE)


def impossible_reasons(facets: Mapping[str, str]) -> list[str]:
    """The reasons of every impossibility rule a (full or partial) combination matches."""
    return [reason for rule, reason in IMPOSSIBLE_REASONS if matches(rule, facets)]
