# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Plan steps: the typed vocabulary of household decisions, their tokens and each household's candidates.

A **step** is one decision: a *family* (what kind of change), a *target* (whose person, account or loan it
changes), *parameters* from the family's small grid, and a *timing* (when it takes effect). A **plan** is an
ordered tuple of steps; :data:`Plan.EMPTY` is the household as written. :func:`life_model_gym.actions.compile.compile_plan`
turns a plan into a changed household spec; :func:`applicable_steps` lists the one-step candidates for a
household.

Token grammar
-------------

Tokens are ASCII, contain no spaces, and round-trip exactly through :meth:`Step.parse` / :meth:`Plan.parse`::

    plan    := "base" | step ("+" step)*
    step    := family ":" target [":" params] "@" timing
    family  := [a-z][a-z0-9]*                       one of TOKEN_FAMILIES (see "Vocabularies")
    target  := ident ("." ident)*                   ident := [A-Za-z0-9_-]+
    params  := value ("," value)*                   value := "-"? [a-z0-9]+  (positional, the family's order)
    timing  := "now" | "age" N | "y" YYYY | "if-" cond
    cond    := [a-z][a-z0-9_]*

Examples: ``k401:john.401k:10,roth@now`` (defer 10% of pay to the Roth 401k from now on),
``claim:jane@age70`` (claim Social Security at 70), ``roth:pat:22,rmd@age65`` (from 65, convert to the top of
the 22% bracket every year until required distributions begin), ``spend:hh:-5@now``,
``retire:john@age62+claim:john@age70``.

**Targets.** A person target is the person's ``id``. A household-wide family targets ``hh``. An account,
home or loan target is the item's ``id`` when it has one (made of ``ident`` characters), else a positional
reference ``<person>.<kind>`` (the person's only item of that kind) or ``<person>.<kind>.<n>`` (the n-th,
from 0, of several, in the order the spec lists them): ``john.401k``, ``jane.bank.1``, ``john.home``,
``jane.car``. A mortgage is targeted through its home.

**Timings.** ``now`` takes effect from the first simulated month, through the spec's standing fields where
they exist. ``age`` is an age of the target's person (of the household head, the first spouse of the first
marriage or else the first person, for a household-wide family) and resolves like an event's ``at: {age}``:
in the year the person reaches it (``birth_year + age``), in the birth month. ``y`` is a calendar year (its
January). ``if-<cond>`` is a state-contingent step: a spec cannot express it, so
:func:`~life_model_gym.actions.compile.compile_plan` raises :class:`ConditionalStepUnsupported`;
:func:`life_model_gym.actions.rules.compile_with_rules` splits such a plan into a compiled spec and the rules the trials apply
year by year (:mod:`life_model_gym.actions.rules`).

**Conditions.** Any ``[a-z][a-z0-9_]*`` name is a well-formed condition token; the ones the rule executor
evaluates (:data:`CONDITIONS`, :func:`parse_condition`) are a metric, a comparison and a value from a small grid::

    cond    := "ddge" X | "ddlt" X | "fundlt" N | "fundge" N | "fund" N "to" N | "bearge" M
               X in {15,25,35}, N in {2,4,6,8,10,12,15,18,20,25,30,40,50}, M in {20,30,40}

``ddgeX``: the household's real investable balances are at least X% below their high-water mark (``ddltX`` is
its negation). ``fundltN``: investable balances cover fewer than N years of the household's written living
spending (``fundgeN``: N years or more; ``fundAtoB``: at least A and fewer than B). ``beargeM``: the stock market's
real total-return level, from the economy's past years only, is at least M% below its high-water mark.
:mod:`life_model_gym.actions.rules` defines the three measures exactly. Steps of one lever whose conditions can never hold together (:meth:`Condition.excludes`) make a
rule with bands: ``spend:hh:-20@if-fundlt8+spend:hh:20@if-fund8to15+spend:hh:50@if-fundge15``. The conditional
families (:data:`CONDITIONAL_FAMILIES`) are ``spend``, ``alloc``, ``claim``, ``retire`` and ``roth``.

Families
--------

========  ==========  ==================================================  =========================
Family    Target      Parameters (positional)                             Timings
========  ==========  ==================================================  =========================
k401      401k        pct {0,6,10,15,max} (% of pay), route {pre,roth}    now, age, year, cond
ira       person      kind {trad,roth} (to the annual limit)              now, age, year, cond
hsa       hsa         level {max}                                         now, age, year, cond
sweep     person      floor {3,6,12,off} (months of household spending)   now, age, year, cond
alloc     person      equity {40,60,80,100} (%, the rest in bonds)        now, cond
extra     loan        monthly {100,250,500,1000} (extra principal)        now, cond
prepay    home        frac {50,100} (% of surplus cash, one time)         now, year, cond
retire    person      (none: the timing is when)                          now, age, cond
claim     person      (none: the timing is when)                          now, age, year, cond
roth      person      bracket {12,22,24}, years {5,10,rmd}                now, age, year, cond
order     hh          order {dflt,roth,pretax,taxable}                    now, cond
spend     hh          pct {-25..100} (change to living spending)          now, age, year, cond
========  ==========  ==================================================  =========================

``spend`` takes the values -25, -20, -15, -10, -5, 5, 10, 15, 20, 25, 30, 40, 50, 75 and 100.

**Two kinds of family.** The *efficiency* families (:data:`EFFICIENCY_FAMILIES`: every family but ``spend`` and
``retire``) change how the same living spending and the same working years are financed: contributions and their
routing, the cash sweep, the allocation, extra debt payments and prepayment, the Social Security claim, Roth
conversions and the withdrawal order. The *preference* families (:data:`PREFERENCE_FAMILIES`: ``spend`` and
``retire``) change how much the household spends or how long anyone works. How a household uses slack (spending
more, stopping work sooner, leaving more behind) is a preference, not something a simulation can prove, so the
search (:mod:`life_model_gym.oracle.search`) proposes only efficiency steps; it uses the preference families as *remedies*
(spending less, working longer: :func:`remedy_steps`) for a household that is not on track and to measure
*headroom* (spending more, retiring earlier: :func:`headroom_steps`) for one that is. Every family keeps its tokens
and compiles the same way whatever the search does with it.

:func:`family_doc` and :data:`FAMILIES` carry each family's meaning; ``compile.py`` says how each maps onto
the spec.

Vocabularies
------------

A **vocabulary** is the set of families and grid values the candidates are drawn from (:data:`VOCABULARIES`).
``base`` is :data:`FAMILIES`, the table above, and is the default everywhere (:func:`applicable_steps`, the search).
``extended`` (:data:`EXTENDED_FAMILIES`) holds every base family and value and adds the values and families the
live levers of :mod:`life_model_gym.envs.levers` act with:

========  ==========  ==================================================  =========================
Family    Target      Added parameters                                    Timings
========  ==========  ==================================================  =========================
ira       person      kind ``off`` (stop every IRA contribution plan)     now, age, year, cond
hsa       hsa         level ``0`` (stop the HSA's contribution plans)     now, age, year, cond
save      person      pct {0,5,10,15} (% of W-2 pay into a brokerage)     now, age, year, cond
extra     loan        monthly ``0`` (stop), ``all`` (pay it off now)      now, cond
card      card        pay {min,fixed,full} (a credit card's payments)     now, cond
========  ==========  ==================================================  =========================

A token names its family and values, so it means the same in every vocabulary: :class:`Step` accepts any family
and value of :data:`TOKEN_FAMILIES` (every vocabulary's, :data:`EXTENDED_FAMILIES` today), and
:func:`~life_model_gym.actions.compile.compile_plan` compiles any of them. The vocabulary decides which steps are *candidates*:
:func:`applicable_steps` and the search (``vocabulary=``) offer only its own (:func:`in_vocabulary`). An edit of a
live lever is the static step's token without ``@timing`` (``save:adult1:10`` is ``save:adult1:10@now``).

:data:`LIVE_COUNTERPARTS` lists the families whose live lever takes exactly these tokens, :data:`RULE_COUNTERPARTS`
those the rule executor runs live with its own values, and :data:`LIVE_ONLY_FAMILIES` the live families with no
static step. ``lump`` (a one-time contribution from surplus cash) is **live only**: its amount is the owner's bank cash after the
tax holdback at the moment it acts, which at a later timing differs from trial to trial (a spec event needs a fixed
amount) and at ``now`` needs the built model's tax holdback and contribution room, which a spec patch cannot read.

**What the spec cannot express, so the vocabulary leaves out:** a later ``alloc``, ``extra``, ``card`` or ``order``
(allocation, extra principal, a card's payments and the withdrawal order are standing fields no event changes);
``retire`` in a calendar year (a ``retire`` event only retires earlier than planned, and a later ``retirement_age``
takes effect in the birth month, not in January); ``prepay`` at an age (a prepayment needs an explicit calendar month
end, which an age-dated event cannot carry); a ``condition`` timing in a spec (the rule executor of
:mod:`life_model_gym.actions.rules` runs the conditional families inside the trials instead); and paying down a mortgage that a
later event takes out. A later ``extra``, ``card`` or ``order`` change and the later mortgage are live-only (the
levers of :mod:`life_model_gym.envs.levers` make them in any month); a later ``alloc`` is a conditional rule's
(:mod:`life_model_gym.actions.rules`).
"""

import copy
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar

__all__ = [
    "BANDED_FAMILIES",
    "BASE_TOKEN",
    "BASE_VOCABULARY",
    "CONDITIONAL_FAMILIES",
    "CONDITIONS",
    "EFFICIENCY_FAMILIES",
    "EXTENDED_EFFICIENCY_FAMILIES",
    "EXTENDED_FAMILIES",
    "FAMILIES",
    "HEADROOM_RETIRE_YEARS",
    "HEADROOM_SPEND_PCTS",
    "HOUSEHOLD",
    "LIVE_COUNTERPARTS",
    "LIVE_ONLY_FAMILIES",
    "PREFERENCE_FAMILIES",
    "REMEDY_SPEND_CUTS",
    "REMEDY_WORK_YEARS",
    "RETIRE_DELAY_CAP_YEARS",
    "RULE_COUNTERPARTS",
    "TOKEN_FAMILIES",
    "VOCABULARIES",
    "Condition",
    "ConditionalStepUnsupported",
    "ConflictingSteps",
    "Family",
    "Lever",
    "Plan",
    "Step",
    "StepError",
    "StepNotApplicable",
    "Timing",
    "TokenError",
    "applicable_steps",
    "check_vocabulary",
    "combined_remedy",
    "efficiency_families",
    "family_doc",
    "headroom_steps",
    "in_vocabulary",
    "is_efficiency",
    "parse_condition",
    "payoff_amount",
    "plain_pay_plan",
    "planned_retirement_age",
    "remedy_steps",
    "spec_data",
    "vocabulary_families",
]

#: Token of the empty plan (the household as written).
BASE_TOKEN = "base"
#: Target of a household-wide family.
HOUSEHOLD = "hh"
#: Separator of a plan's steps in its token.
PLAN_SEPARATOR = "+"

_IDENT = r"[A-Za-z0-9_-]+"
_IDENT_RE = re.compile(rf"^{_IDENT}$")
_STEP_RE = re.compile(
    rf"^(?P<family>[a-z][a-z0-9]*):(?P<target>{_IDENT}(?:\.{_IDENT})*)"
    r"(?::(?P<params>-?[a-z0-9]+(?:,-?[a-z0-9]+)*))?@(?P<timing>[A-Za-z0-9_-]+)$"
)
_TIMING_RE = re.compile(r"^(?:(?P<now>now)|age(?P<age>[0-9]{1,3})|y(?P<year>[0-9]{4})|if-(?P<cond>[a-z][a-z0-9_]*))$")
_COND_RE = re.compile(r"^[a-z][a-z0-9_]*$")


# --------------------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------------------


class StepError(ValueError):
    """A step or plan that cannot be used on this household."""


class TokenError(StepError):
    """A string that is not a well-formed step or plan token."""


class StepNotApplicable(StepError):
    """A step whose target is not in the household, or that the household's spec cannot carry out."""


class ConflictingSteps(StepError):
    """Two steps of one plan that set the same thing at the same time."""


class ConditionalStepUnsupported(StepError):
    """A state-contingent (``if-<cond>``) step: the household spec has no conditional rules to compile it to."""


# --------------------------------------------------------------------------------------------------
# Timing, Step, Plan
# --------------------------------------------------------------------------------------------------

TIMING_KINDS = ("now", "age", "year", "condition")


@dataclass(frozen=True, order=True)
class Timing:
    """When a step takes effect: ``now``, at an ``age`` of its person, in a calendar ``year``, or on a
    ``condition`` (a named state test; representable, not compilable)."""

    kind: str = "now"
    value: int | str | None = None

    def __post_init__(self):
        if self.kind not in TIMING_KINDS:
            raise TokenError(f"timing kind must be one of {TIMING_KINDS}, got {self.kind!r}")
        if self.kind == "now":
            if self.value is not None:
                raise TokenError("a 'now' timing takes no value")
        elif self.kind in ("age", "year"):
            if not isinstance(self.value, int) or isinstance(self.value, bool) or self.value < 0:
                raise TokenError(f"an {self.kind!r} timing needs a non-negative integer, got {self.value!r}")
            if self.kind == "age" and self.value > 120:
                raise TokenError(f"age {self.value} is out of range")
            if self.kind == "year" and not 1000 <= self.value <= 9999:
                raise TokenError(f"year {self.value} must have four digits")
        elif not isinstance(self.value, str) or not _COND_RE.match(self.value):
            raise TokenError(f"a condition must match [a-z][a-z0-9_]*, got {self.value!r}")

    @classmethod
    def now(cls) -> "Timing":
        return cls("now")

    @classmethod
    def at_age(cls, age: int) -> "Timing":
        return cls("age", int(age))

    @classmethod
    def in_year(cls, year: int) -> "Timing":
        return cls("year", int(year))

    @classmethod
    def when(cls, condition: str) -> "Timing":
        return cls("condition", condition)

    def token(self) -> str:
        if self.kind == "now":
            return "now"
        if self.kind == "age":
            return f"age{self.value}"
        if self.kind == "year":
            return f"y{self.value}"
        return f"if-{self.value}"

    @classmethod
    def parse(cls, text: str) -> "Timing":
        match = _TIMING_RE.match(text)
        if match is None:
            raise TokenError(f"not a timing token: {text!r}")
        if match["now"]:
            return cls("now")
        if match["age"] is not None:
            return cls("age", int(match["age"]))
        if match["year"] is not None:
            return cls("year", int(match["year"]))
        return cls("condition", match["cond"])


#: Condition metrics: token prefix -> (metric, comparison). ``drawdown`` is in percent of the household's real
#: investable balances below their high-water mark, ``funding`` in years of living spending, ``market`` in percent
#: of the stock market's real total-return level below its high-water mark (see :mod:`life_model_gym.actions.rules`).
CONDITION_METRICS: dict[str, tuple[str, str]] = {
    "ddge": ("drawdown", "ge"),
    "ddlt": ("drawdown", "lt"),
    "fundlt": ("funding", "lt"),
    "fundge": ("funding", "ge"),
    "bearge": ("market", "ge"),
}
#: Each metric's grid of thresholds.
CONDITION_GRID: dict[str, tuple[int, ...]] = {
    "drawdown": (15, 25, 35),
    "funding": (2, 4, 6, 8, 10, 12, 15, 18, 20, 25, 30, 40, 50),
    "market": (20, 30, 40),
}
_CONDITION_RE = re.compile(r"^(?P<prefix>ddge|ddlt|fundlt|fundge|bearge)(?P<value>[0-9]+)$")
_FUNDING_BAND_RE = re.compile(r"^fund(?P<low>[0-9]+)to(?P<high>[0-9]+)$")


@dataclass(frozen=True)
class Condition:
    """A state test the rule executor evaluates each simulated January (:mod:`life_model_gym.actions.rules`): ``metric``
    (``drawdown``, ``funding`` or ``market``), ``op`` (``ge`` or ``lt``; ``market`` has ``ge`` only) and ``value``
    from :data:`CONDITION_GRID`. A funding band has the ``op`` ``in`` and a second grid value, ``below``: it holds from
    ``value`` up to, and not at, ``below``."""

    metric: str
    op: str
    value: int
    below: int | None = None

    def __post_init__(self):
        if (self.metric, self.op) == ("funding", "in"):
            grid = CONDITION_GRID["funding"]
            if self.value not in grid or self.below not in grid or self.value >= self.below:
                raise TokenError(f"a funding band needs two ascending values of {grid}, got {self.value}, {self.below}")
            return
        if self.below is not None:
            raise TokenError(f"{self.metric} {self.op} takes one threshold")
        if (self.metric, self.op) not in CONDITION_METRICS.values():
            raise TokenError(f"no condition {self.metric!r} {self.op!r}")
        if self.value not in CONDITION_GRID[self.metric]:
            raise TokenError(f"{self.metric} threshold {self.value!r} is not on its grid {CONDITION_GRID[self.metric]}")

    def token(self) -> str:
        if self.op == "in":
            return f"fund{self.value}to{self.below}"
        prefix = next(p for p, mo in CONDITION_METRICS.items() if mo == (self.metric, self.op))
        return f"{prefix}{self.value}"

    @classmethod
    def parse(cls, text: str) -> "Condition":
        band = _FUNDING_BAND_RE.match(text)
        if band is not None:
            condition = cls("funding", "in", int(band["low"]), int(band["high"]))
            if condition.token() != text:
                raise TokenError(f"not a known condition: {text!r} (it is written {condition.token()!r})")
            return condition
        match = _CONDITION_RE.match(text)
        if match is None:
            raise TokenError(f"not a known condition: {text!r} (known: {', '.join(CONDITIONS)}, fund<N>to<N>)")
        metric, op = CONDITION_METRICS[match["prefix"]]
        return cls(metric, op, int(match["value"]))

    def holds(self, measured: float) -> bool:
        """Whether the condition holds for a measured value of its metric."""
        low, high = self._range()
        return low <= measured < high or (measured == high == math.inf)

    def _range(self) -> tuple[float, float]:
        """The values of the metric the condition holds for: from the first up to, and not at, the second."""
        if self.op == "in":
            assert self.below is not None
            return self.value, self.below
        return (self.value, math.inf) if self.op == "ge" else (-math.inf, self.value)

    def excludes(self, other: "Condition") -> bool:
        """Whether the two can never hold together: the same metric, in ranges that do not overlap."""
        if self.metric != other.metric:
            return False
        (low, high), (other_low, other_high) = self._range(), other._range()
        return high <= other_low or other_high <= low


#: Every one-threshold condition token the rule executor evaluates, in grid order (a funding band is any two of the
#: funding grid's values, ``fund8to15``).
CONDITIONS: tuple[str, ...] = tuple(
    f"{prefix}{value}" for prefix, (metric, _) in CONDITION_METRICS.items() for value in CONDITION_GRID[metric]
)


def parse_condition(name: str) -> Condition:
    """The :class:`Condition` a condition token names; :class:`ConditionalStepUnsupported` for a well-formed name
    the rule executor does not evaluate."""
    try:
        return Condition.parse(name)
    except TokenError as error:
        raise ConditionalStepUnsupported(str(error)) from None


#: Families whose conditional (``if-<cond>``) steps run in the trials (:mod:`life_model_gym.actions.rules`).
CONDITIONAL_FAMILIES: tuple[str, ...] = ("spend", "alloc", "claim", "retire", "roth")
#: Those whose lever follows its condition year by year, so steps with conditions that exclude each other
#: (:meth:`Condition.excludes`) can share it; the others take one rule per target.
BANDED_FAMILIES: tuple[str, ...] = ("spend", "alloc")
#: Most years a conditional ``retire`` step delays a retirement (one year at a time).
RETIRE_DELAY_CAP_YEARS = 3


@dataclass(frozen=True)
class Step:
    """One decision: ``family`` (a key of :data:`TOKEN_FAMILIES`: a family of any vocabulary), ``target`` (see the
    module docstring), ``params`` (the family's positional parameter values, as token strings) and ``timing``."""

    family: str
    target: str
    params: tuple[str, ...] = ()
    timing: Timing = field(default_factory=Timing)

    def __post_init__(self):
        if self.family not in TOKEN_FAMILIES:
            raise TokenError(f"unknown step family {self.family!r}; expected one of {', '.join(TOKEN_FAMILIES)}")
        object.__setattr__(self, "params", tuple(str(p) for p in self.params))
        family = TOKEN_FAMILIES[self.family]
        if not all(_IDENT_RE.match(part) for part in self.target.split(".")):
            raise TokenError(f"bad target {self.target!r}")
        if family.target_kind == "household" and self.target != HOUSEHOLD:
            raise TokenError(f"{self.family} targets the household ({HOUSEHOLD!r}), got {self.target!r}")
        if not family.valid_params(self.params):
            raise TokenError(f"{self.family}: parameters {self.params!r} are not on its grid ({family.grid_doc()})")
        if self.timing.kind not in family.timings:
            raise TokenError(f"{self.family} does not take a {self.timing.kind!r} timing (allowed: {family.timings})")

    def token(self) -> str:
        params = f":{','.join(self.params)}" if self.params else ""
        return f"{self.family}:{self.target}{params}@{self.timing.token()}"

    @classmethod
    def parse(cls, text: str) -> "Step":
        match = _STEP_RE.match(text)
        if match is None:
            raise TokenError(f"not a step token: {text!r}")
        params = tuple(match["params"].split(",")) if match["params"] else ()
        return cls(match["family"], match["target"], params, Timing.parse(match["timing"]))

    def __str__(self) -> str:
        return self.token()


@dataclass(frozen=True)
class Plan:
    """An ordered tuple of steps. ``Plan.EMPTY`` (token ``base``) changes nothing."""

    steps: tuple[Step, ...] = ()
    EMPTY: ClassVar["Plan"]

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))
        for step in self.steps:
            if not isinstance(step, Step):
                raise TypeError(f"a plan holds Steps, got {type(step).__name__}")

    def token(self) -> str:
        return PLAN_SEPARATOR.join(step.token() for step in self.steps) if self.steps else BASE_TOKEN

    @classmethod
    def parse(cls, text: str) -> "Plan":
        if text == BASE_TOKEN:
            return cls.EMPTY
        if not text:
            raise TokenError("an empty string is not a plan token (the empty plan is 'base')")
        return cls(tuple(Step.parse(part) for part in text.split(PLAN_SEPARATOR)))

    @classmethod
    def of(cls, *steps: "Step | str") -> "Plan":
        """A plan from steps or step tokens."""
        return cls(tuple(s if isinstance(s, Step) else Step.parse(s) for s in steps))

    def __len__(self) -> int:
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    def __str__(self) -> str:
        return self.token()


Plan.EMPTY = Plan(())


# --------------------------------------------------------------------------------------------------
# Reading a spec (shared with compile.py)
# --------------------------------------------------------------------------------------------------


def spec_data(spec: Any) -> dict:
    """``spec`` (anything ``life_model.api.load_spec`` accepts) as plain, validated spec data (a fresh copy)."""
    from life_model.api import load_spec
    from life_model.spec import to_data

    return copy.deepcopy(to_data(load_spec(spec)))


def people(data: dict) -> list[dict]:
    return list(data.get("people") or [])


def person_by_id(data: dict, person_id: str) -> dict | None:
    return next((p for p in people(data) if p.get("id") == person_id), None)


def person_index(data: dict, person_id: str) -> int:
    for index, p in enumerate(people(data)):
        if p.get("id") == person_id:
            return index
    raise StepNotApplicable(f"no person {person_id!r} in the household")


def head_id(data: dict) -> str:
    """The household head: the first spouse of the first marriage, else the first person."""
    marriages = (data.get("relationships") or {}).get("marriages") or []
    if marriages:
        return marriages[0]["spouses"][0]
    return people(data)[0]["id"]


def start_year(data: dict) -> int:
    return int(data["meta"]["start_year"])


def end_year(data: dict) -> int:
    meta = data["meta"]
    return int(meta["end_year"]) if meta.get("end_year") is not None else start_year(data) + 50


def start_month(data: dict) -> int:
    start = data["meta"].get("start")
    return int(str(start).split("-")[1]) if start else 1


def birth_year_month(data: dict, person: dict) -> tuple[int, int]:
    """The person's birth year and month as the engine takes them (``birth``, else January of
    ``start_year - age``)."""
    birth = person.get("birth")
    if birth:
        year, month = str(birth).split("-")[:2]
        return int(year), int(month)
    return start_year(data) - int(person["age"]), 1


def year_at_age(data: dict, person: dict, age: int) -> int:
    """The calendar year the person reaches ``age`` (the engine's ``Person.get_year_at_age``)."""
    return birth_year_month(data, person)[0] + int(age)


def us_block(person: dict, name: str) -> tuple[dict | None, tuple[str, ...]]:
    """A U.S. person field given either at the top level of the person or under ``us``: ``(value, path)``."""
    if person.get(name) is not None:
        return person[name], (name,)
    us = person.get("us") or {}
    if us.get(name) is not None:
        return us[name], ("us", name)
    return None, (name,)


def is_us_person(data: dict, person: dict) -> bool:
    country = person.get("country") or data["meta"].get("default_country") or "US"
    return country == "US"


def has_earned_income(person: dict) -> bool:
    return bool(person.get("jobs")) or us_block(person, "self_employment")[0] is not None


def is_working(person: dict) -> bool:
    """Has a job or business and has not reached the retirement age."""
    return has_earned_income(person) and float(person["age"]) < float(person["retirement_age"])


def household_spending(data: dict) -> float:
    """The household's yearly living spending at the start: every person's ``amount_annual`` plus their
    categorized lines (start-year money)."""
    total = 0.0
    for p in people(data):
        spending = p.get("spending") or {}
        total += float(spending.get("amount_annual") or 0.0)
        for line in (spending.get("categories") or {}).values():
            if line.get("amount_annual") is not None:
                total += float(line["amount_annual"])
            elif line.get("amount_monthly") is not None:
                total += 12 * float(line["amount_monthly"])
    return total


def months_of_spending(data: dict, months: int) -> float:
    """``months`` of the household's starting living spending, rounded to 100."""
    return float(round(household_spending(data) * months / 12.0, -2))


#: Item collections a target can name, and the kinds in them a step can target.
_COLLECTIONS = ("accounts", "debts", "housing")


def _item_kind(item: dict) -> str:
    return str(item.get("kind"))


def item_ref(person: dict, collection: str, index: int) -> str | None:
    """The target reference of ``person[collection][index]`` (see the module docstring), or None when the
    item cannot be named in a token."""
    item_id = person[collection][index].get("id")
    if item_id is not None and _IDENT_RE.match(str(item_id)):
        return str(item_id)
    return positional_ref(person, collection, index)


def positional_ref(person: dict, collection: str, index: int) -> str | None:
    """``<person>.<kind>`` or ``<person>.<kind>.<n>`` for ``person[collection][index]``, whether or not it has an
    id (a positional reference keeps naming the item after a compiled step gives it one)."""
    item = person[collection][index]
    pid = str(person.get("id"))
    kind = _item_kind(item)
    if not _IDENT_RE.match(pid) or not _IDENT_RE.match(kind):
        return None
    same = [i for i, other in enumerate(person[collection]) if _item_kind(other) == kind]
    if len(same) == 1:
        return f"{pid}.{kind}"
    return f"{pid}.{kind}.{same.index(index)}"


@dataclass(frozen=True)
class ItemRef:
    """Where a target item lives: ``data["people"][person_index][collection][index]``."""

    person_index: int
    collection: str
    index: int

    def get(self, data: dict) -> dict:
        return data["people"][self.person_index][self.collection][self.index]

    def person(self, data: dict) -> dict:
        return data["people"][self.person_index]


def find_item(data: dict, ref: str, collection: str | None = None) -> ItemRef | None:
    """The item a target reference names (by ``id`` first, then by position), or None."""
    collections = (collection,) if collection else _COLLECTIONS
    for pi, p in enumerate(people(data)):
        for name in collections:
            for index, item in enumerate(p.get(name) or []):
                if item.get("id") is not None and str(item["id"]) == ref:
                    return ItemRef(pi, name, index)
    for pi, p in enumerate(people(data)):
        for name in collections:
            for index in range(len(p.get(name) or [])):
                if positional_ref(p, name, index) == ref:
                    return ItemRef(pi, name, index)
    return None


def items(person: dict, collection: str, kinds: tuple[str, ...]) -> list[tuple[int, dict]]:
    """``(index, item)`` of the person's ``collection`` items whose kind is in ``kinds``."""
    return [(i, item) for i, item in enumerate(person.get(collection) or []) if _item_kind(item) in kinds]


def contribution_plans_for(person: dict, account: dict) -> list[dict]:
    """The person's ``contribution_plans`` entries into ``account`` (matched by its id)."""
    account_id = account.get("id")
    if account_id is None:
        return []
    return [plan for plan in person.get("contribution_plans") or [] if plan.get("account") == account_id]


def social_security_claim_events(data: dict, person_id: str) -> list[int]:
    """Indexes of ``events`` that claim Social Security for the person."""
    out = []
    for index, event in enumerate(data.get("events") or []):
        if event.get("person") != person_id:
            continue
        if event.get("action") == "claim_social_security" or (
            event.get("action") == "claim_public_pension" and event.get("program") == "social_security"
        ):
            out.append(index)
    return out


def _at_age_of(data: dict, person: dict, at: Any) -> float | None:
    """The age a simple ``at`` (a year, an age or ``"YYYY-MM"``) resolves to for ``person``; None for a relative one."""
    if isinstance(at, int):
        return float(at - birth_year_month(data, person)[0])
    if isinstance(at, str):
        return float(int(at.split("-")[0]) - birth_year_month(data, person)[0])
    if isinstance(at, Mapping):
        if at.get("age") is not None and at.get("person") in (None, person.get("id")):
            return float(at["age"])
        if at.get("year") is not None:
            return float(int(at["year"]) - birth_year_month(data, person)[0])
    return None


def effective_claim_age(data: dict, person: dict) -> float | None:
    """The age the person claims Social Security at in the spec as written (a claim event's, else
    ``claim_age``, else the retirement age); None without Social Security or for a relatively dated claim."""
    block, _ = us_block(person, "social_security")
    if block is None:
        return None
    events = social_security_claim_events(data, person["id"])
    if events:
        return _at_age_of(data, person, data["events"][events[0]].get("at"))
    if block.get("claim_age") is not None:
        return float(block["claim_age"])
    return float(person["retirement_age"])


def rmd_age(data: dict, person: dict) -> int:
    """The age required minimum distributions begin for the person (the U.S. pack's rule)."""
    from life_model.countries.us.accounts import rmd_start_age

    return int(rmd_start_age(birth_year_month(data, person)[0]))


def _funds_pretax(data: dict | None, person: dict, account: dict) -> bool:
    """Whether pre-tax money goes into the account from the start or later: a contribution plan into it (for a
    401(k), one into its pre-tax bucket), a pre-tax deferral rate, or a ``change_contribution`` event of the
    person's into its pre-tax bucket."""
    kind = account.get("kind")
    for plan in contribution_plans_for(person, account):
        if kind != "401k" or (plan.get("bucket") or "pretax") == "pretax":
            return True
    if kind == "401k" and float(account.get("pretax_contrib_pct") or 0) > 0:
        return True
    account_id = account.get("id")
    for event in (data or {}).get("events") or []:
        if (
            account_id is not None
            and event.get("person") == person.get("id")
            and event.get("action") == "change_contribution"
            and event.get("account") == account_id
            and (event.get("bucket") or "pretax") == "pretax"
        ):
            return True
    return False


def pretax_sources(person: dict, data: dict | None = None) -> list[tuple[int, dict]]:
    """The person's accounts that hold, or will hold, pre-tax money a Roth conversion can draw: traditional IRAs
    with a balance or contributions, else 401(k)s with a pre-tax balance or pre-tax deferrals (``data``, the
    household, adds the deferrals its events start). Judged on the household as it stands, so a conversion step
    after a step that starts pre-tax saving applies."""
    iras = [
        (i, a)
        for i, a in items(person, "accounts", ("traditional_ira",))
        if float(a.get("balance") or 0) > 0 or _funds_pretax(data, person, a)
    ]
    if iras:
        return iras
    return [
        (i, a)
        for i, a in items(person, "accounts", ("401k",))
        if float(a.get("pretax_balance") or 0) > 0 or _funds_pretax(data, person, a)
    ]


# Withdrawal orders (the waterfall's treatment classes; the spec's legacy source names are aliases).
_LEGACY_SOURCES = {
    "bank": "cash",
    "brokerage": "taxable",
    "roth_basis": "tax_free_basis",
    "pretax": "tax_deferred",
    "roth_earnings": "tax_free_earnings",
}
DEFAULT_ORDER = ("cash", "fixed_income", "taxable", "tax_free_basis", "tax_deferred", "tax_free_earnings", "reserve")
#: ``order`` parameter -> the waterfall it sets (``dflt``: the engine's default, written by removing the field).
WITHDRAWAL_ORDERS: dict[str, tuple[str, ...]] = {
    "dflt": DEFAULT_ORDER,
    # Tax-free money first: keeps pre-tax balances (and their deferral) longest.
    "roth": ("cash", "fixed_income", "tax_free_basis", "tax_free_earnings", "taxable", "tax_deferred", "reserve"),
    # Pre-tax first: draws ordinary income early, shrinking later required distributions.
    "pretax": ("cash", "fixed_income", "tax_deferred", "taxable", "tax_free_basis", "tax_free_earnings", "reserve"),
    # The textbook order: taxable, then tax-deferred, then Roth last.
    "taxable": ("cash", "taxable", "fixed_income", "tax_deferred", "tax_free_basis", "tax_free_earnings", "reserve"),
}


def normalized_order(order: list[str] | None) -> tuple[str, ...]:
    """A spec ``withdrawal_order`` in treatment classes with the optional steps in their default places."""
    if not order:
        return DEFAULT_ORDER
    classes = [_LEGACY_SOURCES.get(source, source) for source in order]
    if "fixed_income" not in classes:
        classes.insert(1, "fixed_income")
    if "reserve" not in classes:
        classes.append("reserve")
    return tuple(classes)


#: Account kinds whose investments an ``alloc`` step sets.
INVESTMENT_KINDS = ("brokerage", "401k", "traditional_ira", "roth_ira", "hsa")


def allocation_accounts(person: dict) -> list[tuple[int, dict]]:
    """The person's investment accounts that follow the economy (a numeric ``growth_pct`` fixes an account's
    return, which an allocation cannot change)."""
    return [(i, a) for i, a in items(person, "accounts", INVESTMENT_KINDS) if a.get("growth_pct") in (None, "economy")]


def current_equity_pct(account: dict) -> float | None:
    """The account's equity share: its ``allocation_pct`` (equity plus foreign equity), or 100 when it follows the
    economy's equity return; None for a mix with other classes."""
    allocation = account.get("allocation_pct")
    if not allocation:
        return 100.0
    equity = sum(float(v) for k, v in allocation.items() if str(k).split(":")[0] == "equity")
    bond = sum(float(v) for k, v in allocation.items() if str(k).split(":")[0] == "bond")
    return equity if abs(equity + bond - 100.0) < 1e-9 else None


def mortgage_homes(person: dict) -> list[tuple[int, dict]]:
    """The person's owned homes with a mortgage (``housing`` entries of kind ``home``)."""
    return [(i, h) for i, h in items(person, "housing", ("home",)) if h.get("mortgage")]


#: Loan kinds an ``extra`` step pays down besides mortgages.
LOAN_KINDS = ("car", "student")


# --------------------------------------------------------------------------------------------------
# Families
# --------------------------------------------------------------------------------------------------

ALL_TIMINGS = frozenset(TIMING_KINDS)


@dataclass(frozen=True)
class Family:
    """A step family: its parameter grid (``params``: ``(name, values)`` pairs, positional), the timings it
    allows, the kind of target it takes and its meaning."""

    name: str
    target_kind: str  # "person" | "household" | "401k" | "hsa" | "loan" | "home" | "card"
    params: tuple[tuple[str, tuple[str, ...]], ...]
    timings: frozenset
    doc: str
    #: Parameter combinations left off the grid (they would mean the same as another combination).
    excluded: frozenset = frozenset()
    #: Whether two steps on the same target conflict whatever their timings (a person retires once).
    once: bool = False
    #: ``efficiency`` (finances the same spending and working years differently) or ``preference`` (changes how
    #: much is spent or how long anyone works); see the module docstring.
    kind: str = "efficiency"

    def valid_params(self, params: tuple[str, ...]) -> bool:
        if len(params) != len(self.params):
            return False
        if any(value not in values for value, (_, values) in zip(params, self.params)):
            return False
        return tuple(params) not in self.excluded

    def grid(self) -> list[tuple[str, ...]]:
        combos: list[tuple[str, ...]] = [()]
        for _, values in self.params:
            combos = [(*c, v) for c in combos for v in values]
        return [c for c in combos if c not in self.excluded]

    def grid_doc(self) -> str:
        return ", ".join(f"{name} in {{{','.join(values)}}}" for name, values in self.params) or "no parameters"


_RATES = ("0", "6", "10", "15", "max")

FAMILIES: dict[str, Family] = {
    f.name: f
    for f in (
        Family(
            "k401",
            "401k",
            (("pct", _RATES), ("route", ("pre", "roth"))),
            ALL_TIMINGS,
            "Defer pct% of pay (max: the year's elective-deferral limit) to the 401(k)'s pre-tax or Roth bucket "
            "and stop the other bucket's deferral (0 stops both).",
            excluded=frozenset({("0", "roth")}),
        ),
        Family(
            "ira",
            "person",
            (("kind", ("trad", "roth")),),
            ALL_TIMINGS,
            "Contribute the year's IRA limit from the bank to a traditional or Roth IRA (opened if needed), "
            "replacing the person's other IRA contribution plans.",
        ),
        Family(
            "hsa",
            "hsa",
            (("level", ("max",)),),
            ALL_TIMINGS,
            "Contribute the year's HSA limit (through payroll with a W-2 job, else from the bank).",
        ),
        Family(
            "sweep",
            "person",
            (("floor", ("3", "6", "12", "off")),),
            ALL_TIMINGS,
            "Sweep the person's cash above a floor of N months of the household's starting living spending into "
            "their brokerage account (opened if needed) once a year; off ends the person's sweep.",
        ),
        Family(
            "alloc",
            "person",
            (("equity", ("40", "60", "80", "100")),),
            frozenset({"now", "condition"}),
            "Invest every account of the person that follows the economy at equity% stocks and the rest bonds, "
            "rebalanced yearly.",
        ),
        Family(
            "extra",
            "loan",
            (("monthly", ("100", "250", "500", "1000")),),
            frozenset({"now", "condition"}),
            "Pay this much extra principal every month on a mortgage (targeted through its home), car or student loan.",
        ),
        Family(
            "prepay",
            "home",
            (("frac", ("50", "100")),),
            frozenset({"now", "year", "condition"}),
            "Once, at the end of the timing's first month, pay frac% of the bank cash above a six-month spending "
            "floor and the tax holdback onto the home's mortgage.",
        ),
        Family(
            "retire",
            "person",
            (),
            frozenset({"now", "age", "condition"}),
            "Retire (every job and the business stop) at the timing's age, earlier or later than planned; the "
            "Social Security claim is kept where it was, and a planned change of living spending at the person's "
            "retirement (an event with id retirement_spending_<person> or retirement_spending_<person>__<...>) "
            "moves with it.",
            once=True,
            kind="preference",
        ),
        Family(
            "claim",
            "person",
            (),
            ALL_TIMINGS,
            "Claim Social Security at the timing (62 to 70).",
            once=True,
        ),
        Family(
            "roth",
            "person",
            (("bracket", ("12", "22", "24")), ("years", ("5", "10", "rmd"))),
            ALL_TIMINGS,
            "Each December from the timing's year, for 5 or 10 years or until required distributions begin, "
            "convert pre-tax money to Roth up to the top of the federal bracket.",
        ),
        Family(
            "order",
            "household",
            (("order", tuple(WITHDRAWAL_ORDERS)),),
            frozenset({"now", "condition"}),
            "Draw savings for bills and taxes in this order: the default, Roth first, pre-tax first, or taxable first.",
            once=True,
        ),
        Family(
            "spend",
            "household",
            (("pct", ("-25", "-20", "-15", "-10", "-5", "5", "10", "15", "20", "25", "30", "40", "50", "75", "100")),),
            ALL_TIMINGS,
            "Change every person's base living spending by pct%.",
            kind="preference",
        ),
    )
}


#: The families the search proposes as steps (see the module docstring), in :data:`FAMILIES` order.
EFFICIENCY_FAMILIES: tuple[str, ...] = tuple(name for name, f in FAMILIES.items() if f.kind == "efficiency")
#: The families that change spending or working years: remedies and headroom, never proposed as steps.
PREFERENCE_FAMILIES: tuple[str, ...] = tuple(name for name, f in FAMILIES.items() if f.kind == "preference")


def _widened(name: str, params: tuple[tuple[str, tuple[str, ...]], ...], doc: str) -> Family:
    """Base family ``name`` with a wider grid and the doc that covers the added values."""
    return replace(FAMILIES[name], params=params, doc=doc)


_EXTENDED_ONLY = {
    "ira": _widened(
        "ira",
        (("kind", ("trad", "roth", "off")),),
        "Contribute the year's IRA limit from the bank to a traditional or Roth IRA (opened if needed), "
        "replacing the person's other IRA contribution plans; off stops every IRA contribution plan of theirs.",
    ),
    "hsa": _widened(
        "hsa",
        (("level", ("max", "0")),),
        "Contribute the year's HSA limit (through payroll with a W-2 job, else from the bank); 0 stops the HSA's "
        "contribution plans.",
    ),
    "save": Family(
        "save",
        "person",
        (("pct", ("0", "5", "10", "15")),),
        ALL_TIMINGS,
        "Every month, after the month's bills, move pct% of the month's gross W-2 pay from the bank into the "
        "person's first brokerage account (opened if needed); 0 stops the contributions into it.",
    ),
    "extra": _widened(
        "extra",
        (("monthly", ("0", "100", "250", "500", "1000", "all")),),
        "Pay this much extra principal every month on a mortgage (targeted through its home), car or student loan; "
        "0 stops it; all pays the remaining principal with the first month's payment.",
    ),
    "card": Family(
        "card",
        "card",
        (("pay", ("min", "fixed", "full")),),
        frozenset({"now", "condition"}),
        "Pay a credit card each month at the minimum, at its own fixed payment (the statement's payment_monthly) "
        "or in full (the balance and the month's interest).",
    ),
}

#: The extended vocabulary (see the module docstring, "Vocabularies"): every base family, ``ira``, ``hsa`` and
#: ``extra`` with their wider grids, ``save`` after ``hsa`` and ``card`` after ``extra``.
EXTENDED_FAMILIES: dict[str, Family] = {}
for _name, _family in FAMILIES.items():
    EXTENDED_FAMILIES[_name] = _EXTENDED_ONLY.get(_name, _family)
    if _name == "hsa":
        EXTENDED_FAMILIES["save"] = _EXTENDED_ONLY["save"]
    elif _name == "extra":
        EXTENDED_FAMILIES["card"] = _EXTENDED_ONLY["card"]
del _name, _family

#: The efficiency families of the extended vocabulary, in :data:`EXTENDED_FAMILIES` order.
EXTENDED_EFFICIENCY_FAMILIES: tuple[str, ...] = tuple(
    name for name, f in EXTENDED_FAMILIES.items() if f.kind == "efficiency"
)

#: The vocabulary used when none is named.
BASE_VOCABULARY = "base"
#: Every vocabulary by name: the families (and their grids) its candidates are drawn from.
VOCABULARIES: dict[str, dict[str, Family]] = {"base": FAMILIES, "extended": EXTENDED_FAMILIES}
#: Every family and value a token can name: the widest vocabulary, which holds every other one (checked by
#: ``test_steps_vocabulary.py``). A token means the same whichever vocabulary proposed it.
TOKEN_FAMILIES: dict[str, Family] = EXTENDED_FAMILIES


#: Static families whose live lever (:mod:`life_model_gym.envs.levers`, same family name) takes exactly the family's extended
#: grid as its edit values, so an edit's token is the static step's token without ``@timing``.
LIVE_COUNTERPARTS: tuple[str, ...] = ("k401", "ira", "hsa", "save", "sweep", "extra", "card", "prepay", "order")
#: Static families the rule executor runs (:data:`CONDITIONAL_FAMILIES`): a live lever of the same name takes the
#: executor's own values (``spend:hh:-10``, ``retire:<person>:delay``), not the static grid.
RULE_COUNTERPARTS: tuple[str, ...] = CONDITIONAL_FAMILIES
#: Live lever families with no static step, and why. ``lump`` cannot be one (see the module docstring); the others
#: have no static step yet and are the next candidates for the extended vocabulary.
LIVE_ONLY_FAMILIES: dict[str, str] = {
    "lump": "a one-time contribution whose amount is the surplus cash at the moment it acts",
    "aftertax": "the after-tax 401(k) bucket's deferral (no static step yet)",
    "college": "monthly 529 saving (no static step yet)",
    "floor": "withdrawal floors kept in Roth money (no static step yet)",
    "line": "cutting or stopping a spending line (a preference; no static step yet)",
    "location": "allocation per account (no static step yet)",
    "pension": "a pension's payment form (no static step yet)",
    "purchase": "making, deferring or cancelling a planned purchase (a preference; no static step yet)",
    "sep": "a SEP-IRA contribution rate (no static step yet)",
    "parttime": "a job cut to a share of the base pay it pays when the edit is made (a preference)",
    "bridge": "a bridge job at a share of the last base pay as it stands when the edit is made (a preference)",
    "rework": "a return to work at a share of the last base pay as it stands when the edit is made (a preference)",
    "sell": "selling the home at its simulated value and renting at a share of that value (a preference)",
    "downsize": "selling the home and buying one costing a share of its simulated value (a preference)",
    "state": "moving to another state, legal only once nobody works and no home is owned (a preference)",
    "buy": "re-timing or cancelling the spec's planned home purchase (a preference)",
    "heloc": "a draw of a share of a home-equity line's undrawn credit when the edit is made (a preference)",
    "refi": "a refinance at the market rate of its month, costs a share of the balance then (no static step yet)",
}


def vocabulary_families(vocabulary: str = BASE_VOCABULARY) -> dict[str, Family]:
    """The families of ``vocabulary`` (a key of :data:`VOCABULARIES`); ``ValueError`` for an unknown name."""
    if vocabulary not in VOCABULARIES:
        raise ValueError(f"unknown vocabulary {vocabulary!r}; expected one of {', '.join(VOCABULARIES)}")
    return VOCABULARIES[vocabulary]


def efficiency_families(vocabulary: str = BASE_VOCABULARY) -> tuple[str, ...]:
    """The efficiency families of ``vocabulary`` in its order (:data:`EFFICIENCY_FAMILIES` for ``base``)."""
    if vocabulary_families(vocabulary) is FAMILIES:
        return EFFICIENCY_FAMILIES
    return tuple(name for name, f in vocabulary_families(vocabulary).items() if f.kind == "efficiency")


def in_vocabulary(step: "Step | str", vocabulary: str = BASE_VOCABULARY) -> bool:
    """Whether a step (or step token) is of a family of ``vocabulary`` with values on that family's grid there."""
    step = step if isinstance(step, Step) else Step.parse(step)
    family = vocabulary_families(vocabulary).get(step.family)
    return family is not None and family.valid_params(step.params) and step.timing.kind in family.timings


def check_vocabulary(plan: "Plan | Iterable[Step]", vocabulary: str) -> None:
    """Raise :class:`StepNotApplicable` for the first step of ``plan`` outside ``vocabulary``."""
    for step in plan:
        if not in_vocabulary(step, vocabulary):
            raise StepNotApplicable(f"{step.token()} is not in the {vocabulary} vocabulary")


def is_efficiency(step: "Step | str") -> bool:
    """Whether a step (or step token) is of an efficiency family."""
    family = step.family if isinstance(step, Step) else Step.parse(step).family
    return TOKEN_FAMILIES[family].kind == "efficiency"


def family_doc(name: str, vocabulary: str | None = None) -> str:
    """One line describing family ``name`` in ``vocabulary`` (default: the base vocabulary when it has the family,
    else the widest one)."""
    if vocabulary is not None:
        family = vocabulary_families(vocabulary)[name]
    else:
        family = FAMILIES[name] if name in FAMILIES else TOKEN_FAMILIES[name]
    return f"{name} ({family.grid_doc()}; timings {', '.join(sorted(family.timings))}): {family.doc}"


# --------------------------------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------------------------------

#: Ages a ``retire`` candidate retires at (those still ahead and different from the plan as written).
RETIRE_AGES = (55, 60, 62, 65, 67, 70)
#: Changes to living spending a ``spend`` candidate of :func:`applicable_steps` makes (the grid has more).
SPEND_CANDIDATE_PCTS = ("-10", "-5", "5", "10")
#: Ages a ``claim`` candidate claims at.
CLAIM_AGES = (62, 65, 67, 70)
#: Bounds of the Social Security claiming age.
CLAIM_MIN_AGE, CLAIM_MAX_AGE = 62, 70
#: Conversion windows a ``roth`` candidate offers (the grid also has 10 years).
ROTH_CANDIDATE_YEARS = ("5", "rmd")
#: Medicare age, from which HSA contributions stop.
HSA_LAST_AGE = 65


def _now() -> Timing:
    return Timing("now")


def _k401_state(person: dict, account: dict) -> tuple[str, str] | None:
    """The 401(k)'s deferral as ``(pct, route)`` grid values when it is one of them, else None."""
    plans = contribution_plans_for(person, account)
    pre = float(account.get("pretax_contrib_pct") or 0.0)
    roth = float(account.get("roth_contrib_pct") or 0.0)
    if plans:
        if len(plans) == 1 and plans[0].get("max_out") and plans[0].get("source") == "payroll":
            bucket = plans[0].get("bucket") or "pretax"
            other = roth if bucket == "pretax" else pre
            if other == 0 and bucket in ("pretax", "roth"):
                return "max", "pre" if bucket == "pretax" else "roth"
        return None
    if pre == 0 and roth == 0:
        return "0", "pre"
    for value in _RATES[1:-1]:
        if pre == float(value) and roth == 0:
            return value, "pre"
        if roth == float(value) and pre == 0:
            return value, "roth"
    return None


def _ira_state(person: dict) -> str | None:
    """``trad`` / ``roth`` when the person's only IRA contribution plan funds that kind to the limit."""
    accounts = {a.get("id"): a for a in person.get("accounts") or [] if a.get("id") is not None}
    funded = [
        (accounts[plan["account"]].get("kind"), plan)
        for plan in person.get("contribution_plans") or []
        if plan.get("account") in accounts and accounts[plan["account"]].get("kind") in ("traditional_ira", "roth_ira")
    ]
    if len(funded) == 1 and funded[0][1].get("max_out"):
        return "trad" if funded[0][0] == "traditional_ira" else "roth"
    return None


def _has_ira_plans(person: dict) -> bool:
    accounts = {a.get("id"): a for a in person.get("accounts") or [] if a.get("id") is not None}
    return any(
        accounts.get(plan.get("account"), {}).get("kind") in ("traditional_ira", "roth_ira")
        for plan in person.get("contribution_plans") or []
    )


def _candidates_k401(data: dict, family: Family) -> list[Step]:
    out = []
    for p in people(data):
        if not (is_us_person(data, p) and is_working(p)):
            continue
        job_ids = {j.get("id") for j in p.get("jobs") or [] if j.get("id") is not None}
        for index, account in items(p, "accounts", ("401k",)):
            if account.get("job") not in job_ids:
                continue
            ref = item_ref(p, "accounts", index)
            if ref is None:
                continue
            state = _k401_state(p, account)
            out += [Step("k401", ref, params, _now()) for params in family.grid() if params != state]
    return out


def _candidates_ira(data: dict, family: Family) -> list[Step]:
    out = []
    for p in people(data):
        if not (is_us_person(data, p) and is_working(p)):
            continue
        state = _ira_state(p)
        stoppable = _has_ira_plans(p)
        out += [
            Step("ira", p["id"], (kind,), _now())
            for (kind,) in family.grid()
            if kind != state and (kind != "off" or stoppable)
        ]
    return out


def _candidates_hsa(data: dict, family: Family) -> list[Step]:
    """``max`` for an HSA without contribution plans; ``0`` (where the grid has it) for one with plans."""
    out = []
    stop = ("0",) in family.grid()
    for p in people(data):
        if not (is_us_person(data, p) and is_working(p) and float(p["age"]) < HSA_LAST_AGE):
            continue
        for index, account in items(p, "accounts", ("hsa",)):
            ref = item_ref(p, "accounts", index)
            if ref is None:
                continue
            if not contribution_plans_for(p, account):
                out.append(Step("hsa", ref, ("max",), _now()))
            elif stop:
                out.append(Step("hsa", ref, ("0",), _now()))
    return out


def brokerage_plan_state(person: dict) -> str | None:
    """The ``save`` value in force for the person: ``0`` without a contribution plan into their first brokerage
    account (or without one), the plan's percent when it is one plain ``pay_pct`` plan on the grid, else None."""
    brokerages = items(person, "accounts", ("brokerage",))
    if not brokerages:
        return "0"
    plans = contribution_plans_for(person, brokerages[0][1])
    if not plans:
        return "0"
    if len(plans) == 1 and plain_pay_plan(plans[0]):
        for (value,) in EXTENDED_FAMILIES["save"].grid():
            if float(plans[0]["pay_pct"]) == float(value):
                return value
    return None


def plain_pay_plan(plan: dict) -> bool:
    """A plan of a percent of pay in every month, with no start or end (what a ``change_contribution`` event changes
    in place)."""
    months = plan.get("months", 12)
    return (
        plan.get("pay_pct") is not None
        and plan.get("start") is None
        and plan.get("end") is None
        and plan.get("until_age") is None
        and months in (12, list(range(1, 13)))
    )


def has_own_bank(person: dict) -> bool:
    """Whether the person holds a bank account that is not a reserve."""
    return any(not a.get("reserve") for _, a in items(person, "accounts", ("bank",)))


def _candidates_save(data: dict, family: Family) -> list[Step]:
    """Each percent but the one in force, for a working person with a W-2 job and a bank account of their own."""
    out = []
    for p in people(data):
        if not (p.get("jobs") and is_working(p) and has_own_bank(p)):
            continue
        state = brokerage_plan_state(p)
        out += [Step("save", p["id"], (pct,), _now()) for (pct,) in family.grid() if pct != state]
    return out


def _candidates_sweep(data: dict, family: Family) -> list[Step]:
    out = []
    for p in people(data):
        banks = [a for _, a in items(p, "accounts", ("bank",)) if not a.get("reserve")]
        if not banks or household_spending(data) <= 0:
            continue
        policy = p.get("savings_policy")
        for (floor,) in family.grid():
            if floor == "off":
                if policy is not None:
                    out.append(Step("sweep", p["id"], (floor,), _now()))
                continue
            if policy is not None and float(policy.get("cash_floor", -1)) == months_of_spending(data, int(floor)):
                target = find_item(data, str(policy.get("sweep_to")), "accounts")
                if target is not None and target.get(data).get("kind") == "brokerage":
                    continue
            out.append(Step("sweep", p["id"], (floor,), _now()))
    return out


def _candidates_alloc(data: dict, family: Family) -> list[Step]:
    out = []
    for p in people(data):
        accounts = allocation_accounts(p)
        if not accounts:
            continue
        current = {current_equity_pct(a) for _, a in accounts}
        for (equity,) in family.grid():
            if current != {float(equity)}:
                out.append(Step("alloc", p["id"], (equity,), _now()))
    return out


def loan_targets(data: dict) -> list[tuple[str, ItemRef]]:
    """Every loan an ``extra`` step can target: mortgaged homes and car and student loans."""
    out = []
    for pi, p in enumerate(people(data)):
        for index, _home in mortgage_homes(p):
            ref = item_ref(p, "housing", index)
            if ref is not None:
                out.append((ref, ItemRef(pi, "housing", index)))
        for index, _loan in items(p, "debts", LOAN_KINDS):
            ref = item_ref(p, "debts", index)
            if ref is not None:
                out.append((ref, ItemRef(pi, "debts", index)))
    return out


def loan_of(data: dict, ref: ItemRef) -> dict:
    """The loan record a loan target names (a home's ``mortgage``, or the debt itself)."""
    item = ref.get(data)
    return item["mortgage"] if ref.collection == "housing" else item


def _candidates_extra(data: dict, family: Family) -> list[Step]:
    out = []
    for ref, where in loan_targets(data):
        loan = loan_of(data, where)
        if loan.get("balance") is not None and float(loan["balance"]) <= 0:
            continue
        current = float(loan.get("extra_principal_monthly") or 0.0)
        for (value,) in family.grid():
            if value == "all":
                if payoff_amount(data, where) is not None:
                    out.append(Step("extra", ref, (value,), _now()))
            elif float(value) != current:
                out.append(Step("extra", ref, (value,), _now()))
    return out


def payoff_amount(data: dict, where: ItemRef) -> float | None:
    """The extra principal an ``extra:<loan>:all`` step sets: the larger of the loan's ``balance`` and
    ``original_amount`` as the spec gives them, which is at least the principal owed at the start (the engine caps a
    payment at the principal, so the first month's payment pays the loan off). None for a loan with neither, or a
    student loan in deferment at the start (it makes no payment to pay it off with)."""
    loan = loan_of(data, where)
    if loan.get("kind") == "student" and (
        loan.get("in_deferment")
        or (loan.get("deferment_until") is not None and int(loan["deferment_until"]) >= start_year(data))
    ):
        return None
    amounts = [float(loan[k]) for k in ("balance", "original_amount") if loan.get(k) is not None]
    if not amounts or max(amounts) <= 0:
        return None
    return max(amounts)


def card_targets(data: dict) -> list[tuple[str, ItemRef]]:
    """Every credit card a ``card`` step can target, with where it lives."""
    out = []
    for pi, p in enumerate(people(data)):
        for index, _card in items(p, "debts", ("credit_card",)):
            ref = item_ref(p, "debts", index)
            if ref is not None:
                out.append((ref, ItemRef(pi, "debts", index)))
    return out


#: ``card`` parameter -> the card's ``payment_strategy`` in the spec.
CARD_STRATEGIES: dict[str, str] = {"min": "minimum", "fixed": "fixed", "full": "full_balance"}


def _candidates_card(data: dict, family: Family) -> list[Step]:
    """Each strategy but the one in force (``fixed`` only for a card with a fixed payment), for a card that carries
    a balance or has spending charged to it."""
    out = []
    for ref, where in card_targets(data):
        card = where.get(data)
        if float(card.get("balance") or 0) <= 0 and float(card.get("spending_charged_pct") or 0) <= 0:
            continue
        current = card.get("payment_strategy") or "minimum"
        for (value,) in family.grid():
            if CARD_STRATEGIES[value] == current:
                continue
            if value == "fixed" and float(card.get("payment_monthly") or 0) <= 0:
                continue
            out.append(Step("card", ref, (value,), _now()))
    return out


def _candidates_prepay(data: dict, family: Family) -> list[Step]:
    out = []
    for ref, where in loan_targets(data):
        if where.collection == "housing" and household_spending(data) > 0:
            out += [Step("prepay", ref, params, _now()) for params in family.grid()]
    return out


def _candidates_retire(data: dict, family: Family) -> list[Step]:
    out = []
    for p in people(data):
        if not is_working(p):
            continue
        age, planned = float(p["age"]), float(p["retirement_age"])
        if age >= RETIRE_AGES[0]:
            out.append(Step("retire", p["id"], (), _now()))
        out += [Step("retire", p["id"], (), Timing("age", a)) for a in RETIRE_AGES if a > age and a != planned]
    return out


def _candidates_claim(data: dict, family: Family) -> list[Step]:
    out = []
    for p in people(data):
        if not is_us_person(data, p):
            continue
        claim = effective_claim_age(data, p)
        age = float(p["age"])
        if claim is None or claim <= age:  # no Social Security, or already claiming
            continue
        if CLAIM_MIN_AGE <= age:
            out.append(Step("claim", p["id"], (), _now()))
        out += [
            Step("claim", p["id"], (), Timing("age", a)) for a in CLAIM_AGES if a > age and float(a) != float(claim)
        ]
    return out


def roth_window(data: dict, person: dict, step: Step) -> list[int]:
    """The calendar years a ``roth`` step converts in (clipped to the run)."""
    bracket, years = step.params
    del bracket
    first = first_year_of(data, person, step.timing)
    if years == "rmd":
        last = year_at_age(data, person, rmd_age(data, person)) - 1
    else:
        last = first + int(years) - 1
    return list(range(max(first, start_year(data)), min(last, end_year(data)) + 1))


def first_year_of(data: dict, person: dict, timing: Timing) -> int:
    """The calendar year a ``now`` / ``age`` / ``year`` timing falls in for ``person``."""
    if timing.kind == "now":
        return start_year(data)
    if timing.kind == "age":
        return year_at_age(data, person, int(timing.value))
    if timing.kind == "year":
        return int(timing.value)
    raise ConditionalStepUnsupported(f"a conditional timing ({timing.token()}) has no calendar year")


def _candidates_roth(data: dict, family: Family) -> list[Step]:
    out = []
    for p in people(data):
        if not is_us_person(data, p) or not pretax_sources(p, data):
            continue
        standing, _ = us_block(p, "roth_conversion")
        planned = float(p["retirement_age"])
        timing = (
            Timing("age", int(-(-planned // 1)))
            if is_working(p) and standing is None and year_at_age(data, p, int(-(-planned // 1))) <= end_year(data)
            else _now()
        )
        for bracket in family.params[0][1]:
            for years in ROTH_CANDIDATE_YEARS:
                step = Step("roth", p["id"], (bracket, years), timing)
                if roth_window(data, p, step):
                    out.append(step)
    return out


def _candidates_order(data: dict, family: Family) -> list[Step]:
    current = normalized_order(data.get("withdrawal_order"))
    return [Step("order", HOUSEHOLD, (name,), _now()) for name, order in WITHDRAWAL_ORDERS.items() if order != current]


def _candidates_spend(data: dict, family: Family) -> list[Step]:
    if not any(float((p.get("spending") or {}).get("amount_annual") or 0) > 0 for p in people(data)):
        return []
    return [Step("spend", HOUSEHOLD, (pct,), _now()) for pct in SPEND_CANDIDATE_PCTS]


_CANDIDATES = {
    "k401": _candidates_k401,
    "ira": _candidates_ira,
    "hsa": _candidates_hsa,
    "save": _candidates_save,
    "sweep": _candidates_sweep,
    "alloc": _candidates_alloc,
    "extra": _candidates_extra,
    "card": _candidates_card,
    "prepay": _candidates_prepay,
    "retire": _candidates_retire,
    "claim": _candidates_claim,
    "roth": _candidates_roth,
    "order": _candidates_order,
    "spend": _candidates_spend,
}

#: Per-target bounds of :func:`applicable_steps` (see its docstring), per vocabulary.
CANDIDATE_BOUNDS = {
    "per_person": 2 + 4 + 4 + 7 + 5 + 6,  # ira, sweep, alloc, retire, claim, roth
    "per_401k": 9,
    "per_hsa": 1,
    "per_loan": 4,
    "per_mortgage": 4 + 2,
    "per_card": 0,
    "household": 4 + 4,  # order, spend
}
EXTENDED_CANDIDATE_BOUNDS = {
    **CANDIDATE_BOUNDS,
    "per_person": 3 + 4 + 4 + 4 + 7 + 5 + 6,  # ira, save, sweep, alloc, retire, claim, roth
    "per_loan": 6,
    "per_mortgage": 6 + 2,
    "per_card": 2,
}
_BOUNDS = {"base": CANDIDATE_BOUNDS, "extended": EXTENDED_CANDIDATE_BOUNDS}


def candidate_bound(spec: Any, vocabulary: str = BASE_VOCABULARY) -> int:
    """The most candidates :func:`applicable_steps` can return for this household's shape in ``vocabulary``."""
    vocabulary_families(vocabulary)
    bounds = _BOUNDS[vocabulary]
    data = spec_data(spec)
    bound = bounds["household"]
    for p in people(data):
        bound += bounds["per_person"]
        bound += bounds["per_401k"] * len(items(p, "accounts", ("401k",)))
        bound += bounds["per_hsa"] * len(items(p, "accounts", ("hsa",)))
        bound += bounds["per_mortgage"] * len(mortgage_homes(p))
        bound += bounds["per_loan"] * len(items(p, "debts", LOAN_KINDS))
        bound += bounds["per_card"] * len(items(p, "debts", ("credit_card",)))
    return bound


def applicable_steps(
    spec: Any, families: "Iterable[str] | None" = None, *, vocabulary: str = BASE_VOCABULARY
) -> list[Step]:
    """The one-step candidates for a household, in family order (the vocabulary's: :data:`FAMILIES` for
    ``base``) then target order.

    Every family is crossed with the targets it can change in this household, its parameter grid and its
    candidate timings, leaving out steps that restate what the spec already does (a deferral already at that
    rate, a claim at the age already planned) and steps that cannot apply (a contribution for someone with no
    job or past the retirement age, a claim for someone already claiming, a loan step without the loan).

    Candidate timings: ``now`` for every family except ``retire`` (each age in :data:`RETIRE_AGES` still
    ahead, and ``now`` from 55), ``claim`` (each age in :data:`CLAIM_AGES` still ahead, and ``now`` from 62)
    and ``roth`` (at the planned retirement age for someone still working, else ``now``; windows of 5 years
    and until required distributions). ``year`` timings and the 10-year conversion window are in the
    vocabulary (``Plan.parse``, ``compile_plan``) but not candidates: ages carry across households, calendar
    years do not.

    ``spend`` candidates change living spending by -10, -5, 5 or 10 percent (:data:`SPEND_CANDIDATE_PCTS`).
    ``families`` limits the list to those families (the search passes :func:`efficiency_families`).

    ``vocabulary`` (a key of :data:`VOCABULARIES`, default ``base``) chooses the families and grids. The extended
    vocabulary adds ``ira:<person>:off`` for someone with an IRA contribution plan, ``hsa:<hsa>:0`` for an HSA with
    contribution plans (``max`` stays for one without), ``extra`` at ``0`` (when extra principal is paid) and
    ``all`` (a payoff, for a loan with a balance not in deferment), ``save`` at each percent but the one in force
    for a working person with a W-2 job and a bank account of their own, and ``card`` at each strategy but the one in
    force for a card with a balance or charged spending (``fixed`` only with a fixed payment).

    The list is bounded by the household's shape (:func:`candidate_bound`): in the base vocabulary at most 28 steps
    per person, 9 per 401(k), 1 per HSA, 6 per mortgage, 4 per car or student loan and 8 for the household, so a
    two-earner couple with a 401(k) each, a mortgage and a car loan has at most 94 (the shipped
    ``married_homeowners`` has 75); the extended vocabulary allows 33 per person, 8 per mortgage, 6 per loan and 2
    per credit card. The bound keeps a paired search over every one-step change affordable: at 20-30 trials a
    candidate and 0.1-0.3 core-seconds a trial, a few hundred core-seconds per household.
    """
    registry = vocabulary_families(vocabulary)
    data = spec_data(spec)
    wanted = list(registry) if families is None else list(families)
    for name in wanted:
        if name not in registry:
            raise KeyError(f"unknown step family {name!r} in the {vocabulary} vocabulary")
    out: list[Step] = []
    for name, family in registry.items():
        if name in wanted:
            out.extend(_CANDIDATES[name](data, family))
    return out


# --------------------------------------------------------------------------------------------------
# Remedies and headroom
# --------------------------------------------------------------------------------------------------

#: Spending cuts (percent) a remedy tries, least severe first.
REMEDY_SPEND_CUTS = (5, 10, 15, 20, 25)
#: Years past the planned retirement a remedy keeps a person working, least severe first.
REMEDY_WORK_YEARS = (1, 2, 3, 4, 5)
#: Spending increases (percent) headroom tries, smallest first.
HEADROOM_SPEND_PCTS = (5, 10, 20, 30, 50, 75, 100)
#: Years before the planned retirement headroom tries for each working adult, fewest first.
HEADROOM_RETIRE_YEARS = (1, 2, 3, 5)


def planned_retirement_age(data: dict, person: dict) -> float:
    """The age the person stops working in the spec as written: ``retirement_age``, or the age of an earlier
    ``retire`` event of theirs (one dated by year or age)."""
    planned = float(person["retirement_age"])
    for event in data.get("events") or []:
        if event.get("person") == person.get("id") and event.get("action") == "retire":
            age = _at_age_of(data, person, event.get("at"))
            if age is not None:
                planned = min(planned, age)
    return planned


@dataclass(frozen=True)
class Lever:
    """One way to change spending or working years, as a ladder of levels.

    Attributes:
        name: ``spending`` or ``retirement``.
        target: ``hh`` for spending, else the person id (``+``-joined ids when several people move together).
        unit: ``pct`` (a change to living spending, percent) or ``years`` (a move of the retirement).
        levels: ``(value, steps)`` per level in the order they are tried (least severe first): ``value`` in
            ``unit`` (spending: the change, negative for a cut; retirement: years later, negative for earlier)
            and the steps that make the change.
        planned_age: The person's planned retirement age (retirement levers of one person), else None.
    """

    name: str
    target: str
    unit: str
    levels: tuple[tuple[float, tuple[Step, ...]], ...]
    planned_age: float | None = None


def _spend_step(pct: int) -> Step:
    return Step("spend", HOUSEHOLD, (str(int(pct)),), _now())


def _has_spending(data: dict) -> bool:
    return any(float((p.get("spending") or {}).get("amount_annual") or 0) > 0 for p in people(data))


def _workers(data: dict) -> list[dict]:
    """People who work at the start and plan to stop within the run."""
    return [p for p in people(data) if is_working(p) and planned_retirement_age(data, p) > float(p["age"])]


def _retire_at(data: dict, person: dict, age: int) -> Step | None:
    """A ``retire`` step at the whole ``age``; None when the age is not ahead of the person's or falls after the
    run's end."""
    if age <= float(person["age"]) or year_at_age(data, person, age) > end_year(data):
        return None
    return Step("retire", person["id"], (), Timing("age", int(age)))


def _later(data: dict, person: dict, years: int) -> Step | None:
    planned = planned_retirement_age(data, person)
    return _retire_at(data, person, math.ceil(planned) + years)


def remedy_steps(spec: Any) -> list[Lever]:
    """The remedies for a household that is not on track, one :class:`Lever` per single change, levels least
    severe first: spending cut by each of :data:`REMEDY_SPEND_CUTS` percent (when anyone has living spending);
    each working adult retiring each of :data:`REMEDY_WORK_YEARS` years after their planned retirement (rounded up
    to a whole age; a level past the run's end is left out); and, with two or more working adults, all of them
    working that much longer together."""
    data = spec_data(spec)
    out: list[Lever] = []
    if _has_spending(data):
        out.append(Lever("spending", HOUSEHOLD, "pct", tuple((-c, (_spend_step(-c),)) for c in REMEDY_SPEND_CUTS)))
    workers = _workers(data)
    for person in workers:
        levels = []
        for years in REMEDY_WORK_YEARS:
            step = _later(data, person, years)
            if step is not None:
                levels.append((float(years), (step,)))
        if levels:
            out.append(Lever("retirement", person["id"], "years", tuple(levels), planned_retirement_age(data, person)))
    if len(workers) > 1:
        levels = []
        for years in REMEDY_WORK_YEARS:
            steps = tuple(_later(data, p, years) for p in workers)
            if all(s is not None for s in steps):
                levels.append((float(years), steps))
        if levels:
            target = "+".join(p["id"] for p in workers)
            out.append(Lever("retirement", target, "years", tuple(levels)))
    return out


def combined_remedy(spec: Any) -> Lever | None:
    """The combination tried when no single remedy suffices: the ``i``-th spending cut together with every working
    adult working the ``i``-th number of years longer, least severe first (None without both levers)."""
    data = spec_data(spec)
    workers = _workers(data)
    if not workers or not _has_spending(data):
        return None
    levels = []
    for cut, years in zip(REMEDY_SPEND_CUTS, REMEDY_WORK_YEARS):
        later = tuple(_later(data, p, years) for p in workers)
        if all(s is not None for s in later):
            levels.append((float(-cut), (_spend_step(-cut), *later)))
    if not levels:
        return None
    return Lever("combined", "+".join(["hh", *(p["id"] for p in workers)]), "pct", tuple(levels))


def headroom_steps(spec: Any) -> list[Lever]:
    """The headroom ladders for a household that is on track, smallest change first: living spending raised by
    each of :data:`HEADROOM_SPEND_PCTS` percent (when anyone has living spending), and, separately for each
    working adult, retiring each of :data:`HEADROOM_RETIRE_YEARS` years before the planned retirement (rounded
    down to a whole age). A retirement ladder ends with retiring now when its next level would be at or below
    the person's current age; that level's value is the years from now to the planned retirement."""
    data = spec_data(spec)
    out: list[Lever] = []
    if _has_spending(data):
        out.append(
            Lever("spending", HOUSEHOLD, "pct", tuple((float(p), (_spend_step(p),)) for p in HEADROOM_SPEND_PCTS))
        )
    for person in _workers(data):
        planned = planned_retirement_age(data, person)
        age = float(person["age"])
        levels: list[tuple[float, tuple[Step, ...]]] = []
        for years in HEADROOM_RETIRE_YEARS:
            target = math.floor(planned) - years
            if target <= age:
                levels.append((-round(planned - age, 2), (Step("retire", person["id"], (), _now()),)))
                break
            levels.append((-float(planned - target), (Step("retire", person["id"], (), Timing("age", int(target))),)))
        if levels:
            out.append(Lever("retirement", person["id"], "years", tuple(levels), planned))
    return out
