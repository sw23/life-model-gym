# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The objective: utilities computed from stored trial records under named preference profiles.

:func:`utility` scores one :class:`~life_model_gym.reward.trials.TrialRecord` under a :class:`PreferenceProfile`, relative to
the household's :class:`Reference`. It reads only the record and the reference, so every profile is scored from
the same stored trials with no new simulation, and a plan's paired gain under a profile is the mean per-trial
difference of utilities.

**The reference.** Money enters only as a ratio to the household's own reference consumption, measured once on
the unchanged household (``Plan.EMPTY``) and therefore the same for every plan of the household
(:func:`reference_from_records`):

* ``R`` (:attr:`Reference.consumption`), the median over the unchanged household's trials of its real consumption
  in its first full simulated year (the start year when the run starts in January, else the next one). Consumption
  here and everywhere in the objective is :func:`consumption_of` the record: its *living spending*
  (``TrialRecord.living``: spending and housing outflows in start-year money, less debt interest and mortgage
  insurance), with an owner's housing counted as the rental value of the home, :data:`RENT_YIELD_PCT` of its value a
  year, in place of the owner costs (``TrialRecord.owner_costs``: property tax, home insurance, upkeep, HOA dues and
  the costs of buying or selling a home, which produce or trade that housing rather than add to it). Mortgage
  interest and principal stay out: the financing of the home shows in wealth. So owning a home and
  renting it at that rent consume the same, a smaller home is less housing consumed and more wealth kept, and a
  renter's consumption is its living spending. A record made before the split falls back to its ``consumption``, one
  made before the owner costs to its ``living``. It is the money scale of the shortfall and terminal-wealth terms,
  so one unit is a year of the household's reference consumption under this same convention.
* The reference path (:attr:`Reference.path`), the median over those trials of each year's consumption (at a
  full-year rate), so ``path[0]`` is close to ``R``. A household's consumption changes over its life (children
  leave, the mortgage ends, spending drops in retirement); measuring each year against the household's own
  expected consumption in that year, rather than against its first year, keeps the long, lower-spending years
  of retirement from counting as losses, which would make the utility mostly a count of years lived.

Because every money amount is divided by the reference, scaling every amount in a record and the reference by
one factor leaves the utility unchanged.

**One utility unit is about one year of reference consumption.** Each term is built so that its slope at the
reference point is its weight: consuming a little more in one year, leaving a little more to heirs at a zero
estate, or one more year of retirement are each worth about their weight in years of the reference.

The utility of a trial is the sum of four terms:

``consumption``
    ``sum_t d(t) f(t) u(x(t))``: each simulated year ``t`` at its consumption ratio ``x(t) = c(t) / (f(t) p(t))``,
    where ``p(t)`` is the reference path's value for the year, ``f(t)`` the share of the year simulated (a
    partial first year; the year the last member died, up to that month), ``u`` the relative CRRA utility
    ``u(x) = (x**(1-g) - 1) / (1 - g)`` (``log x`` at ``g = 1``) with ``g = risk_aversion``, and
    ``d(t) = (1 - discount_pct/100) ** (t - start)``. ``u(1) = 0``: a year at the reference contributes
    nothing, so living longer at the household's expected consumption is neither a gain nor a loss. ``x`` is
    floored at ``consumption_floor``, so a year with no consumption is finite (years far below the path are
    mostly months in a care facility, whose cost an insurer or Medicaid pays and the record does not see). More
    consumption is better and the term is concave in each year's consumption. Consumption is
    :func:`consumption_of` the record: interest on a mortgage is a cost of the loan, not something the household
    lives on, so paying a mortgage down early leaves the term unchanged and its benefit shows in terminal wealth;
    an owned home's housing is its rental value.
``shortfall``
    ``-(shortfall_year_penalty * n + shortfall_size_penalty * log(1 + S / R))``: ``n`` is the number of years
    with a shortfall (bills carried as new debt, the engine's test) and ``S`` their real total. It replaces a
    fixed bankruptcy threshold and is monotone in both the number of shortfall years and their size relative to
    the reference; the size enters through a logarithm because unpaid bills compound and are carried again
    each year, so ``S`` can reach thousands of years of consumption in a household that never recovers.
``bequest``
    ``bequest_weight * d(T) * v(1 + W)`` with ``v(y) = (y**(1-b) - 1) / (1 - b)`` (``log y`` at ``b = 1``),
    ``b = bequest_curvature`` and ``W`` the terminal net worth after an heir's tax on tax-deferred money in years
    of ``R``, at the last year ``T``. ``v(1) = 0`` and ``v`` is increasing and concave. A zero or negative ``W``
    contributes zero: debt left at death is never rewarded and never produces a NaN, and the shortfall term is
    what penalizes the bills that built the debt.
``leisure``
    ``leisure_value * sum`` over every person of the years they are alive, no longer working (from the record's
    ``work_stops``) and younger than ``leisure_until_age``, discounted like the consumption term, and of the time off
    before that (the record's ``time_off``): the years between retiring and going back to work in full, and part-time
    years by the share of full time they free. It is a
    **stated preference, not a fact**: the value a profile places on a year of not working while young enough to
    use it. Without it, working longer (more saving, fewer withdrawals) always looks better; a profile may set
    it to zero. The age limit keeps the term about when work stops rather than how long anyone lives.

**The efficiency utility.** Efficiency steps (:data:`life_model_gym.actions.steps.EFFICIENCY_FAMILIES`) hold living spending
and working years fixed: the household spends what it spends (a bill it cannot pay is still counted, on credit)
and stops work when it planned to. Two such plans differ only in shortfalls, in terminal wealth and in when and
how much tax is paid, and the last shows up in the first two: a tax dollar paid is a dollar less of savings
(compounded to the end), a tax deferred past death is charged at the heir's rate, and a tax bill the household
cannot cover is a shortfall. :func:`efficiency_utility` is therefore the ``shortfall`` term and a *wealth* term
alone. The ``consumption`` and ``leisure`` terms of two efficiency plans can differ only by accounting (what the
record counts as spent, the month a paycheck lands), so leaving them out means a step cannot win by shifting what
is counted as consumption.

The wealth term values terminal wealth against the household's own wealth: ``bequest_weight * d(T) *
u(max(W / M, f))``, with ``u`` the CRRA function of the consumption term at curvature ``wealth_risk_aversion``
(by default the profile's ``risk_aversion``), ``W`` the terminal net worth after an heir's tax, ``M`` the
household's reference wealth (:attr:`Reference.wealth`: the median of ``W`` over the trials of the household as
written, measured once with ``R`` before any candidate is scored, and at least one year of ``R``) and ``f`` =
:data:`WEALTH_FLOOR`. With spending and working years fixed, wealth left unspent is the household's remaining
spending capacity, so it carries the risk attitude the profile applies to spending, not the estate preference
(``bequest_curvature`` keeps its meaning in :func:`utility`). Measured against ``M``, a given percentage change
in terminal wealth weighs the same against the shortfall term in every household: ``u(1) = 0`` at the median,
the slope there is ``bequest_weight``, so 10% more terminal wealth is worth about ``0.1 * bequest_weight``,
against ``shortfall_year_penalty`` for one year short. Because ``u`` is CRRA in ``W / M``, dividing by ``M``
does not change how the term ranks two wealth distributions of a household (above the floor). A zero or negative
estate, or one below ``f`` times the median, counts as ``f`` times the median (``u(f)``: finite, never a reward
for debt); above, the term is increasing and concave, and bounded above by ``bequest_weight / (g - 1)`` for a
curvature ``g`` above 1. It is scale-free like every term and deterministic (``M`` is rounded to cents). The
curvature is what makes the allocation the search recommends depend on risk: at curvature 1 (log) it is close
to growth-optimal, so an equity premium makes all-equity win almost everywhere. Allocation advice therefore
follows from the economy's assumed returns and volatility and from the profile's risk aversion; no search can
find a "right" allocation apart from them.

**Status.** Every profile also states how often running short is acceptable: ``shortfall_tolerance``, the largest
share of trials with any shortfall year that still counts as on track, and ``failing_share``, the share from which
the household is failing (see :mod:`life_model_gym.oracle.search`, "Status").

All functions are pure, deterministic and return Python floats. Ratios are formed from the record's rounded
values, so the same record and reference always give the same float.
"""

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

from .trials import TrialRecord

__all__ = [
    "DEFAULT_PROFILE",
    "PROFILES",
    "RENT_YIELD_PCT",
    "WEALTH_FLOOR",
    "PreferenceProfile",
    "Reference",
    "consumed",
    "consumption_of",
    "efficiency_utility",
    "get_profile",
    "reference_from_records",
    "utilities",
    "utility",
    "utility_parts",
    "wealth_term",
    "work_months",
    "work_years",
]


@dataclass(frozen=True)
class PreferenceProfile:
    """A named set of preferences (see the module docstring for each term).

    Attributes:
        name: The profile's name.
        description: What the profile prefers, in plain words.
        risk_aversion: Curvature ``g`` of the yearly consumption utility (0 linear, 1 log, higher dislikes
            low-consumption years more than it likes high ones).
        consumption_floor: Smallest consumption ratio the yearly utility sees (keeps a year of no consumption
            finite).
        discount_pct: Time preference: each later year counts this many percent less than the one before.
        shortfall_year_penalty: Utility lost per year with a shortfall, in years of reference consumption.
        shortfall_size_penalty: Utility lost per year of reference consumption carried as shortfall debt.
        bequest_weight: Weight of the terminal-wealth term (its slope at a zero estate).
        bequest_curvature: Curvature ``b`` of the terminal-wealth term (1 log; lower values value large estates
            more, higher values less).
        leisure_value: Value of each year a living person is not working, in years of reference consumption.
        leisure_until_age: The age from which a year not working is no longer counted.
        wealth_risk_aversion: Curvature of the wealth term of :func:`efficiency_utility` (None: ``risk_aversion``).
        shortfall_tolerance: The largest share of trials with a shortfall that still counts as on track.
        failing_share: The share of trials with a shortfall from which the household is failing (above
            ``shortfall_tolerance``).
    """

    name: str
    description: str
    risk_aversion: float = 2.0
    consumption_floor: float = 0.25
    discount_pct: float = 0.0
    shortfall_year_penalty: float = 1.0
    shortfall_size_penalty: float = 0.5
    bequest_weight: float = 1.0
    bequest_curvature: float = 1.0
    leisure_value: float = 0.0
    leisure_until_age: float = 75.0
    shortfall_tolerance: float = 0.10
    failing_share: float = 0.40
    wealth_risk_aversion: float | None = None

    def __post_init__(self):
        if not self.name:
            raise ValueError("a profile needs a name")
        if self.wealth_risk_aversion is None:
            object.__setattr__(self, "wealth_risk_aversion", self.risk_aversion)
        for f in fields(self):
            if f.name in ("name", "description"):
                continue
            value = getattr(self, f.name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{f.name} must be a finite number, got {value!r}")
            if value < 0:
                raise ValueError(f"{f.name} must not be negative, got {value!r}")
            object.__setattr__(self, f.name, float(value))
        if not 0 < self.consumption_floor <= 1:
            raise ValueError("consumption_floor must be in (0, 1]")
        if self.discount_pct >= 100:
            raise ValueError("discount_pct must be below 100")
        if not 0 < self.shortfall_tolerance < self.failing_share <= 1:
            raise ValueError("need 0 < shortfall_tolerance < failing_share <= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreferenceProfile":
        return cls(**dict(data))


#: The named presets. Their parameters are design choices recorded with every result, not estimates of anyone's
#: preferences.
PROFILES: dict[str, PreferenceProfile] = {
    p.name: p
    for p in (
        PreferenceProfile(
            name="security_first",
            description=(
                "Never run short. Strongly dislikes years of low consumption and any year the bills go on "
                "credit, keeps a reserve (values money left at death) and values time not working little."
            ),
            risk_aversion=3.0,
            shortfall_year_penalty=8.0,
            shortfall_size_penalty=2.0,
            bequest_weight=2.0,
            bequest_curvature=1.0,
            leisure_value=0.05,
            shortfall_tolerance=0.05,
            failing_share=0.25,
        ),
        PreferenceProfile(
            name="balanced",
            description=(
                "The default. Avoids shortfalls, prefers steady consumption, values an estate with diminishing "
                "returns and gives some value to years of retirement."
            ),
            risk_aversion=2.0,
            shortfall_year_penalty=3.0,
            shortfall_size_penalty=1.0,
            bequest_weight=1.0,
            bequest_curvature=1.0,
            leisure_value=0.1,
            shortfall_tolerance=0.10,
            failing_share=0.40,
        ),
        PreferenceProfile(
            name="spend_more",
            description=(
                "Enjoy the money while alive. Values higher consumption and years not working, cares little "
                "about what is left at death, and still dislikes running short."
            ),
            risk_aversion=1.5,
            discount_pct=1.0,
            shortfall_year_penalty=2.0,
            shortfall_size_penalty=0.5,
            bequest_weight=0.25,
            bequest_curvature=1.0,
            leisure_value=0.2,
            shortfall_tolerance=0.15,
            failing_share=0.50,
        ),
        PreferenceProfile(
            name="legacy",
            description=(
                "Leave as much as possible to heirs. Weighs the after-tax estate heavily and with less "
                "diminishing value, avoids shortfalls, and values years not working little."
            ),
            risk_aversion=2.0,
            shortfall_year_penalty=3.0,
            shortfall_size_penalty=1.0,
            bequest_weight=4.0,
            bequest_curvature=0.5,
            leisure_value=0.05,
            shortfall_tolerance=0.10,
            failing_share=0.40,
        ),
    )
}

#: The profile the search and its command use when none is named.
DEFAULT_PROFILE = "balanced"


def get_profile(profile: "str | PreferenceProfile") -> PreferenceProfile:
    """A profile by name (or the profile itself); a ``KeyError`` names the presets for an unknown name."""
    if isinstance(profile, PreferenceProfile):
        return profile
    if profile not in PROFILES:
        raise KeyError(f"unknown profile {profile!r}; expected one of {', '.join(PROFILES)}")
    return PROFILES[profile]


# --------------------------------------------------------------------------------------------------
# Consumption
# --------------------------------------------------------------------------------------------------

#: The rental value of an owned home, percent of its value a year (a price-to-rent ratio of 20): what an owner's
#: housing counts as in consumption (:func:`consumption_of`), and the rent the ``sell`` lever's rental pays
#: (:mod:`life_model_gym.envs.levers.builder_families` uses this one constant). A convention, not a market series: the engine
#: has no rent series.
RENT_YIELD_PCT = 5.0


def consumed(living: float, owner_costs: float, home_value: float) -> float:
    """One year's consumption from its living spending, the owner costs in it and the value of the homes owned (a
    twelfth per month owned): the living spending less the owner costs plus :data:`RENT_YIELD_PCT` of the value,
    rounded to cents."""
    return round(float(living) - float(owner_costs) + float(home_value) * RENT_YIELD_PCT / 100, 2)


def consumption_of(record: TrialRecord) -> tuple[float, ...]:
    """The record's consumption per year as the objective counts it (see the module docstring): :func:`consumed` of
    each year's living spending, owner costs and home value; a record made before those were recorded, its
    ``living`` (or, before the split, ``consumption``)."""
    living = record.living_or_total
    if not record.owner_costs or not record.home_value:
        return living
    return tuple(consumed(v, c, h) for v, c, h in zip(living, record.owner_costs, record.home_value))


# --------------------------------------------------------------------------------------------------
# The reference
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    """A household's reference consumption (start-year money a year; see the module docstring).

    Attributes:
        consumption: ``R``, the median of the unchanged household's consumption in ``year``, its first full
            simulated year.
        year: The year ``consumption`` was measured in.
        trials: How many trials of the unchanged household it was measured on.
        start_year: The first year of ``path``.
        path: The reference consumption of each year from ``start_year`` (full-year rates); a year past its end
            takes its last value. Empty: ``consumption`` in every year.
        wealth: The median terminal net worth after an heir's tax over the same trials (may be zero or negative;
            0 in a reference made before it was recorded). :meth:`wealth_scale` is what the wealth term divides by.
    """

    consumption: float
    year: int
    trials: int
    start_year: int = 0
    path: tuple[float, ...] = ()
    wealth: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "consumption", _positive(self.consumption, "reference consumption"))
        object.__setattr__(self, "path", tuple(_positive(v, "a reference path value") for v in self.path))
        if isinstance(self.wealth, bool) or not isinstance(self.wealth, (int, float)) or not math.isfinite(self.wealth):
            raise ValueError(f"reference wealth must be a finite number, got {self.wealth!r}")
        object.__setattr__(self, "wealth", float(self.wealth))

    def wealth_scale(self) -> float:
        """``M``: :attr:`wealth`, but at least one year of reference consumption."""
        return max(self.wealth, self.consumption)

    def at(self, year: int) -> float:
        """The reference consumption for ``year``."""
        if not self.path:
            return self.consumption
        return self.path[min(max(year - self.start_year, 0), len(self.path) - 1)]

    def scaled(self, factor: float) -> "Reference":
        """The reference with every amount multiplied by ``factor``."""
        return Reference(
            self.consumption * factor,
            self.year,
            self.trials,
            self.start_year,
            tuple(v * factor for v in self.path),
            self.wealth * factor,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "consumption": self.consumption,
            "year": self.year,
            "trials": self.trials,
            "start_year": self.start_year,
            "path": list(self.path),
            "wealth": self.wealth,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Reference":
        return cls(
            consumption=data["consumption"],
            year=int(data["year"]),
            trials=int(data["trials"]),
            start_year=int(data.get("start_year", 0)),
            path=tuple(data.get("path", ())),
            wealth=float(data.get("wealth", 0.0)),
        )


def _positive(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} must be a positive finite number, got {value!r}")
    return float(value)


def first_full_year(record: TrialRecord) -> int:
    """The record's first year simulated from January (its start year when the run starts in January)."""
    return record.start_year if record.start_month == 1 else record.start_year + 1


def reference_from_records(records: Iterable[TrialRecord]) -> Reference:
    """The reference from the unchanged household's trials: ``R``, the median of their consumption
    (:func:`consumption_of`) in the first full simulated year (a trial that ended before it counts its last year),
    and the path, each year's median
    full-year-rate consumption over the trials that reach the year (a year whose median is not positive takes
    ``R``), and the reference wealth, the median terminal net worth after an heir's tax. Rounded to cents.

    Raises:
        ValueError: No records, or an ``R`` that is not positive.
    """
    records = list(records)
    if not records:
        raise ValueError("the reference needs at least one trial of the unchanged household")
    year = first_full_year(records[0])
    firsts = []
    by_year: dict[int, list[float]] = {}
    for record in records:
        living = consumption_of(record)
        index = min(year - record.start_year, len(living) - 1)
        firsts.append(float(living[index]) if index >= 0 else 0.0)
        for y, value, share in zip(record.years, living, _year_fractions(record)):
            by_year.setdefault(y, []).append(float(value) / share)
    median = round(float(statistics.median(firsts)), 2)
    if not median > 0:
        raise ValueError(f"the unchanged household's reference consumption must be positive, got {median!r}")
    start = records[0].start_year
    path = []
    for y in range(start, max(by_year) + 1):
        value = round(float(statistics.median(by_year[y])), 2) if by_year.get(y) else 0.0
        path.append(value if value > 0 else median)
    wealth = round(float(statistics.median(float(r.terminal_net_worth_after_tax) for r in records)), 2)
    return Reference(
        consumption=median, year=year, trials=len(records), start_year=start, path=tuple(path), wealth=wealth
    )


def _as_reference(reference: "Reference | float") -> Reference:
    if isinstance(reference, Reference):
        return reference
    return Reference(consumption=_positive(reference, "reference consumption"), year=0, trials=0)


# --------------------------------------------------------------------------------------------------
# Utility
# --------------------------------------------------------------------------------------------------


def _crra(x: float, gamma: float) -> float:
    """``(x**(1-g) - 1) / (1 - g)``, ``log x`` at ``g = 1``: zero at 1, slope 1 at 1, increasing and concave."""
    if abs(gamma - 1.0) < 1e-12:
        return math.log(x)
    return (x ** (1.0 - gamma) - 1.0) / (1.0 - gamma)


def _month_index(record: TrialRecord, year: int, month: int) -> int:
    """Months from the run's first month to ``(year, month)``."""
    return (year - record.start_year) * 12 + (month - record.start_month)


def _discounted_months(first: int, last: int, q: float) -> float:
    """``sum(q ** (k / 12) for k in first..last) / 12``: discounted years in months ``first..last`` (inclusive)."""
    if last < first:
        return 0.0
    n = last - first + 1
    if q == 1.0:
        return n / 12.0
    step = q ** (1.0 / 12.0)
    return (step**first) * (1.0 - step**n) / (1.0 - step) / 12.0


def _year_fractions(record: TrialRecord) -> list[float]:
    """The share of each record year that was simulated (a partial first year; the last member's death month)."""
    years = list(record.years)
    shares = [1.0] * len(years)
    if years:
        shares[0] = (13 - record.start_month) / 12.0
        if not record.survived:
            last = max((month for _, year, month in record.deaths if year == record.last_year), default=12)
            first_month = record.start_month if record.last_year == record.start_year else 1
            shares[-1] = max(1, int(last) - first_month + 1) / 12.0
    return shares


def _last_month_index(record: TrialRecord, person_id: str) -> int:
    """The last month the person is alive in the run (the death month, else the run's last month)."""
    death = record.death_of(person_id)
    if death is not None:
        return _month_index(record, *death)
    return _month_index(record, record.end_year, 12)


def utility_parts(
    record: TrialRecord, profile: "PreferenceProfile | str", reference: "Reference | float"
) -> dict[str, float]:
    """The four terms of :func:`utility` (``consumption``, ``shortfall``, ``bequest``, ``leisure``) and their
    ``total``, as Python floats."""
    profile = get_profile(profile)
    reference = _as_reference(reference)
    scale = reference.consumption
    beta = 1.0 - profile.discount_pct / 100.0

    consumption = 0.0
    living = consumption_of(record)
    for offset, (year, value, share) in enumerate(zip(record.years, living, _year_fractions(record))):
        ratio = max(float(value) / (share * reference.at(year)), profile.consumption_floor)
        consumption += (beta**offset) * share * _crra(ratio, profile.risk_aversion)

    shortfall = -(
        profile.shortfall_year_penalty * len(record.shortfall_years)
        + profile.shortfall_size_penalty * math.log1p(max(float(record.shortfall_total), 0.0) / scale)
    )

    wealth = float(record.terminal_net_worth_after_tax) / scale
    bequest = 0.0
    if wealth > 0 and profile.bequest_weight:
        bequest = profile.bequest_weight * (beta ** (record.last_year - record.start_year))
        bequest *= _crra(1.0 + wealth, profile.bequest_curvature)

    leisure = 0.0
    if profile.leisure_value:
        for person_id, year, month in record.work_stops:
            if year is None:
                continue
            first = max(_month_index(record, int(year), int(month)), 0)
            last = _last_month_index(record, person_id)
            birth = record.birth_of(person_id)
            if birth is not None:
                # The month before the person reaches ``leisure_until_age``.
                limit = _month_index(record, *birth) + math.ceil(profile.leisure_until_age * 12) - 1
                last = min(last, limit)
            leisure += _discounted_months(first, last, beta)
        for person_id, year, month, months, share in record.time_off:
            first = max(_month_index(record, int(year), int(month)), 0)
            last = first + int(months) - 1
            birth = record.birth_of(person_id)
            if birth is not None:
                last = min(last, _month_index(record, *birth) + math.ceil(profile.leisure_until_age * 12) - 1)
            leisure += float(share) * _discounted_months(first, last, beta)
        leisure *= profile.leisure_value

    total = consumption + shortfall + bequest + leisure
    return {
        "consumption": float(consumption),
        "shortfall": float(shortfall),
        "bequest": float(bequest),
        "leisure": float(leisure),
        "total": float(total),
    }


def utility(record: TrialRecord, profile: "PreferenceProfile | str", reference: "Reference | float") -> float:
    """The utility of one trial under ``profile``, relative to the household's ``reference`` consumption (a
    :class:`Reference` or its consumption as a number). See the module docstring for the terms."""
    return utility_parts(record, profile, reference)["total"]


def efficiency_utility(
    record: TrialRecord, profile: "PreferenceProfile | str", reference: "Reference | float"
) -> float:
    """The utility the search ranks efficiency steps by: the ``shortfall`` term of :func:`utility_parts` and the
    wealth term, terminal wealth valued with ``wealth_risk_aversion`` (see the module docstring, "The efficiency
    utility")."""
    profile = get_profile(profile)
    reference = _as_reference(reference)
    parts = utility_parts(record, profile, reference)
    return float(parts["shortfall"] + wealth_term(record, profile, reference))


#: Share of the household's reference wealth below which terminal wealth (zero and debt included) counts as this
#: share in the wealth term.
WEALTH_FLOOR = 0.25


def wealth_term(record: TrialRecord, profile: "PreferenceProfile | str", reference: "Reference | float") -> float:
    """``bequest_weight * d(T) * u(max(W / M, WEALTH_FLOOR))`` with curvature ``wealth_risk_aversion`` and ``M`` the
    reference's :meth:`~Reference.wealth_scale` (see the module docstring, "The efficiency utility")."""
    profile = get_profile(profile)
    reference = _as_reference(reference)
    if not profile.bequest_weight:
        return 0.0
    ratio = max(float(record.terminal_net_worth_after_tax) / reference.wealth_scale(), WEALTH_FLOOR)
    beta = 1.0 - profile.discount_pct / 100.0
    value = profile.bequest_weight * (beta ** (record.last_year - record.start_year))
    return float(value * _crra(ratio, profile.wealth_risk_aversion))


def utilities(
    records: Iterable[TrialRecord],
    profile: "PreferenceProfile | str",
    reference: "Reference | float",
    *,
    efficiency: bool = False,
) -> list[float]:
    """:func:`utility` (or, with ``efficiency=True``, :func:`efficiency_utility`) of each record, in order."""
    profile = get_profile(profile)
    score = efficiency_utility if efficiency else utility
    return [score(record, profile, reference) for record in records]


def _month_of(record: Any, year: int, month: int) -> int:
    return (int(year) - record.start_year) * 12 + (int(month) - record.start_month)


def work_months(record: Any) -> dict[str, float]:
    """Months each person worked from the run's start until they stopped for good (``work_stops``), less the time off
    in between (``time_off``: a part-time month counts as its share); a person still working when they died or when the
    run ended counts every month they were alive."""
    out = {}
    for person_id, year, month in record.work_stops:
        if year is not None:
            out[person_id] = max(_month_of(record, year, month), 0)
            continue
        death = record.death_of(person_id)
        last = _month_of(record, *death) if death is not None else _month_of(record, record.end_year, 12)
        out[person_id] = last + 1
    for person_id, _, _, months, share in record.time_off:
        out[person_id] -= months * share
    return out


def work_years(record: Any, written: Any) -> float:
    """Years of work ``record`` adds over ``written`` (the same household on the same future), summed over its
    people."""
    mine, theirs = work_months(record), work_months(written)
    return sum(mine[p] - theirs.get(p, 0) for p in mine) / 12.0
