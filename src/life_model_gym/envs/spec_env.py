# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""A household as a decision environment: one episode is one simulated future of one household.

:class:`SpecEnv` is a :class:`gymnasium.Env`. ``reset`` takes a household, a trial seed (the economy and mortality path) and a
preference profile; ``step`` takes one decision per simulated year and simulates that year.

**When a decision is taken.** At the point the rule executor (:mod:`life_model_gym.actions.rules`) evaluates conditional steps:
before the first simulated month of every year (January, or the run's first month in the first year), after the
previous December's year end and before anything of the new year has happened. The observation is read there, the
action is applied there, and the year's months then run. The month loop is :func:`life_model_gym.reward.trials.simulate_trial`'s,
step for step (a test holds the two to the same :class:`~life_model_gym.reward.trials.TrialRecord`), with the trial paused at
each year start.

**Levers.** The action carries the same lever mechanics as the conditional steps, so an action's effect in a year
is exactly the effect a conditional step on that lever has in a year its condition holds: the environment runs a
:class:`~life_model_gym.actions.rules.RuleExecutor` whose rules are the grid's levels, each switched on or off by the action
instead of by a condition. The levers draw no random number and read no future year, so every action sequence meets
the same economy and the same deaths on one trial seed.

**Action space** (``MultiDiscrete``; index 0 of every slot is the household as written, so the all-zero action is
the reference policy). Two adult slots are always laid out; a single household's second adult is masked:

=================  ======================================  ==========================================================
Slot               Values (index order)                    Legal when
=================  ======================================  ==========================================================
``spend``          :data:`SPEND_LEVELS`, -25 to +100 %     always, when someone has living spending (else index 0)
``alloc:<k>``      as written, 40, 60, 80, 100 % equity    adult ``k`` has an account that follows the economy
``claim:<k>``      no, yes                                 yes: adult ``k`` is alive, 62 to 70 (``year - birth
                                                           year``), has not started benefits, and claiming now is
                                                           earlier than planned
``retire:<k>``     no, yes                                 yes: it is the January adult ``k``'s retirement is due
                                                           (planned, or delayed so far), fewer than
                                                           :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS` delays
``roth:<k>``       no, yes                                 yes: a Roth conversion of adult ``k`` is scheduled this
                                                           year (a ``convert_to_roth`` event)
=================  ======================================  ==========================================================

What each value does in the year it is chosen:

* ``spend``: every living person's base living spending is the written base times ``1 + pct/100`` (the
  ``spend`` lever of :mod:`life_model_gym.actions.rules`; as written restores the written base with what applied meanwhile).
* ``alloc:<k>``: every account of adult ``k`` that follows the economy at the start gets the equity share, the rest
  bonds; as written gives each its starting allocation back. The slot keeps acting on those accounts after the
  adult's death, as the conditional ``alloc`` step does.
* ``claim:<k>`` yes: Social Security is claimed this year at this age (the conditional ``claim`` lever).
* ``retire:<k>`` yes: the retirement moves one year later, with the planned spending change at retirement (the
  conditional ``retire`` lever). No: the retirement happens as planned and the slot is masked from then on.
* ``roth:<k>`` yes: every conversion of adult ``k`` dated this year is skipped (the conditional ``roth`` lever,
  which skips the conversions of its own step; a household as generated schedules none, so the slot matters for a
  spec compiled with a ``roth`` step). A standing ``roth_conversion`` policy is not a scheduled event and is not
  skipped.

``levers=`` restricts the environment to ``"spend"``, ``"spend_alloc"`` or ``"all"`` (the default); the action
space then holds only those slots, and every other lever stays as written. :meth:`SpecEnv.action_masks` gives one
boolean array per slot; ``info["action_mask"]`` is their concatenation. **An illegal value** (masked, or outside
the slot) is replaced by the slot's as-written value (index 0) and named in ``info["illegal_slots"]``;
``strict_actions=True`` raises ``ValueError`` instead.

**Observation.** A fixed-length ``float32`` vector (:data:`FEATURE_NAMES`, :func:`feature_names`) of what the
household can know that January: the rule executor's :class:`~life_model_gym.actions.rules.Observation` and the live model's
balances, people and economy history through last December, nothing of the year being entered or later. Money is
measured in years of the year's written living spending, so no feature carries the household's scale. Every
feature is clipped to its bounds. ``k`` is 0 or 1 (an absent adult's features are 0).

=================================  ==================================================================  ===========
Feature                            Value                                                               Range
=================================  ==================================================================  ===========
``funding``                        funding (investable / written spending, years), capped at 50, / 50  0..1
``funding_log``                    ``log1p(min(funding, 1000)) / log1p(1000)``                         0..1
``drawdown``                       household real drawdown, percent / 100                              0..1
``market_drawdown``                stock market real drawdown, percent / 100                           0..1
``market_level``                   ``ln(market level) / 3`` (the real total-return index, 1 at start)  -1..1
``spending_to_income``             written spending / base salaries of jobs not retired, capped 10,    0..1
                                   / 10 (1 without earned income)
``no_earned_income``               1 when no living member's job pays a salary                         0..1
``debt_years``                     ``log1p(loan and mortgage principal / spending) / log1p(50)``        0..1
``unpaid_bills_years``             the same for bills carried as debt (past shortfalls)                0..1
``has_mortgage``                   a living member's home has a mortgage                               0..1
``has_other_debt``                 a car, student, card or home-equity balance                         0..1
``owns_home``                      a living member owns a home                                         0..1
``share_cash``                     share of investable balances in bank accounts and fixed income      0..1
``share_taxable``                  share in brokerage accounts (and kinded money in the taxable class) 0..1
``share_tax_deferred``             share in the waterfall's ``tax_deferred`` class (pre-tax, HSA)      0..1
``share_tax_free``                 share in the ``tax_free_basis`` and ``tax_free_earnings`` classes   0..1
``last_real_equity_return``        last year's ``(1 + equity) / (1 + inflation) - 1``; 0 in year one  -1..1
``last_inflation``                 last year's inflation, percent / 100; 0 in year one                 -1..1
``first_year``                     1 at the run's first decision                                       0..1
``years_elapsed``                  ``(year - start year) / 100``                                       0..1
``years_remaining``                ``(end year - year + 1) / 100``                                     0..1
``adults_alive``                   living adults / 2                                                   0..1
``prev_spend``                     last year's spending change, percent / 100                          -1..1
``a<k>_present``                   adult ``k`` exists in the household                                 0..1
``a<k>_alive``                     adult ``k`` is alive                                                0..1
``a<k>_age``                       exact age / 100 (0 when dead)                                       0..1.2
``a<k>_working``                   a job or business of the adult pays this month                      0..1
``a<k>_retired``                   the adult's retirement has happened                                 0..1
``a<k>_has_social_security``       the adult has a Social Security record                              0..1
``a<k>_claimed``                   benefits are being paid                                             0..1
``a<k>_years_to_retirement``       planned retirement age (with delays) - age, / 40; 0 once retired    0..1
                                   or without a job
``a<k>_written_equity``            balance-weighted equity share of the adult's economy accounts at    0..1
                                   the start (as written)
``a<k>_has_alloc_accounts``        the adult has an account an ``alloc`` slot sets                     0..1
``a<k>_prev_alloc``                last year's equity choice / 100 (0: as written)                     0..1
``a<k>_retire_delays``             retirement delays chosen so far / the cap                           0..1
``a<k>_prev_roth_skip``            a conversion was skipped last year                                  0..1
``a<k>_roth_scheduled``            a conversion is scheduled this year                                 0..1
``a<k>_claim_legal``               claiming now is legal (the ``claim:<k>`` mask)                      0..1
``profile_risk_aversion``          ``risk_aversion / 10``                                              0..1
``profile_discount``               ``discount_pct / 10``                                               0..1
``profile_shortfall_year``         ``shortfall_year_penalty / 20``                                     0..1
``profile_shortfall_size``         ``shortfall_size_penalty / 10``                                     0..1
``profile_bequest_weight``         ``bequest_weight / 10``                                             0..1
``profile_bequest_curvature``      ``bequest_curvature / 5``                                           0..1
``profile_leisure_value``          ``leisure_value / 1``                                               0..1
``profile_leisure_until_age``      ``leisure_until_age / 120``                                         0..1
``profile_shortfall_tolerance``    ``shortfall_tolerance``                                             0..1
``profile_failing_share``          ``failing_share``                                                   0..1
``profile_consumption_floor``      ``consumption_floor``                                               0..1
``profile_wealth_risk_aversion``   ``wealth_risk_aversion / 10``                                       0..1
=================================  ==================================================================  ===========

``info`` also carries the same state unscaled for rule-like policies: ``observation`` (the rule executor's
:class:`~life_model_gym.actions.rules.Observation`), ``ages`` (exact ages, None for a dead or absent adult), ``adults`` (the
adults' person ids in slot order), ``slots`` (the slot names in action order), ``year`` and ``as_written`` (the
all-zero action).

**Rewards.** Utility is :func:`life_model_gym.reward.objective.utility` of the finished trial's record under the episode's
profile, relative to the household's :class:`~life_model_gym.reward.objective.Reference`.

* ``reward="paired"`` (the default): 0 in every year, and at termination the episode's utility minus the utility of
  the *reference policy* (every slot as written, which is the household as written) on the same household, trial
  seed and profile. A future in which the household lives long, or meets a bad economy, scores about the same with
  either policy, so the paired return measures what the decisions changed rather than the luck of the path; the
  absolute return is mostly that luck. The reference policy's record is simulated once per (household, trial seed)
  and kept in the :class:`SimulationCache`; its utility per profile is a pure function of the record.
* ``reward="absolute"``: per-year increments of the utility. After each year that does not end the trial: that
  year's consumption term (its discounted CRRA utility of living spending against the reference path) plus the
  change in the shortfall term since the previous payment (its year count and the log of its size, so far). At
  termination: the utility minus everything paid before, that is the last year's consumption term, the rest of the
  shortfall term, the bequest and the leisure terms (both defined only for the finished trial: leisure counts from
  each person's final stop of work, which a later job can undo), and the difference between the record's
  cent-rounded money and the running values. The rewards therefore sum to the utility up to float summation (within
  ``1e-9`` of it); ``info["utility"]`` holds the exact value.
* ``reward="paired_dense"``: the paired return paid year by year. After each year that does not end the trial: that
  year's ``absolute`` increment minus the increment the reference policy earned in the same year of the same future
  (0 once the reference policy's trial has ended). At termination: the paired return minus everything paid before,
  so the episode's rewards sum to the ``paired`` return (within ``1e-9``), and the reference policy earns exactly 0
  in every year. The reference policy's yearly increments come from its trial run a year at a time once per
  (household, trial seed), kept in the :class:`SimulationCache` with its record (:meth:`SimulationCache.as_written_path`);
  their value per profile is a pure function of that path.

**The reference normalisation** (:class:`~life_model_gym.reward.objective.Reference`, the money scale ``R``, the reference path
and the reference wealth) is :func:`~life_model_gym.reward.objective.reference_from_records` over the household as written on
the reference seeds: the first ``reference_trials`` (16) screening seeds :func:`life_model_gym.oracle.search.search_seeds` gives
for ``reference_root_seed`` (:data:`REFERENCE_ROOT_SEED`), as the search builds its reference from its own screening
seeds. It depends on the household alone (no profile, no episode), is computed once per household and cached, and
an episode's trial seed is never one of the reference seeds (an explicit one raises ``ValueError``; a drawn one is
drawn again), so the reference never sees the path being scored.

**The household** is ``options["spec"]``: a spec mapping, or an object with one as its ``spec``. The environment never
draws one; :class:`life_model_gym.envs.sampled_env.SampledEnv` adds a stream of generated households to tune and evaluate rules on.

**Monthly decisions** (``cadence="month"``). The trial pauses before every simulated month (before its
``model.step()``), and the policy may change any number of levers there through an **edit loop**: the action is one
``Discrete`` index, :data:`ADVANCE` (0) or an edit. An edit sets one lever (a *slot*) to one value; it takes no
simulated time and pays no reward, the environment returns the same month's observation with the masks updated, and
``advance`` simulates the month. An edit **persists**: the value is the setting in force until it is changed again
(``info["settings"]``), not the month's choice. The slots are the yearly ones, laid out the same way; the edits are
every ``(slot, value)`` but the "no" value of a one-way slot (:func:`edit_tokens`, ``slot=value`` tokens such as
``alloc:0=60``; 21 with every lever, so 22 actions).

* *Masks* (:meth:`SpecEnv.action_masks`: one boolean per action; ``info["action_mask"]`` the same). ``advance`` is
  always legal. An edit is masked when its slot has no target in the household, when the slot was already edited
  this month, when it sets the value in force, and when the lever does not allow it now (below). A slot can be edited
  at most once a month, so every month's edit loop ends after at most one edit per slot (masking only the value in
  force would not end it: a lever with three values could alternate forever); nothing is lost, because edits take no
  time and the last value set is what the month runs with.
* *An illegal edit* (masked, or not an action) is ignored and counts as ``advance``: the month is simulated and the
  edit named in ``info["illegal_edits"]``; ``strict_actions=True`` raises ``ValueError``. An
  illegal choice therefore never changes anything, at worst it ends the month early.
* *The programmatic interface* :meth:`SpecEnv.step_month` takes the month's edits as a list (tokens, ``(slot, value)``
  pairs or action indexes) and then advances; an edit that is not legal when its turn comes ends the list (it and the
  rest are ignored, as above).
* *The levers at monthly resolution.* ``spend`` and ``alloc:<k>`` may change in any month, from that month (the base
  is paid a twelfth a month at the base in force; an allocation edit rebalances the adult's accounts to the target that
  month, the as-written one included). The spending grid is the yearly one. ``claim:<k>`` claims from this month at
  the exact age, in any month the adult is alive, 62 to 70 by exact age, not yet paid benefits and claiming earlier
  than planned. ``retire:<k>`` delays a due retirement by a year, as the yearly lever does (at most
  :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS` times), in any month of the year it is due up to and including its
  month. ``roth:<k>`` skips the adult's conversions dated this year that have not run (a bracket-filling conversion
  runs in December), in any month up to the conversion's. A delay and a skip are one-way and belong to their year.
* *The observation* is :data:`MONTH_FEATURE_NAMES`: the yearly features with the definitions below, then month
  features. Nothing of the month being entered or later is read. The rule executor's measures are taken at the start
  of the month: investable balances as of the end of last month; real balances divided by the price level at the start
  of the month (the start of the year's level times the year's monthly inflation through last month); the market's
  real level through last month (the yearly level through last December times this year's monthly real equity returns
  through last month; months of the run's first calendar year before its first month count from the January after it,
  as the yearly level counts them); high-water marks over every month evaluated so far; written spending at the base
  in force with the conditional change taken out, as yearly. In a year's first month funding and the market level are
  the yearly environment's; the drawdowns can differ (their marks include mid-year peaks). ``info["year_observation"]``
  and ``info["year_masks"]`` give, in a year's first month only, the yearly environment's observation (marks over year
  starts) and masks, for playing yearly policies monthly (:class:`~life_model_gym.baselines.policies.YearlyReplay`).

  ==================================  ================================================================  ===========
  Feature (monthly definition)        Value                                                             Range
  ==================================  ================================================================  ===========
  ``first_year``                      1 in every month of the run's first calendar year                 0..1
  ``years_elapsed``                   ``(year - start year + (month - 1) / 12) / 100``                  0..1
  ``years_remaining``                 ``(end year - year + 1 - (month - 1) / 12) / 100``                0..1
  ``prev_spend``                      the spending change in force, percent / 100                       -1..1
  ``a<k>_prev_alloc``                 the equity setting in force / 100 (0: as written)                 0..1
  ``a<k>_prev_roth_skip``             this year's conversion was skipped                                0..1
  ``a<k>_roth_scheduled``             a conversion of this year has not run yet                         0..1
  ``a<k>_claim_legal``                claiming this month is legal                                      0..1
  ``month_of_year``                   ``(month - 1) / 11``                                              0..1
  ``first_month_of_year``             1 in the year's first simulated month                             0..1
  ``months_since_change``             months since the last month with an edit (from the run's start    0..1
                                      without one), capped at 120, / 120
  ``edits_this_month``                edits made so far this month / edit slots                         0..1
  ``last_month_real_equity_return``   last month's ``(1 + equity) / (1 + inflation) - 1``, times 5     -1..1
                                      (0 before the run's second month)
  ``last_month_inflation``            last month's inflation, percent / 100, times 12                   -1..1
  ``ytd_real_equity_return``          this year's real equity return through last month                -1..1
  ``ytd_living_share``                living spending paid this year / the year's written spending,     0..1
                                      capped at 2, / 2
  ``ytd_shortfall``                   a shortfall so far this year                                      0..1
  ``a<k>_retire_legal``               a retirement delay is legal now                                   0..1
  ==================================  ================================================================  ===========

  The other yearly features read the same state at the month's start (``last_real_equity_return`` and
  ``last_inflation`` stay last calendar year's). ``info`` adds ``settings``, ``edits``, ``edit_slots``, ``edit_ids``
  (``(slot, value)`` and token to action index), ``edits_this_month``, ``month``, ``first_month_of_year`` and
  ``births``; the final ``info`` adds ``edit_log`` (``(year, month, token)`` per edit), ``months_in_force`` (months
  each non-written setting was in force), ``months`` and ``decisions``.
* *Rewards* are the yearly ones: ``paired`` at termination; ``absolute`` and ``paired_dense`` pay a year's increment
  at the ``advance`` that completes the year (0 at every other step), so with no edit the monthly rewards are the
  yearly ones and the identities above hold.
* *Adding levers* (``EnvConfig.lever_providers``, :class:`LeverProvider`). A provider lays out a fixed list of
  :class:`EditSlot` (positional names stable across households, value tokens, one-way or not) and binds them to one
  live trial (:meth:`LeverProvider.bind` gives a :class:`BoundLevers`: each slot's target or None, the setting in force,
  whether an edit is legal now, ``apply``, and features). The environment appends its edits to the action space and its
  features to the observation, masks a slot without a target, and applies the same persistence, once-a-month and
  illegal-edit rules to it as to the built-in slots.

**Determinism.** An episode is a function of the household, the trial seed, the profile and the action sequence: the
trial builds from a fresh copy of the process's financial config, draws only from its own seeded streams, and the
caches hold values that are themselves such functions, so the same inputs give the same episode bit for bit,
whatever ran before in the process.
"""

import hashlib
import json
import math
import warnings
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np

from life_model_gym.actions.rules import (
    _ACTIONS,
    Observation,
    Rule,
    RuleExecutor,
    _economy_accounts,
    _living_spendings,
    _resolve_alloc,
    _resolve_claim,
    _resolve_retire,
    _resolve_spend,
    _source,
    investable_balance,
)
from life_model_gym.actions.steps import (
    CLAIM_MAX_AGE,
    CLAIM_MIN_AGE,
    HOUSEHOLD,
    RETIRE_DELAY_CAP_YEARS,
    Step,
    StepNotApplicable,
    Timing,
    people,
)
from life_model_gym.reward.objective import (
    PROFILES,
    PreferenceProfile,
    Reference,
    _crra,
    get_profile,
    reference_from_records,
    utility,
)
from life_model_gym.reward.score import REFERENCE_ROOT_SEED, REFERENCE_TRIALS, reference_seeds
from life_model_gym.reward.trials import (
    CONSUMPTION_KINDS,
    HEIR_TAX_RATE,
    SHORTFALL_KIND,
    TAX_KINDS,
    TrialRecord,
    _birth,
    _entry_amount,
    _fresh_config,
    _money,
    _next_month,
    _stat,
    _tax_deferred,
    _works_this_month,
    economy_path,
    home_value_month,
    is_debt_interest,
    is_owner_cost,
    owned_homes,
    prepare_trial_spec,
    simulate_trial,
    time_off_now,
    time_off_runs,
)

__all__ = [
    "ADVANCE",
    "ALLOC_LEVELS",
    "CADENCES",
    "FEATURE_NAMES",
    "LEVER_SETS",
    "MONTH_FEATURE_NAMES",
    "REFERENCE_ROOT_SEED",
    "REFERENCE_TRIALS",
    "REWARDS",
    "SLOT_NAMES",
    "SPEND_LEVELS",
    "AsWrittenPath",
    "BoundLevers",
    "EditSlot",
    "EnvConfig",
    "LeverProvider",
    "SimulationCache",
    "SpecEnv",
    "edit_catalogue",
    "edit_tokens",
    "feature_names",
    "slot_names",
]

# --------------------------------------------------------------------------------------------------
# The action layout
# --------------------------------------------------------------------------------------------------

#: The spending slot's values (percent change of the written base), as written first: every change a plan's ``spend``
#: step can make, so a policy and a plan choose from one menu.
SPEND_LEVELS: tuple[int, ...] = (0, -20, -10, 10, 20, -25, -15, -5, 5, 15, 25, 30, 40, 50, 75, 100)
#: The allocation slots' values (equity percent), as written (None) first.
ALLOC_LEVELS: tuple[int | None, ...] = (None, 40, 60, 80, 100)
#: Adult slots laid out whatever the household.
MAX_ADULTS = 2
#: Levers in slot order.
LEVERS: tuple[str, ...] = ("spend", "alloc", "claim", "retire", "roth")
#: The lever subsets ``levers=`` names.
LEVER_SETS: dict[str, tuple[str, ...]] = {
    "spend": ("spend",),
    "spend_alloc": ("spend", "alloc"),
    "all": LEVERS,
}
_SLOT_SIZES = {"spend": len(SPEND_LEVELS), "alloc": len(ALLOC_LEVELS), "claim": 2, "retire": 2, "roth": 2}
#: Every slot (lever, adult index or None), in action order for ``levers="all"``.
_ALL_SLOTS: tuple[tuple[str, int | None], ...] = (("spend", None),) + tuple(
    (lever, k) for lever in LEVERS[1:] for k in range(MAX_ADULTS)
)
#: The names of every slot in action order for ``levers="all"``.
SLOT_NAMES: tuple[str, ...] = tuple(lever if k is None else f"{lever}:{k}" for lever, k in _ALL_SLOTS)
#: The condition name the environment's own lever rules carry (the action, not a measured state, switches them).
_POLICY_CONDITION = "policy"
#: Reward modes.
REWARDS = ("paired", "absolute", "paired_dense")
#: Decision cadences: one decision per simulated year (the default) or an edit loop before every month.
CADENCES = ("year", "month")
#: Index of the ``advance`` action of the monthly action space (every other index is an edit).
ADVANCE = 0
#: The value tokens of the built-in slots, index order (index 0 is the household as written).
_VALUE_TOKENS: dict[str, tuple[str, ...]] = {
    "spend": ("written", *(f"{pct:+d}" for pct in SPEND_LEVELS[1:])),
    "alloc": ("written", *(str(level) for level in ALLOC_LEVELS[1:])),
    "claim": ("no", "yes"),
    "retire": ("no", "delay"),
    "roth": ("no", "skip"),
}
#: Built-in levers whose non-written values are one-way acts (claim, a year's delay, a year's skip) rather than
#: settings that can be set back.
_ONE_WAY = frozenset({"claim", "retire", "roth"})


def slot_names(levers: str = "all") -> tuple[str, ...]:
    """The slot names of the action vector for a lever subset (``"spend"``, ``"spend_alloc"`` or ``"all"``)."""
    families = _lever_families(levers)
    return tuple(name for name, (lever, _) in zip(SLOT_NAMES, _ALL_SLOTS) if lever in families)


def _lever_families(levers: str) -> tuple[str, ...]:
    if levers not in LEVER_SETS:
        raise ValueError(f"levers must be one of {', '.join(LEVER_SETS)}, got {levers!r}")
    return LEVER_SETS[levers]


# --------------------------------------------------------------------------------------------------
# The features
# --------------------------------------------------------------------------------------------------

_HOUSEHOLD_FEATURES: tuple[tuple[str, float, float], ...] = (
    ("funding", 0.0, 1.0),
    ("funding_log", 0.0, 1.0),
    ("drawdown", 0.0, 1.0),
    ("market_drawdown", 0.0, 1.0),
    ("market_level", -1.0, 1.0),
    ("spending_to_income", 0.0, 1.0),
    ("no_earned_income", 0.0, 1.0),
    ("debt_years", 0.0, 1.0),
    ("unpaid_bills_years", 0.0, 1.0),
    ("has_mortgage", 0.0, 1.0),
    ("has_other_debt", 0.0, 1.0),
    ("owns_home", 0.0, 1.0),
    ("share_cash", 0.0, 1.0),
    ("share_taxable", 0.0, 1.0),
    ("share_tax_deferred", 0.0, 1.0),
    ("share_tax_free", 0.0, 1.0),
    ("last_real_equity_return", -1.0, 1.0),
    ("last_inflation", -1.0, 1.0),
    ("first_year", 0.0, 1.0),
    ("years_elapsed", 0.0, 1.0),
    ("years_remaining", 0.0, 1.0),
    ("adults_alive", 0.0, 1.0),
    ("prev_spend", -1.0, 1.0),
)
_ADULT_FEATURES: tuple[tuple[str, float, float], ...] = (
    ("present", 0.0, 1.0),
    ("alive", 0.0, 1.0),
    ("age", 0.0, 1.2),
    ("working", 0.0, 1.0),
    ("retired", 0.0, 1.0),
    ("has_social_security", 0.0, 1.0),
    ("claimed", 0.0, 1.0),
    ("years_to_retirement", 0.0, 1.0),
    ("written_equity", 0.0, 1.0),
    ("has_alloc_accounts", 0.0, 1.0),
    ("prev_alloc", 0.0, 1.0),
    ("retire_delays", 0.0, 1.0),
    ("prev_roth_skip", 0.0, 1.0),
    ("roth_scheduled", 0.0, 1.0),
    ("claim_legal", 0.0, 1.0),
)
#: Profile parameters in the observation: (field, divisor).
_PROFILE_FEATURES: tuple[tuple[str, str, float], ...] = (
    ("profile_risk_aversion", "risk_aversion", 10.0),
    ("profile_discount", "discount_pct", 10.0),
    ("profile_shortfall_year", "shortfall_year_penalty", 20.0),
    ("profile_shortfall_size", "shortfall_size_penalty", 10.0),
    ("profile_bequest_weight", "bequest_weight", 10.0),
    ("profile_bequest_curvature", "bequest_curvature", 5.0),
    ("profile_leisure_value", "leisure_value", 1.0),
    ("profile_leisure_until_age", "leisure_until_age", 120.0),
    ("profile_shortfall_tolerance", "shortfall_tolerance", 1.0),
    ("profile_failing_share", "failing_share", 1.0),
    ("profile_consumption_floor", "consumption_floor", 1.0),
    ("profile_wealth_risk_aversion", "wealth_risk_aversion", 10.0),
)

#: Every feature's name, in vector order (see the module docstring's table).
FEATURE_NAMES: tuple[str, ...] = (
    tuple(name for name, _, _ in _HOUSEHOLD_FEATURES)
    + tuple(f"a{k}_{name}" for k in range(MAX_ADULTS) for name, _, _ in _ADULT_FEATURES)
    + tuple(name for name, _, _ in _PROFILE_FEATURES)
)
_LOW = np.array(
    [lo for _, lo, _ in _HOUSEHOLD_FEATURES]
    + [lo for _ in range(MAX_ADULTS) for _, lo, _ in _ADULT_FEATURES]
    + [0.0] * len(_PROFILE_FEATURES),
    dtype=np.float32,
)
_HIGH = np.array(
    [hi for _, _, hi in _HOUSEHOLD_FEATURES]
    + [hi for _ in range(MAX_ADULTS) for _, _, hi in _ADULT_FEATURES]
    + [1.0] * len(_PROFILE_FEATURES),
    dtype=np.float32,
)

_FUNDING_CAP = 50.0
_FUNDING_LOG_CAP = 1000.0
_INCOME_RATIO_CAP = 10.0
_DEBT_YEARS_SCALE = math.log1p(50.0)
_YEARS_SCALE = 100.0
_RETIREMENT_YEARS_SCALE = 40.0


def feature_names(cadence: str = "year") -> tuple[str, ...]:
    """The observation's feature names, in vector order: :data:`FEATURE_NAMES`, or with ``cadence="month"``
    :data:`MONTH_FEATURE_NAMES`."""
    return MONTH_FEATURE_NAMES if _cadence(cadence) == "month" else FEATURE_NAMES


def _cadence(cadence: str) -> str:
    if cadence not in CADENCES:
        raise ValueError(f"cadence must be one of {CADENCES}, got {cadence!r}")
    return cadence


#: Features of the monthly observation after :data:`FEATURE_NAMES` (see the module docstring).
_MONTH_FEATURES: tuple[tuple[str, float, float], ...] = (
    ("month_of_year", 0.0, 1.0),
    ("first_month_of_year", 0.0, 1.0),
    ("months_since_change", 0.0, 1.0),
    ("edits_this_month", 0.0, 1.0),
    ("last_month_real_equity_return", -1.0, 1.0),
    ("last_month_inflation", -1.0, 1.0),
    ("ytd_real_equity_return", -1.0, 1.0),
    ("ytd_living_share", 0.0, 1.0),
    ("ytd_shortfall", 0.0, 1.0),
)
_MONTH_ADULT_FEATURES: tuple[tuple[str, float, float], ...] = (("retire_legal", 0.0, 1.0),)
#: The monthly observation's feature names: :data:`FEATURE_NAMES` (with their monthly definitions), then these.
MONTH_FEATURE_NAMES: tuple[str, ...] = (
    FEATURE_NAMES
    + tuple(name for name, _, _ in _MONTH_FEATURES)
    + tuple(f"a{k}_{name}" for k in range(MAX_ADULTS) for name, _, _ in _MONTH_ADULT_FEATURES)
)
_MONTH_LOW = np.concatenate(
    [
        _LOW,
        np.array(
            [lo for _, lo, _ in _MONTH_FEATURES]
            + [lo for _ in range(MAX_ADULTS) for _, lo, _ in _MONTH_ADULT_FEATURES],
            dtype=np.float32,
        ),
    ]
)
_MONTH_HIGH = np.concatenate(
    [
        _HIGH,
        np.array(
            [hi for _, _, hi in _MONTH_FEATURES]
            + [hi for _ in range(MAX_ADULTS) for _, _, hi in _MONTH_ADULT_FEATURES],
            dtype=np.float32,
        ),
    ]
)
_MONTHS_SINCE_CAP = 120.0
_MONTH_RETURN_SCALE = 5.0


def _profile_features(profile: PreferenceProfile) -> list[float]:
    return [float(getattr(profile, name)) / divisor for _, name, divisor in _PROFILE_FEATURES]


# --------------------------------------------------------------------------------------------------
# One trial, paused at each year start
# --------------------------------------------------------------------------------------------------


class _TrialRun:
    """:func:`life_model_gym.reward.trials.simulate_trial`'s month loop for one prepared spec and seed, run a year at a time:
    the same construction, the same per-month bookkeeping and the same record, so a run whose levers never act
    gives exactly ``simulate_trial(spec, seed)``'s record (``tests/envs/test_spec_env.py`` holds this)."""

    def __init__(self, spec: Any, seed: int, heir_tax_rate: float):
        from life_model.ledger import household_balance_sheet
        from life_model.model import EventKind
        from life_model.spec import build_model

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = build_model(spec, config=_fresh_config(), seed=seed, check=False, collect_data=False)
        self._balance_sheet = household_balance_sheet
        self.model = model
        self.seed = int(seed)
        self.heir_tax_rate = heir_tax_rate
        self.persons = list(model.household.people.items())
        self.deaths: dict[str, tuple[int, int] | None] = {pid: None for pid, _ in self.persons}
        self.last_work: dict[str, tuple[int, int] | None] = {pid: None for pid, _ in self.persons}
        self._off: list[tuple[str, int, int, float]] = []
        self.births = tuple((pid, *_birth(person)) for pid, person in self.persons)
        self.flows: dict[int, list[float]] = {}  # year -> [consumption, taxes, debt interest, living, owner costs]
        self.homes: dict[int, float] = {}  # year -> home value owned, a twelfth per month
        self.closes: dict[int, tuple[float, float, float]] = {}  # year -> (net worth, cash, tax-deferred)
        self.shortfalls: dict[int, float] = {}
        self.terminal: tuple[float, float, int] | None = None  # (net worth, tax-deferred, year)
        self._ledger, self._log = model.ledger, model.event_log
        self._position, self._events_seen = len(self._ledger), len(self._log.list)
        self.first_year = self.last_year = model.year
        self.first_month = model.month
        self._shortfall_kind = EventKind(SHORTFALL_KIND)
        self.final_month = (self.first_year, self.first_month)

    @property
    def finished(self) -> bool:
        return self.model.is_finished or self.terminal is not None

    def _month(self) -> None:
        model, persons = self.model, self.persons
        year, month = model.year, model.month
        self.last_year = year
        self.final_month = (year, month)
        for pid, person in persons:
            if not person.is_deceased and _works_this_month(person):
                self.last_work[pid] = (year, month)
        self._off.extend(time_off_now(persons, year, month))
        opening = (self._balance_sheet(model).net_worth, _tax_deferred(model, year, month), year)
        held = {id(home): float(home.home_value) for home in owned_homes(persons)}
        model.step()
        self.homes[year] = self.homes.get(year, 0.0) + home_value_month(model, persons, held, year)
        flows = self.flows
        for entry in self._ledger.between(self._position):
            if entry.to_account is None and entry.from_account is not None:
                if entry.kind in CONSUMPTION_KINDS:
                    amount = _entry_amount(model, entry)
                    row = flows.setdefault(entry.year, [0.0, 0.0, 0.0, 0.0, 0.0])
                    row[0] += amount
                    row[2 if is_debt_interest(entry.kind, entry.sink) else 3] += amount
                    if is_owner_cost(entry.kind, entry.sink):
                        row[4] += amount
                elif entry.kind in TAX_KINDS:
                    flows.setdefault(entry.year, [0.0, 0.0, 0.0, 0.0, 0.0])[1] += _entry_amount(model, entry)
        self._position = len(self._ledger)
        log = self._log
        for event in log.list[self._events_seen :]:
            if event.kind == self._shortfall_kind:
                at = int(event.year if event.year is not None else year)
                self.shortfalls[at] = self.shortfalls.get(at, 0.0) + float(event.amount or 0.0)
        self._events_seen = len(log.list)
        for pid, person in persons:
            if self.deaths[pid] is None and person.is_deceased:
                self.deaths[pid] = (year, month)
        if persons and all(p.is_deceased for _, p in persons):
            self.terminal = opening
        elif month == 12:
            self.closes[year] = (
                _stat(model, "Net Worth"),
                _stat(model, "Bank Balance"),
                _tax_deferred(model, year, 12),
            )

    def run_month(self) -> bool:
        """Simulate one month: True when another month follows, False at the end of the trial."""
        if self.finished:
            return False
        self._month()
        return not self.finished

    def run_year(self) -> bool:
        """Simulate months until the next year start (True) or the end of the trial (False)."""
        while not self.finished:
            self._month()
            if self.finished:
                return False
            if self.model.is_year_start:
                return True
        return False

    def deflator(self, year: int) -> float:
        reporting = self.model.reporting_currency
        return float(self.model.economy.cumulative_inflation(year, currency=reporting)) or 1.0

    def living(self, year: int) -> float:
        """The year's real living spending as the record rounds it."""
        return _money(self.flows.get(year, [0.0, 0.0, 0.0, 0.0, 0.0])[3] / self.deflator(year))

    def consumed(self, year: int) -> float:
        """The year's consumption as the objective reads it from the record (:func:`life_model_gym.reward.objective.consumed`:
        living spending, an owner's housing at the home's rental value)."""
        from life_model_gym.reward.objective import consumed

        deflator = self.deflator(year)
        row = self.flows.get(year, [0.0, 0.0, 0.0, 0.0, 0.0])
        return consumed(
            _money(row[3] / deflator), _money(row[4] / deflator), _money(self.homes.get(year, 0.0) / deflator)
        )

    def shortfall_so_far(self) -> tuple[int, float]:
        """``(years with a shortfall, their real total)`` so far (the total not yet rounded)."""
        return len(self.shortfalls), sum(amount / self.deflator(y) for y, amount in self.shortfalls.items())

    def record(self) -> TrialRecord:
        """The finished trial's record (``simulate_trial``'s, field for field; ``rules_active`` empty)."""
        model = self.model
        first_year, first_month, last_year = self.first_year, self.first_month, self.last_year
        work_stops = []
        for pid, _ in self.persons:
            worked, died = self.last_work[pid], self.deaths[pid]
            if worked is None:
                stop: tuple[int, int] | None = (first_year, first_month)
            elif worked == (died or self.final_month):
                stop = None
            else:
                stop = _next_month(*worked)
            work_stops.append((pid, *(stop or (None, None))))
        terminal = self.terminal
        if terminal is None:
            nw, _, deferred = self.closes.get(last_year, (0.0, 0.0, 0.0))
            terminal = (nw, deferred, last_year)
        deflator = self.deflator
        years = range(first_year, last_year + 1)
        empty = [0.0, 0.0, 0.0, 0.0, 0.0]
        flows, closes, shortfalls = self.flows, self.closes, self.shortfalls
        consumption = tuple(_money(flows.get(y, empty)[0] / deflator(y)) for y in years)
        taxes = tuple(_money(flows.get(y, empty)[1] / deflator(y)) for y in years)
        debt_interest = tuple(_money(flows.get(y, empty)[2] / deflator(y)) for y in years)
        living = tuple(_money(flows.get(y, empty)[3] / deflator(y)) for y in years)
        closed = [y for y in years if y in closes]
        net_worth = tuple(_money(closes[y][0] / deflator(y)) for y in closed)
        cash = tuple(_money(closes[y][1] / deflator(y)) for y in closed)
        terminal_nw = _money(terminal[0] / deflator(terminal[2]))
        terminal_deferred = _money(terminal[1] / deflator(terminal[2]))
        rate = round(float(self.heir_tax_rate), 4)
        path = economy_path(model, years)
        digest = hashlib.sha256(json.dumps(path).encode()).hexdigest()[:16]
        return TrialRecord(
            seed=self.seed,
            start_year=int(first_year),
            end_year=int(model.end_year),
            last_year=int(last_year),
            consumption=consumption,
            taxes=taxes,
            net_worth=net_worth,
            cash=cash,
            shortfall_years=tuple(sorted(shortfalls)),
            shortfall_total=_money(sum(amount / deflator(y) for y, amount in shortfalls.items())),
            deaths=tuple((pid, *(self.deaths[pid] or (None, None))) for pid, _ in self.persons),
            terminal_net_worth=terminal_nw,
            terminal_tax_deferred=terminal_deferred,
            heir_tax_rate=rate,
            terminal_net_worth_after_tax=_money(terminal_nw - rate * terminal_deferred),
            lifetime_taxes=_money(sum(taxes)),
            lowest_cash=min(cash) if cash else 0.0,
            economy_digest=digest,
            start_month=int(first_month),
            work_stops=tuple(work_stops),
            births=self.births,
            living=living,
            debt_interest=debt_interest,
            owner_costs=tuple(_money(flows.get(y, empty)[4] / deflator(y)) for y in years),
            home_value=tuple(_money(self.homes.get(y, 0.0) / deflator(y)) for y in years),
            time_off=time_off_runs(self._off, work_stops),
        )


# --------------------------------------------------------------------------------------------------
# The levers: the rule executor's, switched by the action
# --------------------------------------------------------------------------------------------------


def _policy_step(family: str, target: str, params: tuple[str, ...] = ()) -> Step:
    return Step(family, target, params, Timing.when(_POLICY_CONDITION))


@dataclass
class _AdultLevers:
    """Which of one adult's levers the household has, and their rule indexes."""

    person_id: str
    alloc: dict[int, int] = field(default_factory=dict)  # equity -> rule index
    claim: int | None = None
    retire: int | None = None
    #: Years a conversion was skipped.
    roth_years: list[int] = field(default_factory=list)


class _Levers(RuleExecutor):
    """A :class:`~life_model_gym.actions.rules.RuleExecutor` whose rules are the action grid's levels. :meth:`begin_year` makes
    the year's observation (as :meth:`~life_model_gym.actions.rules.RuleExecutor.at_year_start` does before evaluating its rules)
    and :meth:`apply` carries out the chosen levels with the executor's own levers, each rule told whether it
    "holds" by the action."""

    def __init__(self, data: dict, adult_ids: Sequence[str], families: Sequence[str]):
        rules: list[Rule] = []
        self.spend: dict[int, int] = {}  # pct -> rule index
        if "spend" in families:
            for pct in SPEND_LEVELS[1:]:
                try:
                    rule = _resolve_spend(data, _policy_step("spend", HOUSEHOLD, (str(pct),)), None)
                except StepNotApplicable:
                    break
                self.spend[pct] = len(rules)
                rules.append(rule)
        self.adults: list[_AdultLevers] = []
        for pid in adult_ids:
            adult = _AdultLevers(pid)
            if "alloc" in families:
                for equity in ALLOC_LEVELS[1:]:
                    try:
                        rule = _resolve_alloc(data, _policy_step("alloc", pid, (str(equity),)), None)
                    except StepNotApplicable:
                        break
                    adult.alloc[int(equity)] = len(rules)
                    rules.append(rule)
            for family, resolve in (("claim", _resolve_claim), ("retire", _resolve_retire)):
                if family not in families:
                    continue
                try:
                    rule = resolve(data, _policy_step(family, pid), None)
                except StepNotApplicable:
                    continue
                setattr(adult, family, len(rules))
                rules.append(rule)
            self.adults.append(adult)
        self.roth = "roth" in families
        super().__init__(rules)
        self.written_equity: list[float] = [0.0] * len(self.adults)
        self.has_alloc_accounts: list[bool] = [False] * len(self.adults)
        # Monthly decisions: high-water marks over every month evaluated, and this year's real equity growth and
        # price change through last month.
        self._month_mark = -math.inf
        self._month_market_mark = 1.0
        self.month_growth = 1.0
        self.month_prices = 1.0

    # --- the year's state ----------------------------------------------------------------------

    def begin_year(self, model: Any) -> Observation:
        """Bind on the first call, then the year's :class:`~life_model_gym.actions.rules.Observation` (updating the marks)."""
        if not self._bound:
            self._bind(model)
            for k, adult in enumerate(self.adults):
                accounts = _economy_accounts(model, self._person(model, adult.person_id))
                self.has_alloc_accounts[k] = bool(adult.alloc) and bool(accounts)
                self.written_equity[k] = _equity_share(accounts)
        observation = self.observe(model)
        self.observations.append(observation)
        return observation

    def _rule_state(self, index: int):
        return self.rules[index], self._states[index]

    def claim_legal(self, model: Any, k: int, year: int) -> bool:
        index = self.adults[k].claim
        if index is None:
            return False
        rule, state = self._rule_state(index)
        if state.done:
            return False
        person = self._person(model, rule.step.target)
        ss = getattr(person, "social_security", None)
        if person.is_deceased or ss is None:
            return False
        age = year - int(person.birth_year)
        if age > CLAIM_MAX_AGE or ss.claim_period[0] < year:
            return False
        return CLAIM_MIN_AGE <= age < ss.withdrawal_start_age

    def retire_due(self, model: Any, k: int) -> int | None:
        """The year adult ``k``'s retirement is due now (planned, with the delays so far), or None when the lever is
        spent or the adult has none."""
        index = self.adults[k].retire
        if index is None:
            return None
        rule, state = self._rule_state(index)
        if state.done:
            return None
        person = self._person(model, rule.step.target)
        if person.is_deceased or person.retirement_triggered:
            return None
        return int(person.get_period_at_age(rule.planned_age + state.delays)[0])

    def retire_legal(self, model: Any, k: int, year: int) -> bool:
        return self.retire_due(model, k) == year

    def retire_delays(self, k: int) -> int:
        index = self.adults[k].retire
        return 0 if index is None else self._states[index].delays

    def planned_age(self, k: int) -> float | None:
        index = self.adults[k].retire
        if index is None:
            return None
        rule, state = self._rule_state(index)
        return float(rule.planned_age) + state.delays

    def roth_scheduled(self, k: int, year: int) -> bool:
        if not self.roth or self._schedule is None:
            return False
        pid = self.adults[k].person_id
        return any(_is_conversion(event, pid, year) for event in self._schedule.life_events)

    # --- monthly decisions -----------------------------------------------------------------------

    def observe_month(self, model: Any) -> Observation:
        """The :class:`~life_model_gym.actions.rules.Observation` at the start of the current month (see the module docstring,
        "Monthly decisions"): balances as they stand, the price level and the market's real level through last
        month, high-water marks over every month evaluated so far. Reads only months already simulated."""
        year, month = int(model.year), int(model.month)
        economy = model.economy
        growth = prices = 1.0
        for past in range(int(model.first_month_of_year), month):
            inflation = 1.0 + float(economy.monthly_rate("inflation", year, past)) / 100.0
            prices *= inflation
            growth *= (1.0 + float(economy.monthly_rate("equity_return", year, past)) / 100.0) / (inflation or 1.0)
        self.month_growth, self.month_prices = growth, prices
        investable = investable_balance(model)
        real = investable / ((float(economy.cumulative_inflation(year)) or 1.0) * prices)
        self._month_mark = max(self._month_mark, real)
        drawdown = 0.0 if self._month_mark <= 0 else max(0.0, 100.0 * (1.0 - real / self._month_mark))
        spending = 0.0
        for budget in _living_spendings(model):
            spending += self._written_base(budget)
            spending += sum(
                line.annual_amount for line in budget.categories.values() if line.active(year) and line.amount
            )
        funding = investable / spending if spending > 0 else math.inf
        market = max(0.0, self._market_level(model, year) * growth)
        self._month_market_mark = max(self._month_market_mark, market)
        mark = self._month_market_mark
        market_drawdown = 0.0 if mark <= 0 else max(0.0, 100.0 * (1.0 - market / mark))
        return Observation(
            year, investable, real, self._month_mark, drawdown, spending, funding, market, mark, market_drawdown
        )

    def claim_legal_month(self, model: Any, k: int) -> bool:
        """Claiming now is legal: the adult is alive with a Social Security record, 62 to 70 by exact age, in or after
        the first month benefits can be paid for (``earliest_claim_period``: the month after the 62nd birthday's
        unless born on the 1st or 2nd), not yet paid benefits, and claiming this month is earlier than planned."""
        index = self.adults[k].claim
        if index is None:
            return False
        rule, state = self._rule_state(index)
        if state.done:
            return False
        person = self._person(model, rule.step.target)
        ss = getattr(person, "social_security", None)
        if person.is_deceased or ss is None:
            return False
        age = float(person.age_years_fractional)
        if not CLAIM_MIN_AGE <= age <= CLAIM_MAX_AGE:
            return False
        now = (int(model.year), int(model.month))
        return tuple(ss.earliest_claim_period) <= now < tuple(ss.claim_period)

    def claim_now(self, model: Any, k: int) -> None:
        """Claim Social Security from this month, at the exact age (the engine's ``claim()``)."""
        index = self.adults[k].claim
        assert index is not None
        rule, state = self._rule_state(index)
        self._person(model, rule.step.target).social_security.claim()
        state.done = True
        state.active_years.append(int(model.year))

    def _conversions_ahead(self, k: int, year: int, month: int) -> list[Any]:
        if not self.roth or self._schedule is None:
            return []
        pid, schedule = self.adults[k].person_id, self._schedule
        return [
            event
            for event in schedule.life_events
            if _is_conversion(event, pid, year) and schedule.due_month(event) >= month
        ]

    def roth_ahead(self, k: int, year: int, month: int) -> bool:
        """A conversion of adult ``k`` dated this year has not run yet (it runs this month or later)."""
        return bool(self._conversions_ahead(k, year, month))

    def skip_roth_ahead(self, k: int, year: int, month: int) -> None:
        """Drop every conversion of adult ``k`` dated this year that has not run yet."""
        ahead = {id(event) for event in self._conversions_ahead(k, year, month)}
        if not ahead:
            return
        self._schedule.life_events = [event for event in self._schedule.life_events if id(event) not in ahead]
        self.adults[k].roth_years.append(year)

    # --- carrying out an action ----------------------------------------------------------------

    def _switch(self, model: Any, indexes: Mapping[Any, int], chosen: Any, family: str, year: int) -> None:
        """Turn every level of one lever off but ``chosen``, then ``chosen`` on (off first, so the written state is
        back before another level applies)."""
        act = _ACTIONS[family]
        for level, index in indexes.items():
            if level == chosen:
                continue
            rule, state = self._rule_state(index)
            if act(self, model, rule, state, False, year):
                state.active_years.append(year)
        if chosen in indexes:
            rule, state = self._rule_state(indexes[chosen])
            if act(self, model, rule, state, True, year):
                state.active_years.append(year)

    def _once(self, model: Any, index: int | None, holds: bool, year: int) -> None:
        if index is None:
            return
        rule, state = self._rule_state(index)
        if state.done:
            return
        if _ACTIONS[rule.step.family](self, model, rule, state, holds, year):
            state.active_years.append(year)

    def apply(self, model: Any, choice: Mapping[str, int], year: int) -> None:
        """Carry out one year's choice: ``{slot name: value index}`` (every slot, legal values only)."""
        if self.spend:
            self._switch(model, self.spend, SPEND_LEVELS[choice.get("spend", 0)], "spend", year)
        for k, adult in enumerate(self.adults):
            if adult.alloc:
                self._switch(model, adult.alloc, ALLOC_LEVELS[choice.get(f"alloc:{k}", 0)], "alloc", year)
        for k, adult in enumerate(self.adults):
            self._once(model, adult.claim, choice.get(f"claim:{k}", 0) == 1, year)
        for k, adult in enumerate(self.adults):
            self._once(model, adult.retire, choice.get(f"retire:{k}", 0) == 1, year)
        for k, adult in enumerate(self.adults):
            if choice.get(f"roth:{k}", 0) == 1 and self._schedule is not None:
                pid = adult.person_id
                before = len(self._schedule.life_events)
                self._schedule.life_events = [
                    event for event in self._schedule.life_events if not _is_conversion(event, pid, year)
                ]
                if len(self._schedule.life_events) < before:
                    adult.roth_years.append(year)

    def lever_years(self) -> dict[str, tuple[int, ...]]:
        """``{lever: years it acted in}`` for every lever that acted (tokens without a timing: ``spend:hh:-10``,
        ``alloc:<person>:40``, ``claim:<person>``, ``retire:<person>``, ``roth:<person>``)."""
        out: dict[str, tuple[int, ...]] = {}
        for rule, state in zip(self.rules, self._states):
            if state.active_years:
                out[rule.token.rsplit("@", 1)[0]] = tuple(state.active_years)
        for adult in self.adults:
            if adult.roth_years:
                out[f"roth:{adult.person_id}"] = tuple(adult.roth_years)
        return out


def _is_conversion(event: Any, person_id: str, year: int) -> bool:
    return (
        event.year == year and _source(event, "action") == "convert_to_roth" and _source(event, "person") == person_id
    )


def _equity_share(accounts: Sequence[Any]) -> float:
    """The balance-weighted equity share of ``accounts`` as they stand (0 without any)."""
    if not accounts:
        return 0.0
    shares, weights = [], []
    for account in accounts:
        allocation = getattr(account, "allocation", None)
        if allocation:
            share = sum(float(w) for k, w in allocation.items() if str(k).split(":")[0] == "equity")
        else:
            share = 1.0 if str(getattr(account, "asset_class", "equity")).split(":")[0] == "equity" else 0.0
        shares.append(share)
        weights.append(max(float(account.balance), 0.0))
    total = sum(weights)
    if total <= 0:
        return float(sum(shares) / len(shares))
    return float(sum(s * w for s, w in zip(shares, weights)) / total)


# --------------------------------------------------------------------------------------------------
# The monthly edit catalogue
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EditSlot:
    """One lever of the monthly edit catalogue: a positional name stable across households (``alloc:0``: the first
    adult's), its family, its value tokens (index 0 is the household as written) and whether its other values are
    one-way acts (``claim``: taken once; ``retire`` and ``roth``: once a year) rather than settings that can be set
    back. An edit is one ``(slot, value index)``; its token is ``<slot>=<value token>`` (``alloc:0=60``)."""

    name: str
    family: str
    values: tuple[str, ...]
    one_way: bool = False

    def token(self, value: int) -> str:
        return f"{self.name}={self.values[value]}"


class BoundLevers:
    """A provider's levers bound to one live trial (see :class:`LeverProvider`). Every method answers at the
    model's current month, before the month is simulated."""

    def begin_month(self, model: Any) -> None:
        """Called before the month's observation and masks are made (once a month, before any edit)."""

    def target(self, slot: str) -> str | None:
        """The household target bound to ``slot`` (a person, account or loan id), or None when this household has
        none: every edit of the slot is then masked."""
        raise NotImplementedError

    def setting(self, slot: str) -> int:
        """The value index in force on ``slot`` (0: as written)."""
        raise NotImplementedError

    def legal(self, model: Any, slot: str, value: int) -> bool:
        """Whether setting ``slot`` to ``value`` is legal now. The environment masks the rest: a slot with no target,
        a slot already edited this month, the value in force, and value 0 of a one-way slot."""
        raise NotImplementedError

    def apply(self, model: Any, slot: str, value: int) -> None:
        """Carry the edit out on the live model: it takes effect from the current month, persists until changed and
        draws no random number."""
        raise NotImplementedError

    def forget(self) -> None:
        """Another provider's lever (or the environment's own) was edited this month: anything kept about what is
        legal or in force may be out of date."""

    def features(self, model: Any) -> list[float]:
        """The provider's observation features now, each in -1..1 (:meth:`LeverProvider.feature_names` order)."""
        return []


class LeverProvider:
    """A source of levers for the monthly environment (``EnvConfig.lever_providers``). The layout
    (:meth:`slots`) is fixed per provider, whatever the household: a family with per-household targets lays out a
    fixed number of positional slots (the first ``n`` of its targets in spec order) and binds each to a target or
    None per trial. Providers must pickle (environments run in spawned processes)."""

    def slots(self) -> tuple[EditSlot, ...]:
        raise NotImplementedError

    def feature_names(self) -> tuple[str, ...]:
        return ()

    def bind(self, model: Any, data: Mapping[str, Any], adults: Sequence[str]) -> BoundLevers:
        """The levers of one live trial: called at the run's first month, before its observation."""
        raise NotImplementedError


class _BoundBuiltin(BoundLevers):
    """The five built-in families (``spend``, ``alloc``, ``claim``, ``retire``, ``roth``) at monthly resolution,
    through the rule executor's levers (:class:`_Levers`)."""

    def __init__(self, levers: _Levers, slots: Sequence[tuple[str, int | None]]):
        self.levers = levers
        self.kinds = {SLOT_NAMES[_ALL_SLOTS.index(s)]: s for s in slots}
        self.settings = {name: 0 for name in self.kinds}

    def begin_month(self, model: Any) -> None:
        if model.is_year_start:  # a delay or a skip is this year's
            for name, (lever, _) in self.kinds.items():
                if lever in ("retire", "roth"):
                    self.settings[name] = 0

    def target(self, slot: str) -> str | None:
        lever, k = self.kinds[slot]
        levers = self.levers
        if lever == "spend":
            return HOUSEHOLD if levers.spend else None
        if k >= len(levers.adults):
            return None
        adult = levers.adults[k]
        present = {
            "alloc": levers.has_alloc_accounts[k],
            "claim": adult.claim is not None,
            "retire": adult.retire is not None,
            "roth": levers.roth,
        }[lever]
        return adult.person_id if present else None

    def setting(self, slot: str) -> int:
        return self.settings[slot]

    def legal(self, model: Any, slot: str, value: int) -> bool:
        lever, k = self.kinds[slot]
        if lever in ("spend", "alloc"):
            return True
        if lever == "claim":
            return self.levers.claim_legal_month(model, k)
        if lever == "retire":
            return self.levers.retire_legal(model, k, int(model.year))
        return self.levers.roth_ahead(k, int(model.year), int(model.month))

    def apply(self, model: Any, slot: str, value: int) -> None:
        lever, k = self.kinds[slot]
        levers, year = self.levers, int(model.year)
        if lever == "spend":
            levers._switch(model, levers.spend, SPEND_LEVELS[value], "spend", year)
        elif lever == "alloc":
            levers._switch(model, levers.adults[k].alloc, ALLOC_LEVELS[value], "alloc", year)
        elif lever == "claim":
            levers.claim_now(model, k)
        elif lever == "retire":
            levers._once(model, levers.adults[k].retire, True, year)
        else:
            levers.skip_roth_ahead(k, year, int(model.month))
        self.settings[slot] = value


def _builtin_edit_slots(slots: Sequence[tuple[str, int | None]]) -> tuple[EditSlot, ...]:
    return tuple(
        EditSlot(SLOT_NAMES[_ALL_SLOTS.index((lever, k))], lever, _VALUE_TOKENS[lever], lever in _ONE_WAY)
        for lever, k in slots
    )


def edit_catalogue(levers: str = "all", providers: Sequence[LeverProvider] = ()) -> tuple[EditSlot, ...]:
    """The monthly environment's edit slots: the built-in slots of ``levers``, then each provider's."""
    families = _lever_families(levers)
    slots = _builtin_edit_slots(tuple(s for s in _ALL_SLOTS if s[0] in families))
    slots += tuple(slot for provider in providers for slot in provider.slots())
    names = [slot.name for slot in slots]
    if len(set(names)) != len(names):
        raise ValueError(f"two edit slots share a name: {sorted({n for n in names if names.count(n) > 1})}")
    return slots


def edit_tokens(levers: str = "all", providers: Sequence[LeverProvider] = ()) -> tuple[str, ...]:
    """The monthly action space's edit tokens: action ``i + 1`` is edit ``i`` (action 0 is ``advance``)."""
    return tuple(slot.token(v) for slot, v in _edits_of(edit_catalogue(levers, providers)))


def _edits_of(slots: Sequence[EditSlot]) -> tuple[tuple[EditSlot, int], ...]:
    return tuple(
        (slot, value) for slot in slots for value in range(len(slot.values)) if not (slot.one_way and value == 0)
    )


# --------------------------------------------------------------------------------------------------
# Caches
# --------------------------------------------------------------------------------------------------


class _LRU(OrderedDict):
    def __init__(self, size: int):
        super().__init__()
        self.size = int(size)

    def get_or(self, key: Any, make: Callable[[], Any]) -> Any:
        if key in self:
            self.move_to_end(key)
            return self[key]
        value = make()
        self[key] = value
        if len(self) > self.size:
            self.popitem(last=False)
        return value


@dataclass(frozen=True)
class _Household:
    key: str
    data: dict
    prepared: Any
    adults: tuple[str, ...]


@dataclass(frozen=True)
class AsWrittenPath:
    """The reference policy's trial on one seed, a year at a time: its record, the run's first year and month, and
    for every year that did not end the trial ``(year, the consumption the objective reads from the record
    (:meth:`_TrialRun.consumed`), shortfall years so far, their real total so far)``, read where the environment reads
    them for the ``absolute`` reward."""

    record: TrialRecord
    first_year: int
    first_month: int
    years: tuple[tuple[int, float, int, float], ...]


def _earliest_claim(person: Any) -> "tuple[int, int] | None":
    """The first month the person's Social Security benefits can be paid for (``earliest_claim_period``), or None."""
    ss = getattr(person, "social_security", None)
    return None if ss is None else tuple(int(v) for v in ss.earliest_claim_period)


def _year_terms(
    profile: PreferenceProfile,
    reference: Reference,
    first_year: int,
    first_month: int,
    year: int,
    living: float,
    count: int,
    total: float,
) -> tuple[float, float]:
    """``(the year's consumption term, the shortfall term so far)`` of the ``absolute`` reward for a year that did
    not end the trial."""
    beta = 1.0 - profile.discount_pct / 100.0
    share = (13 - first_month) / 12.0 if year == first_year else 1.0
    ratio = max(living / (share * reference.at(year)), profile.consumption_floor)
    consumption = (beta ** (year - first_year)) * share * _crra(ratio, profile.risk_aversion)
    shortfall = -(
        profile.shortfall_year_penalty * count
        + profile.shortfall_size_penalty * math.log1p(max(total, 0.0) / reference.consumption)
    )
    return consumption, shortfall


def _path_increments(path: AsWrittenPath, profile: PreferenceProfile, reference: Reference) -> tuple[float, ...]:
    """The ``absolute`` rewards the reference policy earns in each year of ``path`` that did not end its trial."""
    out, paid = [], 0.0
    for year, living, count, total in path.years:
        consumption, shortfall = _year_terms(
            profile, reference, path.first_year, path.first_month, year, living, count, total
        )
        out.append(float(consumption + (shortfall - paid)))
        paid = shortfall
    return tuple(out)


class SimulationCache:
    """What episodes of one household share: the prepared spec, the reference (:class:`Reference`), and the
    reference policy's record per trial seed. Every value is a function of its key, so sharing one cache between
    environments (``make_vec_env`` does) changes their cost, never an episode. ``trials`` counts the trials it
    simulated."""

    def __init__(
        self,
        *,
        reference_trials: int = REFERENCE_TRIALS,
        reference_root_seed: int = REFERENCE_ROOT_SEED,
        scenario: str | None = "stochastic",
        heir_tax_rate: float = HEIR_TAX_RATE,
        households: int = 256,
        records: int = 16384,
    ):
        if reference_trials < 1:
            raise ValueError("reference_trials must be at least 1")
        self.reference_seeds: tuple[int, ...] = reference_seeds(reference_trials, reference_root_seed)
        self.scenario = scenario
        self.heir_tax_rate = float(heir_tax_rate)
        self._households = _LRU(households)
        self._references = _LRU(max(households, 1024))
        self._records = _LRU(records)
        self._paths = _LRU(records)
        self._increments = _LRU(records)
        self.trials = 0

    def household(self, spec: Mapping[str, Any]) -> _Household:
        from life_model_gym.actions.spec_tools import spec_digest
        from life_model_gym.actions.steps import spec_data

        key = spec_digest(spec)

        def make() -> _Household:
            data = spec_data(spec)
            prepared = prepare_trial_spec(data, scenario=self.scenario)
            adults = tuple(str(p["id"]) for p in people(data))
            if not 1 <= len(adults) <= MAX_ADULTS:
                raise ValueError(f"the environment takes households of 1 or {MAX_ADULTS} adults, got {len(adults)}")
            return _Household(key, data, prepared, adults)

        return self._households.get_or(key, make)

    def _simulate(self, household: _Household, seed: int) -> TrialRecord:
        self.trials += 1
        return simulate_trial(household.prepared, int(seed), heir_tax_rate=self.heir_tax_rate)[0]

    def reference(self, household: _Household) -> Reference:
        """The household's reference, from the household as written on :attr:`reference_seeds`."""
        return self._references.get_or(
            household.key,
            lambda: reference_from_records([self.as_written(household, s) for s in self.reference_seeds]),
        )

    def as_written(self, household: _Household, seed: int) -> TrialRecord:
        """The household as written on ``seed`` (the reference policy's record)."""
        return self._records.get_or((household.key, int(seed)), lambda: self._simulate(household, seed))

    def remember(self, household: _Household, seed: int, record: TrialRecord) -> None:
        """Keep ``record`` as the household-as-written record of ``seed`` (an episode that kept every slot as
        written produced it)."""
        self._records.get_or((household.key, int(seed)), lambda: record)

    def as_written_path(self, household: _Household, seed: int) -> AsWrittenPath:
        """The reference policy's trial on ``seed`` a year at a time (:class:`AsWrittenPath`); its record is the
        :meth:`as_written` record (kept there when not yet cached)."""

        def make() -> AsWrittenPath:
            self.trials += 1
            run = _TrialRun(household.prepared, int(seed), self.heir_tax_rate)
            years = []
            while not run.finished:
                year = int(run.model.year)
                if not run.run_year():
                    break
                years.append((year, run.consumed(year), *run.shortfall_so_far()))
            record = run.record()
            self.remember(household, seed, record)
            return AsWrittenPath(record, int(run.first_year), int(run.first_month), tuple(years))

        return self._paths.get_or((household.key, int(seed)), make)

    def as_written_increments(self, household: _Household, seed: int, profile: PreferenceProfile) -> tuple[float, ...]:
        """The ``absolute`` rewards the reference policy earns on ``seed`` under ``profile`` in each year that does
        not end its trial (what ``reward="paired_dense"`` subtracts)."""
        return self._increments.get_or(
            (household.key, int(seed), profile),
            lambda: _path_increments(self.as_written_path(household, seed), profile, self.reference(household)),
        )

    def snapshot(self, household: _Household, seeds: Sequence[int] = ()) -> dict[str, Any]:
        """What the cache holds for ``household``: its reference (None when not computed) and its as-written records
        of ``seeds`` that are cached. Plain data (it pickles), for :meth:`preload` in another process."""
        key = household.key
        records = {int(s): self._records[(key, int(s))] for s in seeds if (key, int(s)) in self._records}
        return {"key": key, "reference": self._references.get(key), "records": records}

    def preload(self, snapshot: Mapping[str, Any]) -> None:
        """Take what :meth:`snapshot` gave (from a cache of the same settings). Every value is a function of its key,
        so preloading changes what is simulated, never an episode; entries already cached are kept."""
        key = snapshot["key"]
        if snapshot.get("reference") is not None:
            self._references.get_or(key, lambda: snapshot["reference"])
        for seed, record in (snapshot.get("records") or {}).items():
            self._records.get_or((key, int(seed)), lambda record=record: record)


# --------------------------------------------------------------------------------------------------
# The environment
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvConfig:
    """How :class:`SpecEnv` plays and scores episodes.

    Attributes:
        levers: ``"spend"``, ``"spend_alloc"`` or ``"all"`` (see the module docstring).
        reward: ``"paired"`` (default), ``"absolute"`` or ``"paired_dense"``.
        profile: A profile name or :class:`PreferenceProfile`, ``"sample"`` (uniform over the presets per episode)
            or a sequence of names or profiles to sample from.
        strict_actions: Raise on an illegal action instead of replacing it by the as-written value.
        reference_trials, reference_root_seed: The reference (see the module docstring).
        scenario: The economy scenario of every trial (``"stochastic"``, as the search runs).
        heir_tax_rate: The heirs' rate on tax-deferred money in the record.
        cadence: ``"year"`` (default: one ``MultiDiscrete`` decision before every simulated year) or ``"month"``
            (an edit loop before every simulated month; see the module docstring).
        lever_providers: ``"month"`` only: further levers (:class:`LeverProvider`) after the built-in ones.
    """

    levers: str = "all"
    reward: str = "paired"
    profile: Any = "balanced"
    strict_actions: bool = False
    reference_trials: int = REFERENCE_TRIALS
    reference_root_seed: int = REFERENCE_ROOT_SEED
    scenario: str | None = "stochastic"
    heir_tax_rate: float = HEIR_TAX_RATE
    cadence: str = "year"
    lever_providers: tuple = ()

    def __post_init__(self):
        _lever_families(self.levers)
        _cadence(self.cadence)
        if self.lever_providers and self.cadence != "month":
            raise ValueError("lever_providers need cadence='month' (the yearly action space is fixed)")
        object.__setattr__(self, "lever_providers", tuple(self.lever_providers))
        if self.reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}, got {self.reward!r}")
        _profiles(self.profile)


def _profiles(profile: Any) -> tuple[PreferenceProfile, ...]:
    """The profiles an episode samples from (one: fixed)."""
    if isinstance(profile, PreferenceProfile):
        return (profile,)
    if isinstance(profile, str):
        if profile == "sample":
            return tuple(PROFILES.values())
        return (get_profile(profile),)
    profiles = tuple(get_profile(p) for p in profile)
    if not profiles:
        raise ValueError("no profile to sample from")
    return profiles


class SpecEnv(gym.Env):
    """One simulated future of one household per episode, one decision per simulated year (see the module
    docstring). ``cache`` may be shared between environments of the same scenario and reference settings."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None, *, cache: SimulationCache | None = None, **overrides: Any):
        super().__init__()
        if config is None:
            config = EnvConfig(**overrides)
        elif overrides:
            from dataclasses import replace

            config = replace(config, **overrides)
        self.config = config
        self._families = _lever_families(config.levers)
        self._slots = tuple(s for s in _ALL_SLOTS if s[0] in self._families)
        self.slots = tuple(SLOT_NAMES[_ALL_SLOTS.index(s)] for s in self._slots)
        self._nvec = np.array([_SLOT_SIZES[lever] for lever, _ in self._slots], dtype=np.int64)
        self.cadence = config.cadence
        self._monthly = config.cadence == "month"
        if self._monthly:
            self.edit_slots = edit_catalogue(config.levers, config.lever_providers)
            self._edits = _edits_of(self.edit_slots)
            self.edits = tuple(slot.token(v) for slot, v in self._edits)
            self._edit_ids = {(slot.name, v): i + 1 for i, (slot, v) in enumerate(self._edits)}
            self._edit_ids.update({token: i + 1 for i, token in enumerate(self.edits)})
            self._provider_features = tuple(n for p in config.lever_providers for n in p.feature_names())
            self.action_space = gym.spaces.Discrete(1 + len(self._edits))
            extra = len(self._provider_features)
            self.observation_space = gym.spaces.Box(
                low=np.concatenate([_MONTH_LOW, -np.ones(extra, dtype=np.float32)]),
                high=np.concatenate([_MONTH_HIGH, np.ones(extra, dtype=np.float32)]),
                dtype=np.float32,
            )
        else:
            self.action_space = gym.spaces.MultiDiscrete(self._nvec)
            self.observation_space = gym.spaces.Box(low=_LOW, high=_HIGH, dtype=np.float32)
        self._profiles = _profiles(config.profile)
        if cache is None:
            cache = SimulationCache(
                reference_trials=config.reference_trials,
                reference_root_seed=config.reference_root_seed,
                scenario=config.scenario,
                heir_tax_rate=config.heir_tax_rate,
            )
        elif (
            cache.scenario != config.scenario
            or cache.heir_tax_rate != float(config.heir_tax_rate)
            or len(cache.reference_seeds) != config.reference_trials
        ):
            raise ValueError("the cache was made for another scenario, heir tax rate or reference")
        self.cache = cache
        self._clear()

    # --- episode bookkeeping ---------------------------------------------------------------------

    def _clear(self) -> None:
        self._run: _TrialRun | None = None
        self._levers: _Levers | None = None
        self._household: _Household | None = None
        self.household_seed: int | None = None
        self.trial_seed: int | None = None
        self.profile: PreferenceProfile | None = None
        self._observation: Observation | None = None
        self._masks: list[np.ndarray] = []
        self._prev: dict[str, int] = {}
        self._as_written_only = True
        self._paid = 0.0
        self._shortfall_paid = 0.0
        self._reference_increments: tuple[float, ...] = ()
        self._years = 0
        self._done = True
        self._last_features = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        # Monthly decisions.
        self._bound: list[BoundLevers] = []
        self._builtin: _BoundBuiltin | None = None
        self._owner: dict[str, BoundLevers] = {}
        self._year_observation: Observation | None = None
        self._year_masks: list[np.ndarray] | None = None
        self._edited: set[str] = set()
        self._month_edits: list[str] = []
        self._edit_log: list[tuple[int, int, str]] = []
        self._in_force: dict[str, int] = {}
        self._months = 0
        self._decisions = 0
        self._last_edit_month: int | None = None

    @property
    def model(self) -> Any:
        """The live model of the current episode (None before ``reset``)."""
        return None if self._run is None else self._run.model

    @property
    def as_written_action(self) -> Any:
        """The reference policy's action: every slot as written (monthly: ``advance``, :data:`ADVANCE`)."""
        if self._monthly:
            return np.int64(ADVANCE)
        return np.zeros(len(self._slots), dtype=np.int64)

    def _spec_of(self, options: Mapping[str, Any]) -> tuple[Mapping[str, Any], int | None]:
        """The episode's household and, when it was drawn from a stream, its seed."""
        if "spec" not in options:
            raise ValueError("reset needs options['spec']: a household spec")
        spec = options["spec"]
        if hasattr(spec, "spec") and isinstance(spec.spec, Mapping):
            return spec.spec, None
        if isinstance(spec, Mapping):
            return spec, None
        raise TypeError(f"options['spec'] must be a spec mapping or a generated household, got {spec!r}")

    def _trial_seed_of(self, options: Mapping[str, Any]) -> int:
        reserved = set(self.cache.reference_seeds)
        if "trial_seed" in options:
            seed = int(options["trial_seed"])
            if seed in reserved:
                raise ValueError(f"trial seed {seed} is one of the reference seeds; the reference must not see it")
            return seed
        while True:
            seed = int(self.np_random.integers(0, 2**32))
            if seed not in reserved:
                return seed

    def _profile_of(self, options: Mapping[str, Any]) -> PreferenceProfile:
        if "profile" in options:
            return get_profile(options["profile"])
        if len(self._profiles) == 1:
            return self._profiles[0]
        return self._profiles[int(self.np_random.integers(len(self._profiles)))]

    # --- gymnasium -------------------------------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Start an episode. ``options``: ``spec`` (the household), ``trial_seed`` and ``profile``; a seed or
        profile not given is drawn from the environment's generator (seeded by ``seed``)."""
        super().reset(seed=seed)
        options = dict(options or {})
        self._clear()
        spec, household_seed = self._spec_of(options)
        for provider in self.config.lever_providers:  # a provider may prepare the spec its levers need
            prepare = getattr(provider, "prepare_spec", None)
            spec = spec if prepare is None else prepare(spec)
        trial_seed = self._trial_seed_of(options)
        profile = self._profile_of(options)
        household = self.cache.household(spec)
        self._household, self.household_seed, self.trial_seed, self.profile = (
            household,
            household_seed,
            trial_seed,
            profile,
        )
        self._run = _TrialRun(household.prepared, trial_seed, self.cache.heir_tax_rate)
        self._levers = _Levers(household.data, household.adults, self._families)
        self._prev = {name: 0 for name in SLOT_NAMES}
        if self._run.finished:
            raise ValueError("the household's run has no simulated year")
        self._done = False
        if self.config.reward in ("absolute", "paired_dense"):
            self.cache.reference(household)  # the per-year rewards measure against it
        if self.config.reward == "paired_dense":
            self._reference_increments = self.cache.as_written_increments(household, trial_seed, profile)
        if self._monthly:
            model = self._run.model
            self._builtin = _BoundBuiltin(self._levers, self._slots)
            self._bound = [self._builtin]
            self._owner = {slot.name: self._builtin for slot in _builtin_edit_slots(self._slots)}
            for provider in self.config.lever_providers:
                bound = provider.bind(model, household.data, household.adults)
                self._bound.append(bound)
                self._owner.update({slot.name: bound for slot in provider.slots()})
            return self._begin_month(), self._info()
        return self._begin_year(), self._info()

    def _begin_year(self) -> np.ndarray:
        assert self._run is not None and self._levers is not None
        model = self._run.model
        self._observation = self._levers.begin_year(model)
        self._masks = self._slot_masks(model, int(model.year))
        return self._features(model)

    def step(self, action: Any):
        if self._done or self._run is None or self._levers is None:
            raise RuntimeError("the episode is over (or not started): call reset()")
        if self._monthly:
            return self._step_monthly(action)
        run, levers = self._run, self._levers
        model = run.model
        year = int(model.year)
        choice, illegal = self._legal(action)
        if any(choice.values()):
            self._as_written_only = False
        levers.apply(model, choice, year)
        self._prev = {name: choice.get(name, 0) for name in SLOT_NAMES}
        self._years += 1
        more = run.run_year()
        if more:
            if self.config.reward == "absolute":
                reward = self._year_reward(year)
            elif self.config.reward == "paired_dense":
                index = self._years - 1
                written = self._reference_increments
                reward = self._year_reward(year) - (written[index] if index < len(written) else 0.0)
            else:
                reward = 0.0
            self._paid += reward
            observation = self._begin_year()
            info = self._info()
            info["illegal_slots"] = illegal
            return observation, float(reward), False, False, info
        self._done = True
        record = run.record()
        household = self._household
        assert household is not None and self.profile is not None
        reference = self.cache.reference(household)
        if self._as_written_only:
            self.cache.remember(household, self.trial_seed, record)
        total = utility(record, self.profile, reference)
        reference_total = utility(self.cache.as_written(household, self.trial_seed), self.profile, reference)
        if self.config.reward == "absolute":
            reward = total - self._paid
        elif self.config.reward == "paired_dense":
            reward = (total - reference_total) - self._paid
        else:
            reward = total - reference_total
        info = {
            "record": record,
            "summary": {
                "shortfall_years": len(record.shortfall_years),
                "shortfall_total": record.shortfall_total,
                "terminal_wealth": record.terminal_net_worth_after_tax,
                "last_year": record.last_year,
                "survived": record.survived,
            },
            "utility": total,
            "reference_utility": reference_total,
            "paired": total - reference_total,
            "years": self._years,
            "lever_years": levers.lever_years(),
            "illegal_slots": illegal,
            "household_seed": self.household_seed,
            "household": household.key,
            "trial_seed": self.trial_seed,
            "profile": self.profile.name,
            "slots": self.slots,
            "adults": household.adults,
        }
        observation = np.clip(self._last_features, _LOW, _HIGH)
        return observation, float(reward), True, False, info

    def action_masks(self) -> Any:
        """Yearly: one boolean array per slot of the action, which values are legal this year. Monthly: one boolean
        array over the ``Discrete`` actions (index 0, ``advance``, always legal)."""
        if self._monthly:
            return np.array(self._masks, dtype=bool, copy=True)
        return tuple(mask.copy() for mask in self._masks)

    # --- monthly decisions -----------------------------------------------------------------------

    def edit_index(self, edit: Any) -> int | None:
        """The action index of an edit given as its token (``"alloc:0=60"``), ``(slot name, value index)`` or an
        action index; None when the catalogue has no such edit."""
        if isinstance(edit, (int, np.integer)) and not isinstance(edit, bool):
            index = int(edit)
            return index if 0 <= index <= len(self._edits) else None
        if isinstance(edit, tuple):
            edit = (str(edit[0]), int(edit[1]))
        return self._edit_ids.get(edit)

    def step_month(self, edits: Sequence[Any] = ()):
        """The programmatic interface of the monthly environment: carry out ``edits`` (tokens, ``(slot, value)``
        pairs or action indexes) in order, then simulate the month. An edit that is not legal when its turn comes
        (or not in the catalogue) ends the month's edits: it and the rest are ignored, named in
        ``info["illegal_edits"]``, and the month is simulated (``strict_actions=True`` raises ``ValueError``).
        Returns what :meth:`step` returns for ``advance``."""
        if not self._monthly:
            raise RuntimeError("step_month needs cadence='month'")
        if self._done or self._run is None or self._levers is None:
            raise RuntimeError("the episode is over (or not started): call reset()")
        illegal: list[str] = []
        model = self._run.model
        for edit in edits:
            index = self.edit_index(edit)
            if index is not None and index != ADVANCE and self._masks[index]:
                self._apply_edit(index)
                self._masks = self._edit_masks(model)
                continue
            if self.config.strict_actions:
                raise ValueError(f"edit {edit!r} is not legal this month")
            illegal.append(str(edit))
            break
        return self._advance(illegal)

    def _step_monthly(self, action: Any):
        values = np.asarray(action).reshape(-1)
        if values.shape[0] != 1:
            raise ValueError(f"the monthly action is one index; got {values.shape[0]} values")
        index = int(values[0])
        illegal: list[str] = []
        if index != ADVANCE:
            if 0 < index < len(self._masks) and self._masks[index]:
                self._apply_edit(index)
                observation = self._refresh()
                info = self._info()
                info["edit"] = self.edits[index - 1]
                return observation, 0.0, False, False, info
            if self.config.strict_actions:
                raise ValueError(f"action {index} is not a legal edit this month")
            illegal.append(self.edits[index - 1] if 0 < index <= len(self.edits) else str(index))
        return self._advance(illegal)

    def _apply_edit(self, index: int) -> None:
        assert self._run is not None
        model = self._run.model
        slot, value = self._edits[index - 1]
        owner = self._owner[slot.name]
        owner.apply(model, slot.name, value)
        for bound in self._bound:
            if bound is not owner:
                bound.forget()
        token = slot.token(value)
        self._edited.add(slot.name)
        self._month_edits.append(token)
        self._edit_log.append((int(model.year), int(model.month), token))
        self._last_edit_month = self._months
        self._decisions += 1
        self._as_written_only = False

    def _begin_month(self) -> np.ndarray:
        assert self._run is not None and self._levers is not None
        model = self._run.model
        if model.is_year_start:
            self._year_observation = self._levers.begin_year(model)
            self._year_masks = self._slot_masks(model, int(model.year))
        else:
            self._year_observation = self._year_masks = None
        for bound in self._bound:
            bound.begin_month(model)
        self._observation = self._levers.observe_month(model)
        self._edited, self._month_edits = set(), []
        return self._refresh()

    def _refresh(self) -> np.ndarray:
        assert self._run is not None
        model = self._run.model
        self._masks = self._edit_masks(model)
        assert self._builtin is not None
        settings = self._builtin.settings
        self._prev = {name: settings.get(name, 0) for name in SLOT_NAMES}
        return self._features(model)

    def _edit_masks(self, model: Any) -> np.ndarray:
        out = np.zeros(1 + len(self._edits), dtype=bool)
        out[ADVANCE] = True
        targets: dict[str, bool] = {}
        for i, (slot, value) in enumerate(self._edits, start=1):
            name = slot.name
            if name in self._edited:
                continue
            bound = self._owner[name]
            if name not in targets:
                targets[name] = bound.target(name) is not None
            if not targets[name]:
                continue
            if slot.one_way:
                if value == 0:
                    continue
            elif value == bound.setting(name):
                continue
            out[i] = bool(bound.legal(model, name, value))
        return out

    def settings(self) -> dict[str, int]:
        """The value index in force on every edit slot (monthly)."""
        return {slot.name: self._owner[slot.name].setting(slot.name) for slot in self.edit_slots}

    def _advance(self, illegal: list[str]):
        run, levers = self._run, self._levers
        assert run is not None and levers is not None
        model = run.model
        year = int(model.year)
        self._decisions += 1
        for slot in self.edit_slots:
            value = self._owner[slot.name].setting(slot.name)
            if value and not slot.one_way:
                token = slot.token(value)
                self._in_force[token] = self._in_force.get(token, 0) + 1
        if model.is_year_start:
            self._years += 1
        self._months += 1
        more = run.run_month()
        if more:
            reward = 0.0
            if run.model.is_year_start:  # the month closed the year
                if self.config.reward == "absolute":
                    reward = self._year_reward(year)
                elif self.config.reward == "paired_dense":
                    index = self._years - 1
                    written = self._reference_increments
                    reward = self._year_reward(year) - (written[index] if index < len(written) else 0.0)
            self._paid += reward
            observation = self._begin_month()
            info = self._info()
            info["illegal_edits"] = illegal
            return observation, float(reward), False, False, info
        self._done = True
        record = run.record()
        household = self._household
        assert household is not None and self.profile is not None
        reference = self.cache.reference(household)
        if self._as_written_only:
            self.cache.remember(household, self.trial_seed, record)
        total = utility(record, self.profile, reference)
        reference_total = utility(self.cache.as_written(household, self.trial_seed), self.profile, reference)
        if self.config.reward == "absolute":
            reward = total - self._paid
        elif self.config.reward == "paired_dense":
            reward = (total - reference_total) - self._paid
        else:
            reward = total - reference_total
        info = {
            "record": record,
            "summary": {
                "shortfall_years": len(record.shortfall_years),
                "shortfall_total": record.shortfall_total,
                "terminal_wealth": record.terminal_net_worth_after_tax,
                "last_year": record.last_year,
                "survived": record.survived,
            },
            "utility": total,
            "reference_utility": reference_total,
            "paired": total - reference_total,
            "years": self._years,
            "months": self._months,
            "decisions": self._decisions,
            "lever_years": levers.lever_years(),
            "edit_log": tuple(self._edit_log),
            "months_in_force": dict(self._in_force),
            "illegal_edits": illegal,
            "household_seed": self.household_seed,
            "household": household.key,
            "trial_seed": self.trial_seed,
            "profile": self.profile.name,
            "slots": self.slots,
            "edit_slots": tuple(slot.name for slot in self.edit_slots),
            "cadence": "month",
            "adults": household.adults,
        }
        observation = np.clip(self._last_features, self.observation_space.low, self.observation_space.high)
        return observation, float(reward), True, False, info

    # --- actions ---------------------------------------------------------------------------------

    def _slot_masks(self, model: Any, year: int) -> list[np.ndarray]:
        levers = self._levers
        assert levers is not None
        out = []
        for lever, k in self._slots:
            mask = np.zeros(_SLOT_SIZES[lever], dtype=bool)
            mask[0] = True
            present = k is not None and k < len(levers.adults)
            if lever == "spend":
                mask[:] = bool(levers.spend)
                mask[0] = True
            elif not present:
                pass
            elif lever == "alloc":
                if levers.has_alloc_accounts[k]:
                    mask[:] = True
            elif lever == "claim":
                mask[1] = levers.claim_legal(model, k, year)
            elif lever == "retire":
                mask[1] = levers.retire_legal(model, k, year)
            elif lever == "roth":
                mask[1] = levers.roth_scheduled(k, year)
            out.append(mask)
        return out

    def _legal(self, action: Any) -> tuple[dict[str, int], list[str]]:
        values = np.asarray(action).reshape(-1)
        if values.shape[0] != len(self._slots):
            raise ValueError(f"the action has {values.shape[0]} values; the environment has {len(self._slots)} slots")
        choice: dict[str, int] = {}
        illegal: list[str] = []
        for name, value, mask in zip(self.slots, values, self._masks):
            index = int(value)
            if not 0 <= index < len(mask) or not mask[index]:
                if self.config.strict_actions:
                    raise ValueError(f"slot {name}: value {index} is not legal this year")
                illegal.append(name)
                index = 0
            choice[name] = index
        return choice, illegal

    # --- rewards ---------------------------------------------------------------------------------

    def _year_reward(self, year: int) -> float:
        """The absolute reward of a year that did not end the trial (see the module docstring)."""
        run, profile, household = self._run, self.profile, self._household
        assert run is not None and profile is not None and household is not None
        reference = self.cache.reference(household)
        count, total = run.shortfall_so_far()
        consumption, shortfall = _year_terms(
            profile, reference, run.first_year, run.first_month, year, run.consumed(year), count, total
        )
        change = shortfall - self._shortfall_paid
        self._shortfall_paid = shortfall
        return float(consumption + change)

    # --- observation -----------------------------------------------------------------------------

    def _features(self, model: Any) -> np.ndarray:
        run, levers, observation, profile = self._run, self._levers, self._observation, self.profile
        assert run is not None and levers is not None and observation is not None and profile is not None
        year = int(model.year)
        living = [p for p in model.household.people.values() if not p.is_deceased]
        spending = observation.spending
        funding = observation.funding
        income = sum(
            float(job.salary.base) for p in living for job in p.jobs if not job.retired and job.salary is not None
        )
        debt = sum(float(p.outstanding_debt_balance) for p in living)
        unpaid = sum(max(float(p.debt), 0.0) for p in living)
        shares = _class_shares(model, year)
        if year > run.first_year:
            equity = float(model.economy.rate("equity_return", year - 1))
            inflation = float(model.economy.rate("inflation", year - 1))
            real_return = (1.0 + equity / 100.0) / ((1.0 + inflation / 100.0) or 1.0) - 1.0
            last_inflation = inflation / 100.0
        else:
            real_return = last_inflation = 0.0
        prev = self._prev
        monthly = self._monthly
        if monthly:
            month = int(model.month)
            first_year = 1.0 if year == run.first_year else 0.0
            years_elapsed = (year - run.first_year + (month - 1) / 12.0) / _YEARS_SCALE
            years_remaining = (int(model.end_year) - year + 1 - (month - 1) / 12.0) / _YEARS_SCALE
        else:
            first_year = 1.0 if len(levers.observations) == 1 else 0.0
            years_elapsed = (year - run.first_year) / _YEARS_SCALE
            years_remaining = (int(model.end_year) - year + 1) / _YEARS_SCALE
        values = [
            min(funding, _FUNDING_CAP) / _FUNDING_CAP,
            math.log1p(min(funding, _FUNDING_LOG_CAP)) / math.log1p(_FUNDING_LOG_CAP),
            observation.drawdown / 100.0,
            observation.market_drawdown / 100.0,
            math.log(max(observation.market, 1e-12)) / 3.0,
            1.0 if income <= 0 else min(spending / income, _INCOME_RATIO_CAP) / _INCOME_RATIO_CAP,
            1.0 if income <= 0 else 0.0,
            _years_of(debt, spending),
            _years_of(unpaid, spending),
            float(any(home.mortgage is not None and home.mortgage.principal > 0 for p in living for home in p.homes)),
            float(any(float(d.principal) > 0 for p in living for d in p.all_debts)),
            float(any(p.homes for p in living)),
            *shares,
            real_return,
            last_inflation,
            first_year,
            years_elapsed,
            years_remaining,
            len(living) / MAX_ADULTS,
            SPEND_LEVELS[prev["spend"]] / 100.0,
        ]
        household = self._household
        assert household is not None
        for k in range(MAX_ADULTS):
            if k >= len(household.adults):
                values.extend([0.0] * len(_ADULT_FEATURES))
                continue
            person = model.household.people[household.adults[k]]
            alive = not person.is_deceased
            ss = getattr(person, "social_security", None)
            age = float(person.age_years_fractional)
            planned = levers.planned_age(k)
            if planned is None:
                planned = float(person.retirement_age)
            has_job = any(not job.retired for job in person.jobs)
            to_retire = 0.0
            if alive and has_job and not person.retirement_triggered:
                to_retire = max(planned - age, 0.0) / _RETIREMENT_YEARS_SCALE
            alloc = ALLOC_LEVELS[prev[f"alloc:{k}"]]
            values.extend(
                [
                    1.0,
                    float(alive),
                    age / 100.0 if alive else 0.0,
                    float(alive and _works_this_month(person)),
                    float(bool(person.retirement_triggered)),
                    float(ss is not None),
                    float(ss is not None and alive and ss.is_claiming),
                    to_retire,
                    levers.written_equity[k],
                    float(levers.has_alloc_accounts[k]),
                    0.0 if alloc is None else alloc / 100.0,
                    levers.retire_delays(k) / RETIRE_DELAY_CAP_YEARS,
                    float(prev[f"roth:{k}"] == 1),
                    float(levers.roth_ahead(k, year, int(model.month)) if monthly else levers.roth_scheduled(k, year)),
                    float(levers.claim_legal_month(model, k) if monthly else levers.claim_legal(model, k, year)),
                ]
            )
        values.extend(_profile_features(profile))
        if monthly:
            values.extend(self._month_values(model))
            low, high = self.observation_space.low, self.observation_space.high
        else:
            low, high = _LOW, _HIGH
        vector = np.clip(np.asarray(values, dtype=np.float32), low, high)
        self._last_features = vector
        return vector.copy()

    def _month_values(self, model: Any) -> list[float]:
        """The monthly observation's features after :data:`FEATURE_NAMES` (see the module docstring)."""
        run, levers, observation = self._run, self._levers, self._observation
        assert run is not None and levers is not None and observation is not None and self._household is not None
        year, month = int(model.year), int(model.month)
        since = self._months - (self._last_edit_month if self._last_edit_month is not None else 0)
        if month > int(model.first_month_of_year):
            last = (year, month - 1)
        elif year > run.first_year:
            last = (year - 1, 12)
        else:
            last = None
        if last is None:
            real_month = inflation_month = 0.0
        else:
            equity = float(model.economy.monthly_rate("equity_return", *last))
            inflation = float(model.economy.monthly_rate("inflation", *last))
            real_month = (1.0 + equity / 100.0) / ((1.0 + inflation / 100.0) or 1.0) - 1.0
            inflation_month = 12.0 * inflation / 100.0
        living = run.flows.get(year, [0.0, 0.0, 0.0, 0.0, 0.0])[3]
        share = min(living / observation.spending, 2.0) / 2.0 if observation.spending > 0 else 0.0
        values = [
            (month - 1) / 11.0,
            float(bool(model.is_year_start)),
            min(since, _MONTHS_SINCE_CAP) / _MONTHS_SINCE_CAP,
            len(self._edited) / max(1, len(self.edit_slots)),
            real_month * _MONTH_RETURN_SCALE,
            inflation_month,
            levers.month_growth - 1.0,
            share,
            float(year in run.shortfalls),
        ]
        for k in range(MAX_ADULTS):
            present = k < len(self._household.adults)
            values.append(float(present and levers.retire_legal(model, k, year)))
        for bound in self._bound[1:]:
            values.extend(float(v) for v in bound.features(model))
        return values

    def _info(self) -> dict[str, Any]:
        household, model = self._household, self.model
        assert household is not None and model is not None and self.profile is not None
        ages = []
        for pid in household.adults:
            person = model.household.people[pid]
            ages.append(None if person.is_deceased else float(person.age_years_fractional))
        if self._monthly:
            births = tuple(
                (int(model.household.people[pid].birth_year), int(model.household.people[pid].birth_month))
                for pid in household.adults
            )
            earliest = tuple(_earliest_claim(model.household.people[pid]) for pid in household.adults)
            year_masks = self._year_masks
            return {
                "cadence": "month",
                "observation": self._observation,
                "action_mask": np.array(self._masks, dtype=bool, copy=True),
                "adults": household.adults,
                "ages": tuple(ages),
                "births": births,
                "earliest_claims": earliest,
                "slots": self.slots,
                "edit_slots": tuple(slot.name for slot in self.edit_slots),
                "edits": self.edits,
                "edit_ids": dict(self._edit_ids),
                "settings": self.settings(),
                "edits_this_month": tuple(self._month_edits),
                "year": int(model.year),
                "month": int(model.month),
                "first_month_of_year": bool(model.is_year_start),
                "year_observation": self._year_observation,
                "year_masks": None if year_masks is None else np.concatenate(year_masks),
                "as_written": self.as_written_action,
                "household_seed": self.household_seed,
                "household": household.key,
                "trial_seed": self.trial_seed,
                "profile": self.profile.name,
            }
        return {
            "observation": self._observation,
            "action_mask": np.concatenate(self._masks) if self._masks else np.zeros(0, dtype=bool),
            "adults": household.adults,
            "ages": tuple(ages),
            "slots": self.slots,
            "year": int(model.year),
            "as_written": self.as_written_action,
            "household_seed": self.household_seed,
            "household": household.key,
            "trial_seed": self.trial_seed,
            "profile": self.profile.name,
        }


def _years_of(amount: float, spending: float) -> float:
    if amount <= 0:
        return 0.0
    if spending <= 0:
        return 1.0
    return min(math.log1p(amount / spending) / _DEBT_YEARS_SCALE, 1.0)


#: Waterfall classes -> the observation's four shares (cash, taxable, tax-deferred, tax-free).
_CLASS_SHARE = {
    "cash": 0,
    "fixed_income": 0,
    "reserve": 0,
    "taxable": 1,
    "tax_deferred": 2,
    "tax_free_basis": 3,
    "tax_free_earnings": 3,
}


def _class_shares(model: Any, year: int) -> list[float]:
    """Shares of investable balances (the rule executor's measure) by the observation's four classes."""
    from life_model.frame_columns import class_balances

    totals = [0.0, 0.0, 0.0, 0.0]
    registries = model.registries
    for person in model.household.people.values():
        if person.is_deceased:
            continue
        for account in registries.bank_accounts.get_items(person):
            totals[0] += max(float(account.balance), 0.0)
        for account in registries.fixed_income.get_items(person):
            totals[0] += max(float(account.balance), 0.0)
        for account in registries.brokerage_accounts.get_items(person):
            totals[1] += max(float(account.balance), 0.0)
        for account in registries.accounts_by_kind.get_all_items(person):
            if getattr(account.kind, "account_class", None) == "education":
                continue
            for name, amount in class_balances(account, year).items():
                totals[_CLASS_SHARE.get(name, 1)] += max(float(amount), 0.0)
    whole = sum(totals)
    if whole <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [value / whole for value in totals]
