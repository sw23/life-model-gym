# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""What a policy can know about each lever before it acts: the state a household would look up to judge the change.

A mask says that an edit is allowed, not that it is a good idea: refinancing a 4% loan at 7% and a 9% loan at 6% are
equally legal. :data:`FEATURES` gives every family the facts that separate such cases (the loan's rate against last
month's market rate, the match left unclaimed, the room left under a yearly limit, the cash above the reserve), and
:class:`~life_model_gym.envs.levers.provider.RegistryProvider` adds them to the monthly observation, slot by slot:

* ``<slot>_present``: the slot has a target in this household;
* ``<slot>_setting`` (standing families): the value in force, as its place in the family's list, 0 to 1;
* ``<slot>_<name>``: the family's own facts below.

**Rules.** A feature reads the model as it stands between two months. It never changes it, never draws a random
number and never asks the economy for a month or a year not yet simulated (the market rate is last month's). Money is
measured against the household's written living spending (:func:`years`), so nothing carries its scale. A slot without
a target is all zeros. Each value is clipped to -1..1.

A family whose decision rests only on what the base observation already holds (``spend``, ``order``) has no facts of its
own; its setting is still reported.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from .base import LiveLever

__all__ = ["FEATURES", "family_features", "feature_suffixes", "years"]

#: ``years`` reaches 1 at this many years of spending (as the environment's debt features do).
_YEARS_CAP = 50.0
_TERM_MONTHS = 360.0
_AHEAD_YEARS = 10.0


def years(lever: LiveLever, amount: float) -> float:
    """``amount`` in years of the household's written living spending, on a log scale: 0 at nothing, 1 at fifty."""
    spending = lever.ctx.written_spending()
    if amount <= 0:
        return 0.0
    if spending <= 0:
        return 1.0
    return min(math.log1p(amount / spending) / math.log1p(_YEARS_CAP), 1.0)


def _share(part: float, whole: float) -> float:
    return min(max(float(part) / float(whole), 0.0), 1.0) if whole > 0 else 0.0


def _agent(lever: Any, target: str) -> Any:
    return lever.ctx.household.items[target]


def _pay(job: Any) -> float:
    return 0.0 if job is None or job.retired else float(job.salary.base)


def _spare_cash(lever: Any, person: Any, months: int = 6) -> float:
    """The person's spendable cash above ``months`` of spending."""
    return max(0.0, float(person.usable_bank_balance) - lever.ctx.months_of_spending(months))


def _room(account: Any) -> float:
    """Share of the year's contribution limit still open."""
    limit = float(account.annual_contribution_limit())
    return _share(float(account.remaining_contribution_room()), limit)


# --- contributions --------------------------------------------------------------------------------


def _k401(lever: Any, target: str) -> tuple[float, ...]:
    pid, account = lever._targets[target]
    job, person = account.job, lever.ctx.person(pid)
    pay = _pay(job)
    if pay <= 0 or person.is_deceased:
        return (0.0,) * 5
    pretax, roth = float(account.pretax_contrib_percent), float(account.roth_contrib_percent)
    # The match is judged on a full year at the election in force and on a year at the plan's whole matched share.
    matched = 100.0 if account.match_tiers is None else sum(width for _, width in account.match_tiers)
    now = account.employer_match((pretax + roth) / 100 * pay, pay)
    unclaimed = max(0.0, account.employer_match(matched / 100 * pay, pay) - now)
    return (pretax / 25, roth / 25, 10 * unclaimed / pay, _elective_room(person), years(lever, pay))


def _elective_room(person: Any) -> float:
    from life_model.countries.us.agents.job401k import elective_deferrals_ytd

    year = person.model.year
    limit = float(person.model.year_config.get_job_401k_contrib_limit(person.age_in(year)))
    return _share(limit - float(elective_deferrals_ytd(person)), limit)


def _ira(lever: Any, target: str) -> tuple[float, ...]:
    kinds = lever._targets[target]
    first = [accounts[0][1] for accounts in kinds.values() if accounts]
    trad, roth = (sum(float(a.balance) for _, a in kinds[k]) for k in ("traditional_ira", "roth_ira"))
    return (
        max((_room(a) for a in first), default=0.0),
        years(lever, trad),
        years(lever, roth),
        years(lever, _spare_cash(lever, lever.ctx.person(target))),
    )


def _hsa(lever: Any, target: str) -> tuple[float, ...]:
    account = lever._targets[target][1]
    return (_room(account), years(lever, float(account.balance)))


def _aftertax(lever: Any, target: str) -> tuple[float, ...]:
    account = lever._targets[target][1]
    return (float(account.after_tax_contrib_percent) / 25, years(lever, _pay(account.job)))


def _sep(lever: Any, target: str) -> tuple[float, ...]:
    return (years(lever, _pay(lever._targets[target])),)


def _college(lever: Any, target: str) -> tuple[float, ...]:
    pid, account = lever._targets[target]
    return (years(lever, float(account.balance)), years(lever, _spare_cash(lever, lever.ctx.person(pid))))


# --- cash -----------------------------------------------------------------------------------------


def _sweep(lever: Any, target: str) -> tuple[float, ...]:
    person = lever.ctx.person(target)
    return (years(lever, float(person.usable_bank_balance)),)


def _save(lever: Any, target: str) -> tuple[float, ...]:
    person = lever.ctx.person(target)
    pay = sum(_pay(job) for job in person.jobs if job.kind == "w2")
    return (years(lever, pay), years(lever, _spare_cash(lever, person)))


_DEFERRED = ("traditional_ira",)
_TAX_FREE = ("roth_ira", "hsa", "529")


def _lump(lever: Any, target: str) -> tuple[float, ...]:
    pid, kind, account = lever._targets[target]
    spare = _spare_cash(lever, lever.ctx.person(pid))
    room = lever._room(account)
    fits = 1.0 if math.isinf(room) else _share(room, spare) if spare > 0 else 0.0
    return (years(lever, spare), fits, float(kind in _DEFERRED), float(kind in _TAX_FREE), float(kind == "brokerage"))


def _floor(lever: Any, target: str) -> tuple[float, ...]:
    registries = lever.ctx.model.registries
    held = sum(
        float(a.balance) for name in lever._REGISTRIES[target] for a in getattr(registries, name).get_all_items()
    )
    return (years(lever, held),)


# --- debt -----------------------------------------------------------------------------------------


def _loan(lever: Any, loan: Any) -> tuple[float, float, float]:
    """A loan's rate (1 at 20%), balance and months left (1 at thirty years)."""
    if loan is None or float(loan.principal) <= 0:
        return (0.0, 0.0, 0.0)
    left = float(getattr(loan, "remaining_months", 0) or 0) / _TERM_MONTHS
    return (float(loan.yearly_interest_rate) / 20, years(lever, float(loan.principal)), left)


def _extra(lever: Any, target: str) -> tuple[float, ...]:
    owner, loan = next((o, x) for ref, o, _, x in lever.ctx.loans() if ref == target)
    person = lever.ctx.person(owner)
    return (*_loan(lever, loan), 0.0 if person is None else years(lever, _spare_cash(lever, person)))


def _prepay(lever: Any, target: str) -> tuple[float, ...]:
    owner, home = lever._homes()[target]
    return (*_loan(lever, home.mortgage), years(lever, _spare_cash(lever, lever.ctx.person(owner))))


def _refi(lever: Any, target: str) -> tuple[float, ...]:
    home = _agent(lever, target)
    loan = _loan(lever, home.mortgage)
    if not loan[1] or home.sold:
        return (0.0,) * 4
    # What the lower rate saves in a year, in shares of spending, against the closing costs it adds to the loan.
    gap = lever.rate_gap(target)
    saved = gap / 100 * float(home.mortgage.principal)
    costs = lever.costs(target)
    return (gap / 5, loan[1], loan[2], min(max(saved / costs, -1.0), 1.0) if costs > 0 else 0.0)


def _card(lever: Any, target: str) -> tuple[float, ...]:
    card = lever._targets[target][1]
    return (float(card.yearly_interest_rate) / 40, years(lever, float(card.balance)))


def _heloc(lever: Any, target: str) -> tuple[float, ...]:
    line = _agent(lever, target)
    return (float(line.yearly_interest_rate) / 20, years(lever, float(line.get_available_credit())))


# --- investments ----------------------------------------------------------------------------------


def _equity(accounts: list[Any]) -> tuple[float, float]:
    """The balance-weighted equity share of ``accounts`` now (their plain mean while all are empty), and their
    balance."""
    from life_model_gym.envs.spec_env import _equity_share

    return float(_equity_share(accounts)), sum(float(a.balance) for a in accounts)


def _alloc(lever: Any, target: str) -> tuple[float, ...]:
    share, balance = _equity([account for account, _ in lever._accounts(target)])
    return (share, years(lever, balance))


def _location(lever: Any, target: str) -> tuple[float, ...]:
    account = lever._targets[target][1]
    share, balance = _equity([account])
    registries = lever.ctx.model.registries
    deferred = account in registries.traditional_iras.get_all_items() or (
        account in registries.job_401k_accounts.get_all_items() and account.pretax_balance >= account.roth_balance
    )
    taxable = account in registries.brokerage_accounts.get_all_items()
    return (share, years(lever, balance), float(deferred), float(taxable))


# --- retirement ------------------------------------------------------------------------------------


def _claim(lever: Any, target: str) -> tuple[float, ...]:
    person = lever.ctx.person(target)
    record = person.social_security
    if person.is_deceased or record is None or record.is_claiming:
        return (0.0, 0.0)
    year, month = record.claim_period
    model = lever.ctx.model
    ahead = max(0.0, (year - model.year) + (month - model.month) / 12)
    return (ahead / _AHEAD_YEARS, max(0.0, float(person.age_years_fractional) - 62) / 8)


def _retire(lever: Any, target: str) -> tuple[float, ...]:
    from life_model_gym.actions.steps import RETIRE_DELAY_CAP_YEARS

    person = lever.ctx.person(target)
    if person.is_deceased or person.retirement_triggered:
        return (0.0, 0.0, 0.0)
    _, _, rule, state = lever._rule(target)
    months = lever._months.get(target, 0)
    if rule is None:
        ahead, used = 0.0, 0.0
    else:
        ahead = max(0.0, lever._due_index(person, lever._due_months(rule, state, months)) - lever._now()) / 12
        used = (state.delays + months / 12) / RETIRE_DELAY_CAP_YEARS
    return (ahead / _AHEAD_YEARS, used, years(lever, sum(_pay(job) for job in person.jobs)))


def _roth(lever: Any, target: str) -> tuple[float, ...]:
    person = lever.ctx.person(target)
    if person.is_deceased:
        return (0.0,) * 4
    year = int(lever.ctx.model.year)
    return (
        years(lever, lever._pretax(person)),
        float((target, year) in lever._filled),
        years(lever, sum(_pay(job) for job in person.jobs)),
        years(lever, _spare_cash(lever, person)),  # what could pay the conversion's tax
    )


def _pension(lever: Any, target: str) -> tuple[float, ...]:
    pid, pension = lever._targets[target]
    person = lever.ctx.person(pid)
    if person.is_deceased:
        return (0.0, 0.0, 0.0)
    ahead = max(0.0, float(pension.start_age or person.age) - float(person.age_years_fractional))
    spouse = person.spouse
    return (
        ahead / _AHEAD_YEARS,
        years(lever, float(pension.benefit_amount or 0.0)),
        float(spouse is not None and not spouse.is_deceased),
    )


# --- spending, work and housing -------------------------------------------------------------------


def _line(lever: Any, target: str) -> tuple[float, ...]:
    line = lever._line(target)
    active = line is not None and line.active(int(lever.ctx.model.year))
    return (_share(line.annual_amount, lever.ctx.written_spending()) if active else 0.0,)


def _due(lever: Any, events: list[Any]) -> float:
    """Years to the first of the scheduled ``events`` (1 at ten)."""
    model = lever.ctx.model
    schedule = lever.ctx.household.life_events
    first = min(e.year * 12 + schedule.due_month(e) for e in events)
    return max(0.0, first - model.year * 12 - model.month) / 12 / _AHEAD_YEARS


def _purchase(lever: Any, target: str) -> tuple[float, ...]:
    from life_model_gym.actions.rules import _source

    ahead = lever._ahead(target)
    if not ahead:
        return (0.0, 0.0)
    amount = _source(ahead[0], "amount") or _source(ahead[0], "amount_annual") or 0.0
    return (_due(lever, ahead), years(lever, float(amount) * len(ahead)))


def _buy(lever: Any, target: str) -> tuple[float, ...]:
    ahead = lever._ahead(target)
    if not ahead:
        return (0.0, 0.0, 0.0)
    source = ahead[0].spec_source
    home = lever._home_of(source)
    buyer = lever.ctx.person(source.person)
    return (
        _due(lever, ahead),
        years(lever, float(home.purchase_price)),
        _share(float(buyer.usable_bank_balance), float(home.down_payment)),
    )


def _parttime(lever: Any, target: str) -> tuple[float, ...]:
    return (years(lever, _pay(_agent(lever, target))), float(target in lever._cut))


def _new_job(lever: Any, target: str) -> tuple[float, ...]:
    return (years(lever, lever.last_base(target)), float(lever._active(target) is not None))


def _home(lever: Any, target: str) -> tuple[float, ...]:
    from .builder_families import _net_proceeds

    home = _agent(lever, target)
    if home.sold:
        return (0.0, 0.0)
    value = float(home.home_value)
    return (years(lever, value), _share(_net_proceeds(lever.ctx, home), value))


def _state(lever: Any, target: str) -> tuple[float, ...]:
    mover = lever._mover()
    return (float(mover is not None and mover[1].residence.region in lever.values),)


#: Family -> (its facts' names, how to read them for a target).
FEATURES: dict[str, tuple[tuple[str, ...], Callable[[Any, str], tuple[float, ...]]]] = {
    "k401": (("pretax_pct", "roth_pct", "unclaimed_match", "room", "pay"), _k401),
    "ira": (("room", "traditional", "roth", "spare_cash"), _ira),
    "hsa": (("room", "balance"), _hsa),
    "sweep": (("cash",), _sweep),
    "extra": (("rate", "balance", "term", "spare_cash"), _extra),
    "prepay": (("rate", "balance", "term", "spare_cash"), _prepay),
    "save": (("pay", "spare_cash"), _save),
    "lump": (("spare_cash", "fits", "deferred", "tax_free", "taxable"), _lump),
    "card": (("rate", "balance"), _card),
    "college": (("balance", "spare_cash"), _college),
    "aftertax": (("pct", "pay"), _aftertax),
    "line": (("share",), _line),
    "purchase": (("due", "cost"), _purchase),
    "floor": (("held",), _floor),
    "sep": (("pay",), _sep),
    "pension": (("due", "benefit", "spouse"), _pension),
    "alloc": (("equity", "balance"), _alloc),
    "location": (("equity", "balance", "deferred", "taxable"), _location),
    "claim": (("due", "since_62"), _claim),
    "retire": (("due", "delays", "pay"), _retire),
    "roth": (("pretax", "filled", "pay", "spare_cash"), _roth),
    "parttime": (("pay", "cut"), _parttime),
    "bridge": (("last_pay", "active"), _new_job),
    "rework": (("last_pay", "active"), _new_job),
    "sell": (("value", "equity"), _home),
    "downsize": (("value", "equity"), _home),
    "state": (("no_income_tax",), _state),
    "buy": (("due", "price", "down_payment_held"), _buy),
    "heloc": (("rate", "credit"), _heloc),
    "refi": (("rate_gap", "balance", "term", "yearly_saving_to_costs"), _refi),
}


def feature_suffixes(family: str, standing: bool) -> tuple[str, ...]:
    """The names a slot of ``family`` adds after its own."""
    own = FEATURES[family][0] if family in FEATURES else ()
    return ("present", *(("setting",) if standing else ()), *own)


def family_features(lever: LiveLever, target: str) -> tuple[float, ...]:
    """The family's own facts for ``target`` now, clipped to -1..1."""
    if lever.family not in FEATURES:
        return ()
    return tuple(min(max(float(v), -1.0), 1.0) for v in FEATURES[lever.family][1](lever, target))
