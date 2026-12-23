# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The live lever families: contributions (``k401``, ``ira``, ``hsa``), the cash sweep (``sweep``), debt
(``extra``, ``prepay``), the withdrawal order (``order``), taxable saving from pay (``save``), one-time
moves of surplus cash into an account (``lump``) and a credit card's payments (``card``).

The first seven are the static families of :mod:`life_model_gym.actions.steps` of the same names made live: an edit made before the
first simulated month does what :func:`life_model_gym.actions.compile.compile_plan` compiles ``<edit>@now`` to, and an edit made
later does, from the month about to be simulated, what the engine's dated event for the action does when it fires
(``save``, ``lump`` and ``card`` have no static family yet: the first two are the engine's ``change_contribution``
and ``contribute`` events made live, ``card`` the card's ``payment_strategy`` field). See
``docs/levers.md`` for each family's timing and how the year's limits and the return treat a change in
the middle of a year.
"""

import math
from typing import Any, ClassVar

from life_model.spec import schema as s

from life_model_gym.actions.steps import FAMILIES, HOUSEHOLD, WITHDRAWAL_ORDERS, item_ref, normalized_order, people

from .base import LiveLever, register

__all__ = [
    "CardLever",
    "ExtraLever",
    "HsaLever",
    "IraLever",
    "K401Lever",
    "LumpLever",
    "OrderLever",
    "PrepayLever",
    "SaveLever",
    "SweepLever",
]

#: Medicare age, from which HSA contributions stop (as :data:`life_model_gym.actions.steps.HSA_LAST_AGE`).
HSA_LAST_AGE = 65
#: Months of written living spending a ``prepay`` edit leaves in the bank (as
#: :data:`life_model_gym.actions.compile.PREPAY_FLOOR_MONTHS`).
PREPAY_FLOOR_MONTHS = 6
#: Account kinds an ``ira`` edit funds.
IRA_KINDS = ("traditional_ira", "roth_ira")
_IRA_KIND = {"trad": "traditional_ira", "roth": "roth_ira"}


def _handler(name: str):
    """An engine event handler of :mod:`life_model.spec.events` (see :mod:`life_model_gym.envs.levers.context`)."""
    from life_model.spec import events

    return getattr(events, name)


def _working(person: Any) -> bool:
    """Whether the person has a job or business not yet retired from."""
    return any(not job.retired for job in person.jobs)


def _w2_working(person: Any) -> bool:
    return any(job.kind == "w2" and not job.retired for job in person.jobs)


def _plans_into(person: Any, account: Any) -> list[Any]:
    return [plan for plan in person.contribution_plans if plan.account is account]


def _is_us(ctx, person_id: str) -> bool:
    from life_model_gym.actions.steps import is_us_person, person_by_id

    spec_person = person_by_id(ctx.data, person_id)
    return spec_person is not None and is_us_person(ctx.data, spec_person)


_BUCKETS = ("pretax", "roth", "after_tax")


def _plan_state(person: Any, accounts: list[Any]) -> tuple:
    """The person's contribution plans into ``accounts`` (each with its amount and rate) and the accounts' payroll
    elections: what :func:`_restore_plans` puts back."""
    plans = tuple(
        (plan, plan.amount_annual, plan.pct_of_pay)
        for plan in person.contribution_plans
        if any(plan.account is a for a in accounts)
    )
    elections = tuple(
        (account, bucket, float(getattr(account, f"{bucket}_contrib_percent")))
        for account in accounts
        for bucket in _BUCKETS
        if hasattr(account, f"{bucket}_contrib_percent")
    )
    return plans, elections


def _plans_match(person: Any, accounts: list[Any], state: tuple) -> bool:
    plans, elections = state
    now = _plan_state(person, accounts)[0]
    if {(id(p), a, r) for p, a, r in now} != {(id(p), a, r) for p, a, r in plans}:
        return False
    planned = {(id(p.account), p.bucket) for p, _, _ in plans}
    # A bucket with a plan takes its election from the plan (each January, and each month for a windowed plan).
    return all(
        float(getattr(account, f"{bucket}_contrib_percent")) == pct
        for account, bucket, pct in elections
        if (id(account), bucket) not in planned
    )


def _restore_plans(person: Any, accounts: list[Any], state: tuple) -> None:
    plans, elections = state
    for account in accounts:
        person.remove_contribution_plan(account)
    for plan, amount, rate in plans:
        plan.amount_annual, plan.pct_of_pay = amount, rate
        person.add_contribution_plan(plan)
    planned = {(id(p.account), p.bucket) for p, _, _ in plans}
    for account, bucket, pct in elections:
        if (id(account), bucket) not in planned:
            account.set_election(bucket, pct)


def _contribution_events(ctx, accounts: list[Any]) -> bool:
    """Whether a dated spec event changes or stops a contribution into one of ``accounts``."""
    keys = {ctx.key_of(account) for account in accounts}
    return any(
        event.get("action") in ("change_contribution", "stop_contribution") and event.get("account") in keys
        for event in ctx.data.get("events") or []
    )


# --------------------------------------------------------------------------------------------------
# Contributions
# --------------------------------------------------------------------------------------------------


@register
class K401Lever(LiveLever):
    """``k401:<401k>:<pct>,<route>``: defer ``pct``% of plan pay (``max``: the year's elective-deferral limit) to the
    401(k)'s pre-tax (``pre``) or Roth (``roth``) bucket and stop the other bucket (``0,pre``: stop both).

    Carried out by the engine's ``stop_contribution`` and ``change_contribution`` handlers, as the compiled
    ``k401:...@age`` / ``@y`` events are; the deferral reaches the paycheck of the month about to be simulated."""

    family = "k401"
    values = tuple(",".join(params) for params in FAMILIES["k401"].grid())

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, tuple[str, Any]] = {}
        for pid in ctx.person_ids():
            if not _is_us(ctx, pid):
                continue
            for ref, account in ctx.accounts_of_kind(pid, ("401k",)):
                # A W-2 job's plan, as the static family's (a solo 401(k) is contributed on the year's profit).
                if getattr(getattr(account, "job", None), "kind", None) == "w2":
                    self._targets[ref] = (pid, account)

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        pid, account = self._targets[target]
        person = self.ctx.person(pid)
        if person.is_deceased or account.job.retired:
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        pid, account = self._targets[target]
        person = self.ctx.person(pid)
        rates = {}
        for bucket in ("pretax", "roth"):
            plan = next((p for p in _plans_into(person, account) if p.bucket == bucket), None)
            if plan is None:
                rates[bucket] = float(getattr(account, f"{bucket}_contrib_percent"))
            elif plan.has_window:
                return None
            elif plan.amount_annual == "max":
                rates[bucket] = "max"
            elif plan.pct_of_pay is not None:
                rates[bucket] = float(plan.pct_of_pay)
            else:
                return None
        pre, roth = rates["pretax"], rates["roth"]
        if pre == 0 and roth == 0:
            return "0,pre"
        for value, route, other in ((pre, "pre", roth), (roth, "roth", pre)):
            if other != 0 or value == 0:
                continue
            token = "max" if value == "max" else _grid_pct(value)
            if token is not None and f"{token},{route}" in self.values:
                return f"{token},{route}"
        return None

    def apply(self, target: str, value: str) -> None:
        pid, account = self._targets[target]
        person = self.ctx.person(pid)
        key = self.ctx.key_of(account)
        pct, route = value.split(",")
        stop, change = _handler("_stop_contribution"), _handler("_change_contribution")
        if pct == "0":
            stop(self.ctx.host, person, _event(s.StopContributionEvent, pid, account=key, bucket=None))
            return
        bucket = "pretax" if route == "pre" else "roth"
        other = "roth" if bucket == "pretax" else "pretax"
        fields: dict[str, Any] = {"account": key, "bucket": bucket, "max_out": pct == "max", "pay_pct": None}
        if pct != "max":
            fields["pay_pct"] = float(pct)
        change(self.ctx.host, person, _event(s.ChangeContributionEvent, pid, **fields))
        stop(self.ctx.host, person, _event(s.StopContributionEvent, pid, account=key, bucket=other))

    def snapshot(self, target: str) -> Any:
        pid, account = self._targets[target]
        return _plan_state(self.ctx.person(pid), [account])

    def matches(self, target: str, snapshot: Any) -> bool:
        pid, account = self._targets[target]
        return _plans_match(self.ctx.person(pid), [account], snapshot)

    def restore(self, target: str, snapshot: Any) -> None:
        pid, account = self._targets[target]
        _restore_plans(self.ctx.person(pid), [account], snapshot)

    def restorable(self, target: str) -> bool:
        return not _contribution_events(self.ctx, [self._targets[target][1]])


def _grid_pct(value: float) -> str | None:
    for token in ("6", "10", "15"):
        if value == float(token):
            return token
    return None


def _event(cls, person_id: str, **fields) -> Any:
    """A spec event of ``cls`` for a handler (see :mod:`life_model_gym.envs.levers.context`)."""
    action = cls.model_fields["action"].annotation.__args__[0]
    return cls.model_construct(action=action, person=person_id, at=s.At.model_construct(), **fields)


@register
class IraLever(LiveLever):
    """``ira:<person>:<kind>``: contribute the year's IRA limit from the bank to the person's first traditional
    (``trad``) or Roth (``roth``) IRA, replacing every other IRA contribution plan of theirs; ``off`` stops them all.

    Carried out by the engine's ``stop_contribution`` (each other IRA of the person with a plan) and
    ``change_contribution`` (``max_out``) handlers; a plain monthly plan already on the chosen IRA is changed in place,
    as the event changes it, and any other plan on it is replaced. The IRA must exist in the model (:func:`life_model_gym.envs.levers.lever_ready_spec` opens an empty
    one of each kind, as ``compile_plan`` opens one when the person has none)."""

    family = "ira"
    values = ("trad", "roth", "off")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, dict[str, list[tuple[str, Any]]]] = {}
        for pid in ctx.person_ids():
            if not _is_us(ctx, pid):
                continue
            kinds = {kind: ctx.accounts_of_kind(pid, (kind,)) for kind in IRA_KINDS}
            if kinds["traditional_ira"] or kinds["roth_ira"]:
                self._targets[pid] = kinds

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        person = self.ctx.person(target)
        if person.is_deceased or not _working(person):
            return ()
        kinds = self._targets[target]
        return tuple(v for v in self.values if v == "off" or kinds[_IRA_KIND[v]])

    def _accounts(self, target: str) -> list[Any]:
        return [account for kind in IRA_KINDS for _, account in self._targets[target][kind]]

    def current(self, target: str) -> str | None:
        person = self.ctx.person(target)
        plans = [plan for account in self._accounts(target) for plan in _plans_into(person, account)]
        if not plans:
            return "off"
        if len(plans) == 1 and plans[0].amount_annual == "max" and not plans[0].has_window:
            first = {k: accounts[0][1] for k, accounts in self._targets[target].items() if accounts}
            if plans[0].account is first.get("traditional_ira"):
                return "trad"
            if plans[0].account is first.get("roth_ira"):
                return "roth"
        return None

    def apply(self, target: str, value: str) -> None:
        person = self.ctx.person(target)
        stop, change = _handler("_stop_contribution"), _handler("_change_contribution")
        chosen = None if value == "off" else self._targets[target][_IRA_KIND[value]][0][1]
        for account in self._accounts(target):
            plans = _plans_into(person, account)
            # The chosen IRA's own plan is changed in place, as the event does, unless it is not a plain monthly
            # plan (a window or some months only), which is replaced, as compile_plan replaces it.
            keep = account is chosen and all(not p.has_window and len(p.months) == 12 for p in plans)
            if plans and not keep:
                stop(self.ctx.host, person, _event(s.StopContributionEvent, target, account=self.ctx.key_of(account)))
        if chosen is None:
            return
        fields = {"account": self.ctx.key_of(chosen), "max_out": True, "pay_pct": None, "bucket": None}
        change(self.ctx.host, person, _event(s.ChangeContributionEvent, target, **fields))

    def snapshot(self, target: str) -> Any:
        return _plan_state(self.ctx.person(target), self._accounts(target))

    def matches(self, target: str, snapshot: Any) -> bool:
        return _plans_match(self.ctx.person(target), self._accounts(target), snapshot)

    def restore(self, target: str, snapshot: Any) -> None:
        _restore_plans(self.ctx.person(target), self._accounts(target), snapshot)

    def restorable(self, target: str) -> bool:
        return not _contribution_events(self.ctx, self._accounts(target))


@register
class HsaLever(LiveLever):
    """``hsa:<hsa>:max``: contribute the year's HSA limit, through payroll while the person has a W-2 job, else from
    the bank (a payroll contribution plan, as the builder makes one); ``0`` stops the HSA's contributions."""

    family = "hsa"
    values = ("max", "0")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, tuple[str, Any]] = {}
        for pid in ctx.person_ids():
            if not _is_us(ctx, pid):
                continue
            for ref, account in ctx.accounts_of_kind(pid, ("hsa",)):
                self._targets[ref] = (pid, account)

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        pid, _ = self._targets[target]
        person = self.ctx.person(pid)
        if person.is_deceased or person.age >= HSA_LAST_AGE or not _working(person):
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        pid, account = self._targets[target]
        plans = _plans_into(self.ctx.person(pid), account)
        if not plans:
            return "0"
        if len(plans) == 1 and plans[0].amount_annual == "max" and not plans[0].has_window:
            return "max"
        return None

    def apply(self, target: str, value: str) -> None:
        from life_model.policies import MAX, ContributionPlan

        pid, account = self._targets[target]
        person = self.ctx.person(pid)
        if value == "0":
            stop = _handler("_stop_contribution")
            stop(self.ctx.host, person, _event(s.StopContributionEvent, pid, account=self.ctx.key_of(account)))
            return
        source = "payroll" if _w2_working(person) else "bank"
        person.add_contribution_plan(ContributionPlan(account, amount_annual=MAX, source=source))

    def snapshot(self, target: str) -> Any:
        pid, account = self._targets[target]
        return _plan_state(self.ctx.person(pid), [account])

    def matches(self, target: str, snapshot: Any) -> bool:
        pid, account = self._targets[target]
        return _plans_match(self.ctx.person(pid), [account], snapshot)

    def restore(self, target: str, snapshot: Any) -> None:
        pid, account = self._targets[target]
        _restore_plans(self.ctx.person(pid), [account], snapshot)

    def restorable(self, target: str) -> bool:
        return not _contribution_events(self.ctx, [self._targets[target][1]])


# --------------------------------------------------------------------------------------------------
# The cash sweep
# --------------------------------------------------------------------------------------------------


@register
class SweepLever(LiveLever):
    """``sweep:<person>:<n>``: once a year (at the year end) sweep the person's bank cash above a floor of ``n``
    months of the household's written living spending, as it is when the edit is made (rounded to 100), into their
    first brokerage account; ``off`` ends the sweep. Before the first month the floor is the one ``compile_plan``
    writes (``n`` months of the starting spending)."""

    family = "sweep"
    values = ("3", "6", "12", "off")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, Any] = {}
        #: person -> (value, policy object this lever installed)
        self._installed: dict[str, tuple[str, Any]] = {}
        for p in people(ctx.data):
            pid = str(p["id"])
            banks = [a for _, a in ctx.accounts_of_kind(pid, ("bank",)) if not getattr(a, "reserve", False)]
            brokerages = ctx.accounts_of_kind(pid, ("brokerage",))
            if banks and brokerages:
                self._targets[pid] = brokerages[0][1]

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        person = self.ctx.person(target)
        if person.is_deceased or self.ctx.written_spending() <= 0:
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        policy = self.ctx.person(target).savings_policy
        if policy is None:
            return "off"
        installed = self._installed.get(target)
        if installed is not None and installed[1] is policy:
            return installed[0]
        if (
            policy.sweep_to is self._targets[target]
            and policy.source_bank is None
            and policy.start_year is None
            and policy.end_year is None
        ):
            for value in self.values[:-1]:
                if policy.cash_floor == self.ctx.months_of_spending(int(value)):
                    return value
        return None

    def floor(self, value: str) -> float:
        """The cash floor an edit to ``value`` sets now."""
        return self.ctx.months_of_spending(int(value))

    def apply(self, target: str, value: str) -> None:
        from life_model.policies import SavingsPolicy

        person = self.ctx.person(target)
        if value == "off":
            person.savings_policy = None
            self._installed.pop(target, None)
            return
        policy = SavingsPolicy(cash_floor=self.floor(value), sweep_to=self._targets[target])
        person.savings_policy = policy
        self._installed[target] = (value, policy)

    def snapshot(self, target: str) -> Any:
        return self.ctx.person(target).savings_policy

    def matches(self, target: str, snapshot: Any) -> bool:
        return self.ctx.person(target).savings_policy is snapshot

    def restore(self, target: str, snapshot: Any) -> None:
        self.ctx.person(target).savings_policy = snapshot
        self._installed.pop(target, None)


# --------------------------------------------------------------------------------------------------
# Debt
# --------------------------------------------------------------------------------------------------


def _loan_open(holder: Any, loan: Any) -> bool:
    from life_model.housing.home import Home

    if loan is None or float(loan.principal) <= 0:
        return False
    if isinstance(holder, Home):
        return not holder.sold and not holder.person.is_deceased
    return not loan.person.is_deceased


@register
class ExtraLever(LiveLever):
    """``extra:<loan>:<monthly>``: pay ``monthly`` extra principal on a mortgage (targeted through its home), car or
    student loan every month with the scheduled payment; ``0`` stops; ``all`` pays the remaining principal with this
    month's payment (a payoff, drawn through the household waterfall like any bill). Homes an event buys later are
    targets once bought (by their id)."""

    family = "extra"
    values = ("0", "100", "250", "500", "1000", "all")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._set: dict[str, str] = {}

    def _loans(self) -> dict[str, tuple[Any, Any]]:
        return {ref: (holder, loan) for ref, _, holder, loan in self.ctx.loans()}

    def targets(self) -> list[str]:
        return list(self._loans())

    def legal_values(self, target: str) -> tuple[str, ...]:
        holder, loan = self._loans()[target]
        if not _loan_open(holder, loan) or getattr(loan, "prepayment_privilege", None) is not None:
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        _, loan = self._loans()[target]
        extra = float(loan.extra_principal_monthly)
        if self._set.get(target) == "all" and extra != 0 and extra not in (100.0, 250.0, 500.0, 1000.0):
            return "all"
        for value in self.values[:-1]:
            if extra == float(value):
                return value
        return None

    def apply(self, target: str, value: str) -> None:
        _, loan = self._loans()[target]
        loan.extra_principal_monthly = float(loan.principal) if value == "all" else float(value)
        self._set[target] = value

    def snapshot(self, target: str) -> Any:
        return float(self._loans()[target][1].extra_principal_monthly)

    def matches(self, target: str, snapshot: Any) -> bool:
        return float(self._loans()[target][1].extra_principal_monthly) == snapshot

    def restore(self, target: str, snapshot: Any) -> None:
        self._loans()[target][1].extra_principal_monthly = float(snapshot)
        self._set.pop(target, None)


@register
class PrepayLever(LiveLever):
    """``prepay:<home>:<frac>``: once, at the end of this month (after its bills), pay ``frac``% of the bank cash
    above a floor of six months of written living spending and the tax holdback onto the home's mortgage: the
    engine's ``prepay_mortgage`` event, scheduled for this month."""

    family = "prepay"
    values = FAMILIES["prepay"].params[0][1]
    one_time = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self._pending: dict[str, int] = {}

    def _homes(self) -> dict[str, tuple[str, Any]]:
        from life_model.housing.home import Home

        return {
            ref: (owner, holder) for ref, owner, holder, _ in self.ctx.loans() if isinstance(holder, Home) and owner
        }

    def targets(self) -> list[str]:
        return list(self._homes())

    def legal_values(self, target: str) -> tuple[str, ...]:
        _, home = self._homes()[target]
        if not _loan_open(home, home.mortgage) or self._pending.get(target) == self.ctx.month_index:
            return ()
        if self.ctx.written_spending() <= 0:
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        return None

    def event(self, target: str, value: str) -> Any:
        """The ``prepay_mortgage`` spec event an edit to ``value`` schedules now."""
        owner, home = self._homes()[target]
        model = self.ctx.model
        return _event(
            s.MortgagePrepaymentEvent,
            owner,
            home=self.ctx.key_of(home),
            cash_fraction=int(value) / 100.0,
            cash_floor=self.ctx.months_of_spending(PREPAY_FLOOR_MONTHS),
        ).model_copy(
            update={"at": s.At.model_construct(year=int(model.year), month=int(model.month), day=self.ctx.last_day())}
        )

    def apply(self, target: str, value: str) -> None:
        from life_model.lifeevents import LifeEvent

        owner, _ = self._homes()[target]
        event = self.event(target, value)
        person = self.ctx.person(owner)
        model = self.ctx.model
        life_event = LifeEvent(
            int(model.year),
            f"{person.name} prepays the mortgage",
            _handler("_prepay_mortgage"),
            self.ctx.host,
            person,
            event,
            stage="post_step",
            month=int(model.month),
            day=self.ctx.last_day(),
        )
        life_event.spec_source = event
        self.ctx.schedule().add(life_event)
        self._pending[target] = self.ctx.month_index


# --------------------------------------------------------------------------------------------------
# The withdrawal order
# --------------------------------------------------------------------------------------------------


@register
class OrderLever(LiveLever):
    """``order:hh:<order>``: draw savings for bills and taxes in this order from now on: the default (``dflt``),
    Roth first, pre-tax first or taxable first (:data:`life_model_gym.actions.steps.WITHDRAWAL_ORDERS`)."""

    family = "order"
    values = tuple(WITHDRAWAL_ORDERS)

    def targets(self) -> list[str]:
        return [HOUSEHOLD]

    def legal_values(self, target: str) -> tuple[str, ...]:
        return self.values if self.ctx.anyone_alive() else ()

    def current(self, target: str) -> str | None:
        order = normalized_order(list(self.ctx.household.family.withdrawal_order))
        for name, candidate in WITHDRAWAL_ORDERS.items():
            if candidate == order:
                return name
        return None

    def apply(self, target: str, value: str) -> None:
        from life_model.people.payment_unit import DEFAULT_WITHDRAWAL_ORDER

        family = self.ctx.household.family
        family.withdrawal_order = DEFAULT_WITHDRAWAL_ORDER if value == "dflt" else tuple(WITHDRAWAL_ORDERS[value])

    def snapshot(self, target: str) -> Any:
        return self.ctx.household.family.withdrawal_order

    def matches(self, target: str, snapshot: Any) -> bool:
        return tuple(self.ctx.household.family.withdrawal_order) == tuple(snapshot)

    def restore(self, target: str, snapshot: Any) -> None:
        self.ctx.household.family.withdrawal_order = snapshot


# --------------------------------------------------------------------------------------------------
# Saving from pay and from surplus cash
# --------------------------------------------------------------------------------------------------


@register
class SaveLever(LiveLever):
    """``save:<person>:<pct>``: every month, after the month's bills, move ``pct``% of the month's gross W-2 pay from
    the bank into the person's first brokerage account (within the cash left after the tax holdback); ``0`` stops.
    The engine's ``change_contribution`` (``pay_pct`` into a brokerage: a bank-sourced contribution plan) and
    ``stop_contribution`` handlers."""

    family = "save"
    values = ("0", "5", "10", "15")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, Any] = {}
        for p in people(ctx.data):
            pid = str(p["id"])
            brokerages = ctx.accounts_of_kind(pid, ("brokerage",))
            if brokerages and p.get("jobs"):
                self._targets[pid] = brokerages[0][1]

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        person = self.ctx.person(target)
        if person.is_deceased or not _w2_working(person):
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        plans = _plans_into(self.ctx.person(target), self._targets[target])
        if not plans:
            return "0"
        plan = plans[0]
        if len(plans) == 1 and plan.pct_of_pay is not None and not plan.has_window and len(plan.months) == 12:
            for value in self.values[1:]:
                if float(plan.pct_of_pay) == float(value):
                    return value
        return None

    def apply(self, target: str, value: str) -> None:
        person, account = self.ctx.person(target), self._targets[target]
        key = self.ctx.key_of(account)
        if value == "0":
            _handler("_stop_contribution")(self.ctx.host, person, _event(s.StopContributionEvent, target, account=key))
            return
        plans = _plans_into(person, account)
        if any(p.has_window or len(p.months) != 12 or p.pct_of_pay is None for p in plans):
            _handler("_stop_contribution")(self.ctx.host, person, _event(s.StopContributionEvent, target, account=key))
        fields = {"account": key, "pay_pct": float(value), "max_out": False, "bucket": None}
        _handler("_change_contribution")(self.ctx.host, person, _event(s.ChangeContributionEvent, target, **fields))

    def snapshot(self, target: str) -> Any:
        return _plan_state(self.ctx.person(target), [self._targets[target]])

    def matches(self, target: str, snapshot: Any) -> bool:
        return _plans_match(self.ctx.person(target), [self._targets[target]], snapshot)

    def restore(self, target: str, snapshot: Any) -> None:
        _restore_plans(self.ctx.person(target), [self._targets[target]], snapshot)

    def restorable(self, target: str) -> bool:
        return not _contribution_events(self.ctx, [self._targets[target]])


#: Months of written living spending a ``lump`` edit leaves in the bank.
LUMP_FLOOR_MONTHS = 6


#: Fixed-income instruments a ``lump`` buys more of (an I bond is left out: its purchases are capped by the Treasury
#: per year, which the engine does not model).
LUMP_FIXED_INCOME = ("cd", "treasury", "bond_fund")


@register
class LumpLever(LiveLever):
    """``lump:<account>:<frac>``: once, this month, move ``frac``% of the owner's bank cash above a floor of six
    months of written living spending and the tax holdback into the account: a traditional or Roth IRA or an HSA
    (within the year's remaining room), a brokerage account, another of the owner's bank accounts (a savings
    account), a fixed-income holding (more of a CD, Treasury or bond fund not yet matured), a 529 plan (within its
    annual and lifetime room) or a donor-advised fund. The amount is fixed when the edit is made, from the cash at
    that moment; the move is the engine's ``contribute`` event, scheduled for this month's events stage (after the
    month's income, before its bills). Two edits of one month share one surplus."""

    family = "lump"
    values = ("50", "100")
    one_time = True
    KINDS = ("traditional_ira", "roth_ira", "hsa", "brokerage", "bank", "fixed_income", "529", "daf")
    #: Kinds that need a U.S. person.
    US_KINDS = ("traditional_ira", "roth_ira", "hsa", "529")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, tuple[str, str, Any]] = {}
        for pid in ctx.person_ids():
            for kind in self.KINDS:
                if kind in self.US_KINDS and not _is_us(ctx, pid):
                    continue
                accounts = ctx.accounts_of_kind(pid, (kind,))
                if kind == "bank":
                    # The owner's other banks: not a reserve, and not their first spendable bank (the bills').
                    spendable = [(ref, a) for ref, a in accounts if not getattr(a, "reserve", False)]
                    accounts = spendable[1:]
                elif kind == "fixed_income":
                    accounts = [(ref, a) for ref, a in accounts if getattr(a, "kind", None) in LUMP_FIXED_INCOME]
                for ref, account in accounts:
                    self._targets[ref] = (pid, kind, account)
        #: (month index, amount) already committed this month.
        self._committed: tuple[int, float] = (-1, 0.0)
        self._cash_epoch: tuple | None = None
        self._cash: dict[int, float] = {}

    def targets(self) -> list[str]:
        return list(self._targets)

    def kind(self, target: str) -> str:
        """The account kind of ``target`` (a :attr:`KINDS` entry)."""
        return self._targets[target][1]

    def _room(self, account: Any) -> float:
        room = getattr(account, "remaining_contribution_room", None)
        if callable(room):
            return float(room())
        rules = getattr(account, "rules", None)
        if hasattr(account, "lifetime_contribution_limit") and rules is not None and rules.room is not None:
            # A 529 plan: the room left under its annual and lifetime limits (what its own contribute allows).
            return float(
                rules.room.available(
                    account.annual_contribution_limit,
                    account.contributions_this_year,
                    account.lifetime_contribution_limit,
                    account.total_contributions,
                )
            )
        return float("inf")

    def surplus(self, person: Any) -> float:
        """Cash a ``lump`` edit of ``person`` may move this month: their spendable bank cash after the tax holdback
        (:func:`life_model.policies.available_cash_after_tax`), less the floor and what earlier ``lump`` edits of the
        month committed."""
        index, committed = self._committed
        used = committed if index == self.ctx.month_index else 0.0
        floor = self.ctx.months_of_spending(LUMP_FLOOR_MONTHS)
        return max(0.0, self._after_tax(person) - floor - used)

    def _after_tax(self, person: Any) -> float:
        """The person's spendable bank cash after the tax holdback (a pure read of the engine's projection), read
        once per pause: nothing an edit does between two months changes it (a ``lump`` commits cash only when its
        event fires, and the lever counts what the month's edits committed)."""
        from life_model.policies import available_cash_after_tax

        epoch = self.ctx.epoch()
        if self._cash_epoch != epoch:
            self._cash_epoch, self._cash = epoch, {}
        key = id(person)
        if key not in self._cash:
            self._cash[key] = float(available_cash_after_tax(person))
        return self._cash[key]

    def amount(self, target: str, value: str) -> float:
        """The amount an edit to ``value`` moves now (rounded down to cents; at most the account's room)."""
        pid, _, account = self._targets[target]
        wanted = min(self.surplus(self.ctx.person(pid)) * int(value) / 100.0, self._room(account))
        return math.floor(max(0.0, wanted) * 100) / 100.0

    def legal_values(self, target: str) -> tuple[str, ...]:
        pid, kind, account = self._targets[target]
        person = self.ctx.person(pid)
        if person.is_deceased or account.person is not person:
            return ()
        if kind in ("traditional_ira", "roth_ira") and not _working(person):
            return ()
        if kind == "hsa" and (person.age >= HSA_LAST_AGE or not _working(person)):
            return ()
        if kind == "fixed_income" and (getattr(account, "matured", False) or account.is_mature_now):
            return ()
        if kind == "bank" and getattr(account, "reserve", False):
            return ()
        # Legality reads the cash above the floor and the month's earlier lumps, which bounds the surplus from above;
        # the amount (with the tax holdback) is fixed when the edit is applied, so an edit in a month whose holdback
        # takes the whole surplus is legal and moves nothing. The holdback is a pure read, but its projection of the
        # year's tax costs about as much as the rest of the environment's month put together.
        index, committed = self._committed
        used = committed if index == self.ctx.month_index else 0.0
        if person.usable_bank_balance - self.ctx.months_of_spending(LUMP_FLOOR_MONTHS) - used < 2.0:
            return ()
        return self.values if self._room(account) >= 1.0 else ()

    def current(self, target: str) -> str | None:
        return None

    def apply(self, target: str, value: str) -> None:
        from life_model.lifeevents import LifeEvent

        pid, _, account = self._targets[target]
        person = self.ctx.person(pid)
        amount = self.amount(target, value)
        key = self.ctx.key_of(account)
        model = self.ctx.model
        event = _event(s.ContributeEvent, pid, account=key, amount=amount)
        life_event = LifeEvent(
            int(model.year),
            f"{person.name} contributes {model.format_money(amount)}",
            _handler("_contribute"),
            self.ctx.host,
            person,
            key,
            amount,
            month=int(model.month),
        )
        life_event.spec_source = event
        self.ctx.schedule().add(life_event)
        index, committed = self._committed
        self._committed = (self.ctx.month_index, (committed if index == self.ctx.month_index else 0.0) + amount)


# --------------------------------------------------------------------------------------------------
# A credit card's payments
# --------------------------------------------------------------------------------------------------


@register
class CardLever(LiveLever):
    """``card:<card>:<strategy>``: pay a credit card each month at the minimum (``min``), at its own fixed payment
    (``fixed``, the statement's ``payment_monthly``) or in full (``full``: the balance and the month's interest),
    from the month about to be simulated; the card's ``payment_strategy``, which the engine reads each month."""

    family = "card"
    values = ("min", "fixed", "full")
    _STRATEGIES: ClassVar[dict[str, str]] = {"min": "MINIMUM", "fixed": "FIXED", "full": "FULL_BALANCE"}

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, tuple[str, Any]] = {}
        for p in people(ctx.data):
            pid = str(p["id"])
            for index, item in enumerate(p.get("debts") or []):
                if item.get("kind") != "credit_card":
                    continue
                ref = item_ref(p, "debts", index)
                agent = ctx.spec_item_agent(pid, "debts", item)
                if ref is not None and agent is not None:
                    self._targets[ref] = (pid, agent)

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        pid, card = self._targets[target]
        if self.ctx.person(pid).is_deceased:
            return ()
        return self.values if float(card.fixed_payment or 0) > 0 else ("min", "full")

    def current(self, target: str) -> str | None:
        _, card = self._targets[target]
        for value, name in self._STRATEGIES.items():
            if card.payment_strategy.name == name:
                return value
        return None

    def apply(self, target: str, value: str) -> None:
        from life_model.debt.credit_card import PaymentStrategy

        _, card = self._targets[target]
        card.payment_strategy = PaymentStrategy[self._STRATEGIES[value]]

    def snapshot(self, target: str) -> Any:
        return self._targets[target][1].payment_strategy

    def matches(self, target: str, snapshot: Any) -> bool:
        return self._targets[target][1].payment_strategy is snapshot

    def restore(self, target: str, snapshot: Any) -> None:
        self._targets[target][1].payment_strategy = snapshot
