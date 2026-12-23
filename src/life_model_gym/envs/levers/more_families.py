# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Live levers that need no engine change beyond the first families: saving into a 529 plan (``college``), the
401(k)'s after-tax bucket (``aftertax``), spending lines (``line``) and planned purchases (``purchase``), withdrawal
floors (``floor``), the self-employed plan rate (``sep``) and a pension's form of payment (``pension``).

Each sets a public engine object or calls an engine event handler, as the first families do; ``docs/levers.md``
gives each family's timing and the equivalences its tests hold.
"""

import calendar
from typing import Any, ClassVar

from life_model.spec import schema as s

from life_model_gym.actions.steps import item_ref, people

from .base import LiveLever, register
from .families import (
    _contribution_events,
    _event,
    _handler,
    _is_us,
    _plan_state,
    _plans_into,
    _plans_match,
    _restore_plans,
)

__all__ = [
    "AfterTaxLever",
    "CollegeLever",
    "FloorLever",
    "LineLever",
    "PensionLever",
    "PurchaseLever",
    "SepLever",
]


# --------------------------------------------------------------------------------------------------
# Saving into a 529 plan
# --------------------------------------------------------------------------------------------------


@register
class CollegeLever(LiveLever):
    """``college:<529>:<monthly>``: move ``monthly`` dollars a month from the bank into the 529 plan, after the
    month's bills (within the cash left after the tax holdback and the plan's room), from this month on; ``0`` stops.
    A bank-sourced contribution plan of ``12 x monthly`` a year whose window starts this month, so its first year is
    prorated to the months left (``monthly`` a month, not the year's amount squeezed into them); the engine's
    ``stop_contribution`` handler stops it."""

    family = "college"
    values = ("0", "100", "250", "500")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, tuple[str, Any]] = {}
        for pid in ctx.person_ids():
            if not _is_us(ctx, pid):
                continue
            for ref, account in ctx.accounts_of_kind(pid, ("529",)):
                self._targets[ref] = (pid, account)

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        pid, account = self._targets[target]
        person = self.ctx.person(pid)
        if person.is_deceased or account.person is not person:
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        pid, account = self._targets[target]
        plans = _plans_into(self.ctx.person(pid), account)
        if not plans:
            return "0"
        plan = plans[0]
        if len(plans) == 1 and plan.pct_of_pay is None and plan.end is None and len(plan.months) == 12:
            for value in self.values[1:]:
                if plan.amount_annual == 12 * float(value):
                    return value
        return None

    def apply(self, target: str, value: str) -> None:
        from life_model.policies import ContributionPlan

        pid, account = self._targets[target]
        person = self.ctx.person(pid)
        stop = _handler("_stop_contribution")
        if _plans_into(person, account):
            stop(self.ctx.host, person, _event(s.StopContributionEvent, pid, account=self.ctx.key_of(account)))
        if value == "0":
            return
        model = self.ctx.model
        start = (int(model.year), int(model.month))
        person.add_contribution_plan(
            ContributionPlan(account, amount_annual=12 * float(value), source="bank", start=start)
        )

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
# The 401(k)'s after-tax bucket
# --------------------------------------------------------------------------------------------------


@register
class AfterTaxLever(LiveLever):
    """``aftertax:<401k>:<pct>``: defer ``pct``% of plan pay to the 401(k)'s after-tax (non-Roth) bucket from this
    month's paycheck (within the year's §415(c) limit), the engine's ``change_contribution`` handler with
    ``bucket: after_tax``; ``0`` stops it (``stop_contribution``). With the plan's in-plan Roth conversion each
    contribution lands in the Roth bucket (the "mega backdoor"). Targets are the W-2 401(k)s whose plan takes after-tax
    money (the spec gives it an after-tax election, balance or the in-plan conversion: a plan feature, not a
    choice)."""

    family = "aftertax"
    values = ("0", "5", "10")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, tuple[str, Any]] = {}
        for pid in ctx.person_ids():
            if not _is_us(ctx, pid):
                continue
            spec_person = next(p for p in people(ctx.data) if p["id"] == pid)
            for index, item in enumerate(spec_person.get("accounts") or []):
                if item.get("kind") != "401k":
                    continue
                offers = item.get("after_tax_contrib_pct") or item.get("after_tax_balance")
                if not (offers or item.get("in_plan_roth_conversion")):
                    continue
                ref = item_ref(spec_person, "accounts", index)
                account = ctx.spec_item_agent(pid, "accounts", item)
                if ref is not None and account is not None and getattr(account.job, "kind", None) == "w2":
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
        plan = next((p for p in _plans_into(self.ctx.person(pid), account) if p.bucket == "after_tax"), None)
        if plan is None:
            rate = float(account.after_tax_contrib_percent)
        elif plan.has_window or plan.pct_of_pay is None:
            return None
        else:
            rate = float(plan.pct_of_pay)
        for value in self.values:
            if rate == float(value):
                return value
        return None

    def apply(self, target: str, value: str) -> None:
        pid, account = self._targets[target]
        person = self.ctx.person(pid)
        key = self.ctx.key_of(account)
        if value == "0":
            event = _event(s.StopContributionEvent, pid, account=key, bucket="after_tax")
            _handler("_stop_contribution")(self.ctx.host, person, event)
            return
        fields = {"account": key, "bucket": "after_tax", "pay_pct": float(value), "max_out": False}
        _handler("_change_contribution")(self.ctx.host, person, _event(s.ChangeContributionEvent, pid, **fields))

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
# Spending lines and planned purchases (preference)
# --------------------------------------------------------------------------------------------------


@register
class LineLever(LiveLever):
    """``line:<person>.<category>:<act>`` (preference): halve a categorized spending line (``-50``) or stop it
    (``stop``) from this month; ``written`` puts it back, with the growth it had meanwhile (a halved line grows as a
    halved line; ``written`` scales it back up by the same factor). A line's amount is paid a twelfth a month, so the
    change acts from this month. Targets are every living-spending budget's categorized lines, by the first owner's
    id and the category name."""

    family = "line"
    values = ("-50", "stop")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, tuple[str, Any, str]] = {}
        seen: set[int] = set()
        for pid in ctx.person_ids():
            person = ctx.person(pid)
            budget = getattr(person, "spending", None)
            if budget is None or id(budget) in seen:
                continue
            seen.add(id(budget))
            for name in budget.categories:
                self._targets[f"{pid}.{name}"] = (pid, budget, name)
        #: target -> (the amount when halved, the halved amount) while halved; target -> end year written while
        #: stopped.
        self._halved: dict[str, tuple[float, float]] = {}
        self._stopped: dict[str, int | None] = {}

    def targets(self) -> list[str]:
        return list(self._targets)

    def _line(self, target: str) -> Any:
        _, budget, name = self._targets[target]
        return budget.categories.get(name)

    def legal_values(self, target: str) -> tuple[str, ...]:
        pid = self._targets[target][0]
        line = self._line(target)
        if line is None or self.ctx.person(pid).is_deceased:
            return ()
        return self.values if line.active(int(self.ctx.model.year)) or target in self._stopped else ()

    def current(self, target: str) -> str | None:
        if target in self._stopped:
            return "stop"
        if target in self._halved:
            return "-50"
        return None

    def apply(self, target: str, value: str) -> None:
        self.restore(target, None)
        line = self._line(target)
        if value == "stop":
            self._stopped[target] = line.end_year
            line.end_year = int(self.ctx.model.year) - 1
            # A line stopped this month: nothing more is paid of it this year (its months already paid stay paid).
            return
        halved = round(float(line.amount) * 0.5, 2)
        self._halved[target] = (float(line.amount), halved)
        line.amount = halved

    def snapshot(self, target: str) -> Any:
        return None

    def matches(self, target: str, snapshot: Any) -> bool:
        return target not in self._halved and target not in self._stopped

    def restore(self, target: str, snapshot: Any) -> None:
        from life_model_gym.actions.rules import _restored

        line = self._line(target)
        if target in self._stopped:
            line.end_year = self._stopped.pop(target)
        if target in self._halved:
            written, halved = self._halved.pop(target)
            line.amount = _restored(float(line.amount), written, halved)


#: Spec actions of a planned purchase.
PURCHASE_ACTIONS = ("one_time_expense", "recurring_expense")


@register
class PurchaseLever(LiveLever):
    """``purchase:<event id>:<act>`` (preference), one-way: a planned purchase (a ``one_time_expense`` or
    ``recurring_expense`` event of the spec, by its id) made now (``now``: a one-time expense moved to this month),
    put off a year or two (``d1``, ``d2``: every payment still ahead, a year or two later in the same month) or
    cancelled (``cancel``: every payment still ahead dropped). Legal while a payment is ahead, once a month. A
    payment put past the run's last year is not made."""

    family = "purchase"
    values = ("now", "d1", "d2", "cancel")
    one_time = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self._ids: list[str] = []
        for event in ctx.data.get("events") or []:
            if event.get("action") in PURCHASE_ACTIONS and isinstance(event.get("id"), str):
                self._ids.append(event["id"])
        self._acted: dict[str, int] = {}

    def targets(self) -> list[str]:
        return list(self._ids)

    def _ahead(self, target: str) -> list[Any]:
        from life_model_gym.actions.rules import _source

        schedule = self.ctx.household.life_events
        if schedule is None:
            return []
        return [
            e for e in schedule.life_events if _source(e, "id") == target and _source(e, "action") in PURCHASE_ACTIONS
        ]

    def legal_values(self, target: str) -> tuple[str, ...]:
        ahead = self._ahead(target)
        if not ahead or self._acted.get(target) == self.ctx.month_index:
            return ()
        from life_model_gym.actions.rules import _source

        one_time = _source(ahead[0], "action") == "one_time_expense"
        model = self.ctx.model
        now = (int(model.year), int(model.month))
        schedule = self.ctx.household.life_events
        due_now = all((e.year, schedule.due_month(e)) == now for e in ahead)
        return tuple(v for v in self.values if v != "now" or (one_time and not due_now))

    def current(self, target: str) -> str | None:
        return None

    def apply(self, target: str, value: str) -> None:
        schedule = self.ctx.household.life_events
        ahead = self._ahead(target)
        model = self.ctx.model
        if value == "cancel":
            gone = {id(e) for e in ahead}
            schedule.life_events = [e for e in schedule.life_events if id(e) not in gone]
        elif value == "now":
            for event in ahead:
                event.year = int(model.year)
                event.set_date(int(model.month), None)
        else:
            years = int(value[1:])
            for event in ahead:
                month, day = event.month, event.day
                event.year += years
                if month is not None and day is not None:
                    day = min(day, calendar.monthrange(event.year, month)[1])
                event.set_date(month, day)
        self._acted[target] = self.ctx.month_index


# --------------------------------------------------------------------------------------------------
# Withdrawal floors
# --------------------------------------------------------------------------------------------------


@register
class FloorLever(LiveLever):
    """``floor:<source>:<years>``: keep at least ``years`` of the household's written living spending (as it is when
    the edit is made, rounded to 100) in a waterfall source the bills and taxes draw: ``roth`` (tax-free), ``pretax``
    (tax-deferred) or ``taxable`` (the household's ``Family.withdrawal_floors``, which every payment reads from this
    month's bills; required distributions are not waterfall draws). ``0`` removes the source's floor. Targets are
    the sources the household holds accounts of."""

    family = "floor"
    values = ("0", "1", "2")
    #: Target -> the floor class of :data:`life_model.people.payment_unit.WITHDRAWAL_FLOOR_SOURCES`.
    SOURCES: ClassVar[dict[str, str]] = {"roth": "tax_free", "pretax": "tax_deferred", "taxable": "taxable"}
    _REGISTRIES: ClassVar[dict[str, tuple[str, ...]]] = {
        "roth": ("roth_iras",),
        "pretax": ("traditional_iras", "job_401k_accounts"),
        "taxable": ("brokerage_accounts",),
    }

    def __init__(self, ctx):
        super().__init__(ctx)
        registries = ctx.model.registries
        self._targets = [
            source
            for source, names in self._REGISTRIES.items()
            if any(getattr(registries, name).get_all_items() for name in names)
        ]
        #: target -> (value, floor in dollars) this lever set.
        self._set: dict[str, tuple[str, float]] = {}

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        if not self.ctx.anyone_alive() or self.ctx.written_spending() <= 0:
            return ()
        return self.values

    def _floors(self) -> dict[str, float]:
        from life_model.account.classes import canonical_floor

        return {canonical_floor(k): v for k, v in self.ctx.household.family.withdrawal_floors.items()}

    def current(self, target: str) -> str | None:
        floor = self._floors().get(self.SOURCES[target], 0.0)
        if floor == 0:
            return "0"
        value, dollars = self._set.get(target, (None, None))
        return value if dollars == floor else None

    def floor(self, value: str) -> float:
        """The dollar floor an edit to ``value`` sets now."""
        return self.ctx.months_of_spending(12 * int(value))

    def apply(self, target: str, value: str) -> None:
        floors = self._floors()
        dollars = self.floor(value)
        floors[self.SOURCES[target]] = dollars
        self.ctx.household.family.withdrawal_floors = floors
        self._set[target] = (value, dollars)

    def snapshot(self, target: str) -> Any:
        return self._floors().get(self.SOURCES[target], 0.0)

    def matches(self, target: str, snapshot: Any) -> bool:
        return self._floors().get(self.SOURCES[target], 0.0) == snapshot

    def restore(self, target: str, snapshot: Any) -> None:
        floors = self._floors()
        floors[self.SOURCES[target]] = float(snapshot)
        self.ctx.household.family.withdrawal_floors = floors
        self._set.pop(target, None)


# --------------------------------------------------------------------------------------------------
# The self-employed plan rate
# --------------------------------------------------------------------------------------------------


@register
class SepLever(LiveLever):
    """``sep:<person>:<pct>``: the self-employed owner's SEP IRA contribution rate (percent of net self-employment
    earnings, within the year's limit), which the engine reads with December's business payment: an edit in any month
    of a year, December's included, decides that year's contribution. The SEP IRA is the person's first traditional
    IRA (as the builder attaches one; :func:`life_model_gym.envs.levers.lever_ready_spec` opens one). Not for a business with
    a solo 401(k)."""

    family = "sep"
    values = ("0", "10", "20", "25")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, Any] = {}
        for pid in ctx.person_ids():
            person = ctx.person(pid)
            if person is None or not _is_us(ctx, pid):
                continue
            job = next((j for j in person.jobs if j.kind == "self_employed"), None)
            if job is not None and job.retirement_account is None and (job.sep_account or person.traditional_iras):
                self._targets[pid] = job

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        job = self._targets[target]
        if self.ctx.person(target).is_deceased or job.retired:
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        pct = float(self._targets[target].plan_contribution_percent or 0.0)
        return next((v for v in self.values if float(v) == pct), None)

    def apply(self, target: str, value: str) -> None:
        job = self._targets[target]
        job.plan_contribution_percent = float(value)
        if float(value) > 0 and job.sep_account is None:
            job.sep_account = self.ctx.person(target).traditional_iras[0]

    def snapshot(self, target: str) -> Any:
        job = self._targets[target]
        return (job.plan_contribution_percent, job.sep_account)

    def matches(self, target: str, snapshot: Any) -> bool:
        return float(self._targets[target].plan_contribution_percent or 0.0) == float(snapshot[0] or 0.0)

    def restore(self, target: str, snapshot: Any) -> None:
        job = self._targets[target]
        job.plan_contribution_percent, job.sep_account = snapshot


# --------------------------------------------------------------------------------------------------
# A pension's form of payment
# --------------------------------------------------------------------------------------------------


@register
class PensionLever(LiveLever):
    """``pension:<pension>:<form>``: how a pension not yet in pay will be paid: a single-life annuity (``life``), a
    joint-and-survivor annuity continuing 50% or 100% to the spouse (``j50``, ``j100``: the retiree's benefit reduced
    to equal present value, the plan's ``actuarial`` reduction) or a lump sum at the start age (``lump``: the plan's
    stated amount, else the benefit's present value). The engine reads the form when payments start, so an edit in
    any month before then is the plan election made at the start; legal while the first payment is still ahead (the
    owner is under the start age), ``j50`` and ``j100`` only with a living spouse, ``lump`` only for a vested
    pension."""

    family = "pension"
    values = ("life", "j50", "j100", "lump")

    def __init__(self, ctx):
        super().__init__(ctx)
        self._targets: dict[str, tuple[str, Any]] = {}
        for pid in ctx.person_ids():
            for ref, account in ctx.accounts_of_kind(pid, ("pension",)):
                if not getattr(account, "is_survivor_stream", False):
                    self._targets[ref] = (pid, account)

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        pid, pension = self._targets[target]
        person = self.ctx.person(pid)
        if person.is_deceased or pension.paid_out or pension.commencement_factor is not None or pension.is_eligible():
            return ()
        spouse = person.spouse
        married = spouse is not None and not spouse.is_deceased
        out = ["life"]
        if married:
            out += ["j50", "j100"]
        if pension.is_vested:
            out.append("lump")
        return tuple(v for v in self.values if v in out)

    def current(self, target: str) -> str | None:
        _, pension = self._targets[target]
        if pension.lump_sum:
            return "lump"
        if not pension.survivor_percent:
            return "life"
        if pension.survivor_reduction == "actuarial":
            return {50.0: "j50", 100.0: "j100"}.get(float(pension.survivor_percent))
        return None

    def apply(self, target: str, value: str) -> None:
        _, pension = self._targets[target]
        pension.lump_sum = value == "lump"
        if value in ("j50", "j100"):
            pension.survivor_percent = float(value[1:])
            pension.survivor_reduction = "actuarial"
        else:
            pension.survivor_percent = 0.0

    def snapshot(self, target: str) -> Any:
        _, pension = self._targets[target]
        return (pension.lump_sum, pension.survivor_percent, pension.survivor_reduction)

    def matches(self, target: str, snapshot: Any) -> bool:
        return self.snapshot(target) == snapshot

    def restore(self, target: str, snapshot: Any) -> None:
        _, pension = self._targets[target]
        pension.lump_sum, pension.survivor_percent, pension.survivor_reduction = snapshot
