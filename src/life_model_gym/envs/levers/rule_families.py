# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The five families the rule executor runs (``spend``, ``alloc``, ``claim``, ``retire``, ``roth``) as live levers,
and the per-account allocation (``location``).

The five are carried out by the monthly decision environment's own mechanics: one shared
``life_model_gym.envs.spec_env._Levers`` per trial (:meth:`life_model_gym.envs.levers.context.LiveContext.rule_levers`), a
:class:`~life_model_gym.actions.rules.RuleExecutor` whose rules are the environment's grid levels, bound as the environment binds
it at the run's first month. On the environment's grid a registry edit calls exactly what the environment's
built-in slot calls (``_switch``, ``claim_now``, ``_once``, ``skip_roth_ahead``) and is legal exactly when the
slot's edit is, so an edit here in month ``m`` gives the environment's record for the same edit in month ``m``
(``tests/envs/test_levers_rules.py``). Beyond the grid:

* ``alloc`` takes a glide path, ``g<N>``: every account the person's ``alloc`` sets holds ``N - age`` percent equity
  (between 20 and 100, the rest bonds), set now and again each January before the year-start stage by a
  self-renewing life event, until another ``alloc`` edit;
* ``location`` sets one account's allocation (``0`` to ``100`` percent equity);
* ``claim`` is the environment's ``yes`` (``now``);
* ``retire`` adds ``now`` (the engine's ``retire`` event this month, with the planned change of living spending at
  retirement moved to this month, as ``retire:<person>@now`` compiles) and delays of 3 and 6 months (``d3``,
  ``d6``), set as an exact number of months of age so the engine's float comparison cannot slip a month;
* ``roth`` adds a conversion this year to the top of a bracket (``b12``, ``b22``, ``b24``: the engine's
  ``convert_to_roth`` event, which fills a bracket in December) and a conversion now of a share of the person's
  traditional-IRA balance (``p25``, ``p50``, ``p100``: the same event with an amount, this month).
"""

import math
from typing import Any

from life_model.spec import schema as s

from .base import LiveLever, register
from .families import _event, _working

__all__ = ["AllocLever", "ClaimLever", "LocationLever", "RetireLever", "RothLever", "SpendLever"]

#: The glide path's equity floor and ceiling (percent).
GLIDE_FLOOR, GLIDE_CEILING = 20, 100


def _rules(ctx) -> Any:
    return ctx.rule_levers()


def _year(ctx) -> int:
    return int(ctx.model.year)


# --------------------------------------------------------------------------------------------------
# Spending
# --------------------------------------------------------------------------------------------------


@register
class SpendLever(LiveLever):
    """``spend:hh:<pct>``: every living person's base living spending is the written base times ``1 + pct/100``
    from this month (the environment's ``spend`` slot: the rule executor's ``spend`` levels, rounded to cents when the
    change starts); ``written`` restores the written base, carrying over what has happened to it since (growth,
    schedule steps, ``change_spending`` events)."""

    family = "spend"
    values = ("-20", "-10", "10", "20")
    #: A spending change moves the written spending the cash floors of other families are measured in.
    affects = None

    def _levels(self) -> dict[int, int]:
        ex = _rules(self.ctx)
        return {} if ex is None else ex.spend

    def targets(self) -> list[str]:
        return ["hh"] if self._levels() else []

    def legal_values(self, target: str) -> tuple[str, ...]:
        return self.values

    def _on(self) -> int | None:
        ex = _rules(self.ctx)
        for pct, index in self._levels().items():
            if ex._states[index].on:
                return pct
        return None

    def current(self, target: str) -> str | None:
        pct = self._on()
        return None if pct is None else str(pct)

    def apply(self, target: str, value: str) -> None:
        ex = _rules(self.ctx)
        ex._switch(self.ctx.model, ex.spend, int(value), "spend", _year(self.ctx))

    def snapshot(self, target: str) -> Any:
        return None

    def matches(self, target: str, snapshot: Any) -> bool:
        return self._on() is None

    def restore(self, target: str, snapshot: Any) -> None:
        ex = _rules(self.ctx)
        ex._switch(self.ctx.model, ex.spend, 0, "spend", _year(self.ctx))


# --------------------------------------------------------------------------------------------------
# Allocation
# --------------------------------------------------------------------------------------------------


def _glide_equity(person: Any, n: int) -> int:
    return int(min(GLIDE_CEILING, max(GLIDE_FLOOR, n - int(person.age))))


def _equity_target(equity: int) -> dict | None:
    """The allocation the rule executor's ``alloc`` sets for ``equity`` percent (100: the account follows equity)."""
    return None if equity == 100 else {"equity": float(equity), "bond": float(100 - equity)}


@register
class AllocLever(LiveLever):
    """``alloc:<person>:<equity>``: every account of the person that followed the economy at the start holds
    ``equity`` percent stocks and the rest bonds, rebalanced to it now and at each year end (the environment's
    ``alloc`` slot: the rule executor's ``alloc`` levels); ``written`` gives each account back its allocation.

    ``g<N>`` (*live only*) is a glide path: ``N - age`` percent equity (20 to 100) on the same accounts, set now and
    each January (before the year-start stage) from the age then, until another edit of the person's ``alloc``."""

    family = "alloc"
    values = ("40", "60", "80", "100", "g100", "g110", "g120")
    #: An ``alloc`` edit sets every account a ``location`` target names.
    affects = frozenset({"location"})

    def __init__(self, ctx):
        super().__init__(ctx)
        #: person -> (N, the pending January life event) while a glide path is in force.
        self._glide: dict[str, tuple[int, Any]] = {}

    def _adult(self, target: str):
        ex = _rules(self.ctx)
        k = self.ctx.adult_index(target)
        return ex, k, ex.adults[k]

    def targets(self) -> list[str]:
        ex = _rules(self.ctx)
        if ex is None:
            return []
        return [a.person_id for k, a in enumerate(ex.adults) if ex.has_alloc_accounts[k]]

    def legal_values(self, target: str) -> tuple[str, ...]:
        return self.values

    def _level(self, target: str) -> int | None:
        ex, _, adult = self._adult(target)
        for equity, index in adult.alloc.items():
            if ex._states[index].on:
                return equity
        return None

    def current(self, target: str) -> str | None:
        if target in self._glide:
            return f"g{self._glide[target][0]}"
        level = self._level(target)
        return None if level is None else str(level)

    def _accounts(self, target: str) -> list[tuple[Any, dict | None]]:
        """The person's ``alloc`` accounts and each one's allocation at the start (the rule executor's own list)."""
        ex, _, adult = self._adult(target)
        index = next(iter(adult.alloc.values()))
        return list(ex._states[index].accounts)

    def _end_glide(self, target: str) -> None:
        from life_model_gym.actions.rules import _set_raw_allocation

        glide = self._glide.pop(target, None)
        if glide is None:
            return
        schedule = self.ctx.household.life_events
        if schedule is not None:
            schedule.life_events = [e for e in schedule.life_events if e is not glide[1]]
        for account, before in self._accounts(target):
            _set_raw_allocation(account, before)

    def _set_glide(self, target: str, n: int) -> None:
        person = self.ctx.person(target)
        if person.is_deceased:
            self._glide.pop(target, None)
            return
        allocation = _equity_target(_glide_equity(person, n))
        for account, _ in self._accounts(target):
            account.set_allocation(allocation)
        self._glide[target] = (n, self._schedule_glide(target, n))

    def _schedule_glide(self, target: str, n: int) -> Any:
        from life_model.lifeevents import LifeEvent

        year = _year(self.ctx) + 1
        if year > int(self.ctx.model.end_year):
            return None
        event = LifeEvent(
            year,
            f"{self.ctx.person(target).name} follows a glide path ({n} - age)",
            self._set_glide,
            target,
            n,
            stage="pre_step",
            month=1,
            before_year_start=True,
        )
        self.ctx.schedule().add(event)
        return event

    def apply(self, target: str, value: str) -> None:
        self._end_glide(target)
        ex, _, adult = self._adult(target)
        if value.startswith("g"):
            ex._switch(self.ctx.model, adult.alloc, None, "alloc", _year(self.ctx))
            self._set_glide(target, int(value[1:]))
            return
        ex._switch(self.ctx.model, adult.alloc, int(value), "alloc", _year(self.ctx))

    def snapshot(self, target: str) -> Any:
        return None

    def matches(self, target: str, snapshot: Any) -> bool:
        return target not in self._glide and self._level(target) is None

    def restore(self, target: str, snapshot: Any) -> None:
        self._end_glide(target)
        ex, _, adult = self._adult(target)
        ex._switch(self.ctx.model, adult.alloc, None, "alloc", _year(self.ctx))


#: Person registries a ``location`` target lives in (the accounts the rule executor's ``alloc`` sets).
_LOCATION_REGISTRIES = ("brokerage_accounts", "job_401k_accounts", "traditional_iras", "roth_iras", "hsa_accounts")


@register
class LocationLever(LiveLever):
    """``location:<account>:<equity>`` (*live only*): one account holds ``equity`` percent stocks and the rest bonds,
    rebalanced to it now and at each year end (``0``: all bonds; ``100``: all stocks); ``written`` gives it back its
    allocation at the start. Targets are the accounts that followed the economy at the start, of every person, by
    their model key. The last allocation edit wins: an ``alloc`` edit of the owner (or its ``written``, or a glide
    path's January re-set) sets every one of the owner's accounts, this one included."""

    family = "location"
    values = ("0", "40", "60", "80", "100")

    def __init__(self, ctx):
        super().__init__(ctx)
        from life_model_gym.actions.rules import _economy_accounts

        self._targets: dict[str, tuple[str, Any]] = {}
        model = ctx.model
        for pid in ctx.person_ids():
            person = ctx.person(pid)
            if person is None:
                continue
            for account in _economy_accounts(model, person):
                key = ctx.key_of(account)
                if key is not None:
                    self._targets[key] = (pid, account)

    def targets(self) -> list[str]:
        return list(self._targets)

    def legal_values(self, target: str) -> tuple[str, ...]:
        pid, account = self._targets[target]
        person = self.ctx.person(pid)
        if person.is_deceased or account.person is not person:
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        _, account = self._targets[target]
        allocation = account.allocation
        if not allocation:
            return None
        equity = round(100 * sum(float(w) for k, w in allocation.items() if k == "equity"), 6)
        bond = round(100 * sum(float(w) for k, w in allocation.items() if k == "bond"), 6)
        if equity + bond != 100 or set(allocation) - {"equity", "bond"}:
            return None
        token = f"{equity:g}"
        return token if token in self.values else None

    def apply(self, target: str, value: str) -> None:
        _, account = self._targets[target]
        equity = int(value)
        account.set_allocation({"equity": float(equity), "bond": float(100 - equity)})

    def snapshot(self, target: str) -> Any:
        from life_model_gym.actions.rules import _allocation

        return _allocation(self._targets[target][1])

    def matches(self, target: str, snapshot: Any) -> bool:
        from life_model_gym.actions.rules import _allocation

        return _allocation(self._targets[target][1]) == snapshot

    def restore(self, target: str, snapshot: Any) -> None:
        from life_model_gym.actions.rules import _set_raw_allocation

        _set_raw_allocation(self._targets[target][1], snapshot)


# --------------------------------------------------------------------------------------------------
# Social Security
# --------------------------------------------------------------------------------------------------


@register
class ClaimLever(LiveLever):
    """``claim:<person>:now``: claim Social Security from this month at the exact age (the environment's ``claim``
    slot): legal while the person is alive with a Social Security record, 62 to 70 by exact age, not yet paid benefits
    and claiming this month is earlier than planned. One-time."""

    family = "claim"
    values = ("now",)
    one_time = True

    def targets(self) -> list[str]:
        ex = _rules(self.ctx)
        if ex is None:
            return []
        return [a.person_id for a in ex.adults if a.claim is not None]

    def legal_values(self, target: str) -> tuple[str, ...]:
        k = self.ctx.adult_index(target)
        return self.values if _rules(self.ctx).claim_legal_month(self.ctx.model, k) else ()

    def current(self, target: str) -> str | None:
        return None

    def apply(self, target: str, value: str) -> None:
        _rules(self.ctx).claim_now(self.ctx.model, self.ctx.adult_index(target))


# --------------------------------------------------------------------------------------------------
# Retirement
# --------------------------------------------------------------------------------------------------


@register
class RetireLever(LiveLever):
    """``retire:<person>:<act>``, one-way:

    * ``delay``: retire a year later than now planned (the environment's ``retire`` slot: the rule executor's
      ``retire`` lever), legal in the months of the year the retirement is due up to and including its month, at most
      :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS` times;
    * ``d3``, ``d6`` (*live only*): retire 3 or 6 months later, legal while the retirement is due within twelve
      months, the delays together at most the same cap; the retirement age is set to an exact number of months of
      age (``months / 12``, the very expression the engine compares the age against), so it takes effect in exactly
      that month;
    * ``now`` (*live only*): retire this month, through the engine's ``retire`` event applied live
      (``life_model.spec.live.apply_event``: every job retires in this month's events stage, after this month's
      pay), with the person's later ``retire`` events dropped and the planned change of living spending at retirement
      (``retirement_spending_<person>`` events) moved to this month, as ``retire:<person>@now`` compiles; legal while
      the person is alive and works.

    The Social Security claim does not move."""

    family = "retire"
    values = ("delay", "d3", "d6", "now")
    one_time = True
    #: Retiring ends the person's contribution levers.
    affects = None

    def __init__(self, ctx):
        super().__init__(ctx)
        #: person -> months of delay this lever added beyond the rule's whole years.
        self._months: dict[str, int] = {}
        #: Persons this lever retired (``now``).
        self._retired: set[str] = set()

    def targets(self) -> list[str]:
        ex = _rules(self.ctx)
        if ex is None:
            return []
        out = []
        for adult in ex.adults:
            person = self.ctx.person(adult.person_id)
            if adult.retire is not None or (person is not None and _working(person)):
                out.append(adult.person_id)
        return out

    def _rule(self, target: str):
        ex = _rules(self.ctx)
        k = self.ctx.adult_index(target)
        index = ex.adults[k].retire
        return (ex, k, None, None) if index is None else (ex, k, *ex._rule_state(index))

    def _due_months(self, rule: Any, state: Any, extra: int) -> int:
        """The retirement's due age in whole months (the rule's planned age with its delays and ``extra`` months)."""
        return round(float(rule.planned_age) * 12) + 12 * state.delays + extra

    def legal_values(self, target: str) -> tuple[str, ...]:
        person = self.ctx.person(target)
        if person is None or person.is_deceased or person.retirement_triggered or target in self._retired:
            return ()
        out = []
        ex, k, rule, state = self._rule(target)
        months = self._months.get(target, 0)
        if rule is not None and not state.done:
            if months == 0:
                if ex.retire_legal(self.ctx.model, k, _year(self.ctx)):
                    out.append("delay")
            else:
                due = self._due_index(person, self._due_months(rule, state, months))
                if 0 <= due - self._now() <= 11 and 12 * (state.delays + 1) + months <= self._cap():
                    out.append("delay")
            due = self._due_index(person, self._due_months(rule, state, months))
            for value, n in (("d3", 3), ("d6", 6)):
                if 0 <= due - self._now() <= 11 and 12 * state.delays + months + n <= self._cap():
                    out.append(value)
        if _working(person):
            out.append("now")
        return tuple(v for v in self.values if v in out)

    @staticmethod
    def _cap() -> int:
        from life_model_gym.actions.steps import RETIRE_DELAY_CAP_YEARS

        return 12 * RETIRE_DELAY_CAP_YEARS

    def _now(self) -> int:
        return int(self.ctx.model.year) * 12 + int(self.ctx.model.month) - 1

    @staticmethod
    def _due_index(person: Any, months_of_age: int) -> int:
        year, month = person.get_period_at_age(months_of_age / 12)
        return year * 12 + month - 1

    def current(self, target: str) -> str | None:
        return None

    def apply(self, target: str, value: str) -> None:
        ex, k, rule, state = self._rule(target)
        if value == "now":
            self._retire_now(target)
            return
        months = self._months.get(target, 0)
        if value == "delay" and months == 0:
            ex._once(self.ctx.model, ex.adults[k].retire, True, _year(self.ctx))
            return
        from life_model_gym.actions.steps import RETIRE_DELAY_CAP_YEARS

        if value == "delay":
            state.delays += 1
        else:
            months += int(value[1:])
            self._months[target] = months
        state.active_years.append(_year(self.ctx))
        total = self._due_months(rule, state, months)
        ex._move_retirement(self.ctx.person(target), target, total / 12)
        if 12 * state.delays + months >= 12 * RETIRE_DELAY_CAP_YEARS:
            state.done = True

    def _retire_now(self, target: str) -> None:
        from life_model_gym.actions.compile import RETIREMENT_SPENDING_ID
        from life_model_gym.actions.rules import _source

        model = self.ctx.model
        year, month = int(model.year), int(model.month)
        schedule = self.ctx.schedule()
        schedule.life_events = [
            e for e in schedule.life_events if not (_source(e, "action") == "retire" and _source(e, "person") == target)
        ]
        own = f"{RETIREMENT_SPENDING_ID}{target}"
        for event in schedule.life_events:
            event_id = _source(event, "id")
            if isinstance(event_id, str) and (event_id == own or event_id.startswith(own + "__")):
                event.year = year
                event.set_date(month, None)
        from life_model.spec.live import apply_event

        apply_event(model, {"action": "retire", "person": target, "at": {"year": year, "month": month}})
        self._retired.add(target)
        state = self._rule(target)[3]
        if state is not None:
            state.done = True


# --------------------------------------------------------------------------------------------------
# Roth conversions
# --------------------------------------------------------------------------------------------------


@register
class RothLever(LiveLever):
    """``roth:<person>:<act>``, one-way:

    * ``skip``: drop the person's conversions dated this year that have not run (the environment's ``roth`` slot),
      legal in any month up to the conversion's;
    * ``b12``, ``b22``, ``b24`` (*live only*): convert this year to the top of the federal bracket, the engine's
      ``convert_to_roth`` event with ``fill_bracket_pct`` (which runs in December, before the year's taxes, on the
      year's income); once a year;
    * ``p25``, ``p50``, ``p100`` (*live only*): convert now that share of one traditional IRA's balance (the largest
      that may convert; the amount fixed when the edit is made, rounded down to cents), the same event with
      ``amount`` and that IRA as ``source`` in this month's events stage; once a month. From an IRA that owes a
      required distribution this year the engine's ``convert_to_roth`` first distributes what the year's
      distribution still lacks (a required distribution cannot be converted) and converts the rest, up to the amount.

    A conversion is legal while the person is alive and holds traditional-IRA money (a U.S. person)."""

    family = "roth"
    values = ("skip", "b12", "b22", "b24", "p25", "p50", "p100")
    one_time = True

    def __init__(self, ctx):
        super().__init__(ctx)
        #: (person, year) of the bracket fills this lever scheduled; (person, month index) of its amounts.
        self._filled: set[tuple[str, int]] = set()
        self._converted: set[tuple[str, int]] = set()

    def targets(self) -> list[str]:
        ex = _rules(self.ctx)
        if ex is None or not ex.roth:
            return []
        return [a.person_id for a in ex.adults]

    def _executor(self) -> Any:
        """The rule executor, pointed at the model's schedule when a lever made one after it was bound (a ``lump``,
        ``prepay`` or conversion edit in a household that had no dated events)."""
        ex = _rules(self.ctx)
        if ex._schedule is None and self.ctx.household.life_events is not None:
            ex._schedule = self.ctx.household.life_events
        return ex

    def _pretax(self, person: Any) -> float:
        return float(sum(ira.balance for ira in getattr(person, "traditional_iras", ()) if ira.balance > 0))

    def legal_values(self, target: str) -> tuple[str, ...]:
        from .families import _is_us

        ex = self._executor()
        k = self.ctx.adult_index(target)
        model = self.ctx.model
        out = []
        if ex.roth_ahead(k, int(model.year), int(model.month)):
            out.append("skip")
        person = self.ctx.person(target)
        if not person.is_deceased and _is_us(self.ctx, target) and self._pretax(person) > 0:
            if (target, _year(self.ctx)) not in self._filled:
                out += ["b12", "b22", "b24"]
            if (target, self.ctx.month_index) not in self._converted and self._convertible(person)[1] >= 1.0:
                out += ["p25", "p50", "p100"]
        return tuple(out)

    def _convertible(self, person: Any) -> tuple[Any, float]:
        """The traditional IRA an amount converts from now and its balance: the largest of the person's traditional
        IRAs (one that owes a required distribution this year pays it first when it converts). ``(None, 0.0)`` when
        none holds money."""
        best, room = None, 0.0
        for ira in getattr(person, "traditional_iras", ()):
            if float(ira.balance) > room:
                best, room = ira, float(ira.balance)
        return best, room

    def current(self, target: str) -> str | None:
        return None

    def _has_id(self, key: "str | None") -> bool:
        """Whether ``key`` is an item's spec id (a positional key, ``<person>.accounts[<n>]``, is not)."""
        return key is not None and "." not in key and "[" not in key

    def _spec_owner(self, key: str) -> "str | None":
        """The spec person whose account ``key`` is (an IRA a surviving spouse inherited is still the decedent's in
        the spec, which the live entry point's validator reads, so its conversion takes the life-event path)."""
        from life_model_gym.actions.steps import find_item

        where = find_item(self.ctx.data, key, "accounts")
        return None if where is None else str(where.person(self.ctx.data)["id"])

    def amount(self, target: str, value: str) -> float:
        """The amount a ``p<share>`` edit converts now: the share of the convertible IRA's balance, rounded down to
        cents."""
        share = int(value[1:]) / 100.0
        return math.floor(self._convertible(self.ctx.person(target))[1] * share * 100) / 100.0

    def event(self, target: str, value: str) -> Any:
        """The ``convert_to_roth`` spec event an edit to ``value`` schedules now."""
        model = self.ctx.model
        if value.startswith("b"):
            fields = {"fill_bracket_pct": float(value[1:]), "amount": None}
            at = s.At.model_construct(year=int(model.year))
            source = None
        else:
            fields = {"amount": self.amount(target, value), "fill_bracket_pct": None}
            at = s.At.model_construct(year=int(model.year), month=int(model.month))
            source = self.ctx.key_of(self._convertible(self.ctx.person(target))[0])
        return _event(s.ConvertToRothEvent, target, source=source, target=None, **fields).model_copy(update={"at": at})

    def apply(self, target: str, value: str) -> None:
        ex = self._executor()
        model = self.ctx.model
        if value == "skip":
            ex.skip_roth_ahead(self.ctx.adult_index(target), int(model.year), int(model.month))
            return
        person = self.ctx.person(target)
        event = self.event(target, value)
        bracket = value.startswith("b")
        if not bracket and self._has_id(event.source) and self._spec_owner(event.source) == target:
            # An amount now: the engine's live entry point, as the spec event dated this month.
            from life_model.spec.live import apply_event

            fields = {"action": "convert_to_roth", "person": target, "amount": event.amount, "source": event.source}
            apply_event(model, {**fields, "at": {"year": int(model.year), "month": int(model.month)}})
            self._converted.add((target, self.ctx.month_index))
            return
        # A bracket fill (a year-only date the live entry point reads as January), an IRA without a spec id or one
        # inherited from a spouse: the life event the builder compiles from the same spec event.
        from life_model.countries.us.spec_builders import _convert_to_roth
        from life_model.lifeevents import LifeEvent

        life_event = LifeEvent(
            int(model.year),
            f"{person.name} converts to Roth",
            _convert_to_roth,
            self.ctx.host,
            person,
            event,
            month=12 if bracket else int(model.month),
        )
        life_event.spec_source = event
        self.ctx.schedule().add(life_event)
        if bracket:
            self._filled.add((target, _year(self.ctx)))
        else:
            self._converted.add((target, self.ctx.month_index))
