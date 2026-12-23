# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Live levers that build or remove engine objects mid-run, through the engine's live entry point
(``life_model.spec.live.apply_event``): moving to part time (``parttime``), a bridge job after retiring
(``bridge``), returning to work (``rework``), selling the home and renting (``sell``), downsizing (``downsize``),
moving to another state (``state``), re-timing a home purchase the spec plans (``buy``), drawing on a home-equity
line (``heloc``) and refinancing a mortgage at the market rate (``refi``).

Every family here but ``refi`` is a preference or a life decision, not an efficiency step
(:data:`life_model_gym.envs.levers.catalogue.FAMILY_KINDS`); ``refi``, with no cash out, is an efficiency step. Each edit is
one spec event applied to the month about to be simulated, so an edit before month ``m`` is the same event written
into the spec dated month ``m``; :meth:`event` gives the event an edit applies, built from what the model holds when
the edit is made (pay, the home's value, the line's undrawn credit). The numbers the household does not control are
never a lever value: each comes from the simulation or from a fixed convention stated with the family
(:data:`RENT_YIELD_PCT`, the shares of pay, the economy's assumed home appreciation, its market mortgage rate). ``buy`` re-dates the spec's
own scheduled purchase rather than applying a new event (its price moved by the home's assumed appreciation).

Every family is one-way (``one_time``): an edit acts in its month and none is undone by ``written``.
"""

from typing import Any, ClassVar

from life_model_gym.reward.objective import RENT_YIELD_PCT
from life_model_gym.reward.trials import set_hours_share

from . import more_families, rule_families  # noqa: F401 - the earlier families register first
from .base import LiveLever, register

__all__ = [
    "BRIDGE_EMPLOYER",
    "REFI_SEASONING_MONTHS",
    "RENT_YIELD_PCT",
    "BridgeLever",
    "BuyLever",
    "DownsizeLever",
    "HelocLever",
    "PartTimeLever",
    "RefiLever",
    "ReworkLever",
    "SellLever",
    "StateLever",
    "market_mortgage_rate",
]

# The yearly rent of a home sold by ``sell`` is RENT_YIELD_PCT of the home's simulated value when the edit is made (a
# gross rent yield; a price-to-rent ratio of 20): the objective's own rental value of an owned home
# (life_model_gym.reward.objective.RENT_YIELD_PCT), so selling and renting the same home is housing consumed at the same value. A
# fixed convention: the engine has no rent series and the household does not set the market's rent.
#: The employer named on a job the ``bridge`` and ``rework`` levers start (numbered in the order they start).
BRIDGE_EMPLOYER = "Bridge employer"
#: The age from which a bridge job is no longer offered, and from which no one returns to work.
BRIDGE_LAST_AGE = 70
REWORK_LAST_AGE = 67
#: States a ``state`` edit moves to: the engine's no-income-tax state packs (Washington's is left out: its
#: capital-gains excise is not modeled, so the pack would flatter it).
MOVE_STATES = ("FL", "TX")
#: Spec actions that buy a home (``buy`` targets).
BUY_ACTIONS = ("move", "buy_home")


def _apply(ctx, event: dict) -> None:
    """Apply one spec event in the month about to be simulated (the engine's live entry point)."""
    from life_model.spec.live import apply_event

    model = ctx.model
    apply_event(model, {**event, "at": {"year": int(model.year), "month": int(model.month)}})


def _state(ctx) -> dict:
    """What the levers of this module share on one trial: the month each person, home or line was last acted on, and
    each person's job started by ``bridge`` or ``rework`` (``(family, job id)``)."""
    state = getattr(ctx, "_builder_levers", None)
    if state is None:
        state = {"acted": {}, "jobs": {}}
        ctx._builder_levers = state
    return state


def _acted(ctx, key: str) -> bool:
    return _state(ctx)["acted"].get(key) == ctx.month_index


def _act(ctx, key: str) -> None:
    _state(ctx)["acted"][key] = ctx.month_index


def _person_id(ctx, person: Any) -> str | None:
    for pid, other in ctx.household.people.items():
        if other is person:
            return pid
    return None


def _owned(ctx, cls) -> list[tuple[str, Any]]:
    """``(spec id, agent)`` of every item of ``cls`` the model holds under a spec id (the spec's, or an event's)."""
    out = []
    seen = set()
    for key, agent in ctx.household.items.items():
        if isinstance(agent, cls) and "." not in key and id(agent) not in seen:
            seen.add(id(agent))
            out.append((key, agent))
    return out


def _fresh_id(ctx, stem: str) -> str:
    n = 1
    while f"{stem}_{n}" in ctx.household.items:
        n += 1
    return f"{stem}_{n}"


def _money(value: float) -> float:
    return round(float(value), 2)


# --------------------------------------------------------------------------------------------------
# Work
# --------------------------------------------------------------------------------------------------


def _job_class():
    from life_model.work.job import Job

    return Job


def _lever_job_ids(ctx) -> set[str]:
    """Ids of every job ``bridge`` or ``rework`` started on this trial."""
    return _state(ctx).setdefault("created", set())


@register
class PartTimeLever(LiveLever):
    """``parttime:<job>:<pct>`` (preference), one-way: cut a W-2 job to ``pct``% of its base pay from this month, the
    engine's ``change_job`` with ``salary_annual`` (the payroll true-up applies it to this month's pay). The new base
    is ``pct``% of the job's base salary when the edit is made; it grows with the job's raises after. What does not
    scale: the employer plan's match is a percent of pay (it scales), but a health premium, stock grants and a
    pension's own terms are the job's as written. The hours are cut by the same share, which the objective counts as
    time off (:func:`life_model_gym.reward.trials.set_hours_share`). Legal once per job while its owner is alive and it is not
    retired."""

    family = "parttime"
    values = ("50", "75")
    one_time = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self._cut: set[str] = set()

    def targets(self) -> list[str]:
        lever_jobs = _lever_job_ids(self.ctx)
        return [key for key, job in _owned(self.ctx, _job_class()) if job.kind == "w2" and key not in lever_jobs]

    def legal_values(self, target: str) -> tuple[str, ...]:
        job = self.ctx.household.items.get(target)
        if job is None or target in self._cut or job.retired or job.owner.is_deceased or job.salary.base <= 0:
            return ()
        return self.values

    def current(self, target: str) -> str | None:
        return None

    def salary(self, target: str, value: str) -> float:
        """The base pay an edit to ``value`` sets now."""
        return _money(float(value) / 100 * self.ctx.household.items[target].salary.base)

    def event(self, target: str, value: str) -> dict:
        job = self.ctx.household.items[target]
        pid = _person_id(self.ctx, job.owner)
        return {"action": "change_job", "person": pid, "job": target, "salary_annual": self.salary(target, value)}

    def apply(self, target: str, value: str) -> None:
        _apply(self.ctx, self.event(target, value))
        set_hours_share(self.ctx.model, target, float(value) / 100)
        self._cut.add(target)


class _NewJobLever(LiveLever):
    """A job at a share of the person's last base pay, started by ``change_job`` with ``new_job`` (a W-2 job of
    :data:`BRIDGE_EMPLOYER` and a number, raises at the economy's wage growth, default withholding, no employer plan
    or health premium); ``end`` stops it (``change_job`` with ``stop``). One such job at a time per person, across
    ``bridge`` and ``rework``. The last base pay is the largest base salary among the person's own W-2 jobs, all
    retired, as the model holds it when the edit is made (a retired job's base keeps the raises of its pay path)."""

    one_time = True
    #: Starting and ending a job changes what the contribution and retirement levers allow.
    affects = None
    last_age: ClassVar[int] = 0
    #: Whether the share of pay is a share of hours (time off for the rest) rather than a lower wage.
    part_time: ClassVar[bool] = False

    def targets(self) -> list[str]:
        lever_jobs = _lever_job_ids(self.ctx)
        out = []
        for pid in self.ctx.person_ids():
            person = self.ctx.person(pid)
            if person is not None and any(j.kind == "w2" and j.spec_id not in lever_jobs for j in person.jobs):
                out.append(pid)
        return out

    def _active(self, pid: str) -> tuple[str, Any] | None:
        """``(family, job)`` of the person's job started by these levers and not ended, or None."""
        entry = _state(self.ctx)["jobs"].get(pid)
        if entry is None:
            return None
        job = self.ctx.household.items.get(entry[1])
        if job is None or job.retired:
            return None
        return entry[0], job

    def last_base(self, pid: str) -> float:
        lever_jobs = _lever_job_ids(self.ctx)
        person = self.ctx.person(pid)
        return max(
            (float(j.salary.base) for j in person.jobs if j.kind == "w2" and j.spec_id not in lever_jobs), default=0.0
        )

    def legal_values(self, target: str) -> tuple[str, ...]:
        person = self.ctx.person(target)
        if person is None or person.is_deceased or _acted(self.ctx, f"job:{target}"):
            return ()
        active = self._active(target)
        if active is not None:
            return ("end",) if active[0] == self.family else ()
        if person.age_years_fractional >= self.last_age or any(not job.retired for job in person.jobs):
            return ()
        if self.last_base(target) <= 0:
            return ()
        return tuple(v for v in self.values if v != "end")

    def current(self, target: str) -> str | None:
        return None

    def salary(self, target: str, value: str) -> float:
        return _money(float(value) / 100 * self.last_base(target))

    def event(self, target: str, value: str) -> dict:
        if value == "end":
            _, job = self._active(target)
            return {"action": "change_job", "person": target, "job": job.spec_id, "stop": True}
        job_id = _fresh_id(self.ctx, f"{self.family}_{target}")
        new_job = {
            "id": job_id,
            # One employer name per job: the engine's checks tell a job's income apart by its employer.
            "company": f"{BRIDGE_EMPLOYER} {len(_lever_job_ids(self.ctx)) + 1}",
            "salary_annual": self.salary(target, value),
            "raise_pct": "economy",
            "payroll": {"withholding": "w4_default"},
        }
        return {"action": "change_job", "person": target, "new_job": new_job}

    def apply(self, target: str, value: str) -> None:
        event = self.event(target, value)
        _apply(self.ctx, event)
        state = _state(self.ctx)
        if value == "end":
            state["jobs"].pop(target)
        else:
            state["jobs"][target] = (self.family, event["new_job"]["id"])
            _lever_job_ids(self.ctx).add(event["new_job"]["id"])
            if self.part_time:
                set_hours_share(self.ctx.model, event["new_job"]["id"], float(value) / 100)
        _act(self.ctx, f"job:{target}")


@register
class BridgeLever(_NewJobLever):
    """``bridge:<person>:<pct>`` (preference), one-way: take a part-time bridge job at ``pct``% (30, 50) of the last
    base pay, from this month, once every job of the person's has retired and while under 70; ``end`` stops it.
    See :class:`_NewJobLever`. The offer is an assumption: a job of that pay is taken to be available."""

    family = "bridge"
    values = ("30", "50", "end")
    last_age = BRIDGE_LAST_AGE
    part_time = True


@register
class ReworkLever(_NewJobLever):
    """``rework:<person>:<pct>`` (preference), one-way: return to work at ``pct``% (75, 100) of the last base pay,
    from this month, once every job of the person's has retired and while under 67; ``end`` stops it. See
    :class:`_NewJobLever`. The offer is an assumption: the employer is taken to hire at that pay."""

    family = "rework"
    values = ("75", "100", "end")
    last_age = REWORK_LAST_AGE


# --------------------------------------------------------------------------------------------------
# Housing
# --------------------------------------------------------------------------------------------------


def _home_class():
    from life_model.housing.home import Home

    return Home


def assumed_home_growth(ctx, home: Any) -> float:
    """The yearly appreciation (percent) assumed for ``home`` (a spec home or the model's): its own rate, else the
    economy's assumed mean home appreciation, never a year's draw."""
    rate = getattr(home, "value_growth_pct", getattr(home, "_value_yearly_increase_override", None))
    if isinstance(rate, (int, float)) and not isinstance(rate, bool):
        return float(rate)
    config = ctx.model.economy.config
    if config.mode == "stochastic":
        return float(config.stochastic.home_appreciation_mean)
    return float(config.home_appreciation)


def _scheduled(ctx) -> list[Any]:
    schedule = ctx.household.life_events
    return [] if schedule is None else list(schedule.life_events)


def _planned_homes(ctx) -> set[str]:
    """Ids of the homes a scheduled spec event still ahead sells (a ``move`` or ``sell_home``), read once per pause."""
    cache = _state(ctx).get("planned")
    epoch = ctx.epoch()
    if cache is not None and cache[0] == epoch and cache[1] == len(_scheduled(ctx)):
        return cache[2]
    from life_model_gym.actions.rules import _source

    out = set()
    for event in _scheduled(ctx):
        action = _source(event, "action")
        if action == "move" and _source(event, "sell_home"):
            out.add(_source(event, "sell_home"))
        elif action == "sell_home":
            out.add(_source(event, "home"))
    _state(ctx)["planned"] = (epoch, len(_scheduled(ctx)), out)
    return out


def _selling_cost_pct(ctx) -> float:
    return float(ctx.model.base_config.housing.selling_cost_percent)


def _closing_cost_pct(ctx, home: Any = None) -> float:
    pct = getattr(home, "closing_cost_percent", None) if home is not None else None
    return float(ctx.model.base_config.housing.closing_cost_percent if pct is None else pct)


def _net_proceeds(ctx, home: Any) -> float:
    """What a sale of ``home`` now leaves in the bank: its simulated value less selling costs, the mortgage and the
    lines it secures (as ``Home.sell`` pays them)."""
    value = float(home.home_value)
    debt = float(home.mortgage.principal) if home.mortgage is not None else 0.0
    debt += sum(float(line.balance) for line in home.person.home_equity_lines if line.home is home)
    return value * (1 - _selling_cost_pct(ctx) / 100) - debt


class _HomeLever(LiveLever):
    """A lever on an owned home (by its spec id: the spec's homes and those an event bought), legal while the home is
    not sold, its owner is alive, nothing was done to it this month and no scheduled spec event ahead sells it (the
    household's own plan decides then; ``buy`` re-times or cancels that plan)."""

    one_time = True
    #: Selling a home ends its mortgage's levers and frees cash.
    affects = None

    def targets(self) -> list[str]:
        return [key for key, _ in _owned(self.ctx, _home_class())]

    def _home(self, target: str) -> Any:
        return self.ctx.household.items[target]

    def _open(self, target: str) -> bool:
        home = self._home(target)
        return (
            not home.sold
            and not home.person.is_deceased
            and home.home_value > 0
            and not _acted(self.ctx, f"home:{target}")
            and target not in _planned_homes(self.ctx)
        )

    def current(self, target: str) -> str | None:
        return None

    def apply(self, target: str, value: str) -> None:
        _apply(self.ctx, self.event(target, value))
        _act(self.ctx, f"home:{target}")
        _act(self.ctx, "household")


@register
class SellLever(_HomeLever):
    """``sell:<home>:rent`` (preference), one-way: sell the home this month and rent from then on, the engine's
    ``move`` with ``sell_home`` (the home's simulated value, less the configured selling costs; the mortgage and any
    line it secures paid off; the gain taxed above the §121 exclusion) and ``new_rental``. The rent is the
    convention :data:`RENT_YIELD_PCT` of the home's value when the edit is made, a twelfth a month, growing after at
    the appreciation the economy assumes for homes (:func:`assumed_home_growth`): the objective counts an owned home as
    consuming its rental value, which grows with the home, so a rent growing slower would make selling look like
    consuming less of the same home."""

    family = "sell"
    values = ("rent",)

    def legal_values(self, target: str) -> tuple[str, ...]:
        return self.values if self._open(target) else ()

    def rent(self, target: str) -> float:
        """The monthly rent an edit now sets."""
        return _money(float(self._home(target).home_value) * RENT_YIELD_PCT / 100 / 12)

    def event(self, target: str, value: str) -> dict:
        home = self._home(target)
        rental = {
            "kind": "rental",
            "id": _fresh_id(self.ctx, "rental_after_sale"),
            "name": "Apartment",
            "rent_monthly": self.rent(target),
            "rent_growth_pct": assumed_home_growth(self.ctx, home),
        }
        return {
            "action": "move",
            "person": _person_id(self.ctx, home.person),
            "sell_home": target,
            "new_rental": rental,
        }


@register
class DownsizeLever(_HomeLever):
    """``downsize:<home>:<pct>`` (preference), one-way: sell the home this month and buy, for cash, a home costing
    ``pct``% (50, 75) of its simulated value, the engine's ``move`` with ``sell_home`` and ``buy_home``. The new home's
    price is its value (a smaller home of the same kind, in the same state); its property tax and insurance rates are
    the old home's, its upkeep and HOA dues the old home's scaled by ``pct``%, growing with the economy; closing
    costs are the configured default. Legal when the sale's net proceeds cover the price and closing costs."""

    family = "downsize"
    values = ("50", "75")

    def price(self, target: str, value: str) -> float:
        return float(round(float(value) / 100 * float(self._home(target).home_value), -2))

    def legal_values(self, target: str) -> tuple[str, ...]:
        if not self._open(target):
            return ()
        home = self._home(target)
        proceeds = _net_proceeds(self.ctx, home)
        closing = _closing_cost_pct(self.ctx) / 100
        return tuple(v for v in self.values if proceeds >= self.price(target, v) * (1 + closing))

    def event(self, target: str, value: str) -> dict:
        home = self._home(target)
        price = self.price(target, value)
        share = float(value) / 100
        value_now = float(home.home_value)
        cost = home.expenses
        expenses: dict[str, Any] = {}
        if cost.property_tax_annual is None:
            expenses["property_tax_pct"] = float(cost.property_tax_percent)
        else:
            expenses["property_tax_pct"] = round(100 * float(cost.property_tax_annual) / value_now, 4)
        if cost.insurance_annual is None:
            expenses["insurance_pct"] = float(cost.home_insurance_percent)
        else:
            expenses["insurance_pct"] = round(100 * float(cost.insurance_annual) / value_now, 4)
        expenses["maintenance_annual"] = _money(float(cost.maintenance_amount) * share)
        expenses["maintenance_growth_pct"] = "economy"
        if cost.hoa_amount:
            expenses["hoa_monthly"] = _money(float(cost.hoa_amount) * share / 12)
            expenses["hoa_growth_pct"] = "economy"
        new_home = {
            "kind": "home",
            "id": _fresh_id(self.ctx, "home_downsized"),
            "name": "Smaller home",
            "purchase_price": price,
            "down_payment": price,
            "expenses": expenses,
        }
        return {
            "action": "move",
            "person": _person_id(self.ctx, home.person),
            "sell_home": target,
            "buy_home": new_home,
        }


@register
class StateLever(LiveLever):
    """``state:hh:<code>`` (preference), one-way: move the household to another state this month, the engine's
    ``move`` with ``state`` (the person and the spouse; part-year state returns that year). Legal for a household that
    owns no home (a home ties it to its state: sell it first) and in which nobody works (a job is taken to stay where
    it is), when the first living adult is a U.S. resident outside that state; at most once a month. The rent, the
    spending and everything else move unchanged; the cost of moving is not modeled."""

    family = "state"
    values = MOVE_STATES
    one_time = True

    def targets(self) -> list[str]:
        return ["hh"]

    def _mover(self) -> tuple[str, Any] | None:
        for pid in self.ctx.person_ids():
            person = self.ctx.person(pid)
            if person is not None and not person.is_deceased:
                return pid, person
        return None

    def legal_values(self, target: str) -> tuple[str, ...]:
        mover = self._mover()
        if mover is None or _acted(self.ctx, "household"):
            return ()
        residence = mover[1].residence
        if residence.country != "US":
            return ()
        people = [p for p in self.ctx.household.people.values() if not p.is_deceased]
        if any(not job.retired for p in people for job in p.jobs):
            return ()
        homes = self.ctx.model.registries.homes.get_all_items()
        if any(not home.sold and not home.person.is_deceased for home in homes):
            return ()
        return tuple(v for v in self.values if v != residence.region)

    def current(self, target: str) -> str | None:
        return None

    def event(self, target: str, value: str) -> dict:
        return {"action": "move", "person": self._mover()[0], "state": value}

    def apply(self, target: str, value: str) -> None:
        _apply(self.ctx, self.event(target, value))
        _act(self.ctx, "household")


@register
class BuyLever(LiveLever):
    """``buy:<event id>:<act>`` (preference), one-way: a home purchase the spec plans (a ``move`` or ``buy_home``
    event with a home, by the event's id) made this month (``now``), a year later (``d1``) or not at all
    (``cancel``: the whole planned move dropped, so the rental or the home it would end stays). The home, its
    mortgage terms and its expenses are the spec's; only the date moves, and with it the price, the down payment and
    the mortgage amount (and its start year), scaled by the home's assumed appreciation over the shift:
    ``(1 + g / 100) ** (months / 12)``, with ``g`` the home's own ``value_growth_pct`` or, for a home that follows the
    economy, the economy's assumed mean home appreciation (never a year's draw). ``now`` is legal when the buyer's
    bank cash (with what the move's own sale would bring) covers the down payment and closing costs; ``d1`` while the
    new date is within the run. Re-dates the scheduled event itself, as the spec dated that month compiles it."""

    family = "buy"
    values = ("now", "d1", "cancel")
    one_time = True
    affects = None

    def __init__(self, ctx):
        super().__init__(ctx)
        self._ids: list[str] = []
        for event in ctx.data.get("events") or []:
            home = event.get("buy_home") if event.get("action") == "move" else event.get("home")
            if event.get("action") in BUY_ACTIONS and isinstance(event.get("id"), str) and home is not None:
                self._ids.append(event["id"])

    def targets(self) -> list[str]:
        return list(self._ids)

    def _ahead(self, target: str) -> list[Any]:
        from life_model_gym.actions.rules import _source

        return [e for e in _scheduled(self.ctx) if _source(e, "id") == target and _source(e, "action") in BUY_ACTIONS]

    def _now_index(self) -> int:
        model = self.ctx.model
        return int(model.year) * 12 + int(model.month) - 1

    def _due_index(self, life_event: Any) -> int:
        return int(life_event.year) * 12 + int(self.ctx.household.life_events.due_month(life_event)) - 1

    def growth(self, home: Any) -> float:
        """The yearly appreciation (percent) the price is moved by: the home's own rate, else the economy's assumed
        mean home appreciation."""
        return assumed_home_growth(self.ctx, home)

    def legal_values(self, target: str) -> tuple[str, ...]:
        ahead = self._ahead(target)
        if not ahead or _acted(self.ctx, f"buy:{target}"):
            return ()
        source = ahead[0].spec_source
        buyer = self.ctx.person(source.person)
        if buyer is None or buyer.is_deceased:
            return ()
        due = self._due_index(ahead[0])
        out = ["cancel"]
        if (due // 12) + 1 <= int(self.ctx.model.end_year):
            out.append("d1")
        if due > self._now_index() and self._affordable_now(target, source, buyer):
            out.append("now")
        return tuple(v for v in self.values if v in out)

    def _home_of(self, source: Any) -> Any:
        return source.buy_home if source.action == "move" else source.home

    def _affordable_now(self, target: str, source: Any, buyer: Any) -> bool:
        moved = self.redated_event(target, "now")
        home = self._home_of(moved)
        closing = float(home.purchase_price) * _closing_cost_pct(self.ctx, home) / 100
        cash = float(buyer.usable_bank_balance)
        if source.action == "move" and source.sell_home:
            sold = self.ctx.household.items.get(source.sell_home)
            if sold is not None and not sold.sold:
                cash += max(0.0, _net_proceeds(self.ctx, sold))
        return cash >= float(home.down_payment) + closing

    def _new_date(self, target: str, value: str) -> tuple[int, int, int]:
        """``(year, month, months moved)`` of the purchase after an edit to ``value``."""
        ahead = self._ahead(target)
        due = self._due_index(ahead[0])
        if value == "now":
            new = self._now_index()
        else:
            new = due + 12
        return new // 12, new % 12 + 1, new - due

    def redated_event(self, target: str, value: str) -> Any:
        """The spec event an edit to ``now`` or ``d1`` puts in force (a validated spec event)."""
        source = self._ahead(target)[0].spec_source
        year, month, shift = self._new_date(target, value)
        home = self._home_of(source)
        factor = (1 + self.growth(home) / 100) ** (shift / 12)
        update: dict[str, Any] = {
            "purchase_price": _money(home.purchase_price * factor),
            "down_payment": _money(home.down_payment * factor),
        }
        if home.current_value is not None:
            update["current_value"] = _money(home.current_value * factor)
        if home.mortgage is not None:
            mortgage_update: dict[str, Any] = {"original_amount": _money(home.mortgage.original_amount * factor)}
            if getattr(home.mortgage, "start_year", None) is not None:
                mortgage_update["start_year"] = year
            update["mortgage"] = home.mortgage.model_copy(update=mortgage_update)
        new_home = home.model_copy(update=update)
        at = type(source.at)(year=year, month=month)
        field = "buy_home" if source.action == "move" else "home"
        return source.model_copy(update={field: new_home, "at": at})

    def event(self, target: str, value: str) -> dict | None:
        """The spec event (data) the edit puts in force in place of the planned one (None for ``cancel``)."""
        if value == "cancel":
            return None
        from life_model.spec import to_data

        data = to_data(self.redated_event(target, value))
        data.pop("spec_version", None)
        return data

    def current(self, target: str) -> str | None:
        return None

    def apply(self, target: str, value: str) -> None:
        ahead = self._ahead(target)
        schedule = self.ctx.household.life_events
        if value == "cancel":
            gone = {id(e) for e in ahead}
            schedule.life_events = [e for e in schedule.life_events if id(e) not in gone]
        else:
            moved = self.redated_event(target, value)
            year, month, _ = self._new_date(target, value)
            field = "buy_home" if moved.action == "move" else "home"
            for life_event in ahead:
                args = list(life_event.event_args)
                for i, arg in enumerate(args):
                    if arg is life_event.spec_source:
                        args[i] = moved
                    elif arg is getattr(life_event.spec_source, field):
                        args[i] = getattr(moved, field)
                life_event.event_args = tuple(args)
                life_event.spec_source = moved
                life_event.year = year
                life_event.set_date(month, None)
        # The built spec the live entry point validates later events against is the household as this edit leaves
        # it (the spec with the event re-dated or dropped), so a later sale of the home it buys is checked against
        # the purchase's new date.
        built = self.ctx.household
        events = [] if value == "cancel" else [moved]
        built.spec = built.spec.model_copy(
            update={"events": [e for old in built.spec.events for e in (events if old.id == target else [old])]}
        )
        _act(self.ctx, f"buy:{target}")
        _act(self.ctx, "household")


# --------------------------------------------------------------------------------------------------
# Debt
# --------------------------------------------------------------------------------------------------


@register
class HelocLever(LiveLever):
    """``heloc:<line>:<pct>`` (preference: borrowing to spend), one-time: draw ``pct``% (10, 25) of a home-equity
    line's undrawn credit into the bank this month, the engine's ``heloc_draw``. The amount is fixed when the edit is
    made. Targets are the lines the spec gives (opening a line is not an event); legal while the line's home is not
    sold, its owner is alive and it has at least two units of credit undrawn, once a month."""

    family = "heloc"
    values = ("10", "25")
    one_time = True

    def targets(self) -> list[str]:
        from life_model.debt.heloc import HomeEquityLine

        return [key for key, _ in _owned(self.ctx, HomeEquityLine)]

    def legal_values(self, target: str) -> tuple[str, ...]:
        line = self.ctx.household.items[target]
        if line.person.is_deceased or line.home.sold or _acted(self.ctx, f"heloc:{target}"):
            return ()
        return self.values if line.get_available_credit() >= 2 else ()

    def amount(self, target: str, value: str) -> float:
        return _money(float(value) / 100 * self.ctx.household.items[target].get_available_credit())

    def event(self, target: str, value: str) -> dict:
        line = self.ctx.household.items[target]
        return {
            "action": "heloc_draw",
            "person": _person_id(self.ctx, line.person),
            "heloc": target,
            "amount": self.amount(target, value),
        }

    def current(self, target: str) -> str | None:
        return None

    def apply(self, target: str, value: str) -> None:
        _apply(self.ctx, self.event(target, value))
        _act(self.ctx, f"heloc:{target}")


#: Months a mortgage must have run before ``refi`` may refinance it: since the lever last refinanced it, and since its
#: home was bought, for a home bought in the run. A lender's seasoning of a rate-and-term refinance is commonly six to
#: twelve months; twelve also keeps a policy from paying closing costs on the same loan more than once a year.
REFI_SEASONING_MONTHS = 12


def market_mortgage_rate(ctx, currency: str | None = None) -> float:
    """The market mortgage rate (annual percent) quoted in the latest month simulated, or in the first month before
    any has run (the start year is resolved when the model is built). A decision between months reads last month's
    quote: this month's moves with this month's bond return, and in a January pause the new year is not resolved yet
    (resolving it early would move its draws)."""
    model = ctx.model
    economy = model.economy
    if ctx.month_index == 0:
        year, month = int(model.year), int(model.month)
    else:
        year, month = (int(model.year), int(model.month) - 1) if model.month > 1 else (int(model.year) - 1, 12)
    return float(economy.mortgage_rate(year, month, currency=currency))


@register
class RefiLever(LiveLever):
    """``refi:<home>:<term>`` (efficiency), one-way: refinance the home's mortgage this month at the market rate, the
    engine's ``refinance`` without ``rate_pct`` (the economy's mortgage rate of this month, as the dated spec event
    takes it), for the loan's remaining term (``keep``: the months left) or a new 15- or 30-year term, no cash out.
    The closing costs are the engine's configured closing cost (``housing.closing_cost_percent``) on the balance when
    the edit is made, rolled into the new loan. The lever never chooses the rate: legality does not ask whether the
    market rate is below the loan's (when it is worth it is the caller's to judge); :meth:`rate_gap` gives the loan's rate less
    last month's market rate for a rule to condition on. Legal for an owned home with a mortgage balance, its owner
    alive and a U.S. person, once the mortgage has run :data:`REFI_SEASONING_MONTHS` months (since the lever last
    refinanced it, and since a purchase in the run), at most once a month."""

    family = "refi"
    values = ("keep", "15", "30")
    one_time = True

    def __init__(self, ctx):
        super().__init__(ctx)
        #: home -> month index of the lever's last refinance of it.
        self._last: dict[str, int] = {}

    def targets(self) -> list[str]:
        return [key for key, home in _owned(self.ctx, _home_class()) if home.mortgage is not None]

    def _now_index(self) -> int:
        model = self.ctx.model
        return int(model.year) * 12 + int(model.month) - 1

    def _seasoned(self, target: str, home: Any) -> bool:
        last = self._last.get(target)
        if last is not None and self.ctx.month_index - last < REFI_SEASONING_MONTHS:
            return False
        bought = getattr(home, "purchase_period", None)
        if bought is None:
            return True
        model = self.ctx.model
        bought_index = bought[0] * 12 + bought[1] - 1
        if bought_index < int(model.start_year) * 12 + int(model.start_month) - 1:
            return True  # bought before the run
        return self._now_index() - bought_index >= REFI_SEASONING_MONTHS

    def legal_values(self, target: str) -> tuple[str, ...]:
        from .families import _is_us

        home = self.ctx.household.items[target]
        loan = home.mortgage
        if home.sold or home.person.is_deceased or loan is None or loan.principal <= 0 or loan.remaining_months < 1:
            return ()
        pid = _person_id(self.ctx, home.person)
        if pid is None or not _is_us(self.ctx, pid) or _acted(self.ctx, f"refi:{target}"):
            return ()
        return self.values if self._seasoned(target, home) else ()

    def loan_rate(self, target: str) -> float:
        """The mortgage's quoted annual rate (percent)."""
        loan = self.ctx.household.items[target].mortgage
        quoted = getattr(loan, "quoted_rate_pct", None)
        return float(loan.yearly_interest_rate if quoted is None else quoted)

    def rate_gap(self, target: str) -> float:
        """The loan's quoted rate less last month's market mortgage rate (points; positive: the market is lower)."""
        home = self.ctx.household.items[target]
        return self.loan_rate(target) - market_mortgage_rate(self.ctx, home.currency)

    def costs(self, target: str) -> float:
        """The closing costs an edit now rolls in: the configured closing cost on the balance."""
        loan = self.ctx.household.items[target].mortgage
        return _money(float(loan.principal) * _closing_cost_pct(self.ctx) / 100)

    def event(self, target: str, value: str) -> dict:
        home = self.ctx.household.items[target]
        event: dict[str, Any] = {
            "action": "refinance",
            "person": _person_id(self.ctx, home.person),
            "debt": target,
            "costs": self.costs(target),
            "finance_costs": True,
        }
        if value == "keep":
            event["term_months"] = int(home.mortgage.remaining_months)
        else:
            event["term_years"] = int(value)
        return event

    def current(self, target: str) -> str | None:
        return None

    def apply(self, target: str, value: str) -> None:
        _apply(self.ctx, self.event(target, value))
        self._last[target] = self.ctx.month_index
        _act(self.ctx, f"refi:{target}")
