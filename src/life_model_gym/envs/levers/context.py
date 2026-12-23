# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""What a live lever reads and calls on a running model: spec targets resolved to agents, the household's written
spending, and the engine's own event handlers.

A :class:`LiveContext` is made once per live trial (:func:`life_model_gym.envs.levers.bind`) from the built model and the spec
data it was built from. It never draws a random number and never asks the economy for a year not yet simulated: it
reads balances, spending budgets, jobs and loans as they stand between two months.

**Engine handlers.** Where the engine has a dated spec event for an action, a lever calls that event's handler
(``life_model.spec.events``): ``_change_contribution``, ``_stop_contribution`` and ``_prepay_mortgage``. A handler is
called with the household builder, of which it reads only ``built`` (the spec-id to agent map the model keeps as
``model.household``) and ``model``; :class:`_HandlerHost` is that pair. The event object it gets is the spec event
itself (built with ``model_construct``, so a positional item key is accepted where a spec would need an id). The
tests hold each lever to a trial of a spec carrying the same event, so a change in a handler shows up there.
"""

import calendar
from dataclasses import dataclass
from typing import Any

from life_model_gym.actions.steps import find_item, item_ref, items, loan_targets, people

__all__ = ["LiveContext"]


@dataclass(frozen=True)
class _HandlerHost:
    """The two attributes of the household builder an event handler reads (see the module docstring)."""

    built: Any
    model: Any

    def item(self, key: str) -> Any:
        """The agent of spec item ``key`` (what a country fragment's event context answers)."""
        return self.built.item(key)


class LiveContext:
    """A running model and the spec data it was built from, with the lookups the levers share."""

    def __init__(self, model: Any, spec_data: dict):
        self.model = model
        self.data = spec_data
        self.household = model.household
        self.host = _HandlerHost(model.household, model)
        self._canonical: dict | None = None
        self._keys: dict[int, str] = {}
        for key, agent in self.household.items.items():
            self._keys.setdefault(id(agent), key)
        self._loans: tuple[tuple, list] | None = None
        self._rules: Any = False

    # --- the rule executor's levers --------------------------------------------------------------

    def rule_levers(self) -> Any:
        """The monthly environment's rule-executor levers (``life_model_gym.envs.spec_env._Levers``) over every person of the spec and
        the five families it runs (``spend``, ``alloc``, ``claim``, ``retire``, ``roth``), bound to this model as the
        environment binds them at the run's first month; None for a model the executor cannot run (more than one
        currency). Made once, on first use, and shared by the five live families."""
        if self._rules is False:
            from life_model_gym.actions.steps import ConditionalStepUnsupported
            from life_model_gym.envs.spec_env import LEVERS, _Levers

            levers = _Levers(self.data, self.person_ids(), LEVERS)
            try:
                levers.begin_year(self.model)
            except ConditionalStepUnsupported:
                levers = None
            self._rules = levers
        return self._rules

    def adult_index(self, person_id: str) -> int | None:
        """The rule-executor index of ``person_id`` (None without the executor or the person)."""
        levers = self.rule_levers()
        if levers is None:
            return None
        return next((k for k, a in enumerate(levers.adults) if a.person_id == person_id), None)

    # --- the clock --------------------------------------------------------------------------------

    def epoch(self) -> tuple[int, Any, int]:
        """What the household's targets can change with: the months simulated, the stage running and the number of
        items the model holds (an event that buys a home adds one). Nothing an edit does between two months changes
        it, so a lookup keyed on it holds for the whole pause."""
        model = self.model
        return (int(model.period), model.current_stage, len(self.household.items))

    @property
    def between_months(self) -> bool:
        """Whether the model is paused between two months (no stage running) and not finished."""
        return self.model.current_stage is None and not self.model.is_finished

    @property
    def month_index(self) -> int:
        """Months simulated so far (0 before the first simulated month)."""
        return int(self.model.period)

    # --- people and items -------------------------------------------------------------------------

    def person(self, person_id: str) -> Any:
        return self.household.people.get(person_id)

    def person_ids(self) -> list[str]:
        return [str(p["id"]) for p in people(self.data)]

    def living(self, person_id: str) -> bool:
        person = self.person(person_id)
        return person is not None and not person.is_deceased

    def anyone_alive(self) -> bool:
        return any(not p.is_deceased for p in self.household.people.values())

    def key_of(self, agent: Any) -> str | None:
        """The model's item key of ``agent`` (its spec id, or ``<person>.<collection>[<n>]``)."""
        key = self._keys.get(id(agent))
        if key is None:
            for k, a in self.household.items.items():
                if a is agent:
                    self._keys[id(agent)] = k
                    return k
        return key

    def spec_item_agent(self, person_id: str, collection: str, item: dict) -> Any:
        """The agent built for spec ``item`` of ``person_id``'s ``collection`` (None when the model has none)."""
        if item.get("id") is not None:
            return self.household.items.get(str(item["id"]))
        # An item without an id is keyed by its position in the canonical spec the model was built from.
        if self._canonical is None:
            from life_model.spec import to_data

            self._canonical = to_data(self.household.spec)
        person = next((p for p in people(self._canonical) if p.get("id") == person_id), None)
        for index, other in enumerate((person or {}).get(collection) or []):
            if other == item:
                return self.household.items.get(f"{person_id}.{collection}[{index}]")
        return None

    def agent_of_ref(self, ref: str, collection: str | None = None) -> Any:
        """The agent a target reference (:func:`life_model_gym.actions.steps.find_item`) names, or None."""
        where = find_item(self.data, ref, collection)
        if where is None:
            agent = self.household.items.get(ref)
            return agent if collection is None or agent is not None else None
        person_id = str(where.person(self.data)["id"])
        return self.spec_item_agent(person_id, where.collection, where.get(self.data))

    def accounts_of_kind(self, person_id: str, kinds: tuple[str, ...]) -> list[tuple[str, Any]]:
        """``(target reference, agent)`` of the person's spec accounts of ``kinds``, in spec order."""
        person = next(p for p in people(self.data) if p["id"] == person_id)
        out = []
        for index, item in items(person, "accounts", kinds):
            ref = item_ref(person, "accounts", index)
            agent = self.spec_item_agent(person_id, "accounts", item)
            if ref is not None and agent is not None:
                out.append((ref, agent))
        return out

    def loans(self) -> list[tuple[str, str, Any, Any]]:
        """``(target reference, owner id, holder, loan)`` of every loan a lever can pay down: the spec's mortgaged
        homes and car and student loans, then each home with an id and a mortgage that an event bought since
        (``holder`` is the home for a mortgage, else the loan). Read once per :meth:`epoch`."""
        epoch = self.epoch()
        if self._loans is None or self._loans[0] != epoch:
            self._loans = (epoch, self._read_loans())
        return list(self._loans[1])

    def _read_loans(self) -> list[tuple[str, str, Any, Any]]:
        out = []
        seen = set()
        for ref, where in loan_targets(self.data):
            owner = str(where.person(self.data)["id"])
            holder = self.spec_item_agent(owner, where.collection, where.get(self.data))
            if holder is None:
                continue
            loan = holder.mortgage if where.collection == "housing" else holder
            seen.add(id(holder))
            out.append((ref, owner, holder, loan))
        from life_model.housing.home import Home

        for key, agent in self.household.items.items():
            if isinstance(agent, Home) and id(agent) not in seen and agent.mortgage is not None and "." not in key:
                seen.add(id(agent))
                out.append((key, str(agent.person.spec_id or ""), agent, agent.mortgage))
        return out

    # --- money ------------------------------------------------------------------------------------

    def written_spending(self) -> float:
        """The household's written living spending for the current year (nominal): every living member's base
        spending plus the annual amount of each categorized line active this year, each budget once."""
        year = int(self.model.year)
        seen: dict[int, Any] = {}
        for person in self.household.people.values():
            if not person.is_deceased and person.spending is not None:
                seen.setdefault(id(person.spending), person.spending)
        total = 0.0
        for budget in seen.values():
            total += float(budget.base)
            total += sum(line.annual_amount for line in budget.categories.values() if line.active(year) and line.amount)
        return total

    def months_of_spending(self, months: int) -> float:
        """``months`` of :meth:`written_spending`, rounded to 100 (as :func:`life_model_gym.actions.steps.months_of_spending`
        rounds the starting spending)."""
        return float(round(self.written_spending() * months / 12.0, -2))

    # --- the schedule -----------------------------------------------------------------------------

    def schedule(self) -> Any:
        """The model's life-event schedule (made, as the builder makes it, when the model has none)."""
        if self.household.life_events is None:
            from life_model.lifeevents import LifeEvents

            self.household.life_events = LifeEvents(self.model)
        return self.household.life_events

    def last_day(self) -> int:
        return calendar.monthrange(int(self.model.year), int(self.model.month))[1]
