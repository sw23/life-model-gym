# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""What a household will not do: hard limits applied before anything is optimized.

A preference profile prices a cut in spending or another year of work; it cannot say that a change is out of the
question. :class:`HouseholdLimits` does. A change outside the limits is never simulated, ranked or offered, so a large
gain from working longer cannot outweigh "not past 67".

* ``max_spending_cut_pct`` and ``min_spending_annual`` bound how far living spending may be cut (the tighter one
  binds). The minimum is in start-year money, against the household's written base spending (every person's
  ``spending.amount_annual``).
* ``latest_retirement_age`` is the age past which nobody is asked to work. A person who already plans to work longer
  keeps their plan; no change moves them later still.
* ``refuse`` names families of change that are out of the question: a step family (:data:`life_model_gym.actions.steps.FAMILIES`) or
  a live lever (:data:`life_model_gym.envs.levers.REGISTRY`: ``sell``, ``downsize``, ``state``, ``rework``, ``bridge``, ...).

A rule that delays a retirement can do so up to :data:`~life_model_gym.actions.steps.RETIRE_DELAY_CAP_YEARS` years, so it is allowed
only when the longest delay stays within the limit for everyone it may delay. The limits bind changes the adviser
proposes, not the household as written. Without limits every result is exactly what it is without this module.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from life_model_gym.actions.steps import (
    RETIRE_DELAY_CAP_YEARS,
    Lever,
    Step,
    people,
    planned_retirement_age,
    vocabulary_families,
)

__all__ = ["NO_LIMITS", "HouseholdLimits", "add_limit_arguments", "limits_from_arguments"]


def _known_families() -> set[str]:
    from life_model_gym.envs.levers import catalogue  # noqa: F401 - registers the live families
    from life_model_gym.envs.levers.base import REGISTRY

    return set(vocabulary_families("extended")) | set(REGISTRY)


@dataclass(frozen=True)
class HouseholdLimits:
    """Changes a household rules out (see the module docstring); the default rules out nothing."""

    max_spending_cut_pct: float | None = None
    min_spending_annual: float | None = None
    latest_retirement_age: float | None = None
    refuse: tuple[str, ...] = ()

    def __post_init__(self):
        for name, high in (
            ("max_spending_cut_pct", 100.0),
            ("min_spending_annual", math.inf),
            ("latest_retirement_age", 120.0),
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= high:
                raise ValueError(f"{name} must be a number from 0 to {high:g}, got {value!r}")
            object.__setattr__(self, name, float(value))
        if isinstance(self.refuse, str):
            raise TypeError("refuse takes a sequence of family names")
        refuse = tuple(sorted({str(f) for f in self.refuse}))
        unknown = sorted(set(refuse) - _known_families()) if refuse else []
        if unknown:
            raise ValueError(f"unknown families of change: {', '.join(unknown)}")
        object.__setattr__(self, "refuse", refuse)

    def __bool__(self) -> bool:
        return self != NO_LIMITS

    def largest_cut_pct(self, data: Mapping[str, Any]) -> float:
        """The deepest cut of living spending allowed, in percent (infinite without a limit)."""
        if "spend" in self.refuse:
            return 0.0
        allowed = math.inf if self.max_spending_cut_pct is None else self.max_spending_cut_pct
        if self.min_spending_annual is not None:
            written = sum(float((p.get("spending") or {}).get("amount_annual") or 0) for p in people(dict(data)))
            room = 100.0 * (1.0 - self.min_spending_annual / written) if written > 0 else 0.0
            allowed = min(allowed, max(0.0, room))
        return allowed

    def allows_spending(self, data: Mapping[str, Any], pct: float) -> bool:
        """Whether living spending may change by ``pct`` percent (a raise is refused only with ``spend``)."""
        if "spend" in self.refuse:
            return False
        return pct >= 0 or -pct <= self.largest_cut_pct(data) + 1e-9

    def allows_retirement(self, data: Mapping[str, Any], person_id: str, age: float) -> bool:
        """Whether the person may be asked to retire at ``age``."""
        if "retire" in self.refuse:
            return False
        if self.latest_retirement_age is None:
            return True
        person = next(p for p in people(dict(data)) if p.get("id") == person_id)
        return age <= max(self.latest_retirement_age, planned_retirement_age(dict(data), person)) + 1e-9

    def allows_delay(self, data: Mapping[str, Any], person_id: str) -> bool:
        """Whether a rule may delay the person's retirement: its longest delay must stay within the limit."""
        person = next(p for p in people(dict(data)) if p.get("id") == person_id)
        latest = planned_retirement_age(dict(data), person) + RETIRE_DELAY_CAP_YEARS
        return self.allows_retirement(data, person_id, latest)

    def allows_step(self, data: Mapping[str, Any], step: Step) -> bool:
        """Whether a step is within the limits."""
        if step.family in self.refuse:
            return False
        if step.family == "spend":
            return self.allows_spending(data, float(step.params[0]))
        if step.family == "retire":
            if step.timing.kind == "condition":
                return self.allows_delay(data, step.target)
            if step.timing.kind == "age":
                return self.allows_retirement(data, step.target, float(step.timing.value))
        return True

    def trim(self, data: Mapping[str, Any], lever: Lever) -> Lever | None:
        """The remedy ladder with only the levels within the limits (None when no level is)."""
        levels = tuple((v, steps) for v, steps in lever.levels if all(self.allows_step(data, s) for s in steps))
        return replace(lever, levels=levels) if levels else None

    def words(self) -> list[str]:
        """The limits in words, one phrase each."""
        out = []
        if self.max_spending_cut_pct is not None:
            out.append(f"living spending cut by at most {self.max_spending_cut_pct:g}%")
        if self.min_spending_annual is not None:
            out.append(f"living spending of at least ${self.min_spending_annual:,.0f} a year")
        if self.latest_retirement_age is not None:
            out.append(f"nobody asked to work past {self.latest_retirement_age:g}")
        if self.refuse:
            out.append(f"no change of these kinds: {', '.join(self.refuse)}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_spending_cut_pct": self.max_spending_cut_pct,
            "min_spending_annual": self.min_spending_annual,
            "latest_retirement_age": self.latest_retirement_age,
            "refuse": list(self.refuse),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> HouseholdLimits:
        if not data:
            return NO_LIMITS
        return cls(
            max_spending_cut_pct=data.get("max_spending_cut_pct"),
            min_spending_annual=data.get("min_spending_annual"),
            latest_retirement_age=data.get("latest_retirement_age"),
            refuse=tuple(data.get("refuse", ())),
        )


#: Nothing ruled out.
NO_LIMITS = HouseholdLimits()


def add_limit_arguments(parser: argparse.ArgumentParser) -> None:
    """The commands' options for the limits."""
    group = parser.add_argument_group("limits", "changes the household rules out; nothing outside them is tried")
    group.add_argument(
        "--max-spending-cut", type=float, metavar="PCT", help="deepest acceptable cut of living spending"
    )
    group.add_argument("--min-spending", type=float, metavar="AMOUNT", help="least acceptable living spending a year")
    group.add_argument(
        "--latest-retirement-age", type=float, metavar="AGE", help="nobody is asked to work past this age"
    )
    group.add_argument(
        "--refuse", action="append", default=[], metavar="FAMILY", help="a kind of change ruled out (repeatable)"
    )


def limits_from_arguments(args: argparse.Namespace) -> HouseholdLimits:
    """The limits of a command's parsed arguments (``ValueError`` for one that makes no sense)."""
    return HouseholdLimits(args.max_spending_cut, args.min_spending, args.latest_retirement_age, tuple(args.refuse))
