# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The live-lever interface: edits, the registry of lever families and the bound set a trial plays.

An **edit** is a ``(family, target, value)`` triple (:class:`Edit`) with a stable token
``<family>:<target>:<value>``: the static step token (:mod:`life_model_gym.actions.steps`) without its ``@timing``, so
``k401:k401_1:10,pre`` is the edit that ``k401:k401_1:10,pre@now`` makes before the first month. A family may take
values the static grid does not have (``hsa`` ``0``, ``ira`` ``off``, ``extra`` ``0`` and ``all``): stopping is an
edit a live policy needs, while a static plan can only write the household's stopping into the spec.

A **lever** (:class:`LiveLever`) is one family bound to one live trial; :data:`REGISTRY` maps each family name to its
class. :func:`bind` binds the levers of a model once, giving a :class:`LeverSet`. Between two months the set lists
the legal edits (:meth:`LeverSet.edits`), reports the setting in force per ``(family, target)``
(:meth:`LeverSet.settings`) and applies an edit (:meth:`LeverSet.apply`). Any number of edits may be applied in one
month, in order; each takes effect from the month about to be simulated and persists until another edit of the same
``(family, target)`` changes it (a one-time family, ``prepay`` or ``lump``, acts once in that month). The value
:data:`WRITTEN` puts a standing target's as-written setting back. Applying an edit reads the
model as it stands and never draws a random number, so every sequence of edits meets the same economy and the same
deaths on one trial seed.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from .context import LiveContext

__all__ = [
    "REGISTRY",
    "WRITTEN",
    "Edit",
    "IllegalEdit",
    "LeverSet",
    "LiveLever",
    "bind",
    "register",
]


#: The value of the edit that puts a standing target's as-written setting back (the setting in force when the levers
#: were bound, normally before the first month).
WRITTEN = "written"


class IllegalEdit(ValueError):
    """An edit that is not legal now: an unknown family, target or value, or one this month does not allow."""


@dataclass(frozen=True, order=True)
class Edit:
    """One edit: ``family`` (a key of :data:`REGISTRY`), ``target`` (a person id, ``hh`` or an item reference, as in
    :mod:`life_model_gym.actions.steps`) and ``value`` (the family's parameter values joined by commas)."""

    family: str
    target: str
    value: str

    def token(self) -> str:
        return f"{self.family}:{self.target}:{self.value}"

    def __str__(self) -> str:
        return self.token()

    @classmethod
    def parse(cls, text: "str | Edit") -> "Edit":
        if isinstance(text, Edit):
            return text
        parts = str(text).split(":")
        if len(parts) != 3 or not all(parts):
            raise IllegalEdit(f"not an edit token (family:target:value): {text!r}")
        return cls(*parts)

    @property
    def params(self) -> tuple[str, ...]:
        return tuple(self.value.split(","))

    def step_token(self, timing: str = "now") -> str:
        """The static step token of this edit at ``timing`` (it parses only when the value is on the static grid)."""
        return f"{self.token()}@{timing}"


class LiveLever:
    """One family's live lever on one trial (subclasses fill in the four methods).

    Attributes:
        family: The family name (a key of :data:`REGISTRY`).
        values: The family's live grid, in a fixed order.
        one_time: Whether an edit acts once (in the month it is made) rather than setting a standing choice.
    """

    family: ClassVar[str] = ""
    values: ClassVar[tuple[str, ...]] = ()
    one_time: ClassVar[bool] = False
    #: The other families whose legal edits or setting an edit of this family can change in the same month (an
    #: edit always can change its own family's); None: any family. A cache of legal edits recomputes only these.
    affects: ClassVar[frozenset[str] | None] = frozenset()

    def __init__(self, ctx: LiveContext):
        self.ctx = ctx

    def targets(self) -> list[str]:
        """Every target of this family the household has now (legal or not this month)."""
        raise NotImplementedError

    def legal_values(self, target: str) -> tuple[str, ...]:
        """The values an edit of ``target`` may take this month (none when the target cannot be changed now)."""
        raise NotImplementedError

    def current(self, target: str) -> str | None:
        """The value in force for ``target`` (None when what is in force is not on the grid, or for a one-time
        family)."""
        raise NotImplementedError

    def apply(self, target: str, value: str) -> None:
        """Carry out a legal edit."""
        raise NotImplementedError

    # --- the household as written (standing families) ----------------------------------------------

    def snapshot(self, target: str) -> Any:
        """What is in force for ``target`` now, in a form :meth:`restore` can put back (taken when the target is
        first seen: at :func:`bind` for the spec's targets)."""
        raise NotImplementedError

    def matches(self, target: str, snapshot: Any) -> bool:
        """Whether what is in force for ``target`` is ``snapshot``."""
        raise NotImplementedError

    def restore(self, target: str, snapshot: Any) -> None:
        """Put ``snapshot`` back in force."""
        raise NotImplementedError

    def restorable(self, target: str) -> bool:
        """Whether the snapshot is still the household as written: False when a dated spec event changes the
        target's setting, which a restored snapshot would not replay."""
        return True


#: Family name -> lever class, in the order :func:`bind` binds them.
REGISTRY: dict[str, type[LiveLever]] = {}


def register(cls: type[LiveLever]) -> type[LiveLever]:
    """Class decorator: add a lever family to :data:`REGISTRY`."""
    if not cls.family or cls.family in REGISTRY:
        raise ValueError(f"lever family {cls.family!r} is unnamed or registered twice")
    REGISTRY[cls.family] = cls
    return cls


class LeverSet:
    """The levers of one live trial (see the module docstring). Made by :func:`bind`."""

    def __init__(self, ctx: LiveContext, families: Sequence[str]):
        self.ctx = ctx
        self.levers: dict[str, LiveLever] = {name: REGISTRY[name](ctx) for name in families}
        #: ``(month index, year, month, edit)`` of every edit applied, in order.
        self.history: list[tuple[int, int, int, Edit]] = []
        #: ``(family, target)`` -> the setting in force when the target was first seen (the household as written).
        self._written: dict[tuple[str, str], Any] = {}
        #: Each family's targets, read once per :meth:`LiveContext.epoch` (targets change only as months run).
        self._targets: dict[str, list[str]] = {}
        self._epoch: tuple | None = None
        self._remember()

    def _fresh(self) -> None:
        """Re-read the targets when the model has moved since they were read, and snapshot any target seen for the
        first time (before any edit of the pause can change it)."""
        epoch = self.ctx.epoch()
        if epoch == self._epoch:
            return
        self._epoch = epoch
        self._targets = {name: lever.targets() for name, lever in self.levers.items()}
        for name, lever in self.levers.items():
            if lever.one_time:
                continue
            for target in self._targets[name]:
                if (name, target) not in self._written:
                    self._written[(name, target)] = lever.snapshot(target)

    def _remember(self) -> None:
        self._fresh()

    def written(self, family: str, target: str) -> bool:
        """Whether the household as written's setting (at :func:`bind`) is in force for ``(family, target)``."""
        self._fresh()
        key = (family, target)
        return key in self._written and self.lever(family).matches(target, self._written[key])

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(self.levers)

    def lever(self, family: str) -> LiveLever:
        try:
            return self.levers[family]
        except KeyError:
            raise IllegalEdit(f"no live lever {family!r} in this set ({', '.join(self.levers)})") from None

    def targets(self, family: str) -> list[str]:
        lever = self.lever(family)
        self._fresh()
        return list(self._targets[lever.family])

    def legal(self, edit: "Edit | str") -> bool:
        edit = Edit.parse(edit)
        if edit.family not in self.levers or not self.ctx.between_months:
            return False
        lever = self.levers[edit.family]
        self._fresh()
        if edit.target not in self._targets[edit.family]:
            return False
        if edit.value == WRITTEN:
            return (
                not lever.one_time
                and (edit.family, edit.target) in self._written
                and bool(lever.legal_values(edit.target))
                and lever.restorable(edit.target)
            )
        return edit.value in lever.legal_values(edit.target)

    def legal_values(self, family: str, target: str) -> frozenset[str]:
        """Every value ``v`` for which ``legal(Edit(family, target, v))`` holds now (:data:`WRITTEN` included), read
        in one pass."""
        if family not in self.levers or not self.ctx.between_months:
            return frozenset()
        lever = self.levers[family]
        self._fresh()
        if target not in self._targets[family]:
            return frozenset()
        values = set(lever.legal_values(target))
        if values and not lever.one_time and (family, target) in self._written and lever.restorable(target):
            values.add(WRITTEN)
        return frozenset(values)

    def edits(self, family: str | None = None) -> list[Edit]:
        """Every legal edit now that would change something: each family's targets crossed with their legal values,
        leaving out the value already in force (a one-time family lists every legal value), and the restoring edit
        (value :data:`WRITTEN`) of each standing target whose as-written setting is not in force."""
        if not self.ctx.between_months:
            return []
        self._fresh()
        out = []
        for name, lever in self.levers.items():
            if family is not None and name != family:
                continue
            for target in self._targets[name]:
                legal = lever.legal_values(target)
                if not legal:
                    continue
                current = None if lever.one_time else lever.current(target)
                out.extend(Edit(name, target, value) for value in legal if value != current)
                if not lever.one_time and lever.restorable(target) and not self.written(name, target):
                    out.append(Edit(name, target, WRITTEN))
        return out

    def settings(self) -> dict[tuple[str, str], str | None]:
        """``{(family, target): value in force}`` for every target of every standing family (one-time families
        are left out: they hold no setting)."""
        self._fresh()
        out = {}
        for name, lever in self.levers.items():
            if lever.one_time:
                continue
            for target in self._targets[name]:
                out[(name, target)] = lever.current(target)
        return out

    def apply(self, edit: "Edit | str") -> bool:
        """Apply a legal edit; False (nothing done) when it restates the value in force. Raises
        :class:`IllegalEdit` for an edit that is not legal now."""
        edit = Edit.parse(edit)
        if not self.legal(edit):
            raise IllegalEdit(f"{edit.token()} is not legal in {self.ctx.model.year}-{self.ctx.model.month:02d}")
        lever = self.levers[edit.family]
        if edit.value == WRITTEN:
            if self.written(edit.family, edit.target):
                return False
            lever.restore(edit.target, self._written[(edit.family, edit.target)])
        elif not lever.one_time and lever.current(edit.target) == edit.value:
            return False
        else:
            lever.apply(edit.target, edit.value)
        model = self.ctx.model
        self.history.append((self.ctx.month_index, int(model.year), int(model.month), edit))
        return True

    def apply_all(self, edits: Iterable["Edit | str"]) -> list[bool]:
        return [self.apply(edit) for edit in edits]


def bind(model: Any, spec_data: dict, families: "Iterable[str] | None" = None) -> LeverSet:
    """Bind the live levers of ``families`` (default: every registered family) to a built model, before its first
    month or between any two months. ``spec_data`` is the plain spec data the model was built from."""
    from . import catalogue as _catalogue  # noqa: F401 - registers the families

    names = list(REGISTRY) if families is None else list(families)
    for name in names:
        if name not in REGISTRY:
            raise KeyError(f"unknown live lever family {name!r}; known: {', '.join(REGISTRY)}")
    return LeverSet(LiveContext(model, spec_data), names)
