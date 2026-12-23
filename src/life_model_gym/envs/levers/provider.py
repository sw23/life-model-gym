# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The lever registry as a lever provider of the monthly decision environment.

The environment (``src/life_model_gym/envs/spec_env.py``) takes further levers from providers: a provider lays out a fixed list of edit
slots (a positional name, a family, value tokens with index 0 the household as written, and whether the other
values are one-way acts) and binds them to one live trial. :class:`RegistryProvider` does that for the families of
:data:`life_model_gym.envs.levers.REGISTRY` by duck typing; this module imports nothing from ``life_model_gym.envs.spec_env``.

* **Slots.** ``<family>:<k>`` for the first ``n`` targets of each family (:data:`DEFAULT_SLOTS`), in the order the
  lever lists them (spec order, then items an event created). A standing family's values are ``written`` (put the
  as-written setting back) and its grid; a one-time family's (``prepay``, ``lump``) are ``none`` and its grid, one-way.
* **Bound** (:class:`RegistryBound`). ``target(slot)`` is the ``k``-th target in spec order or None; ``setting(slot)``
  the index in force (0 while the as-written setting is in force, and for a setting off the grid); ``legal`` reads
  a slot's legal edits, worked out the first time the month asks and again only for the families an applied edit
  can change; ``apply`` goes through :class:`~life_model_gym.envs.levers.LeverSet`.
* **Features.** Every slot adds what a policy needs to judge it (:mod:`life_model_gym.envs.levers.features`): whether it has a
  target, the setting in force and the family's facts. The environment's own features of ``alloc``, ``claim``,
  ``retire`` and ``roth`` follow its built-in slots only; when the registry carries those families, these do.

* **Families.** Every registered family but the five the environment has built in (:data:`BUILTIN_FAMILIES`:
  ``spend``, ``alloc``, ``claim``, ``retire``, ``roth``), so no lever has two slots; ``builtin=True`` (or a subset)
  adds them, for an environment whose ``levers`` leave them out or for use outside the environment. Their slot names
  (``alloc:0``) would collide with the environment's own when both are present, which the environment refuses.
* **Lever-ready episodes** (``lever_ready=True``, off by default). The environment asks each provider for
  :meth:`RegistryProvider.prepare_spec` before it builds an episode; with the option on, the spec is
  :func:`life_model_gym.envs.levers.lever_ready_spec` of it (the empty accounts the ``ira``, ``lump``, ``save`` and ``sweep``
  levers route money into), so those slots have targets in every household; off, the spec is passed through
  untouched.
"""

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .base import REGISTRY, WRITTEN, Edit, LeverSet, bind
from .features import family_features, feature_suffixes

__all__ = ["BUILTIN_FAMILIES", "DEFAULT_SLOTS", "LeverSlot", "RegistryBound", "RegistryProvider"]

_log = logging.getLogger(__name__)

#: Slots per family: how many of a household's targets the layout reaches.
DEFAULT_SLOTS: dict[str, int] = {
    "k401": 2,
    "ira": 2,
    "hsa": 2,
    "sweep": 2,
    "extra": 3,
    "prepay": 1,
    "order": 1,
    "save": 2,
    "lump": 3,
    "card": 1,
    "spend": 1,
    "alloc": 2,
    "location": 4,
    "claim": 2,
    "retire": 2,
    "roth": 2,
    "parttime": 2,
    "bridge": 2,
    "rework": 2,
    "sell": 1,
    "downsize": 1,
    "state": 1,
    "buy": 1,
    "heloc": 1,
    "refi": 1,
}
#: The families the monthly environment has built-in slots for (its ``levers``), left out unless asked for.
BUILTIN_FAMILIES: tuple[str, ...] = ("spend", "alloc", "claim", "retire", "roth")
#: Value 0 of a one-time family's slot (masked: a one-way slot has no "as written" act).
NONE = "none"


@dataclass(frozen=True)
class LeverSlot:
    """One edit slot (the fields of the environment's ``EditSlot``)."""

    name: str
    family: str
    values: tuple[str, ...]
    one_way: bool = False

    def token(self, value: int) -> str:
        return f"{self.name}={self.values[value]}"


class RegistryBound:
    """The provider's slots bound to one live trial.

    Slot ``<family>:<j>`` is bound at :meth:`RegistryProvider.bind` to the family's ``j``-th target in spec order;
    targets past the family's ``K`` slots are kept in :attr:`surplus` (and logged at debug level), a slot without a
    target is None (the environment masks it), and an empty slot takes the next target an event creates later (a
    mortgage on a home bought in a later year).

    **Legality is worked out lazily.** A slot's legal values and its setting are read from the levers the first time
    they are asked for in a month and kept for the rest of the month; an applied edit forgets only the slots of the
    families it can change (its own and the lever's :attr:`~life_model_gym.envs.levers.LiveLever.affects`: two ``lump`` slots
    share one surplus), so an edit costs one family's re-reading, not every slot's. :meth:`legal` and
    :meth:`setting` change nothing on the model."""

    def __init__(self, levers: LeverSet, slots: Sequence[LeverSlot]):
        self.levers = levers
        self.slots = {slot.name: slot for slot in slots}
        self._bound: dict[str, str | None] = {}
        self.surplus: dict[str, tuple[str, ...]] = {}
        by_family: dict[str, list[str]] = {}
        for slot in slots:
            by_family.setdefault(slot.family, []).append(slot.name)
        for family, names in by_family.items():
            targets = levers.targets(family)
            for j, name in enumerate(names):
                self._bound[name] = targets[j] if j < len(targets) else None
            if len(targets) > len(names):
                self.surplus[family] = tuple(targets[len(names) :])
                _log.debug(
                    "%s: %d targets past its %d slots: %s",
                    family,
                    len(targets) - len(names),
                    len(names),
                    ", ".join(self.surplus[family]),
                )
        self._families = by_family
        #: The value of each slot's values in the levers' own terms (index 0: ``written``, or None for a one-way
        #: slot, which has no as-written act).
        self._value_of = {
            slot.name: tuple(
                (None if slot.one_way else WRITTEN) if i == 0 else slot.values[i] for i in range(len(slot.values))
            )
            for slot in slots
        }
        # This month's caches (see the class docstring), valid while the model is at ``_epoch``.
        self._epoch: tuple | None = None
        self._legal: dict[str, frozenset[int]] = {}
        self._setting: dict[str, int] = {}

    def _adopt_new_targets(self) -> None:
        for family, names in self._families.items():
            bound = {self._bound[n] for n in names} | set(self.surplus.get(family, ()))
            fresh = [t for t in self.levers.targets(family) if t not in bound]
            for name in names:
                if self._bound[name] is None and fresh:
                    self._bound[name] = fresh.pop(0)
            if fresh:
                self.surplus[family] = (*self.surplus.get(family, ()), *fresh)

    def _current(self) -> None:
        """Forget the month's caches once the model has moved on."""
        model = self.levers.ctx.model
        epoch = (model.period, model.current_stage)
        if epoch != self._epoch:
            self._epoch = epoch
            self._legal.clear()
            self._setting.clear()

    def _work_out(self, name: str) -> frozenset[int]:
        spec, target = self.slots[name], self._bound[name]
        if target is None:
            return frozenset()
        legal = self.levers.legal_values(spec.family, target)
        return frozenset(i for i, value in enumerate(self._value_of[name]) if value is not None and value in legal)

    def begin_month(self, model: Any) -> None:
        self._adopt_new_targets()
        self._epoch = None
        self._current()

    def target(self, slot: str) -> str | None:
        return self._bound[slot]

    def setting(self, slot: str) -> int:
        """The value index in force: 0 while the as-written setting is in force, and for a setting off the grid."""
        self._current()
        cached = self._setting.get(slot)
        if cached is None:
            cached = self._setting[slot] = self._read_setting(slot)
        return cached

    def _read_setting(self, slot: str) -> int:
        spec, target = self.slots[slot], self._bound[slot]
        if target is None or spec.one_way or self.levers.written(spec.family, target):
            return 0
        current = self.levers.lever(spec.family).current(target)
        return spec.values.index(current) if current in spec.values[1:] else 0

    def _edit(self, slot: str, value: int) -> "Edit | None":
        spec, target = self.slots[slot], self._bound[slot]
        if target is None or (spec.one_way and value == 0) or not 0 <= value < len(spec.values):
            return None
        return Edit(spec.family, target, WRITTEN if value == 0 else spec.values[value])

    def legal(self, model: Any, slot: str, value: int) -> bool:
        self._current()
        cached = self._legal.get(slot)
        if cached is None:
            cached = self._legal[slot] = self._work_out(slot)
        return value in cached

    def apply(self, model: Any, slot: str, value: int) -> None:
        edit = self._edit(slot, value)
        if edit is None:
            raise ValueError(f"{slot}={value} is not an edit of this household")
        self.levers.apply(edit)
        self._current()
        affects = self.levers.lever(edit.family).affects
        families = None if affects is None else {edit.family, *affects}
        for name, spec in self.slots.items():
            if families is None or spec.family in families:
                self._legal.pop(name, None)
                self._setting.pop(name, None)

    def forget(self) -> None:
        self._legal.clear()
        self._setting.clear()

    def features(self, model: Any) -> list[float]:
        """Each slot's features (:mod:`life_model_gym.envs.levers.features`), in slot order; read afresh, since an edit made this
        month can change what the next one should see (cash a payment used, a limit's room)."""
        out: list[float] = []
        for name, slot in self.slots.items():
            suffixes = feature_suffixes(slot.family, not slot.one_way)
            target = self._bound[name]
            if target is None:
                out.extend([0.0] * len(suffixes))
                continue
            out.append(1.0)
            if not slot.one_way:
                out.append(self.setting(name) / max(1, len(slot.values) - 1))
            out.extend(family_features(self.levers.lever(slot.family), target))
        return out


class RegistryProvider:
    """A lever provider over the registry's families (see the module docstring). Picklable.

    Args:
        families: The families to lay out, in this order (default: every registered family, less the built-in ones
            ``builtin`` does not add).
        slots: Slots per family, over :data:`DEFAULT_SLOTS` (a family not named there gets one).
        builtin: Add the environment's built-in families to the default families: True for all five, or the names
            of some of them. Ignored when ``families`` is given.
        lever_ready: Build each episode from :func:`~life_model_gym.envs.levers.lever_ready_spec` of its spec
            (:meth:`prepare_spec`).
    """

    def __init__(
        self,
        families: "Iterable[str] | None" = None,
        slots: "Mapping[str, int] | None" = None,
        *,
        builtin: "bool | Iterable[str]" = False,
        lever_ready: bool = False,
    ):
        from . import catalogue as _catalogue  # noqa: F401 - registers the families

        if families is None:
            added = set(BUILTIN_FAMILIES) if builtin is True else set(builtin or ())
            unknown = added - set(BUILTIN_FAMILIES)
            if unknown:
                raise ValueError(f"not built-in families: {sorted(unknown)} (built in: {', '.join(BUILTIN_FAMILIES)})")
            families = [f for f in REGISTRY if f not in BUILTIN_FAMILIES or f in added]
        self.families = tuple(families)
        for family in self.families:
            if family not in REGISTRY:
                raise KeyError(f"unknown live lever family {family!r}; known: {', '.join(REGISTRY)}")
        self.lever_ready = bool(lever_ready)
        counts = dict(DEFAULT_SLOTS)
        counts.update(slots or {})
        self.counts = {family: int(counts.get(family, 1)) for family in self.families}

    def slots(self) -> tuple[LeverSlot, ...]:
        out = []
        for family in self.families:
            lever = REGISTRY[family]
            first = NONE if lever.one_time else WRITTEN
            for k in range(self.counts[family]):
                out.append(LeverSlot(f"{family}:{k}", family, (first, *lever.values), one_way=lever.one_time))
        return tuple(out)

    def feature_names(self) -> tuple[str, ...]:
        """The observation features the bound levers give (:meth:`RegistryBound.features`): ``<slot>_<name>``."""
        return tuple(
            f"{slot.name}_{suffix}"
            for slot in self.slots()
            for suffix in feature_suffixes(slot.family, not slot.one_way)
        )

    def prepare_spec(self, spec: Any) -> Any:
        """The spec an episode is built from: ``spec`` itself, or with ``lever_ready`` its
        :func:`~life_model_gym.envs.levers.lever_ready_spec` for this provider's families."""
        if not self.lever_ready:
            return spec
        from .driver import lever_ready_spec

        return lever_ready_spec(spec, self.families)

    def bind(self, model: Any, data: Mapping[str, Any], adults: Sequence[str] = ()) -> RegistryBound:
        return RegistryBound(bind(model, dict(data), self.families), self.slots())
