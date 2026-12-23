# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Where a decision policy's gain comes from: the policy with some of its slots left as written, and each paired
gain split into the objective's own terms.

:class:`SlotSubset` plays a policy but keeps every slot whose lever is not in ``levers`` as written (index 0), so
``SlotSubset(rule, ("spend",))`` is the rule's spending decisions alone. The kept slots still see the state the
subset produced, so a subset is the rule acting through those levers only, not a share of the full rule's episode.
A descriptor ``subset:<levers>:<policy descriptor>`` (levers ``+``-joined, e.g. ``subset:spend+retire:rule.json``)
names one for :func:`play_terms`.

:func:`play_terms` plays every descriptor of a task on one household's episodes, exactly as
:func:`life_model_gym.eval.compare.play_household` does (the same environments, loader and caches, so the same paired values),
and keeps per episode, for each profile asked for, the policy's :func:`~life_model_gym.reward.objective.utility_parts` minus the
household as written on the same future (``consumption``, ``shortfall``, ``bequest``, ``leisure`` and ``total``),
the years of work it added (:func:`work_years`, summed over the household's people), the change in lifetime living
spending in years of the household's reference consumption, and the shortfall years of both. A policy that reads
only ``info`` (every rule-like policy) takes the same actions under every profile, so one episode is scored under
several profiles from its record; a policy that reads the observation vector (whose features hold the episode's
profile) is refused for more than one profile.

:func:`term_rows` turns the stored rows into ``(household, value)`` pairs for :func:`life_model_gym.eval.compare.summarize`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from life_model_gym.baselines.policies import LEVERS, SlotSubset
from life_model_gym.reward.objective import work_years

__all__ = [
    "LEVER_SETS",
    "SUBSET_PREFIX",
    "TERMS",
    "parse_subset",
    "play_terms",
    "term_rows",
]

#: The prefix of a :class:`SlotSubset` descriptor.
SUBSET_PREFIX = "subset:"
#: Named lever subsets used to split a rule's gain.
LEVER_SETS: dict[str, tuple[str, ...]] = {
    "spend": ("spend",),
    "alloc": ("alloc",),
    "retire": ("retire",),
    "claim": ("claim",),
    "spend+retire": ("spend", "retire"),
    "all": LEVERS,
}
#: The terms of :func:`life_model_gym.reward.objective.utility_parts`.
TERMS = ("consumption", "shortfall", "bequest", "leisure", "total")


def parse_subset(descriptor: str) -> tuple[tuple[str, ...], str]:
    """``(levers, inner descriptor)`` of ``subset:<levers>:<descriptor>``."""
    if not descriptor.startswith(SUBSET_PREFIX):
        raise ValueError(f"{descriptor!r} is not a {SUBSET_PREFIX!r} descriptor")
    rest = descriptor[len(SUBSET_PREFIX) :]
    levers, sep, inner = rest.partition(":")
    if not sep or not inner:
        raise ValueError(f"{descriptor!r}: expected subset:<levers>:<policy>")
    names = tuple(levers.split("+"))
    return names, inner


def _load(descriptor: str) -> tuple[Any, str]:
    from .compare import _load as load

    if descriptor.startswith(SUBSET_PREFIX):
        levers, inner = parse_subset(descriptor)
        policy, env_levers = load(inner)
        return SlotSubset(policy, levers), env_levers
    return load(descriptor)


def _terms(record: Any, written: Any, profiles: Sequence[str], reference: Any) -> dict[str, Any]:
    from life_model_gym.reward.objective import utility_parts

    out: dict[str, Any] = {}
    for name in profiles:
        mine, theirs = utility_parts(record, name, reference), utility_parts(written, name, reference)
        out[name] = {term: float(mine[term] - theirs[term]) for term in TERMS}
    scale = float(reference.consumption)
    living, living_written = float(sum(record.living_or_total)), float(sum(written.living_or_total))
    return {
        "parts": out,
        "work_years": work_years(record, written),
        "living": (living - living_written) / scale,
        "living_ratio": (living / living_written - 1.0) if living_written > 0 else None,
        "shortfall_years": len(record.shortfall_years),
        "written_shortfall_years": len(written.shortfall_years),
    }


def play_terms(task: Mapping[str, Any]) -> dict[str, Any]:
    """Every descriptor of ``task`` on one household's episodes, split into the objective's terms (see the module
    docstring).

    ``task``: ``split``, ``household_seed``, ``episodes`` (``[(trial seed, profile), ...]``; the profile is the one
    the episode is played under), ``policies`` (descriptors, ``subset:`` ones included), ``profiles`` (the profiles
    each episode is scored under; default: the episode's own) and ``reference_trials``. Returns ``{"household_seed",
    "rows": {descriptor: [row per episode]}, "as_written": [{"shortfall_years"}]}``; a row holds ``paired`` (the
    environment's paired value under the episode's profile) and what :func:`_terms` gives."""
    from life_model_gym.baselines.policies import play_episode
    from life_model_gym.guards import network_disabled
    from life_model_gym.households.splits import draw_household

    from .policy_eval import _cache, _env

    split, household_seed, rt = task["split"], int(task["household_seed"]), int(task["reference_trials"])
    with network_disabled():
        cache = _cache(rt)
        household = cache.household(draw_household(split, household_seed).spec)
        reference = cache.reference(household)
        out: dict[str, Any] = {"household_seed": household_seed, "rows": {}, "as_written": []}
        for descriptor in task["policies"]:
            policy, levers = _load(descriptor)
            env = _env(split, levers, rt)
            rows = []
            for trial_seed, profile in task["episodes"]:
                profiles = list(task.get("profiles") or [profile])
                if getattr(policy, "reads_vector", False) and profiles != [profile]:
                    raise ValueError(
                        f"{descriptor}: a policy that reads the observation is scored under its own profile"
                    )
                options = {"household_seed": household_seed, "trial_seed": int(trial_seed), "profile": profile}
                episode, info = play_episode(env, policy, options)
                written = cache.as_written(household, int(trial_seed))
                row = _terms(info["record"], written, profiles, reference)
                row["paired"] = float(episode.paired)
                rows.append(row)
            out["rows"][descriptor] = rows
        for trial_seed, _ in task["episodes"]:
            written = cache.as_written(household, int(trial_seed))
            out["as_written"].append({"shortfall_years": len(written.shortfall_years)})
    return out


def term_rows(
    results: Sequence[Mapping[str, Any]],
    policy: str,
    *,
    profile: str,
    term: str = "total",
    minus: str | None = None,
    households: set[int] | None = None,
) -> list[tuple[int, float]]:
    """``(household seed, value)`` per episode: ``policy``'s ``term`` (a term of :data:`TERMS`, or ``work_years``,
    ``living``) against the household as written, or against ``minus`` on the same episode."""

    def value(row: Mapping[str, Any]) -> float:
        if term in TERMS:
            return float(row["parts"][profile][term])
        return float(row[term])

    out = []
    for result in results:
        seed = int(result["household_seed"])
        if households is not None and seed not in households:
            continue
        mine = result["rows"][policy]
        theirs = result["rows"][minus] if minus is not None else None
        for i, row in enumerate(mine):
            v = value(row)
            if theirs is not None:
                v -= value(theirs[i])
            out.append((seed, v))
    return out
