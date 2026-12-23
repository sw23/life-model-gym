# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Per-episode scores of decision policies on common random numbers, how often each policy uses each slot, and
paired comparisons pooled over policies.

:func:`life_model_gym.eval.policy_eval.evaluate_policies` reports summaries; a comparison pooled over several tuning seeds
(the mean of several rules against the adviser, episode by episode) needs the episodes themselves. :func:`play_household` plays every policy of a task on one household's episodes exactly as
``evaluate_policies`` does (the same environments, caches and loader, so the same paired values) and returns, per
policy and episode, the paired difference, the utility, whether the future had a shortfall, the lifetime living
spending, and per slot how many years the slot offered a value other than as written and how many of those the
policy took one (:class:`Recording`).

**Variants.** A task may also carry *variants*: a policy played on another spec of the same household (the
household with a plan compiled into it), scored on the original household's scale: the episode's record is valued
by :func:`life_model_gym.reward.objective.utility` against the original household's reference and the household-as-written
record on the same trial seed, so every variant's paired value is its lifetime utility minus the household as
written on the same future, as for the policies played on the household itself. A ``fixed:<tokens>`` descriptor is
a :class:`~life_model_gym.baselines.policies.FixedRule` of conditional-step tokens (a reactive rule).

:func:`paired` turns rows into ``(household, value)`` pairs, averaging several policies episode by episode and
subtracting another set the same way; :func:`summarize` gives the household-bootstrap interval
(:func:`life_model_gym.reward.bootstrap.household_interval`) with the counts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from life_model_gym.baselines.policies import Policy, _masks
from life_model_gym.reward.bootstrap import household_interval

__all__ = [
    "FIXED_PREFIX",
    "Recording",
    "advise_and_play",
    "adviser_seeds",
    "paired",
    "play_household",
    "search_result_from_record",
    "status_of",
    "summarize",
    "use_shares",
]

#: The prefix of a :class:`~life_model_gym.baselines.policies.FixedRule` descriptor (``fixed:spend:hh:-10@if-fundlt15``).
FIXED_PREFIX = "fixed:"


class Recording(Policy):
    """Plays ``policy`` and counts, per slot, the years the slot had a legal value other than as written
    (``legal``) and the years the policy chose such a value (``chosen``): ``use[slot] = [chosen, legal]``. A value
    the masks forbid is played as written by the environment and is not counted as chosen."""

    def __init__(self, policy: Any):
        self.policy = policy
        self.name = getattr(policy, "name", type(policy).__name__)
        self.reads_vector = getattr(policy, "reads_vector", False)
        self.use: dict[str, list[int]] = {}

    def reset(self, info: Mapping[str, Any]) -> None:
        self.use = {}
        self.policy.reset(info)

    def act(self, observation: np.ndarray, info: Mapping[str, Any]) -> np.ndarray:
        action = np.asarray(self.policy.act(observation, info)).reshape(-1)
        masks = _masks(info)
        for name, value in zip(info["slots"], action):
            mask = masks[name]
            if not mask[1:].any():
                continue
            counts = self.use.setdefault(name, [0, 0])
            counts[1] += 1
            index = int(value)
            counts[0] += int(0 < index < len(mask) and bool(mask[index]))
        return action


def _load(descriptor: str) -> Any:
    """``(policy, levers)`` of a descriptor: ``fixed:<tokens>`` or anything :func:`life_model_gym.eval.policy_eval.load_policy`
    takes (cached per process)."""
    from .policy_eval import _WORKER, _loaded

    if descriptor.startswith(FIXED_PREFIX):
        key = ("fixed", descriptor)
        if key not in _WORKER:
            from life_model_gym.baselines.policies import FixedRule

            _WORKER[key] = FixedRule(descriptor[len(FIXED_PREFIX) :])
        return _WORKER[key], "all"
    loaded = _loaded(descriptor, "year")
    return loaded.policy, loaded.levers


def _row(info: Mapping[str, Any], paired_value: float, utility_value: float, use: Mapping[str, list[int]]) -> dict:
    record = info["record"]
    return {
        "paired": float(paired_value),
        "utility": float(utility_value),
        "shortfall": bool(record.shortfall_years),
        "living": float(sum(record.living_or_total)),
        "use": {k: list(v) for k, v in sorted(use.items())},
    }


def play_household(task: Mapping[str, Any]) -> dict[str, Any]:
    """Every policy and variant of ``task`` on one household's episodes (see the module docstring).

    ``task``: ``split``, ``household_seed``, ``episodes`` (``[(trial seed, profile), ...]``), ``policies``
    (descriptors played on the household itself), ``reference_trials``, optionally ``status_seeds`` (further
    as-written futures for the household's status), ``variants`` (``[{"name", "policy", "spec"}]``: a descriptor
    played on ``spec``, scored on the household's own scale) and ``plans`` (``[(name, plan token)]``: a plan, with
    conditional steps or not, run by :func:`life_model_gym.reward.trials.run_paired` on the household's trial seeds instead of
    through the environment, and scored the same way). Returns ``{"household_seed", "rows": {name: [row per
    episode]}, "as_written": [{"shortfall", "living"}], "status": shortfalls in the status futures or None,
    "status_trials"}``."""
    from life_model_gym.baselines.policies import RandomPolicy, play_episode
    from life_model_gym.guards import network_disabled
    from life_model_gym.households.splits import draw_household
    from life_model_gym.reward.objective import get_profile, utility

    from .policy_eval import _cache, _env

    split, household_seed, rt = task["split"], int(task["household_seed"]), int(task["reference_trials"])
    with network_disabled():
        cache = _cache(rt)
        household = cache.household(draw_household(split, household_seed).spec)
        out: dict[str, Any] = {"household_seed": household_seed, "rows": {}, "as_written": [], "status": None}
        for descriptor in task.get("policies", ()):
            policy, levers = _load(descriptor)
            if descriptor == "random":  # its own stream per household, as policy_eval plays it
                policy = RandomPolicy(seed=household_seed)
            recording = Recording(policy)
            env = _env(split, levers, rt)
            rows = []
            for trial_seed, profile in task["episodes"]:
                options = {"household_seed": household_seed, "trial_seed": int(trial_seed), "profile": profile}
                episode, info = play_episode(env, recording, options)
                rows.append(_row(info, episode.paired, episode.utility, recording.use))
            out["rows"][descriptor] = rows
        reference = cache.reference(household)
        for variant in task.get("variants", ()):
            policy, levers = _load(variant["policy"])
            recording = Recording(policy)
            env = _env(split, levers, rt)
            rows = []
            for trial_seed, profile in task["episodes"]:
                options = {"spec": variant["spec"], "trial_seed": int(trial_seed), "profile": profile}
                _, info = play_episode(env, recording, options)
                prof = get_profile(profile)
                value = utility(info["record"], prof, reference)
                written = utility(cache.as_written(household, int(trial_seed)), prof, reference)
                rows.append(_row(info, value - written, value, recording.use))
            out["rows"][variant["name"]] = rows
        seeds = [int(s) for s, _ in task["episodes"]]
        for name, token in task.get("plans", ()):
            from life_model_gym.reward.trials import run_paired

            records = run_paired(household.data, [token], seeds, scenario=cache.scenario, workers=1)
            rows = []
            for record, (trial_seed, profile) in zip(next(iter(records.values())), task["episodes"]):
                prof = get_profile(profile)
                value = utility(record, prof, reference)
                written = utility(cache.as_written(household, int(trial_seed)), prof, reference)
                rows.append(
                    {
                        "paired": float(value - written),
                        "utility": float(value),
                        "shortfall": bool(record.shortfall_years),
                        "living": float(sum(record.living_or_total)),
                        "use": {},
                    }
                )
            out["rows"][name] = rows
        for trial_seed, _ in task["episodes"]:
            record = cache.as_written(household, int(trial_seed))
            out["as_written"].append(
                {"shortfall": bool(record.shortfall_years), "living": float(sum(record.living_or_total))}
            )
        status_seeds = task.get("status_seeds") or []
        if status_seeds:
            out["status"] = sum(bool(cache.as_written(household, int(s)).shortfall_years) for s in status_seeds)
            out["status_trials"] = len(status_seeds)
    return out


def status_of(result: Mapping[str, Any], profile: str) -> str:
    """The household's status as written (the search's rule) on its status futures, or on its episodes when it has
    none (as :func:`life_model_gym.eval.policy_eval.evaluate_policies` decides it)."""
    from life_model_gym.oracle.search import shortfall_status
    from life_model_gym.reward.objective import get_profile

    if result.get("status") is not None:
        k, n = int(result["status"]), int(result["status_trials"])
    else:
        k, n = sum(row["shortfall"] for row in result["as_written"]), len(result["as_written"])
    return shortfall_status(k, n, get_profile(profile)).status


def _mean_rows(result: Mapping[str, Any], names: Sequence[str], of: str) -> np.ndarray:
    return np.mean([[row[of] for row in result["rows"][name]] for name in names], axis=0)


def paired(
    results: Sequence[Mapping[str, Any]],
    policies: Sequence[str],
    minus: Sequence[str] = (),
    *,
    of: str = "paired",
    households: set[int] | None = None,
) -> list[tuple[int, float]]:
    """``(household seed, value)`` per episode: the mean over ``policies`` of ``of``, minus the mean over ``minus``
    (none: against the household as written, for ``of="paired"``), over the results' households (or only those in
    ``households``)."""
    out = []
    for result in results:
        seed = int(result["household_seed"])
        if households is not None and seed not in households:
            continue
        values = _mean_rows(result, policies, of)
        if minus:
            values = values - _mean_rows(result, minus, of)
        out.extend((seed, float(v)) for v in values)
    return out


def summarize(pairs: Sequence[tuple[int, float]], *, bootstrap: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Mean, household-bootstrap 95% interval, episodes and households of ``(household, value)`` pairs."""
    if not pairs:
        return {"mean": None, "lo": None, "hi": None, "episodes": 0, "households": 0}
    interval = household_interval(list(pairs), bootstrap=bootstrap, seed=seed)
    return {
        "mean": float(np.mean([v for _, v in pairs])),
        "lo": interval["lo"],
        "hi": interval["hi"],
        "episodes": len(pairs),
        "households": len({h for h, _ in pairs}),
    }


def use_shares(results: Sequence[Mapping[str, Any]], policies: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Per slot, pooled over ``policies`` and every episode: the share of the years the slot offered a value other
    than as written in which the policies took one, with both counts."""
    totals: dict[str, list[int]] = {}
    for result in results:
        for name in policies:
            for row in result["rows"][name]:
                for slot, (chosen, legal) in row["use"].items():
                    counts = totals.setdefault(slot, [0, 0])
                    counts[0] += int(chosen)
                    counts[1] += int(legal)
    return {slot: {"share": (c / n if n else None), "chosen": c, "legal": n} for slot, (c, n) in sorted(totals.items())}


# --------------------------------------------------------------------------------------------------
# The adviser's output in the same episodes
# --------------------------------------------------------------------------------------------------


def search_result_from_record(record: Mapping[str, Any]) -> Any:
    """The :class:`~life_model_gym.oracle.search.SearchResult` of one dataset record (:mod:`life_model_gym.oracle.records`; one profile), as
    :func:`life_model_gym.oracle.records.build_records` split it: what :func:`life_model_gym.baselines.adviser.reactive.reactive_rules` reads (the
    profile's result, the budget, the root seed, the scenario, the reference) is restored exactly; the timing is
    not kept in a record."""
    from life_model_gym.oracle.limits import HouseholdLimits
    from life_model_gym.oracle.search import CandidateScore, Outcomes, ProfileResult, SearchBudget, SearchResult
    from life_model_gym.reward.objective import Reference

    search, result = record["search"], record["result"]
    profile = dict(result)
    profile["profile"] = record["profile"]["params"]
    return SearchResult(
        household=dict(search["household"]),
        root_seed=int(search["trial_root_seed"]),
        scenario=search.get("scenario"),
        budget=SearchBudget.from_dict(search["budget"]),
        reference=Reference.from_dict(result["reference"]),
        baseline=Outcomes.from_dict(result["baseline"]),
        candidates=tuple(CandidateScore.from_dict(c) for c in result["candidates"]),
        profiles={record["profile"]["name"]: ProfileResult.from_dict(profile)},
        trials=int(result["trials"]),
        budget_exhausted=bool(result["budget_exhausted"]),
        vocabulary=str(search.get("vocabulary", "base")),
        add_ons=bool(search.get("add_ons", False)),
        limits=HouseholdLimits.from_dict(search.get("limits")),
    )


def adviser_seeds(result: Any) -> frozenset[int]:
    """Every trial seed the search behind ``result`` and its reactive-rules stage may use: the screening seeds and
    the confirmation seeds (which hold the evaluation seeds) of :func:`life_model_gym.oracle.search.search_seeds` for the
    result's root seed and budget."""
    from life_model_gym.oracle.search import search_seeds

    seeds = search_seeds(int(result.root_seed), result.budget)
    return frozenset(int(s) for s in (*seeds.screening, *seeds.evaluation, *seeds.confirmation))


def advise_and_play(task: Mapping[str, Any]) -> dict[str, Any]:
    """The adviser on one household, then its output and other policies in the same episodes.

    ``task``: ``split``, ``household_seed``, ``profile``, ``record`` (a dataset record of this household and
    profile whose stored search is reused) or None (the search is run:
    :func:`life_model_gym.oracle.search.search_household` with the ``dataset`` budget and the household's own root, as
    :mod:`life_model_gym.oracle.generate` runs it), ``futures``, ``trial_root_seed``, ``reference_trials``, ``policies``
    (descriptors played on the household) and ``plan_policies`` (descriptors played on the household with the plan
    compiled into it). The reactive-rules stage runs with its default budget (no retirement delays, as the adviser
    runs it by default).

    The episodes' trial seeds are :func:`life_model_gym.envs.episodes.household_trial_seeds` of the root and the
    household, skipping the environment's reference seeds and every seed of :func:`adviser_seeds`, so no scoring
    future is one the adviser chose or confirmed its plan or rules on. Rows: ``plan`` and ``plan+reactive`` (the
    offered rule, when there is one) by :func:`life_model_gym.reward.trials.run_paired`, and ``written`` (the household
    as written by the same route: 0 in every episode when the two routes agree); ``env:plan`` (the plan through
    the environment, a check of the two routes) and ``plan+<descriptor>`` through the environment; and each
    descriptor of ``policies``."""
    import time

    from life_model_gym.actions.compile import compile_plan
    from life_model_gym.actions.spec_tools import spec_digest
    from life_model_gym.actions.steps import Plan
    from life_model_gym.baselines.adviser.reactive import reactive_rules
    from life_model_gym.envs.episodes import household_trial_seeds
    from life_model_gym.guards import network_disabled
    from life_model_gym.households.splits import draw_household
    from life_model_gym.oracle.records import household_trial_root
    from life_model_gym.oracle.search import SearchBudget, search_household

    from .policy_eval import _cache

    split, seed, profile = task["split"], int(task["household_seed"]), str(task["profile"])
    with network_disabled():
        household = draw_household(split, seed)
        started = time.process_time()
        if task.get("record") is not None:
            record = task["record"]
            if record["household"]["spec_digest"] != spec_digest(household.spec):
                raise ValueError(f"household {seed}: the record's spec is not the household's")
            if record["profile"]["name"] != profile:
                raise ValueError(f"household {seed}: the record is for {record['profile']['name']}, not {profile}")
            result, source = search_result_from_record(record), "record"
        else:
            result = search_household(
                household.spec,
                profiles=[profile],
                root_seed=household_trial_root(0, seed),
                budget=SearchBudget.for_dataset(1),
                workers=1,
                scenario="stochastic",
            )
            source = "searched"
        search_cpu = time.process_time() - started
        started = time.process_time()
        rules = reactive_rules(household.spec, result, profile=profile, workers=1)
        reactive_cpu = time.process_time() - started
    p = result.profiles[profile]
    plan = Plan.parse(p.plan_token) if p.plan_token else Plan.EMPTY
    used = adviser_seeds(result)
    reserved = set(_cache(int(task["reference_trials"])).reference_seeds) | used
    seeds = household_trial_seeds(int(task["trial_root_seed"]), seed, int(task["futures"]), sorted(reserved))
    if used & set(seeds):
        raise AssertionError("a scoring future is one the adviser used")
    compiled = compile_plan(household.spec, plan)
    plans = [("written", Plan.EMPTY.token()), ("plan", plan.token())]
    if rules.offered:
        plans.append(("plan+reactive", Plan.parse(rules.chosen.plan).token()))
    variants = [{"name": "env:plan", "policy": "as_written", "spec": compiled}]
    variants += [{"name": f"plan+{d}", "policy": d, "spec": compiled} for d in task.get("plan_policies", ())]
    played = play_household(
        {
            "split": split,
            "household_seed": seed,
            "episodes": [(s, profile) for s in seeds],
            "policies": list(task.get("policies", ())),
            "variants": variants,
            "plans": plans,
            "reference_trials": int(task["reference_trials"]),
        }
    )
    played.update(
        source=source,
        plan=plan.token(),
        basis=p.basis,
        status_before=None if p.status_before is None else p.status_before.status,
        status_after=None if p.status_after is None else p.status_after.status,
        reactive={
            "kind": rules.kind,
            "stopped": rules.stopped,
            "offered": rules.offered,
            "step": None if rules.chosen is None else rules.chosen.step,
            "trials": rules.trials,
        },
        trial_seeds=seeds,
        adviser_seeds=len(used),
        search_cpu=round(search_cpu, 2),
        reactive_cpu=round(reactive_cpu, 2),
    )
    return played
