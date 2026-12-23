# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The benchmark that decides whether the trade-off remedies are on by default: the adviser as shipped, at its full
budget, under all four profiles, with every offer scored on futures it never saw.

::

    python -m life_model_gym.eval.benchmark run --split test --households 24 --workers 6 --out reports/tmp/bench.jsonl
    python -m life_model_gym.eval.benchmark report reports/tmp/bench.jsonl

**Why it exists.** Earlier measurements answered other questions. They used households and futures that had already
shaped the rule (the level at which spending may rise was looked at on the test split after a harmful case), scored only
the first offer of a household, or ran one profile. Those panels stay as regression tests; they are not evidence for a
default.

**What is fixed here, before any number exists** (:data:`PROTOCOL`, :func:`verdict`):

* *Households and futures.* Drawn from :data:`HOUSEHOLD_ROOT` and :data:`TRIAL_ROOT`, used for nothing else
  (:func:`fresh_households` refuses a household any earlier root gives). Scoring futures skip every seed the search, the
  stage after it and the last check use.
* *The adviser.* ``SearchBudget.for_profiles(4)``: each profile has the allowance it has alone, and the shared trials
  are simulated once. Then the rules and trade-offs and the last check, as :func:`life_model_gym.baselines.adviser.advise.advise` runs them.
* *What is scored.* Every offer the report would show, and every one the last check withdrew (kept apart), against the
  strongest alternative the adviser gives: its spending rule when it offers one, else the plan.
* *The unit is the household.* Intervals resample households with all their offers and futures.

**The verdict per profile** (:func:`verdict`), from the offers that survived the last check:

* ``off``: the mean gain's interval lies below zero;
* ``default``: at least :data:`MIN_HOUSEHOLDS` households had an offer; the interval of the mean gain, for every offer
  and for first offers, lies above zero; the share of futures an offer makes short is within the profile's limit
  (:data:`life_model_gym.baselines.adviser.final_check.ADDED_SHORTFALL_LIMIT`); the exact 95% upper bound on the share of households given an
  offer that breaks that limit is at most :data:`MAX_HARMFUL_HOUSEHOLDS`; and the worst twentieth of households loses no
  more than :data:`MAX_TAIL_LOSS` units on average;
* ``opt_in``: anything else, with the reasons. An interval that spans zero is a reason, never a proof of no loss.

Thirty clean households are the fewest that can bound the harmful share at 10%, so a pilot can say ``off`` or
``opt_in`` and cannot say ``default``.

**Cost.** A household that is on track as written under every profile gets no trade-off, so it is counted with no offer
and not searched. The others take about an hour of one core each. The run is resumable: a household already in the
output file is not run again.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from life_model_gym.reward.objective import PROFILES
from life_model_gym.reward.stats import proportion_interval

__all__ = [
    "HOUSEHOLD_ROOT",
    "MAX_HARMFUL_HOUSEHOLDS",
    "MAX_TAIL_LOSS",
    "MIN_HOUSEHOLDS",
    "PROTOCOL",
    "SPENT_ROOTS",
    "TRIAL_ROOT",
    "fresh_households",
    "leisure_reversals",
    "main",
    "report",
    "run_household",
    "summary",
    "verdict",
]

#: The benchmark's own roots. Once a default has been decided on them they are spent: choose new ones.
HOUSEHOLD_ROOT = 20_270_101
TRIAL_ROOT = 9_020_270_101
#: Household roots earlier datasets, tuning, training and evaluations drew from.
SPENT_ROOTS = (0, 1, 3, 7, 42, 20_261_216, 20_261_217)
#: Of each spent root, how many households of a split are refused (more than any run used).
SPENT_HOUSEHOLDS = 1000
PROTOCOL: dict[str, Any] = {
    "version": 1,
    "splits": ("test", "heldout_economy"),
    "profiles": tuple(sorted(PROFILES)),
    "budget": "for_profiles(4)",
    "final_trials": 128,
    "futures": 64,
}
#: Fewest households with an offer a default can rest on, the largest share of them that may be given a harmful one
#: (exact upper bound) and the largest mean loss of the worst twentieth, in years of the household's spending.
MIN_HOUSEHOLDS = 30
MAX_HARMFUL_HOUSEHOLDS = 0.10
MAX_TAIL_LOSS = 0.5


def fresh_households(split: str, n: int) -> list[int]:
    """The first ``n`` benchmark households of ``split``; an error when one was ever drawn before."""
    from life_model_gym.households.splits import split_household_seeds

    if split not in PROTOCOL["splits"]:
        raise ValueError(f"split must be one of {PROTOCOL['splits']}, got {split!r}")
    seeds = split_household_seeds(split, HOUSEHOLD_ROOT, n)
    for root in SPENT_ROOTS:
        used = set(seeds) & set(split_household_seeds(split, root, SPENT_HOUSEHOLDS))
        if used:
            raise ValueError(f"households {sorted(used)} were already drawn from root {root}")
    return seeds


# --------------------------------------------------------------------------------------------------
# One household
# --------------------------------------------------------------------------------------------------


def _compare(mine: Sequence[Any], theirs: Sequence[Any], profile: Any, reference: Any) -> dict[str, list]:
    """Per future: the gain by term, a shortfall added or removed, the work and the years of cut and raised spending
    it asks for."""
    from life_model_gym.baselines.adviser.reactive import _spend_years
    from life_model_gym.reward.objective import utility_parts, work_years

    out: dict[str, list] = {k: [] for k in ("gain", "leisure", "adds", "removes", "work", "cut", "raised")}
    for a, b in zip(mine, theirs):
        x, y = utility_parts(a, profile, reference), utility_parts(b, profile, reference)
        cut, raised = _spend_years(a)
        out["gain"].append(round(x["total"] - y["total"], 5))
        out["leisure"].append(round(x["leisure"] - y["leisure"], 5))
        out["adds"].append(int(bool(a.shortfall_years) and not b.shortfall_years))
        out["removes"].append(int(bool(b.shortfall_years) and not a.shortfall_years))
        out["work"].append(round(work_years(a, b), 3))
        out["cut"].append(cut)
        out["raised"].append(raised)
    return out


def run_household(task: Mapping[str, Any]) -> dict[str, Any]:
    """The whole benchmark for one household: ``task`` has ``split`` and ``household_seed`` (and, for tests,
    ``budget``, ``final_trials``, ``futures``, ``profiles``)."""
    from life_model_gym.actions.steps import spec_data
    from life_model_gym.baselines.adviser.final_check import final_check, offers_of, run_offers
    from life_model_gym.baselines.adviser.reactive import reactive_rules
    from life_model_gym.envs.episodes import household_trial_seeds
    from life_model_gym.guards import network_disabled
    from life_model_gym.households.splits import draw_household
    from life_model_gym.oracle.search import SearchBudget, final_seeds, search_household, search_seeds, shortfall_status
    from life_model_gym.reward.trials import run_trials

    from .compare import adviser_seeds

    started = time.process_time()
    split, seed = task["split"], int(task["household_seed"])
    profiles = tuple(task.get("profiles", PROTOCOL["profiles"]))
    budget = task.get("budget") or SearchBudget.for_profiles(len(profiles))
    n_final, futures = (
        int(task.get("final_trials", PROTOCOL["final_trials"])),
        int(task.get("futures", PROTOCOL["futures"])),
    )
    out: dict[str, Any] = {"split": split, "household_seed": seed, "protocol": PROTOCOL["version"], "profiles": {}}
    with network_disabled():
        data = spec_data(draw_household(split, seed).spec)
        written = run_trials(data, search_seeds(0, budget).evaluation)
        short = sum(1 for r in written if r.shortfall_years)
        out["as_written_short"] = [short, len(written)]
        if all(shortfall_status(short, len(written), PROFILES[p], budget.status_level).within for p in profiles):
            out.update(searched=False, cpu_seconds=round(time.process_time() - started, 1))
            return out
        out["searched"] = True
        result = search_household(data, profiles=list(profiles), budget=budget, add_ons=True)
        out["search_cpu"] = round(time.process_time() - started, 1)
        used = adviser_seeds(result) | set(final_seeds(result.root_seed, budget, n_final))
        seeds = household_trial_seeds(TRIAL_ROOT, seed, futures, sorted(used))
        advised = {}
        for name in profiles:
            rules = reactive_rules(data, result, profile=name, tradeoffs=True)
            final = final_check(data, result, rules, profile=name, trials=n_final) if n_final else None
            advised[name] = (rules, final, offers_of(result, rules, name))
        out["advice_cpu"] = round(time.process_time() - started, 1)
        records = run_offers(data, list({o.key: o for _, _, os in advised.values() for o in os}.values()), seeds,
                             reference=result.reference)  # fmt: skip
        for name, (rules, final, offers) in advised.items():
            p = result.profiles[name]
            rows = []
            for offer in offers:
                # The strongest alternative the adviser gives is the last one listed (its spending rule, if any).
                versus, key = offer.against[-1]
                if key not in records:
                    records.update(run_offers(data, [offer], seeds, reference=result.reference))
                rows.append(
                    {
                        "name": offer.name,
                        "family": offer.family,
                        "versus": versus,
                        "withdrawn": final is not None and offer.name in final.withdrawn,
                        **_compare(records[offer.key], records[key], p.profile, result.reference),
                    }
                )
            out["profiles"][name] = {
                "basis": p.basis,
                "plan": p.plan_token,
                "status": None if p.status_after is None else p.status_after.status,
                "stopped": None if rules.tradeoffs is None else rules.tradeoffs.stopped,
                "offers": rows,
            }
    out["cpu_seconds"] = round(time.process_time() - started, 1)
    return out


# --------------------------------------------------------------------------------------------------
# Reading the results
# --------------------------------------------------------------------------------------------------


def _bootstrap(by_household: Sequence[Sequence[float]], draws: int = 4000, seed: int = 0) -> tuple[float, float]:
    """The household-bootstrap 95% interval of the mean over all values."""
    sums = np.array([sum(v) for v in by_household], dtype=float)
    counts = np.array([len(v) for v in by_household], dtype=float)
    pick = np.random.default_rng(seed).integers(len(sums), size=(draws, len(sums)))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _tradeoffs(result: Mapping[str, Any], profile: str, withdrawn: bool = False) -> list[Mapping[str, Any]]:
    offers = result["profiles"].get(profile, {}).get("offers", ())
    return [o for o in offers if o["family"] == "tradeoff" and bool(o["withdrawn"]) == withdrawn]


def _gains(households: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """The gain over ``households`` (each its offers): mean and interval over futures, and the households' own means."""
    values = [[g for o in offers for g in o["gain"]] for offers in households]
    if not values:
        return {"households": 0, "mean": None, "low": None, "high": None}
    means = sorted(float(np.mean(v)) for v in values)
    low, high = _bootstrap(values)
    tail = means[: max(1, round(len(means) / 20))]
    return {
        "households": len(values),
        "mean": float(np.mean([g for v in values for g in v])),
        "low": low,
        "high": high,
        "median_household": float(np.median(means)),
        "worst_twentieth": float(np.mean(tail)),
        "households_losing": sum(m < 0 for m in means),
        "top_three_share": float(sum(means[-3:]) / sum(means)) if sum(means) > 0 else None,
    }


def summary(results: Sequence[Mapping[str, Any]], profile: str) -> dict[str, Any]:
    """The numbers :func:`verdict` reads for ``profile``, over ``results`` of :func:`run_household`."""
    from life_model_gym.baselines.adviser.final_check import ADDED_SHORTFALL_LIMIT, DEFAULT_ADDED_LIMIT

    limit = ADDED_SHORTFALL_LIMIT.get(profile, DEFAULT_ADDED_LIMIT)
    offered = [offers for r in results if (offers := _tradeoffs(r, profile))]
    every = [o for offers in offered for o in offers]
    futures = sum(len(o["gain"]) for o in every)
    adds, removes = (sum(sum(o[k]) for o in every) for k in ("adds", "removes"))
    harmful = sum(any(sum(o["adds"]) > limit * len(o["adds"]) for o in offers) for offers in offered)
    mean = {k: float(np.mean([v for o in every for v in o[k]])) if every else None for k in ("work", "cut", "raised")}
    return {
        "profile": profile,
        "households": len(results),
        "searched": sum(bool(r["searched"]) for r in results),
        "not_on_track": sum(
            r["profiles"].get(profile, {}).get("status") not in (None, "on_track") for r in results if r["searched"]
        ),
        "every_offer": {"offers": len(every), **_gains(offered)},
        "first_offer": _gains([offers[:1] for offers in offered]),
        "all_households": _gains([_tradeoffs(r, profile)[:1] or [{"gain": [0.0]}] for r in results]),
        "withdrawn": {
            "offers": sum(len(_tradeoffs(r, profile, True)) for r in results),
            **_gains([o for r in results if (o := _tradeoffs(r, profile, True))]),
        },
        "added_limit": limit,
        "futures": futures,
        "adds": adds,
        "removes": removes,
        "added_share": adds / futures if futures else None,
        "harmful_households": harmful,
        "harmful_high": proportion_interval(harmful, len(offered), 0.90).high,
        "extra_work_years": mean["work"],
        "cut_years": mean["cut"],
        "raised_years": mean["raised"],
    }


def verdict(s: Mapping[str, Any]) -> tuple[str, list[str]]:
    """``(default | opt_in | off, reasons)`` for one profile's :func:`summary` (see the module docstring)."""
    every, first = s["every_offer"], s["first_offer"]
    n = every["households"]
    if not n:
        return "opt_in", ["no household had an offer"]
    if every["high"] < 0:
        return "off", [f"offers lose: {every['mean']:+.2f} [{every['low']:+.2f}, {every['high']:+.2f}]"]
    reasons = []
    if n < MIN_HOUSEHOLDS:
        reasons.append(f"{n} households had an offer; a default needs {MIN_HOUSEHOLDS}")
    for label, g in (("every offer", every), ("first offers", first)):
        if g["low"] <= 0:
            reasons.append(f"the gain of {label} is not shown: {g['mean']:+.2f} [{g['low']:+.2f}, {g['high']:+.2f}]")
    if s["added_share"] > s["added_limit"]:
        reasons.append(f"offers make {s['added_share']:.2%} of futures short; the limit is {s['added_limit']:.0%}")
    if s["harmful_high"] > MAX_HARMFUL_HOUSEHOLDS:
        reasons.append(
            f"{s['harmful_households']} of {n} households got an offer over that limit; the true share could be "
            f"{s['harmful_high']:.0%}, the most allowed {MAX_HARMFUL_HOUSEHOLDS:.0%}"
        )
    if every["worst_twentieth"] < -MAX_TAIL_LOSS:
        reasons.append(f"the worst twentieth of households loses {-every['worst_twentieth']:.2f}")
    return ("opt_in", reasons) if reasons else ("default", [])


def leisure_reversals(results: Sequence[Mapping[str, Any]], profile: str, value: float) -> dict[str, Any]:
    """How many surviving offers would no longer be worth it (a mean gain at or below zero) if a year of retirement were
    worth ``value`` to the profile instead of its own ``leisure_value``. The leisure term is proportional to it, so
    nothing is simulated again; which offers were *found* still rests on the profile's own value."""
    own = PROFILES[profile].leisure_value
    offers = [o for r in results for o in _tradeoffs(r, profile)]
    changed = [
        float(np.mean([g + (value / own - 1.0) * x for g, x in zip(o["gain"], o["leisure"])])) if own else None
        for o in offers
    ]
    return {
        "value": value,
        "offers": len(offers),
        "reversed": sum(c is not None and c <= 0 < float(np.mean(o["gain"])) for c, o in zip(changed, offers)),
        "mean": float(np.mean([c for c in changed if c is not None])) if offers and own else None,
    }


def _fmt(g: Mapping[str, Any]) -> str:
    if not g["households"]:
        return "none"
    return f"{g['mean']:+.2f} [{g['low']:+.2f}, {g['high']:+.2f}]"


def report(results: Sequence[Mapping[str, Any]]) -> str:
    """The benchmark in words and tables (Markdown), a section per split."""
    lines = []
    for split in PROTOCOL["splits"]:
        rows = [r for r in results if r["split"] == split]
        if not rows:
            continue
        cpu = sum(r["cpu_seconds"] for r in rows) / 3600
        lines += [
            f"## {split}: {len(rows)} households, {sum(bool(r['searched']) for r in rows)} searched, {cpu:.1f} CPU-hours",
            "",
            (
                "Gains are over the adviser's own strongest offer, in years of the household's spending; intervals resample "
                "households."
            ),
            "",
            (
                "| Profile | Not on track | With an offer | Every offer | First offer | Median household | Worst twentieth | "
                "Futures made short / kept clear | More work, years | Verdict |"
            ),
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        notes = []
        for profile in PROTOCOL["profiles"]:
            s = summary(rows, profile)
            every = s["every_offer"]
            word, reasons = verdict(s)
            has = bool(every["households"])
            cells = [
                f"`{profile}`",
                str(s["not_on_track"]),
                f"{every['households']} ({every['offers']} offers)",
                _fmt(every),
                _fmt(s["first_offer"]),
                f"{every['median_household']:+.2f}" if has else "",
                f"{every['worst_twentieth']:+.2f}" if has else "",
                f"{s['adds']} / {s['removes']} of {s['futures']}" if has else "",
                f"{s['extra_work_years']:.2f}" if has else "",
                word,
            ]
            lines.append("| " + " | ".join(cells) + " |")
            notes += [f"- `{profile}`: {word}: {'; '.join(reasons) or 'every condition holds'}."]
            if s["withdrawn"]["offers"]:
                w = s["withdrawn"]
                notes.append(f"  Withdrawn by the last check: {w['offers']} offers, worth {_fmt(w)} here.")
            if has and PROFILES[profile].leisure_value:
                turned = [leisure_reversals(rows, profile, v) for v in (0.0, 0.1, 0.2, 0.3, 0.5)]
                words = ", ".join(f"{t['value']:g}: {t['reversed']}" for t in turned)
                notes.append(f"  Of {every['offers']} offers, no longer worth it if a retired year is worth {words}.")
        lines += ["", *notes, ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    from life_model_gym.guards import PrivateSourceError, require_synthetic_source

    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.eval.benchmark", description=__doc__.split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run or resume the benchmark")
    run.add_argument("--split", required=True, choices=PROTOCOL["splits"])
    run.add_argument("--households", type=int, required=True)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--out", required=True, help="JSON Lines, one per household; resumed when it exists")
    show = commands.add_parser("report", help="summarise a results file")
    show.add_argument("path")
    args = parser.parse_args(argv)
    try:
        path = require_synthetic_source(args.path if args.command == "report" else args.out)
    except PrivateSourceError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.command == "report":
        sys.stdout.write(report(_read(path)) + "\n")
        return 0
    done = {(r["split"], r["household_seed"]) for r in _read(path)} if path.exists() else set()
    todo = [s for s in fresh_households(args.split, args.households) if (args.split, s) not in done]
    print(f"{args.households - len(todo)} done, {len(todo)} to run", flush=True)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(run_household, {"split": args.split, "household_seed": s}) for s in todo]
        for i, future in enumerate(as_completed(futures), start=1):
            r = future.result()
            with path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(r) + "\n")
            offers = {p: len([o for o in v["offers"] if o["family"] == "tradeoff"]) for p, v in r["profiles"].items()}
            print(f"{i}/{len(todo)} {r['household_seed']} searched {r['searched']} offers {offers} cpu "
                  f"{r['cpu_seconds']:.0f} wall {time.perf_counter() - started:.0f}", flush=True)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
