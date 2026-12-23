# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""How hard a set of generated households presses on its means as written: the share of each household's Monte
Carlo trials with a shortfall, banded, overall and by facet value, and how close the comfortable ones are to the
edge.

A household is scored on ``trials`` stochastic-economy trials (:func:`life_model_gym.reward.trials.run_jobs`) and placed in a
band by the share of its trials with a shortfall year (a year the engine carried bills as new debt):

``none``
    no trial falls short;
``slight``
    some do, under 10%;
``at_risk``
    at least 10%, under half (the adviser calls 10% or more at risk);
``half``
    at least half, under 90%;
``nearly_all``
    at least 90% (close to hopeless as written).

**The raised-spending pass.** The households short in under :data:`COMFORTABLE` of their trials are run again on
the same trial seeds with every holder's living spending raised by ``raise_pct`` (30% by default); the report
gives the share of them then short in at least 10% of trials. It shows whether the comfortable households sit
near the edge or far inside it.

:data:`TARGETS` are the generator's calibration targets on the training split. The measurement runs the
simulator, so it lives apart from generation, which never does. Run
``python -m life_model_gym.households.calibration --n 320 --trials 32 --workers 6`` for a report.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from typing import Any

from .facets import FACETS

#: The bands, in order.
BANDS = ("none", "slight", "at_risk", "half", "nearly_all")
#: The least share of trials with a shortfall of the ``at_risk``, ``half`` and ``nearly_all`` bands.
AT_RISK = 0.1
HALF = 0.5
NEARLY_ALL = 0.9
#: A household short in under this share of its trials is comfortable (the raised-spending pass reruns it).
COMFORTABLE = 0.05
#: The raised-spending pass's default rise of living spending, percent.
RAISE_PCT = 30.0

#: Calibration targets on the training split, as shares of households: at most ``nearly_all_max`` short in at least
#: 90% of trials, at most ``half_or_more_max`` in at least half, between ``at_risk_min`` and ``at_risk_max`` in at
#: least 10%, between ``any_min`` and ``any_max`` in any; and of the comfortable households, between
#: ``raised_min`` and ``raised_max`` short in at least 10% of trials once their spending is raised 30%.
TARGETS = {
    "nearly_all_max": 0.05,
    "half_or_more_max": 0.12,
    "at_risk_min": 0.20,
    "at_risk_max": 0.30,
    "any_min": 0.35,
    "any_max": 0.55,
    "raised_min": 0.30,
    "raised_max": 0.60,
}

#: The facets the report shows by default (``--facets all`` shows every one).
REPORT_FACETS = (
    "spending_pressure",
    "savings_level",
    "income_level",
    "life_stage",
    "housing",
    "debts",
    "household",
)


def band(share: float) -> str:
    """The band of a household whose trials fall short in ``share`` of cases."""
    if share >= NEARLY_ALL:
        return "nearly_all"
    if share >= HALF:
        return "half"
    if share >= AT_RISK:
        return "at_risk"
    return "slight" if share > 0 else "none"


def with_spending_raised(spec: Mapping[str, Any], pct: float) -> dict[str, Any]:
    """A copy of ``spec`` with every person's living spending (``spending.amount_annual``) raised by ``pct``."""
    data = json.loads(json.dumps(spec))
    for person in data["people"]:
        spending = person.get("spending")
        if spending:
            spending["amount_annual"] = round(spending["amount_annual"] * (1 + pct / 100), 2)
    return data


def shortfall_shares(
    households: Sequence[Any],
    *,
    trials: int = 32,
    trial_seed: int = 0,
    workers: int = 1,
    executor: Executor | None = None,
) -> list[float]:
    """The share of ``trials`` stochastic-economy trials with a shortfall, for each household (``ScenarioHousehold``
    objects or specs), on the same trial seeds for every household."""
    from life_model_gym.reward.trials import prepare_trial_spec, run_jobs, trial_seeds

    seeds = trial_seeds(trial_seed, trials)
    jobs = {
        str(index): (prepare_trial_spec(getattr(h, "spec", h), scenario="stochastic"), seeds)
        for index, h in enumerate(households)
    }
    if executor is None and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = run_jobs(jobs, executor=pool)
    else:
        records = run_jobs(jobs, executor=executor)
    return [sum(bool(r.shortfall_years) for r in records[str(i)]) / trials for i in range(len(households))]


def raised_shares(
    households: Sequence[Any],
    shares: Sequence[float],
    *,
    raise_pct: float = RAISE_PCT,
    trials: int = 32,
    trial_seed: int = 0,
    workers: int = 1,
    executor: Executor | None = None,
) -> dict[int, float]:
    """The raised-spending pass: for each comfortable household (index into ``households``, short in under
    :data:`COMFORTABLE` of trials per ``shares``), its share of trials with a shortfall with every holder's living
    spending raised ``raise_pct``, on the same trial seeds."""
    picked = [i for i, share in enumerate(shares) if share < COMFORTABLE]
    specs = [with_spending_raised(getattr(households[i], "spec", households[i]), raise_pct) for i in picked]
    raised = shortfall_shares(specs, trials=trials, trial_seed=trial_seed, workers=workers, executor=executor)
    return dict(zip(picked, raised, strict=True))


def _shares(bands: Iterable[str]) -> dict[str, Any]:
    bands = list(bands)
    n = len(bands)
    counts = {name: bands.count(name) for name in BANDS}
    out: dict[str, Any] = {"n": n}
    out.update({name: (counts[name] / n if n else 0.0) for name in BANDS})
    out["any"] = (n - counts["none"]) / n if n else 0.0
    out["at_risk_or_worse"] = (counts["at_risk"] + counts["half"] + counts["nearly_all"]) / n if n else 0.0
    out["half_or_more"] = (counts["half"] + counts["nearly_all"]) / n if n else 0.0
    return out


def _raised(indices: Iterable[int], raised: Mapping[int, float]) -> dict[str, Any]:
    picked = [i for i in indices if i in raised]
    n = len(picked)
    return {"n": n, "at_risk_or_worse": sum(raised[i] >= AT_RISK for i in picked) / n if n else None}


def calibration_report(
    households: Sequence[Any], shares: Sequence[float], raised: Mapping[int, float] | None = None
) -> dict[str, Any]:
    """The banded shares of ``households`` (with facets) given each one's share of trials with a shortfall, and the
    raised-spending pass's result when ``raised`` (from :func:`raised_shares`) is given.

    Returns a JSON-serializable dict: ``overall`` (``n``, each band's share of households, ``any``,
    ``at_risk_or_worse`` and ``half_or_more``; with ``raised``, also ``raised``: the number of comfortable
    households and the share of them at risk or worse once raised), ``by_facet`` (facet -> value -> the same, for
    every facet value present), ``targets`` and ``misses`` (each target the overall shares miss, as text; empty
    when all are met)."""
    if len(households) != len(shares):
        raise ValueError("one share per household")
    bands = [band(s) for s in shares]
    by_facet: dict[str, dict[str, Any]] = {}
    for name, values in FACETS.items():
        table = {}
        for value in values:
            indices = [i for i, h in enumerate(households) if _facets(h)[name] == value]
            if indices:
                table[value] = _shares(bands[i] for i in indices)
                if raised is not None:
                    table[value]["raised"] = _raised(indices, raised)
        by_facet[name] = table
    overall = _shares(bands)
    if raised is not None:
        overall["raised"] = _raised(range(len(households)), raised)
    return {"overall": overall, "by_facet": by_facet, "targets": dict(TARGETS), "misses": misses(overall)}


def misses(overall: Mapping[str, Any], tolerance: Mapping[str, float] | float = 0.0) -> list[str]:
    """The calibration targets ``overall`` misses by more than ``tolerance`` (a share of households, one for every
    target or one per target name); the raised-spending targets only when ``overall`` has a ``raised`` result."""

    def tol(name: str) -> float:
        return tolerance if isinstance(tolerance, (int, float)) else tolerance.get(name, 0.0)

    checks = [
        ("nearly_all", "nearly_all_max", overall["nearly_all"]),
        ("half_or_more", "half_or_more_max", overall["half_or_more"]),
        ("at_risk_or_worse", "at_risk_min", overall["at_risk_or_worse"]),
        ("at_risk_or_worse", "at_risk_max", overall["at_risk_or_worse"]),
        ("any", "any_min", overall["any"]),
        ("any", "any_max", overall["any"]),
    ]
    raised = overall.get("raised")
    if raised is not None and raised["at_risk_or_worse"] is not None:
        checks += [
            ("raised at_risk_or_worse", "raised_min", raised["at_risk_or_worse"]),
            ("raised at_risk_or_worse", "raised_max", raised["at_risk_or_worse"]),
        ]
    out = []
    for label, target, value in checks:
        bound = TARGETS[target]
        if target.endswith("_max") and value > bound + tol(target):
            out.append(f"{label} {value:.3f} > {bound}")
        if target.endswith("_min") and value < bound - tol(target):
            out.append(f"{label} {value:.3f} < {bound}")
    return out


def _facets(household: Any) -> Mapping[str, str]:
    return household.facets if hasattr(household, "facets") else household["facets"]


def format_calibration(report: Mapping[str, Any], facets: Iterable[str] = REPORT_FACETS) -> str:
    """A readable text form of a :func:`calibration_report`."""

    def row(label: str, s: Mapping[str, Any]) -> str:
        cells = "  ".join(f"{s[name]:>10.2f}" for name in BANDS)
        raised = s.get("raised")
        tail = ""
        if raised is not None:
            value = raised["at_risk_or_worse"]
            tail = f"  {raised['n']:>5}  {'-' if value is None else f'{value:.2f}':>6}"
        return (
            f"  {label:<22}{s['n']:>5}  {cells}  {s['any']:>6.2f}  {s['at_risk_or_worse']:>6.2f}  "
            f"{s['half_or_more']:>6.2f}{tail}"
        )

    header = (
        f"  {'':<22}{'n':>5}  "
        + "  ".join(f"{name:>10}" for name in BANDS)
        + f"  {'any':>6}  {'>=10%':>6}  {'>=half':>6}"
    )
    if "raised" in report["overall"]:
        header += f"  {'comf.':>5}  {'raised':>6}"
    lines = ["Shortfall bands (share of households):", header, row("all", report["overall"])]
    for name in facets:
        lines.append(f"  {name}")
        for value, shares in report["by_facet"][name].items():
            lines.append(row(f"  {value}", shares))
    lines.append("")
    if "raised" in report["overall"]:
        lines.append(
            "comf.: households short in under 5% of trials; raised: the share of them short in at least 10% with "
            "living spending raised."
        )
    lines.append("Targets missed: " + ("; ".join(report["misses"]) if report["misses"] else "none"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from .sampler import sample_households

    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.households.calibration",
        description="Shortfall bands of generated households as written (stochastic economy).",
    )
    parser.add_argument("--n", type=int, default=320, help="number of households (default 320)")
    parser.add_argument("--seed", type=int, default=0, help="root seed of the households (default 0)")
    parser.add_argument("--split", choices=("train", "heldout", "any"), default="train", help="default: train")
    parser.add_argument("--trials", type=int, default=32, help="trials per household (default 32)")
    parser.add_argument("--trial-seed", type=int, default=0, help="root seed of the trial seeds (default 0)")
    parser.add_argument("--workers", type=int, default=1, help="worker processes (default 1)")
    parser.add_argument(
        "--raise-pct", type=float, default=RAISE_PCT, help="the raised-spending pass's rise, percent (default 30)"
    )
    parser.add_argument("--no-raised", action="store_true", help="skip the raised-spending pass")
    parser.add_argument("--facets", default=",".join(REPORT_FACETS), help="facets to show, or 'all'")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)
    households = sample_households(args.n, args.seed, split=args.split)
    options = {"trials": args.trials, "trial_seed": args.trial_seed}
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            shares = shortfall_shares(households, executor=pool, **options)
            raised = (
                None
                if args.no_raised
                else raised_shares(households, shares, raise_pct=args.raise_pct, executor=pool, **options)
            )
    else:
        shares = shortfall_shares(households, **options)
        raised = None if args.no_raised else raised_shares(households, shares, raise_pct=args.raise_pct, **options)
    report = calibration_report(households, shares, raised)
    report["sample"] = {
        "n": args.n,
        "seed": args.seed,
        "split": args.split,
        "trials": args.trials,
        "trial_seed": args.trial_seed,
        "raise_pct": None if args.no_raised else args.raise_pct,
    }
    report["shares"] = list(shares)
    report["raised_shares"] = None if raised is None else {str(i): s for i, s in raised.items()}
    if args.json:
        json.dump(report, sys.stdout, indent=1, sort_keys=True)
        sys.stdout.write("\n")
    else:
        facets = list(FACETS) if args.facets == "all" else [f for f in args.facets.split(",") if f]
        print(
            f"Households: {args.n} (seed {args.seed}, split {args.split}), {args.trials} stochastic trials each "
            f"(trial seed {args.trial_seed})"
        )
        print(format_calibration(report, facets))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
