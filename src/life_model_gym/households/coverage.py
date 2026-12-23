# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""How varied a set of generated households is: marginal and pairwise facet counts, and the gaps.

:func:`coverage_report` counts every facet value and every pair of values of two facets. A pairwise cell
below the minimum count is a gap unless no household can have it: cells the facet rules declare
impossible (:data:`~life_model_gym.households.facets.IMPOSSIBLE`) are reported apart and never count as gaps,
and so are the cells a two-facet reservation keeps out of training (:func:`~life_model_gym.households.holdout.
held_out_pairs`) unless ``exclude_held_out`` is false.

Run ``python -m life_model_gym.households.coverage --n 5000 --seed 0`` for a readable report.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import combinations
from typing import Any

from .facets import FACETS, pair_possible
from .holdout import held_out_pairs

#: The default least count of a pairwise cell.
DEFAULT_MIN_COUNT = 5


def _facets_of(household: Any) -> Mapping[str, str]:
    return household.facets if hasattr(household, "facets") else household


def coverage_report(
    households: Iterable[Any], *, min_count: int = DEFAULT_MIN_COUNT, exclude_held_out: bool = True
) -> dict[str, Any]:
    """The coverage of ``households`` (``ScenarioHousehold`` objects or facet dicts).

    Returns a JSON-serializable dict:

    ``n``, ``distinct_combinations`` (full facet combinations that occur), ``min_count``;
    ``marginals``: facet -> value -> count (every value, zeros included);
    ``pairs``: ``"facet_a|facet_b"`` -> ``"value_a|value_b"`` -> count, for every pair of facets (in
    :data:`~life_model_gym.households.facets.FACETS` order) and every pair of their values;
    ``gaps``: the possible cells below ``min_count`` (``{"facets", "values", "count"}``, fewest first);
    ``impossible``: the cells no possible household has (never gaps), with the count found in them (zero
    unless the households came from elsewhere);
    ``reserved``: the cells a two-facet held-out reservation keeps out of training (not gaps when
    ``exclude_held_out``);
    ``summary``: cell totals (``possible_cells``, ``filled_cells``, ``cells_below_min``,
    ``impossible_cells``, ``reserved_cells``, ``min_possible_count``).
    """
    facet_rows = [dict(_facets_of(h)) for h in households]
    names = list(FACETS)
    marginals = {name: {value: 0 for value in FACETS[name]} for name in names}
    pair_counts: Counter[tuple[str, str, str, str]] = Counter()
    combos = set()
    for row in facet_rows:
        combos.add(tuple(row[name] for name in names))
        for name in names:
            marginals[name][row[name]] += 1
        for a, b in combinations(names, 2):
            pair_counts[(a, row[a], b, row[b])] += 1

    reserved_cells = held_out_pairs() if exclude_held_out else set()
    pairs: dict[str, dict[str, int]] = {}
    gaps, impossible, reserved = [], [], []
    possible = filled = 0
    least: int | None = None
    for a, b in combinations(names, 2):
        table = {}
        for value_a in FACETS[a]:
            for value_b in FACETS[b]:
                count = pair_counts[(a, value_a, b, value_b)]
                table[f"{value_a}|{value_b}"] = count
                cell = {"facets": [a, b], "values": [value_a, value_b], "count": count}
                if not pair_possible(a, value_a, b, value_b):
                    impossible.append(cell)
                elif (a, value_a, b, value_b) in reserved_cells:
                    reserved.append(cell)
                else:
                    possible += 1
                    filled += count > 0
                    least = count if least is None else min(least, count)
                    if count < min_count:
                        gaps.append(cell)
        pairs[f"{a}|{b}"] = table
    gaps.sort(key=lambda cell: (cell["count"], cell["facets"], cell["values"]))
    return {
        "n": len(facet_rows),
        "distinct_combinations": len(combos),
        "min_count": min_count,
        "marginals": marginals,
        "pairs": pairs,
        "gaps": gaps,
        "impossible": impossible,
        "reserved": reserved,
        "summary": {
            "possible_cells": possible,
            "filled_cells": filled,
            "cells_below_min": len(gaps),
            "impossible_cells": len(impossible),
            "reserved_cells": len(reserved),
            "min_possible_count": least,
        },
    }


def format_report(report: Mapping[str, Any], *, show_gaps: int = 25) -> str:
    """A readable text form of a :func:`coverage_report`."""
    summary = report["summary"]
    lines = [
        f"Households: {report['n']}  distinct facet combinations: {report['distinct_combinations']}",
        (
            f"Pairwise cells: {summary['possible_cells']} possible, {summary['filled_cells']} filled, "
            f"{summary['cells_below_min']} below the minimum of {report['min_count']} "
            f"(least count {summary['min_possible_count']}); {summary['impossible_cells']} impossible and "
            f"{summary['reserved_cells']} held out (not gaps)"
        ),
        "",
        "Marginal counts:",
    ]
    width = max(len(name) for name in report["marginals"])
    for name, values in report["marginals"].items():
        cells = "  ".join(f"{value}={count}" for value, count in values.items())
        lines.append(f"  {name:<{width}}  {cells}")
    gaps = report["gaps"]
    lines.append("")
    if gaps:
        lines.append(f"Gaps (possible cells below {report['min_count']}, fewest first; {len(gaps)} in all):")
        for cell in gaps[:show_gaps]:
            (a, b), (value_a, value_b) = cell["facets"], cell["values"]
            lines.append(f"  {a}={value_a} x {b}={value_b}: {cell['count']}")
        if len(gaps) > show_gaps:
            lines.append(f"  ... and {len(gaps) - show_gaps} more")
    else:
        lines.append(f"No gaps: every possible pairwise cell has at least {report['min_count']} households.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from .sampler import SamplerConfig, household_seed, sample_facets

    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.households.coverage", description="Facet coverage of generated households."
    )
    parser.add_argument("--n", type=int, default=2000, help="number of households (default 2000)")
    parser.add_argument("--seed", type=int, default=0, help="root seed (default 0)")
    parser.add_argument("--split", choices=("train", "heldout", "any"), default="train", help="default: train")
    parser.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT, help="least count of a pairwise cell")
    parser.add_argument("--gaps", type=int, default=25, help="gaps to list (default 25)")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)
    config = SamplerConfig(split=args.split)
    rows = [sample_facets(household_seed(args.seed, index), config) for index in range(args.n)]
    report = coverage_report(rows, min_count=args.min_count, exclude_held_out=args.split == "train")
    if args.json:
        json.dump(report, sys.stdout, indent=1, sort_keys=True)
        sys.stdout.write("\n")
    else:
        print(format_report(report, show_gaps=args.gaps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
