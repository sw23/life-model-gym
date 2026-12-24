# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""``python -m life_model_gym.intake_lab``: score an extractor, show a description, measure the round trip, write
training pairs.

::

    python -m life_model_gym.intake_lab score --extractor pattern --split validation --households 200
    python -m life_model_gym.intake_lab score --extractor mypackage.module:extract --split test --households 200 --json r.json
    python -m life_model_gym.intake_lab describe --split validation --index 0
    python -m life_model_gym.intake_lab round-trip --households 60 --described
    python -m life_model_gym.intake_lab ablate --households 60 --workers 3
    python -m life_model_gym.intake_lab pairs --households 300 --root-seed 0

Households always come from seeds: ``score`` from an evaluation split (``train`` is refused), ``pairs`` from
``train``. Every path given to those commands goes through ``require_synthetic_source``; ``advise`` reads the
household it is asked about, private or not. Every command runs with the network refused. Exit status 2 for a refused
split or path, or bad arguments.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from life_model_gym.guards import PrivateSourceError, network_disabled, require_synthetic_source
from life_model_gym.intake_lab.harness import EVALUATION_SPLITS, SplitRefused


def _write(path: str | None, text: str) -> None:
    if path is None:
        return
    target = require_synthetic_source(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _score(args: argparse.Namespace) -> int:
    from life_model_gym.intake.extractors import resolve_extractor
    from life_model_gym.intake_lab.harness import check_evaluation_split, evaluation_cases, score_extractor

    check_evaluation_split(args.split)
    for path in (args.json, args.report):
        if path is not None:
            require_synthetic_source(path)
    with network_disabled():
        cases = evaluation_cases(
            args.split, args.root_seed, args.households, variants=args.variants, omit_rate=args.omit_rate
        )
        extractor = resolve_extractor(args.extractor, cases)
        settings = {"root_seed": args.root_seed, "variants": args.variants, "omit_rate": args.omit_rate}
        report = score_extractor(
            extractor,
            cases,
            name=args.extractor,
            bootstrap=args.bootstrap,
            bootstrap_seed=args.bootstrap_seed,
            settings=settings,
        )
    text = report.to_text(fields=args.fields)
    sys.stdout.write(text)
    _write(args.report, text)
    if args.json is not None:
        _write(args.json, json.dumps(report.to_dict(cases=args.cases), indent=1, sort_keys=True) + "\n")
    return 0


def _describe(args: argparse.Namespace) -> int:
    from life_model_gym.households.splits import draw_household, split_household_seeds
    from life_model_gym.intake_lab.describe import describe, description_seed

    from .form import form_to_dict, spec_to_form

    seed = args.seed
    if seed is None:
        seed = split_household_seeds(args.split, args.root_seed, args.index + 1)[args.index]
    with network_disabled():
        household = draw_household(args.split, seed)
        d = describe(spec_to_form(household.spec), description_seed(seed, args.variant), omit_rate=args.omit_rate)
    if args.json:
        payload = {
            "household_seed": seed,
            "text": d.text,
            "expected": form_to_dict(d.expected),
            "missing": d.missing,
            "omitted": d.omitted,
            "style": d.style,
        }
        sys.stdout.write(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    else:
        sys.stdout.write(d.text + "\n")
        sys.stdout.write(f"[household {seed}, {d.style}; omitted {d.omitted}; missing {d.missing}]\n")
    return 0


def _round_trip(args: argparse.Namespace) -> int:
    from life_model_gym.households.splits import split_household_seeds
    from life_model_gym.intake_lab.round_trip import ROUND_TRIP_SPLITS, measure

    if args.json is not None:
        require_synthetic_source(args.json)
    splits = args.split or list(ROUND_TRIP_SPLITS)
    with network_disabled():
        seeds = {split: split_household_seeds(split, args.root_seed, args.households) for split in splits}
        report = measure(seeds, described=args.described)
    sys.stdout.write(report.to_text())
    if args.json is not None:
        _write(args.json, json.dumps(report.to_dict(), indent=1, sort_keys=True) + "\n")
    return 0


def _ablate(args: argparse.Namespace) -> int:
    from life_model_gym.intake_lab.ablation import default_seeds, run, table, table_text

    if args.json is not None:
        require_synthetic_source(args.json)
    if not 1 <= args.workers <= 3:
        raise SystemExit("--workers must be 1 to 3")
    seeds = default_seeds(args.households, args.root_seed)
    with network_disabled():
        rows = run(seeds, workers=args.workers)
    summary = table(rows, sum(len(v) for v in seeds.values()))
    sys.stdout.write(table_text(summary))
    if args.json is not None:
        _write(args.json, json.dumps({"rows": rows, "table": summary}, indent=1, sort_keys=True) + "\n")
    return 0


def _pairs(args: argparse.Namespace) -> int:
    from life_model_gym.intake_lab.pairs import write_pairs

    path = write_pairs(
        args.out, root_seed=args.root_seed, households=args.households, variants=args.variants, omit_rate=args.omit_rate
    )
    lines = path.read_bytes().count(b"\n")
    sys.stdout.write(f"wrote {lines} pairs to {path}\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    from life_model_gym.intake_lab.pairs import DEFAULT_OUT

    parser = argparse.ArgumentParser(prog="python -m life_model_gym.intake_lab", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    score = sub.add_parser("score", help="score an extractor on an evaluation split")
    score.add_argument("--extractor", default="pattern", help="oracle, empty, pattern, or module:function")
    score.add_argument("--split", default="validation", help=f"one of {', '.join(EVALUATION_SPLITS)}")
    score.add_argument("--root-seed", type=int, default=0)
    score.add_argument("--households", type=int, default=200)
    score.add_argument("--variants", type=int, default=1, help="descriptions per household")
    score.add_argument("--omit-rate", type=float, default=0.12)
    score.add_argument("--bootstrap", type=int, default=1000)
    score.add_argument("--bootstrap-seed", type=int, default=0)
    score.add_argument("--fields", type=int, default=25, help="fields listed in the report")
    score.add_argument("--json", help="write the report's numbers as JSON here")
    score.add_argument("--report", help="write the readable report here")
    score.add_argument("--cases", action="store_true", help="include every case's comparison in --json")
    score.set_defaults(run=_score)

    show = sub.add_parser("describe", help="print one generated description")
    show.add_argument("--split", default="validation")
    show.add_argument("--root-seed", type=int, default=0)
    show.add_argument("--index", type=int, default=0, help="the index-th household of the split")
    show.add_argument("--seed", type=int, help="a household seed (instead of --index)")
    show.add_argument("--variant", type=int, default=0)
    show.add_argument("--omit-rate", type=float, default=0.12)
    show.add_argument("--json", action="store_true", help="print the text with its expected form")
    show.set_defaults(run=_describe)

    round_trip = sub.add_parser("round-trip", help="round-trip generated households through the form")
    round_trip.add_argument("--households", type=int, default=60, help="households per split")
    round_trip.add_argument("--root-seed", type=int, default=0)
    round_trip.add_argument("--split", action="append", help="a split (repeatable; default: all five)")
    round_trip.add_argument(
        "--described", action="store_true", help="also project the form a complete description states"
    )
    round_trip.add_argument("--json")
    round_trip.set_defaults(run=_round_trip)

    ablate = sub.add_parser("ablate", help="measure which defaults move a household's projection")
    ablate.add_argument("--households", type=int, default=60, help="households per split")
    ablate.add_argument("--root-seed", type=int, default=0)
    ablate.add_argument("--workers", type=int, default=1, help="worker processes (1 to 3)")
    ablate.add_argument("--json")
    ablate.set_defaults(run=_ablate)

    pairs = sub.add_parser("pairs", help="write description/target pairs of the train split as JSONL")
    pairs.add_argument("--households", type=int, default=300)
    pairs.add_argument("--root-seed", type=int, default=0)
    pairs.add_argument("--variants", type=int, default=1)
    pairs.add_argument("--omit-rate", type=float, default=0.12)
    pairs.add_argument("--out", default=str(DEFAULT_OUT))
    pairs.set_defaults(run=_pairs)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (PrivateSourceError, SplitRefused) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
