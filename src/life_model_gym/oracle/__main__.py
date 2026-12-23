# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""``python -m life_model_gym.oracle``: run the search on one household and print everything it found.

The adviser (``python -m life_model_gym.baselines.adviser``) is the command for advice; this one shows the search behind it, on a
generated household (``--seed``) or a spec file (``--spec``).
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from life_model_gym.actions.steps import BASE_VOCABULARY, VOCABULARIES
from life_model_gym.households import sample_household
from life_model_gym.reward.objective import DEFAULT_PROFILE, PROFILES

from .search import SHARED_TRIALS, SearchBudget, format_result, search_household


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m life_model_gym.oracle``: search a generated household (``--seed``) or a spec file (``--spec``)."""
    parser = argparse.ArgumentParser(prog="python -m life_model_gym.oracle", description=main.__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int, help="search the generated household drawn from this seed")
    source.add_argument("--spec", help="search the household spec at this path (YAML or JSON)")
    parser.add_argument(
        "--profile", action="append", choices=sorted(PROFILES), help=f"profile (repeatable; default {DEFAULT_PROFILE})"
    )
    parser.add_argument("--workers", type=int, default=1, help="processes to simulate in (default 1)")
    parser.add_argument("--trial-seed", type=int, default=0, help="root seed of the trials (default 0)")
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help=f"most trials to simulate (default {SHARED_TRIALS} plus each profile's allowance)",
    )
    parser.add_argument(
        "--scenario",
        default="stochastic",
        help="economy scenario of the trials (default stochastic; 'spec' runs a spec under its own meta.scenario)",
    )
    parser.add_argument(
        "--vocabulary",
        choices=sorted(VOCABULARIES),
        default=BASE_VOCABULARY,
        help=f"step vocabulary the candidates come from (default {BASE_VOCABULARY})",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)

    if args.seed is not None:
        household = sample_household(args.seed)
        spec: Any = household.spec
        header = f"Generated household {household.scenario_id} (seed {args.seed}): " + ", ".join(
            f"{k}={v}" for k, v in household.facets.items()
        )
    else:
        spec = args.spec
        header = f"Household spec {args.spec}"
    profiles = args.profile or [DEFAULT_PROFILE]
    budget = SearchBudget.for_profiles(len(profiles))
    if args.budget is not None:
        budget = replace(budget, max_trials=args.budget)
    result = search_household(
        spec,
        profiles=profiles,
        root_seed=args.trial_seed,
        budget=budget,
        workers=args.workers,
        scenario=None if args.scenario == "spec" else args.scenario,
        vocabulary=args.vocabulary,
    )
    if args.json:
        print(result.to_json(indent=2))
        return 0
    print(header)
    for i, name in enumerate(profiles):
        if i:
            print("\n" + "-" * 72)
        print(format_result(result, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
