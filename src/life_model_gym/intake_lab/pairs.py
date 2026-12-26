# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Description/target pairs of the ``train`` split, as JSONL, for fitting an extractor later.

Each line is one description of one generated training household, written canonically (sorted keys, no spaces,
UTF-8), in the order of the split's household stream and then by variant::

    {"describe_seed": ..., "describe_version": 1, "form_version": 1, "generator_version": 6,
     "household_seed": ..., "missing": ["cash.checking_balance"], "omitted": ["checking"], "pairs_version": 1,
     "split": "train", "style": {...}, "target": {...}, "text": "...", "variant": 0}

``target`` is the expected form with only the stated fields (absent means not stated), ``missing`` the required
fields the text leaves out (what a reader should ask for), ``omitted`` the facts left out on purpose. The file
is a function of the root seed, the counts and the code alone (:func:`pairs_bytes`), so it is not committed:
the default location, ``data/intake/``, is git-ignored.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from life_model_gym.guards import network_disabled, require_synthetic_source
from life_model_gym.intake.form import FORM_VERSION, form_to_dict
from life_model_gym.intake.names import DESCRIBE_VERSION
from life_model_gym.paths import DATA

PAIRS_VERSION = 2
#: Where pairs go by default (``data/*`` is git-ignored).
DEFAULT_OUT = DATA / "intake" / "train_pairs.jsonl"


def pair_lines(root_seed: int, households: int, *, variants: int = 1, omit_rate: float = 0.12) -> list[str]:
    """The JSONL lines of ``households`` training households drawn from ``root_seed``."""
    from ..households.sampler import GENERATOR_VERSION
    from ..households.splits import split_household_seeds
    from .harness import household_cases

    seeds = split_household_seeds("train", root_seed, households)
    lines = []
    for case in household_cases("train", seeds, variants=variants, omit_rate=omit_rate):
        d = case.description
        record = {
            "pairs_version": PAIRS_VERSION,
            "form_version": FORM_VERSION,
            "describe_version": DESCRIBE_VERSION,
            "generator_version": GENERATOR_VERSION,
            "split": "train",
            "household_seed": case.household_seed,
            "variant": case.variant,
            "describe_seed": d.seed,
            "text": d.text,
            "target": form_to_dict(d.expected),
            "missing": d.missing,
            "omitted": d.omitted,
            "style": d.style,
        }
        lines.append(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    return lines


def pairs_bytes(root_seed: int, households: int, *, variants: int = 1, omit_rate: float = 0.12) -> bytes:
    """The file :func:`write_pairs` writes, as bytes."""
    lines = pair_lines(root_seed, households, variants=variants, omit_rate=omit_rate)
    return ("\n".join(lines) + "\n").encode("utf-8") if lines else b""


def write_pairs(
    out: str | os.PathLike = DEFAULT_OUT,
    *,
    root_seed: int = 0,
    households: int = 300,
    variants: int = 1,
    omit_rate: float = 0.12,
) -> Path:
    """Write the pairs to ``out`` (refused inside a private directory) and return the path. Runs with the network
    refused; the file is written to a temporary name and renamed."""
    path = require_synthetic_source(out)
    with network_disabled():
        data = pairs_bytes(root_seed, households, variants=variants, omit_rate=omit_rate)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path
