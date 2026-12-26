# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""An extractor combining the pattern matcher and a model: the pattern matcher's value for each field where it is
precise, the model's for the rest, and the grounding filter on everything.

* **Where the pattern matcher is precise** is measured, not assumed: :func:`precise_fields` reads a scored run
  of the pattern matcher (a :class:`~life_model_gym.intake_lab.harness.Report` on evaluation households) and keeps the
  fields (generic paths) it filled at least ``min_filled`` times with a precision (correct over filled) of at
  least ``min_precision``.
* **Merging**: the model's form, flattened; each of the pattern matcher's leaves on a precise field replaces or
  adds to it.
* **Grounding on everything**: the model's values were grounded in its own reading; each number the pattern
  matcher contributes must pass the same filter (:class:`~life_model_gym.intake.model_extractor.Grounding`: written
  in the description, or converted from a written number within its sentence) or it is left out. Whatever
  ``form_from_dict`` refuses in the merged form is removed (:func:`~life_model_gym.intake.model_extractor.repair`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from life_model_gym.intake import model_extractor as mx
from life_model_gym.intake.form import field_kind, flatten, form_from_dict, form_to_dict, generic_path, unflatten

from .harness import Report


def precise_fields(report: Report, *, min_precision: float = 0.98, min_filled: int = 10) -> frozenset[str]:
    """The generic fields an extractor filled at least ``min_filled`` times with at least ``min_precision`` of
    them correct, from a scored :class:`~life_model_gym.intake_lab.harness.Report` (its case scores)."""
    filled: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for score in report.case_scores:
        for path in score.correct:
            filled[generic_path(path)] += 1
            correct[generic_path(path)] += 1
        for path in score.wrong + score.invented:
            filled[generic_path(path)] += 1
    return frozenset(f for f, n in filled.items() if n >= min_filled and correct[f] / n >= min_precision)


def merge(
    model_form: Mapping[str, Any],
    pattern_form: Mapping[str, Any],
    precise: frozenset[str],
    grounding: mx.Grounding | None = None,
) -> dict[str, Any]:
    """The model's form with the pattern matcher's leaves on ``precise`` fields put over it (flattened leaves;
    lists keep the longer count). With ``grounding``, a number of the pattern matcher's that it does not trace
    is not used."""
    leaves = dict(flatten(form_from_dict(model_form))) if model_form else {}
    try:
        pattern = flatten(form_from_dict(pattern_form)) if pattern_form else {}
    except ValueError:
        pattern = {}
    for path, value in pattern.items():
        if generic_path(path) not in precise:
            continue
        kind = field_kind(path)
        numeric = kind in ("amount", "pct", "int", "age") and isinstance(value, (int, float))
        if grounding is not None and numeric and value != 0 and not grounding.number(float(value), kind=kind):
            continue
        if path.endswith(".count"):
            leaves[path] = max(value, leaves.get(path, 0))
        else:
            leaves[path] = value
    try:
        return form_to_dict(unflatten(leaves))
    except (KeyError, TypeError, ValueError):
        return dict(model_form)


def hybrid_extractor(
    model: Callable[[str], Any],
    pattern: Callable[[str], Any],
    precise: frozenset[str],
    *,
    start_year: int | None = None,
) -> Callable[[str], dict[str, Any]]:
    """An extractor: ``pattern``'s values on ``precise`` fields, ``model``'s elsewhere, grounded together."""
    if start_year is None:
        from ..households import ranges

        start_year = ranges.START_YEAR

    def extract(text: str) -> dict[str, Any]:
        merged = merge(model(text), pattern(text), precise, mx.Grounding.of(text, start_year))
        return mx.repair(merged)

    extract.__name__ = "hybrid"
    return extract
