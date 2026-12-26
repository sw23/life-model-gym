# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""End to end: does the household spec built from an extractor's form change the advice?

For each description, the extractor's form is taken as the adviser would take it: every field
:func:`~life_model_gym.intake.form.form_to_spec` asks for (the missing list) is answered with the household's own
value (from its complete form, as a person asked the question would answer it), until nothing is missing.
Whatever the extractor filled stays as it filled it, wrong or invented. The spec built from that form is then
projected as in :mod:`life_model_gym.intake_lab.round_trip` (one deterministic run, every adult living to 90) beside the
generated household's spec, and compared on the headline outputs: whether the household runs short (the
advice status), net worth ten years in and lifetime taxes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from life_model_gym.intake.form import (
    ASKED,
    FormError,
    IntakeForm,
    field_kind,
    flatten,
    form_from_dict,
    form_to_spec,
    generic_path,
    spec_to_form,
    unflatten,
)

from .round_trip import projection, projection_gap, provenance


def _object_paths(path: str) -> list[str]:
    """The object paths above a field, nearest last (``adults[0].job_end.year``: ``adults[0]``,
    ``adults[0].job_end``)."""
    parts = path.split(".")
    return [".".join(parts[:n]) for n in range(1, len(parts))]


def answered(form: IntakeForm, truth: IntakeForm, *, rounds: int = 8) -> tuple[IntakeForm, int, int]:
    """``form`` with each field the adviser asks for answered from ``truth`` (its value and everything under
    it), until nothing more is asked or nothing more can be answered; the form, the number of answers and the
    number of corrections. Asked about something the household does not have (a job end the form holds but the
    household has not), the person says so and that object is removed (a correction); asked for an asked
    default it has none of (a savings balance with no savings account), the person answers "none" (0, or an empty
    list), as the form defines it. An answer that would contradict what the form holds is not taken."""
    leaves = flatten(form)
    true_leaves = flatten(truth)
    asked = corrected = 0
    for _ in range(rounds):
        missing = [m.field for m in form_to_spec(unflatten(leaves)).missing]
        if not missing:
            break
        changed = False
        for path in missing:
            trial = dict(leaves)
            answers = {p: v for p, v in true_leaves.items() if p == path or p.startswith((path + ".", path + "["))}
            removal = False
            if not answers:
                gone = next((o for o in _object_paths(path) if o in trial and o not in true_leaves), None)
                if gone is not None:
                    trial = {p: v for p, v in trial.items() if p != gone and not p.startswith((gone + ".", gone + "["))}
                    removal = True
                elif generic_path(path) in ASKED and field_kind(path) == "list":
                    trial[path + ".count"] = 0
                elif generic_path(path) in ASKED and field_kind(path) in ("amount", "pct"):
                    trial[path] = 0
                else:
                    continue
            else:
                for p, v in answers.items():
                    trial.setdefault(p, v)
                for parent in _object_paths(path):
                    if parent in true_leaves and parent not in trial:
                        trial[parent] = true_leaves[parent]
            if trial == leaves:
                continue
            try:
                form_to_spec(unflatten(trial))
            except (FormError, KeyError, ValueError):
                continue
            leaves = trial
            asked += 1
            corrected += removal
            changed = True
        if not changed:
            break
    return unflatten(leaves), asked, corrected


def compare(
    cases: Sequence[Any], outputs: Mapping[str, Callable[[Any], Any]], *, run_seed: int = 0
) -> dict[str, list[dict[str, Any]]]:
    """For each named way of getting a form from a case (``outputs[name](case)`` gives a form-shaped dict), one
    row per case: the questions asked, whether a spec could be built, and the projection gap against the
    generated spec."""
    from ..households.splits import draw_household

    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in outputs}
    for case in cases:
        spec = draw_household(case.split, case.household_seed).spec
        truth = spec_to_form(spec)
        original = projection(spec, seed=run_seed)
        for name, get in outputs.items():
            row: dict[str, Any] = {"household_seed": case.household_seed}
            try:
                form = form_from_dict(get(case))
            except FormError:
                form = IntakeForm()
            filled, asked, corrected = answered(form, truth)
            result = form_to_spec(filled, meta=provenance(spec))
            row["asked"] = asked
            row["corrected"] = corrected
            row["missing_after"] = [m.field for m in result.missing]
            if result.spec is not None:
                try:
                    rebuilt = projection(result.spec, seed=run_seed)
                except ValueError as error:  # a spec the engine refuses (an event dated before the start)
                    row["error"] = f"{type(error).__name__}: {error}"
                else:
                    row.update(original=original, rebuilt=rebuilt, gap=projection_gap(original, rebuilt))
            rows[name].append(row)
    return rows


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Status changes (short in one run and not the other), households without a spec (none could be built, or
    the engine refused it: ``refused``), and the median, 90th percentile and largest absolute relative gaps."""
    built = [r for r in rows if "gap" in r]
    out: dict[str, Any] = {
        "households": len(rows),
        "no_spec": len(rows) - len(built),
        "refused": sum(1 for r in rows if "error" in r),
        "status_changed": sum(
            1 for r in built if (r["original"]["shortfall_years"] > 0) != (r["rebuilt"]["shortfall_years"] > 0)
        ),
        "asked_median": sorted(r["asked"] for r in rows)[len(rows) // 2] if rows else None,
        "corrections": sum(r.get("corrected", 0) for r in rows),
    }
    for key in ("net_worth_10y_relative", "lifetime_taxes_relative", "shortfall_years"):
        values = sorted(abs(r["gap"][key]) for r in built)
        if values:
            out[key] = {
                "median": values[len(values) // 2],
                "p90": values[min(len(values) - 1, int(0.9 * len(values)))],
                "max": values[-1],
            }
    return out
