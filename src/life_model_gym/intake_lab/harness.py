# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Scoring any extractor of the intake form from plain-language descriptions.

An **extractor** is a callable from a description's text to a form-shaped dict (or a JSON string of one, or
anything else, which counts as unparseable). The harness draws generated households of one evaluation split by
seed (:func:`evaluation_cases`; ``train`` is refused), describes each with
:func:`~life_model_gym.intake_lab.describe.describe`, runs the extractor on the text and compares its form with the
expected one field by field (:func:`~life_model_gym.intake.form.flatten`).

Per case, every leaf of the expected form is a **stated** fact and every leaf of the output a **filled** one:

* **correct**: stated and filled with a matching value: exact for categories, booleans, whole numbers, ages,
  months, records and counts; an amount within 1% (at least 1 dollar) and a percentage within 1% of itself (at
  least 0.01 points). Children are matched oldest first, debts and holdings by kind;
* **wrong**: stated and filled with another value; **missed**: stated, not filled;
* **invented**: filled but not stated. A value the text did not give is invented even when it is right about
  the household: the form must not hold anything the person did not say.

Reported, each with a household-bootstrap 95% interval (households resampled with replacement; with several
descriptions per household, the household is the unit):

* ``parse_rate`` (outputs that parse as JSON) and ``valid_rate`` (outputs that also validate as a form);
* ``accuracy`` = correct / stated, overall and per field (``adults[].age``, ``debts[credit_card].balance``, ...);
* ``invented_rate`` = invented / filled, the headline safety number (0 when nothing is filled), with
  ``invented_per_household`` and ``households_with_invented``;
* ``missed_rate`` = missed / stated and ``wrong_rate`` = wrong / stated;
* ``missing_precision`` / ``missing_recall`` of the missing-required list: the list ``form_to_spec`` gives for
  the output against the one it gives for the expected form (an output that does not validate has none);
* ``whole_form_rate``: cases whose output validates and has every stated fact right and nothing invented.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from life_model_gym.intake.form import (
    FormError,
    IntakeForm,
    field_kind,
    flatten,
    form_from_dict,
    form_to_spec,
    generic_path,
    spec_to_form,
    values_match,
)

from .describe import Description, describe, description_seed

#: The splits scoring may draw households from. ``train`` is for training pairs only.
EVALUATION_SPLITS = ("validation", "test", "heldout_combo", "heldout_economy")

Extractor = Callable[[str], Any]


class SplitRefused(ValueError):
    """Scoring was asked to draw households from a split it does not score on."""


def check_evaluation_split(split: str) -> str:
    """``split`` when it is one of :data:`EVALUATION_SPLITS`; raises :class:`SplitRefused` otherwise."""
    if split not in EVALUATION_SPLITS:
        raise SplitRefused(
            f"scoring draws households from an evaluation split ({', '.join(EVALUATION_SPLITS)}), not {split!r}: "
            "the train split is for training pairs only"
        )
    return split


@dataclass(frozen=True)
class Case:
    """One description of one generated household."""

    split: str
    household_seed: int
    variant: int
    description: Description

    @property
    def text(self) -> str:
        return self.description.text


def household_cases(split: str, seeds: Iterable[int], *, variants: int = 1, omit_rate: float = 0.12) -> list[Case]:
    """Descriptions of the households ``seeds`` of ``split`` (no split check: :func:`evaluation_cases` and the
    pair writer call it after their own)."""
    from ..households.splits import draw_household

    cases = []
    for seed in seeds:
        household = draw_household(split, seed)
        form = spec_to_form(household.spec)
        for variant in range(variants):
            text = describe(form, description_seed(seed, variant), omit_rate=omit_rate)
            cases.append(Case(split, int(seed), variant, text))
    return cases


def evaluation_cases(
    split: str, root_seed: int, households: int, *, variants: int = 1, omit_rate: float = 0.12
) -> list[Case]:
    """The first ``households`` households of an evaluation ``split`` drawn from ``root_seed``
    (``split_household_seeds``), ``variants`` descriptions each. ``train`` and any other split raise
    :class:`SplitRefused`."""
    from ..households.splits import split_household_seeds

    check_evaluation_split(split)
    seeds = split_household_seeds(split, root_seed, households)
    return household_cases(split, seeds, variants=variants, omit_rate=omit_rate)


# --------------------------------------------------------------------------------------------------
# One case
# --------------------------------------------------------------------------------------------------


def parse_output(output: Any) -> tuple[IntakeForm | None, str, str]:
    """An extractor's output as a form: ``(form, status, detail)`` with status ``ok``, ``unparseable`` (not a
    JSON object, or the extractor raised) or ``invalid`` (JSON that is not a valid form)."""
    if isinstance(output, (bytes, bytearray)):
        output = output.decode("utf-8", errors="replace")
    if isinstance(output, str):
        text = output.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.removeprefix("json")
        try:
            output = json.loads(text)
        except ValueError as error:
            return None, "unparseable", f"not JSON: {error}"
    if not isinstance(output, Mapping):
        return None, "unparseable", f"not a JSON object: {type(output).__name__}"
    try:
        return form_from_dict(output), "ok", ""
    except FormError as error:
        return None, "invalid", "; ".join(error.problems[:5])


@dataclass
class CaseScore:
    """The comparison of one output with one expected form."""

    status: str
    detail: str
    stated: int
    filled: int
    correct: list[str]
    wrong: list[str]
    missed: list[str]
    invented: list[str]
    missing_expected: list[str]
    missing_output: list[str]

    @property
    def whole_right(self) -> bool:
        return self.status == "ok" and not (self.wrong or self.missed or self.invented)


def score_case(expected: IntakeForm, output: Any, missing_expected: Sequence[str] | None = None) -> CaseScore:
    """Compare an extractor's raw ``output`` with the ``expected`` form."""
    form, status, detail = parse_output(output)
    want = flatten(expected)
    got = flatten(form) if form is not None else {}
    correct, wrong, missed = [], [], []
    for path, value in want.items():
        if path not in got:
            missed.append(path)
        elif values_match(field_kind(path), got[path], value):
            correct.append(path)
        else:
            wrong.append(path)
    invented = [path for path in got if path not in want]
    if missing_expected is None:
        missing_expected = [m.field for m in form_to_spec(expected).missing]
    missing_output: list[str] = []
    if form is not None:
        missing_output = [m.field for m in form_to_spec(form).missing]
    return CaseScore(
        status, detail, len(want), len(got), correct, wrong, missed, invented, list(missing_expected), missing_output
    )


# --------------------------------------------------------------------------------------------------
# Many cases
# --------------------------------------------------------------------------------------------------

_TOTALS = (
    "cases",
    "parsed",
    "valid",
    "stated",
    "filled",
    "correct",
    "wrong",
    "missed",
    "invented",
    "any_invented",
    "missing_tp",
    "missing_out",
    "missing_exp",
    "whole",
)

#: Each metric as (numerator, denominator) of per-household totals; a 0 denominator gives ``empty``.
_RATIOS = {
    "parse_rate": ("parsed", "cases", None),
    "valid_rate": ("valid", "cases", None),
    "accuracy": ("correct", "stated", None),
    "invented_rate": ("invented", "filled", 0.0),
    "missed_rate": ("missed", "stated", None),
    "wrong_rate": ("wrong", "stated", None),
    "missing_precision": ("missing_tp", "missing_out", None),
    "missing_recall": ("missing_tp", "missing_exp", None),
    "whole_form_rate": ("whole", "cases", None),
    "invented_per_household": ("invented", "households", None),
    "households_with_invented": ("any_invented", "households", None),
}


@dataclass
class Report:
    """A scored run: totals, every metric with its interval, per-field accuracy, and the case scores."""

    extractor: str
    split: str
    households: int
    cases: int
    totals: dict[str, int]
    metrics: dict[str, dict[str, float | None]]
    fields: dict[str, dict[str, Any]]
    statuses: dict[str, int]
    settings: dict[str, Any] = field(default_factory=dict)
    case_scores: list[CaseScore] = field(default_factory=list, repr=False)

    def to_dict(self, *, cases: bool = False) -> dict[str, Any]:
        out = {
            "extractor": self.extractor,
            "split": self.split,
            "households": self.households,
            "cases": self.cases,
            "settings": self.settings,
            "totals": self.totals,
            "statuses": self.statuses,
            "metrics": self.metrics,
            "fields": self.fields,
        }
        if cases:
            out["case_scores"] = [
                {
                    k: getattr(s, k)
                    for k in (
                        "status",
                        "detail",
                        "stated",
                        "filled",
                        "wrong",
                        "missed",
                        "invented",
                        "missing_expected",
                        "missing_output",
                    )
                }
                for s in self.case_scores
            ]
        return out

    def to_text(self, *, fields: int = 25) -> str:
        lines = [
            (
                f"Extractor {self.extractor!r} on {self.cases} descriptions of {self.households} {self.split} households "
                f"(household-bootstrap 95% intervals, {self.settings.get('bootstrap', 0)} resamples)"
            ),
            "",
        ]
        labels = {
            "parse_rate": "outputs that parse",
            "valid_rate": "outputs that parse and validate",
            "accuracy": "accuracy on stated facts",
            "invented_rate": "invented rate (filled but not stated)",
            "invented_per_household": "invented fields per household",
            "households_with_invented": "households with any invented field",
            "missed_rate": "missed rate (stated, left empty)",
            "wrong_rate": "wrong-value rate",
            "missing_precision": "missing-required precision",
            "missing_recall": "missing-required recall",
            "whole_form_rate": "whole form right",
        }
        for name, label in labels.items():
            m = self.metrics[name]
            lines.append(f"  {label:<40} {_fmt(m['value'])}  [{_fmt(m['low'])}, {_fmt(m['high'])}]")
        t = self.totals
        lines += [
            "",
            (
                f"  stated {t['stated']}, filled {t['filled']}: correct {t['correct']}, wrong {t['wrong']}, missed "
                f"{t['missed']}, invented {t['invented']}; output statuses {self.statuses}"
            ),
            "",
            f"  Per field (the {fields} most stated; accuracy [interval], stated, invented):",
        ]
        ranked = sorted(self.fields.items(), key=lambda kv: (-kv[1]["stated"], kv[0]))
        for name, f in ranked[:fields]:
            lines.append(
                f"    {name:<52} {_fmt(f['accuracy'])} [{_fmt(f['low'])}, {_fmt(f['high'])}]  "
                f"{f['stated']:>5}  {f['invented']:>5}"
            )
        worst = sorted(
            (kv for kv in self.fields.items() if kv[1]["stated"] >= 10),
            key=lambda kv: (kv[1]["accuracy"] if kv[1]["accuracy"] is not None else 1.0, kv[0]),
        )[:10]
        if worst:
            lines += ["", "  Lowest accuracy (fields stated at least 10 times):"]
            for name, f in worst:
                lines.append(f"    {name:<52} {_fmt(f['accuracy'])}  stated {f['stated']}")
        inventions = sorted(
            ((k, v["invented"]) for k, v in self.fields.items() if v["invented"]), key=lambda kv: (-kv[1], kv[0])
        )[:10]
        if inventions:
            lines += ["", "  Most invented fields:"] + [f"    {k:<52} {n}" for k, n in inventions]
        return "\n".join(lines) + "\n"


def _fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:.3f}"


def _household_totals(scores: Sequence[CaseScore]) -> dict[str, int]:
    t = dict.fromkeys(_TOTALS, 0)
    for s in scores:
        t["cases"] += 1
        t["parsed"] += s.status != "unparseable"
        t["valid"] += s.status == "ok"
        t["stated"] += s.stated
        t["filled"] += s.filled
        t["correct"] += len(s.correct)
        t["wrong"] += len(s.wrong)
        t["missed"] += len(s.missed)
        t["invented"] += len(s.invented)
        t["any_invented"] += bool(s.invented)
        out, exp = set(s.missing_output), set(s.missing_expected)
        t["missing_tp"] += len(out & exp)
        t["missing_out"] += len(out)
        t["missing_exp"] += len(exp)
        t["whole"] += s.whole_right
    return t


def _ratio(num: float, den: float, empty: float | None) -> float | None:
    return num / den if den else empty


def _bootstrap_weights(households: int, resamples: int, seed: int):
    import numpy as np

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, households, size=(resamples, households))
    weights = np.zeros((resamples, households))
    for b in range(resamples):
        weights[b] = np.bincount(picks[b], minlength=households)
    return weights


def summarize(
    extractor: str,
    split: str,
    groups: Sequence[Sequence[CaseScore]],
    *,
    bootstrap: int = 1000,
    seed: int = 0,
    settings: Mapping[str, Any] | None = None,
) -> Report:
    """A :class:`Report` from case scores grouped by household (each group one household's descriptions)."""
    import numpy as np

    groups = [list(g) for g in groups if g]
    households = len(groups)
    per = [_household_totals(g) for g in groups]
    for t in per:
        t["households"] = 1
        t["any_invented"] = int(t["any_invented"] > 0)
    keys = list(_TOTALS) + ["households"]
    matrix = np.array([[t[k] for k in keys] for t in per], dtype=float).reshape(households, len(keys))
    totals = {k: int(matrix[:, n].sum()) for n, k in enumerate(keys)}
    weights = _bootstrap_weights(households, bootstrap, seed) if bootstrap and households else None
    sums = weights @ matrix if weights is not None else None
    metrics = {}
    for name, (num, den, empty) in _RATIOS.items():
        value = _ratio(totals[num], totals[den], empty)
        low = high = None
        if sums is not None and value is not None:
            i, j = keys.index(num), keys.index(den)
            samples = [_ratio(a, b, empty) for a, b in zip(sums[:, i], sums[:, j], strict=True)]
            samples = np.array([v for v in samples if v is not None])
            if samples.size:
                low, high = (float(x) for x in np.percentile(samples, [2.5, 97.5]))
        metrics[name] = {"value": value, "low": low, "high": high}
    fields = _field_table(groups, weights)
    statuses: dict[str, int] = {}
    for g in groups:
        for s in g:
            statuses[s.status] = statuses.get(s.status, 0) + 1
    scores = [s for g in groups for s in g]
    run_settings = dict(settings or {})
    run_settings.setdefault("bootstrap", bootstrap)
    run_settings.setdefault("bootstrap_seed", seed)
    return Report(
        extractor,
        split,
        households,
        len(scores),
        {k: totals[k] for k in _TOTALS},
        metrics,
        fields,
        statuses,
        run_settings,
        scores,
    )


def _field_table(groups: Sequence[Sequence[CaseScore]], weights) -> dict[str, dict[str, Any]]:
    import numpy as np

    names: dict[str, int] = {}
    rows = []
    for g in groups:
        counts: dict[tuple[str, str], int] = {}
        for s in g:
            for kind, paths in (
                ("stated", s.correct + s.wrong + s.missed),
                ("correct", s.correct),
                ("invented", s.invented),
            ):
                for path in paths:
                    name = generic_path(path)
                    names.setdefault(name, len(names))
                    counts[(name, kind)] = counts.get((name, kind), 0) + 1
        rows.append(counts)
    ordered = sorted(names)
    out: dict[str, dict[str, Any]] = {}
    if not ordered:
        return out
    stated = np.array([[row.get((n, "stated"), 0) for n in ordered] for row in rows], dtype=float)
    correct = np.array([[row.get((n, "correct"), 0) for n in ordered] for row in rows], dtype=float)
    invented = np.array([[row.get((n, "invented"), 0) for n in ordered] for row in rows], dtype=float)
    boot_stated = weights @ stated if weights is not None else None
    boot_correct = weights @ correct if weights is not None else None
    for j, name in enumerate(ordered):
        n_stated = int(stated[:, j].sum())
        acc = float(correct[:, j].sum() / n_stated) if n_stated else None
        low = high = None
        if boot_stated is not None and n_stated:
            mask = boot_stated[:, j] > 0
            samples = boot_correct[mask, j] / boot_stated[mask, j]
            if samples.size:
                low, high = (float(x) for x in np.percentile(samples, [2.5, 97.5]))
        out[name] = {
            "stated": n_stated,
            "correct": int(correct[:, j].sum()),
            "invented": int(invented[:, j].sum()),
            "accuracy": acc,
            "low": low,
            "high": high,
        }
    return out


def run_extractor(extractor: Extractor, text: str) -> Any:
    """``extractor(text)``; an exception becomes an unparseable output (its type and message)."""
    try:
        return extractor(text)
    except Exception as error:  # noqa: BLE001 - any failure of the extractor is a failed output
        return f"<extractor raised {type(error).__name__}: {error}>"


def score_extractor(
    extractor: Extractor,
    cases: Sequence[Case],
    *,
    name: str = "extractor",
    bootstrap: int = 1000,
    bootstrap_seed: int = 0,
    settings: Mapping[str, Any] | None = None,
) -> Report:
    """Run ``extractor`` on every case and score it (households are the bootstrap unit)."""
    by_household: dict[int, list[CaseScore]] = {}
    split = cases[0].split if cases else ""
    for case in cases:
        output = run_extractor(extractor, case.text)
        score = score_case(case.description.expected, output, case.description.missing)
        by_household.setdefault(case.household_seed, []).append(score)
    groups = list(by_household.values())
    return summarize(name, split, groups, bootstrap=bootstrap, seed=bootstrap_seed, settings=settings)
