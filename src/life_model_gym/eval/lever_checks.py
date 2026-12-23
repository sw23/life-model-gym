# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Comparisons of two trials on the engine's own monthly records: where their ledgers part, and which record fields
differ. Used by the tests and the measurement to check that an edit acts from its month and not before."""

from typing import Any

__all__ = ["first_divergence", "ledger_rows", "record_diff", "shorter"]


def record_diff(a: Any, b: Any) -> list[str]:
    """The names of the :class:`~life_model_gym.reward.trials.TrialRecord` fields in which ``a`` and ``b`` differ."""
    return [name for name in a.__dataclass_fields__ if getattr(a, name) != getattr(b, name)]


def ledger_rows(model: Any) -> list[tuple]:
    """Every ledger entry of ``model`` as a comparable tuple: ``(year, month, stage, kind, amount, from, to, source,
    sink, cause)``, the amount rounded to cents. Account labels carry agent numbers, which two trials of one spec
    share."""
    return [
        (
            e.year,
            e.month,
            e.stage,
            e.kind,
            round(float(e.amount), 2),
            e.from_account,
            e.to_account,
            e.source,
            e.sink,
            e.cause,
        )
        for e in model.ledger.between(0)
    ]


#: Stages in the order a month runs them (``None``: outside a stage, last).
_STAGE_ORDER = {"on_year_start": 0, "pre_step": 1, "events": 2, "step": 3, "post_step": 4, "on_year_end": 5}


def first_divergence(a: Any, b: Any) -> "tuple[int, int, str | None] | None":
    """``(year, month, stage)`` of the first ledger entry in which two models differ (None when their ledgers are
    the same). Entries are compared position by position; at the first position that differs, the earlier of the two
    entries (by month, then by stage) is reported."""
    rows_a, rows_b = ledger_rows(a), ledger_rows(b)
    for row_a, row_b in zip(rows_a, rows_b):
        if row_a != row_b:
            first = min(
                (row_a[0], row_a[1], _STAGE_ORDER.get(row_a[2], 9)), (row_b[0], row_b[1], _STAGE_ORDER.get(row_b[2], 9))
            )
            stage = row_a[2] if (row_a[0], row_a[1], _STAGE_ORDER.get(row_a[2], 9)) == first else row_b[2]
            return (int(first[0]), int(first[1]), stage)
    if len(rows_a) != len(rows_b):
        longer = rows_a if len(rows_a) > len(rows_b) else rows_b
        row = longer[min(len(rows_a), len(rows_b))]
        return (int(row[0]), int(row[1]), row[2])
    return None


def shorter(spec: Any, years: int) -> dict:
    """The household's spec data with the run cut to ``years`` simulated years (for fast tests)."""
    from life_model.api import merge_patch

    from life_model_gym.actions.steps import spec_data, start_year

    data = spec_data(spec)
    return merge_patch(data, {"meta": {"end_year": start_year(data) + int(years) - 1}})
