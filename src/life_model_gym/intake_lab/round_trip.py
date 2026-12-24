# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""How faithfully the intake form carries a generated household.

* **Round trip**: ``form_to_spec(spec_to_form(spec))`` against the spec, compared as canonical JSON (keys sorted,
  every value with its type), with ``meta``'s provenance (name, description, seed) passed through. The rebuilt
  spec is validated with ``life_model``.
* **Projection**: for a household that does not round-trip exactly, and for the form a complete description
  states (values as written, summaries instead of statement detail, defaults for what it leaves unsaid), one
  deterministic run of each spec (``life_model.api.run`` with ``seed=0``, the spec's own economy, every adult living
  to 90, start-year money) and the difference in three headline outputs: net worth ten years in, lifetime taxes and
  shortfall years.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from life_model_gym.intake.form import form_to_spec, spec_to_form

from .describe import describe, description_seed

#: The splits the round trip is measured on (it checks the builder, not a model, so ``train`` is included).
ROUND_TRIP_SPLITS = ("train", "validation", "test", "heldout_combo", "heldout_economy")


def canonical_json(spec: Any) -> str:
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def differences(a: Any, b: Any, path: str = "") -> list[str]:
    """Where two JSON values differ (type-strict: ``5`` and ``5.0`` differ)."""
    if type(a) is not type(b):
        return [f"{path or '/'}: {a!r} != {b!r}"]
    if isinstance(a, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in a:
                out.append(f"{path}.{key}: missing")
            elif key not in b:
                out.append(f"{path}.{key}: extra")
            else:
                out += differences(a[key], b[key], f"{path}.{key}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: {len(a)} items != {len(b)}"]
        return [line for n, (x, y) in enumerate(zip(a, b, strict=True)) for line in differences(x, y, f"{path}[{n}]")]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def provenance(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The ``meta`` fields a person never states, passed to ``form_to_spec`` for an exact comparison."""
    meta = spec["meta"]
    return {k: meta[k] for k in ("name", "description", "seed") if k in meta}


#: The year of the run whose net worth is compared, counted from the start (the run's last year when shorter).
NET_WORTH_YEARS = 10
#: Every adult lives to this age in a projection (a year past their age when older), in both specs compared, so a
#: difference comes from the household's facts and not from another draw of who dies when.
FIXED_DEATH_AGE = 90


def projection(spec: Mapping[str, Any], *, seed: int = 0) -> dict[str, float]:
    """Headline outputs of one deterministic run, in start-year money: net worth ten years in, taxes over the whole
    run, and the number of shortfall years. Every adult lives to :data:`FIXED_DEATH_AGE` (mortality is a modelling
    convention, not a fact the form carries; with stochastic mortality a changed default sex or a changed number of
    random draws would move deaths and swamp the comparison). Net worth at the end of the run is no headline: the
    estate has passed on by then."""
    from life_model import api

    spec = json.loads(json.dumps(spec))
    for person in spec["people"]:
        person["mortality"] = "fixed_age"
        person["death_age"] = max(FIXED_DEATH_AGE, person["age"] + 1)
    result = api.run(spec, seed=seed, checks="off", real_terms=True)
    frame = result.model_frame
    year = spec["meta"]["start_year"] + NET_WORTH_YEARS
    rows = frame[frame["Year"] == year]
    row = rows.iloc[0] if len(rows) else frame.iloc[-1]
    return {
        "net_worth_10y": float(row["Net Worth"]),
        "lifetime_taxes": float(frame["Taxes"].sum()),
        "shortfall_years": float(len(api.shortfall_years(result))),
    }


def projection_gap(original: Mapping[str, float], rebuilt: Mapping[str, float]) -> dict[str, float]:
    """Per output, rebuilt minus original, and for the money outputs the gap relative to the original (divided by
    the larger of the original's size and 1,000, so a near-zero original does not inflate it)."""
    gap: dict[str, float] = {}
    for key, value in original.items():
        gap[key] = rebuilt[key] - value
        if key != "shortfall_years":
            gap[f"{key}_relative"] = (rebuilt[key] - value) / max(abs(value), 1000.0)
    return gap


@dataclass
class RoundTripReport:
    households: int = 0
    exact: int = 0
    by_split: dict[str, dict[str, int]] = field(default_factory=dict)
    validation_errors: int = 0
    validation_warnings: int = 0
    unsupported: list[str] = field(default_factory=list)
    inexact: list[dict[str, Any]] = field(default_factory=list)
    described: list[dict[str, Any]] = field(default_factory=list)
    everything: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "households": self.households,
            "exact": self.exact,
            "by_split": self.by_split,
            "validation_errors": self.validation_errors,
            "validation_warnings": self.validation_warnings,
            "unsupported": self.unsupported,
            "inexact": self.inexact,
            "described": self.described,
            "everything": self.everything,
            "described_summary": self.described_summary(self.described),
            "everything_summary": self.described_summary(self.everything),
        }

    @staticmethod
    def described_summary(described: list[dict[str, Any]]) -> dict[str, Any]:
        rows = [row for row in described if "gap" in row]
        if not rows:
            return {}
        out: dict[str, Any] = {
            "households": len(rows),
            "with_missing": sum(1 for r in described if r.get("missing")),
            "assumptions_median": sorted(r["assumptions"] for r in rows)[len(rows) // 2],
        }
        for key in ("net_worth_10y_relative", "lifetime_taxes_relative", "shortfall_years"):
            values = sorted(abs(r["gap"][key]) for r in rows)
            out[key] = {
                "median_abs": values[len(values) // 2],
                "p90_abs": values[min(len(values) - 1, int(0.9 * len(values)))],
                "max_abs": values[-1],
            }
        out["shortfall_status_changed"] = sum(
            1 for r in rows if (r["original"]["shortfall_years"] > 0) != (r["rebuilt"]["shortfall_years"] > 0)
        )
        return out

    def to_text(self) -> str:
        lines = [f"Round trip: {self.exact} of {self.households} households rebuilt exactly"]
        for split, counts in self.by_split.items():
            lines.append(f"  {split:<16} {counts['exact']} / {counts['households']}")
        lines.append(f"Rebuilt specs: {self.validation_errors} validation errors, {self.validation_warnings} warnings")
        if self.unsupported:
            lines.append(f"Not carried by the form: {len(self.unsupported)} ({'; '.join(self.unsupported[:5])})")
        for row in self.inexact[:10]:
            lines.append(f"  inexact {row['split']} {row['seed']}: {row['differences'][:3]} gap {row.get('gap')}")
        for label, rows in (
            ("typical complete descriptions (minor details sometimes left unsaid)", self.described),
            ("descriptions stating every fact the renderer can", self.everything),
        ):
            summary = self.described_summary(rows)
            if not summary:
                continue
            lines.append(
                f"The form as written in {label}, {summary['households']} households, against the generated "
                "spec (one deterministic run each):"
            )
            for key in ("net_worth_10y_relative", "lifetime_taxes_relative", "shortfall_years"):
                s = summary[key]
                lines.append(
                    f"  |{key}|: median {s['median_abs']:.4f}, 90th percentile {s['p90_abs']:.4f}, "
                    f"max {s['max_abs']:.4f}"
                )
            lines.append(
                f"  shortfall in one run but not the other: {summary['shortfall_status_changed']}; median "
                f"assumptions listed {summary['assumptions_median']}; with a required field unsaid: "
                f"{summary['with_missing']}"
            )
        return "\n".join(lines) + "\n"


def measure(
    seeds_by_split: Mapping[str, Iterable[int]],
    *,
    validate: bool = True,
    described: bool = False,
    run_seed: int = 0,
) -> RoundTripReport:
    """Round-trip every household (and, with ``described``, project the form of a complete description of it)."""
    from life_model import api

    from life_model_gym.intake.form import UnsupportedSpec

    from ..households.splits import draw_household

    report = RoundTripReport()
    for split, seeds in seeds_by_split.items():
        counts = report.by_split.setdefault(split, {"households": 0, "exact": 0})
        for seed in seeds:
            spec = draw_household(split, seed).spec
            report.households += 1
            counts["households"] += 1
            try:
                form = spec_to_form(spec)
            except UnsupportedSpec as error:
                report.unsupported.append(f"{split} {seed}: {error}")
                continue
            rebuilt = form_to_spec(form, meta=provenance(spec)).spec
            if rebuilt is not None and canonical_json(rebuilt) == canonical_json(spec):
                report.exact += 1
                counts["exact"] += 1
            else:
                row: dict[str, Any] = {
                    "split": split,
                    "seed": seed,
                    "differences": differences(rebuilt, spec) if rebuilt else ["no spec"],
                }
                if rebuilt is not None:
                    row["gap"] = projection_gap(projection(spec, seed=run_seed), projection(rebuilt, seed=run_seed))
                report.inexact.append(row)
            if validate and rebuilt is not None:
                findings = api.validate(rebuilt)
                report.validation_errors += sum(1 for f in findings if f.level == "error")
                report.validation_warnings += sum(1 for f in findings if f.level == "warning")
            if described:
                original = projection(spec, seed=run_seed)
                for everything, rows in ((False, report.described), (True, report.everything)):
                    text = describe(form, description_seed(seed), omit_rate=0.0, everything=everything)
                    result = form_to_spec(text.expected, meta=provenance(spec))
                    row = {
                        "split": split,
                        "seed": seed,
                        "missing": [m.field for m in result.missing],
                        "assumptions": len(result.assumptions),
                    }
                    if result.spec is not None:
                        stated = projection(result.spec, seed=run_seed)
                        row.update(original=original, rebuilt=stated, gap=projection_gap(original, stated))
                    rows.append(row)
    return report
