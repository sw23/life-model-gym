# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Which defaults matter: blank one defaultable field of a household's complete form and project the result.

For every generated household and every entry of :data:`ABLATIONS` (one field, or a few that only make sense
together) whose field the household's form holds, the field is blanked so ``form_to_spec`` uses its default, and
the rebuilt spec is projected against the generated one as :func:`life_model_gym.intake_lab.round_trip.projection` does
(every adult living to 90, net worth ten years in, lifetime taxes, shortfall years). A field whose default moves the
projection enough is one the intake must ask for (``form.ASKED``).

Only defaults of a thing that is stated are measured (a home's upkeep, a 401(k)'s match), and the two lists the
form can state as empty (children, debts). A whole account, policy or plan that a description does not mention is
an omitted fact, not a default, and is not measured. The economy block is measured but is the projection's
assumption, not a fact about the household (see ``form.ASKED``).

``python -m life_model_gym.intake_lab ablate --households 60`` (households per split) prints the table.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from life_model_gym.intake.form import IntakeForm, generic_path, spec_to_form

from .round_trip import ROUND_TRIP_SPLITS, projection, projection_gap, provenance

Condition = Callable[[IntakeForm, str], bool]


def _adult(form: IntakeForm, path: str):
    match = re.match(r"adults\[(\d+)\]", path)
    return form.adults[int(match.group(1))] if match else None


def _work_in(*works: str) -> Condition:
    return lambda form, path: _adult(form, path) is not None and _adult(form, path).work in works


def _stops_before_medicare(form: IntakeForm, path: str) -> bool:
    a = _adult(form, path)
    stop = a.early_retirement_age if a.early_retirement_age is not None else a.retirement_age
    return a.age < 65 and stop is not None and stop < 65


def _starts_later(form: IntakeForm, path: str) -> bool:
    plan = _adult(form, path).marketplace_plan
    return plan is not None and not plan.covered_now


def _pension_in_pay(form: IntakeForm, path: str) -> bool:
    pension = _adult(form, path).pension
    return pension is not None and pension.benefit_annual is not None


@dataclass(frozen=True)
class Ablation:
    """Fields blanked together (generic paths, ``adults[].k401.match``), and when they count (a condition on the
    form and the field's path)."""

    name: str
    patterns: tuple[str, ...]
    condition: Condition | None = None


def _a(name: str, *patterns: str, condition: Condition | None = None) -> Ablation:
    return Ablation(name, tuple(patterns) or (re.escape(name),), condition)


A = r"adults\[\]"
#: The defaults measured.
ABLATIONS: tuple[Ablation, ...] = (
    _a("adults[].birth_month"),
    _a("adults[].sex"),
    _a("adults[].retirement_age (not working, retired)", rf"{A}\.retirement_age",
       condition=_work_in("not_working", "retired")),
    _a("adults[].bonus_pct (no bonus)", rf"{A}\.bonus_pct", rf"{A}\.bonus_range_pct"),
    _a("adults[].bonus_range_pct", rf"{A}\.bonus_range_pct"),
    _a("adults[].stock.refresher_annual", rf"{A}\.stock\.refresher_annual"),
    _a("adults[].stock.vesting_years", rf"{A}\.stock\.vesting_years"),
    _a("adults[].stock.espp_contribution_pct", rf"{A}\.stock\.espp_contribution_pct"),
    _a("adults[].health_premium_monthly", rf"{A}\.health_premium_monthly"),
    _a("adults[].employer_hsa_annual", rf"{A}\.employer_hsa_annual"),
    _a("adults[].k401.roth_balance", rf"{A}\.k401\.roth_balance"),
    _a("adults[].k401.pretax_contrib_pct", rf"{A}\.k401\.pretax_contrib_pct"),
    _a("adults[].k401.roth_contrib_pct", rf"{A}\.k401\.roth_contrib_pct"),
    _a("adults[].k401.match", rf"{A}\.k401\.match"),
    _a("adults[].roth_ira contributions", rf"{A}\.roth_ira\.max_out", rf"{A}\.roth_ira\.contribution_annual"),
    _a("adults[].hsa.coverage", rf"{A}\.hsa\.coverage"),
    _a("adults[].hsa.contribution_annual", rf"{A}\.hsa\.contribution_annual"),
    _a("adults[].pension.vesting_years", rf"{A}\.pension\.vesting_years"),
    _a("adults[].pension.years_of_service (in pay)", rf"{A}\.pension\.years_of_service", condition=_pension_in_pay),
    _a("adults[].pension.final_salary_annual", rf"{A}\.pension\.final_salary_annual"),
    _a("adults[].pension.start_age", rf"{A}\.pension\.start_age"),
    _a("adults[].pension.cola_pct", rf"{A}\.pension\.cola_pct"),
    _a("adults[].pension.survivor_pct", rf"{A}\.pension\.survivor_pct"),
    _a("adults[].social_security.claim_age", rf"{A}\.social_security\.claim_age"),
    _a("adults[].social_security.career_start_age (employee)", rf"{A}\.social_security\.career_start_age",
       condition=_work_in("employee")),
    _a("adults[].social_security.earnings_record (career summary used)", rf"{A}\.social_security\.earnings_record",
       condition=_work_in("retired", "self_employed", "not_working")),
    _a("adults[].social_security record and summary (self-employed)", rf"{A}\.social_security\.earnings_record",
       rf"{A}\.social_security\.(final_pay_annual|career_start_age|career_end_age)",
       condition=_work_in("self_employed")),
    _a("adults[].social_security.spousal_benefit", rf"{A}\.social_security\.spousal_benefit"),
    _a("adults[].life_insurance.term_years", rf"{A}\.life_insurance\.term_years"),
    _a("adults[].life_insurance.issue_year", rf"{A}\.life_insurance\.issue_year"),
    _a("adults[].life_insurance whole-life values", rf"{A}\.life_insurance\.(cash_value|cash_value_growth_pct|"
       r"loan_interest_pct)"),
    _a("adults[].disability_insurance.benefit_pct", rf"{A}\.disability_insurance\.benefit_pct"),
    _a("adults[].disability_insurance.benefit_max_monthly", rf"{A}\.disability_insurance\.benefit_max_monthly"),
    _a("adults[].disability_insurance.coverage_amount", rf"{A}\.disability_insurance\.coverage_amount"),
    _a("adults[].disability_insurance.elimination_months", rf"{A}\.disability_insurance\.elimination_months"),
    _a("adults[].disability_insurance.coverage_end_age", rf"{A}\.disability_insurance\.coverage_end_age"),
    _a("adults[].ltc_insurance.elimination_months", rf"{A}\.ltc_insurance\.elimination_months"),
    _a("adults[].ltc_insurance.benefit_growth_pct", rf"{A}\.ltc_insurance\.benefit_growth_pct"),
    _a("adults[].marketplace_plan (default plan)", rf"{A}\.marketplace_plan", condition=_stops_before_medicare),
    _a("adults[].marketplace_plan.premium_annual", rf"{A}\.marketplace_plan\.premium_annual"),
    _a("adults[].marketplace_plan.deductible", rf"{A}\.marketplace_plan\.deductible"),
    _a("adults[].marketplace_plan.oop_max_annual", rf"{A}\.marketplace_plan\.oop_max_annual"),
    _a("adults[].marketplace_plan.benchmark_monthly", rf"{A}\.marketplace_plan\.benchmark_monthly"),
    _a("adults[].marketplace_plan.start_age", rf"{A}\.marketplace_plan\.start_age", condition=_starts_later),
    _a("adults[].job_end.month", rf"{A}\.job_end\.month"),
    _a("adults[].job_end.reason", rf"{A}\.job_end\.reason"),
    _a("adults[].job_end.severance", rf"{A}\.job_end\.severance"),
    _a("adults[].next_job.month", rf"{A}\.next_job\.month"),
    _a("children (none)", r"children"),
    _a("children[].birth_month", r"children\[\]\.birth_month"),
    _a("children[].annual_cost", r"children\[\]\.annual_cost"),
    _a("children[].college_annual", r"children\[\]\.college_annual"),
    _a("children[].care_annual", r"children\[\]\.care_annual"),
    _a("housing.purchase_price"),
    _a("housing.down_payment"),
    _a("housing.property_tax_pct"),
    _a("housing.insurance_pct"),
    _a("housing.maintenance_annual"),
    _a("housing.hoa_monthly"),
    _a("housing.mortgage.term_years", r"housing\.mortgage\.term_years"),
    _a("housing.mortgage by balance and months left", r"housing\.mortgage\.(original_amount|term_years|origination)"),
    _a("debts (none)", r"debts"),
    _a("debts[credit_card].credit_limit", r"debts\[credit_card\]\.credit_limit"),
    _a("debts[credit_card].payment_monthly", r"debts\[credit_card\]\.payment_monthly"),
    _a("debts[student_loan].loan_type", r"debts\[student_loan\]\.loan_type"),
    _a("debts loan term", r"debts\[(car_loan|student_loan)\]\.(term_years|term_months)"),
    _a("debts loans by balance and months left", r"debts\[(car_loan|student_loan)\]\.(original_amount|term_years|"
       r"term_months|origination)"),
    _a("cash.checking_interest_pct"),
    _a("cash.savings_balance"),
    _a("cash.savings_interest_pct"),
    _a("cash.keep_in_checking"),
    _a("brokerage.cost_basis", r"brokerage\.cost_basis", r"brokerage\.lots"),
    _a("brokerage lots (value and basis used)", r"brokerage\.lots"),
    _a("brokerage.dividend_yield_pct"),
    _a("bonds[cd].penalty_months", r"bonds\[cd\]\.penalty_months"),
    _a("bonds[i_bond].purchased", r"bonds\[i_bond\]\.purchased"),
    _a("bonds[bond_fund].cost_basis", r"bonds\[bond_fund\]\.cost_basis"),
    _a("allocation (engine default)", r"allocation"),
    _a("allocation bond and cash split", r"allocation\.(bond_pct|cash_pct)"),
    _a("economy (engine's packaged economy)", r"economy"),
    _a("spending.survivor_keeps_pct"),
    _a("spending retirement change (ratio and per-earner steps)", r"spending\.retirement_ratio_pct",
       rf"{A}\.retirement_spending_change_pct"),
    _a("adults[].retirement_spending_change_pct (household ratio used)", rf"{A}\.retirement_spending_change_pct"),
    _a("spending.later_steps", r"spending\.later_steps"),
    _a("plans.home_purchase.down_payment"),
    _a("plans.home_purchase.term_years"),
    _a("plans.home_purchase.property_tax_pct"),
    _a("plans.home_purchase.insurance_pct"),
    _a("plans.home_purchase.maintenance_annual"),
    _a("plans.home_purchase.hoa_monthly"),
)  # fmt: skip


def _walk(obj: Any, path: str) -> Iterator[tuple[Any, str, Any, str]]:
    """Every field of a form in place: ``(parent, name, value, path)``, lists by key or position."""
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        here = f"{path}.{f.name}" if path else f.name
        yield obj, f.name, value, here
        kind = f.metadata["kind"]
        if kind == "object" and value is not None:
            yield from _walk(value, here)
        elif kind == "list" and value is not None:
            key = f.metadata["key"]
            for n, item in enumerate(value):
                label = getattr(item, key) if key else n
                yield from _walk(item, f"{here}[{label}]")


def blank(form: IntakeForm, ablation: Ablation) -> tuple[IntakeForm, bool]:
    """A copy of ``form`` with the ablation's fields blanked, and whether any of them was stated."""
    out = copy.deepcopy(form)
    present = False
    for parent, name, value, path in list(_walk(out, "")):
        if value is None:
            continue
        generic = generic_path(path)
        if not any(re.fullmatch(p, generic) for p in ablation.patterns):
            continue
        if ablation.condition is not None and not ablation.condition(out, path):
            continue
        setattr(parent, name, None)
        present = True
    return out, present


def ablate_household(task: tuple[str, int]) -> list[dict[str, Any]]:
    """The rows of one household: one per ablation whose field it states."""
    from life_model_gym.intake.form import form_to_spec

    from ..households.splits import draw_household

    split, seed = task
    spec = draw_household(split, seed).spec
    form = spec_to_form(spec)
    original = projection(spec)
    rows = []
    for ablation in ABLATIONS:
        blanked, present = blank(form, ablation)
        if not present:
            continue
        result = form_to_spec(blanked, meta=provenance(spec))
        row: dict[str, Any] = {"ablation": ablation.name, "split": split, "seed": seed}
        if result.spec is None:
            row["missing"] = [m.field for m in result.missing]
        else:
            rebuilt = projection(result.spec)
            row.update(original=original, rebuilt=rebuilt, gap=projection_gap(original, rebuilt))
        rows.append(row)
    return rows


def run(seeds_by_split: Mapping[str, Iterable[int]], *, workers: int = 1) -> list[dict[str, Any]]:
    """Every household's rows, in household order (the same for any number of workers)."""
    tasks = [(split, int(seed)) for split, seeds in seeds_by_split.items() for seed in seeds]
    if workers <= 1:
        return [row for task in tasks for row in ablate_household(task)]
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return [row for rows in pool.map(ablate_household, tasks, chunksize=4) for row in rows]


def _quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else 0.0


def table(rows: Iterable[dict[str, Any]], households: int) -> list[dict[str, Any]]:
    """Per ablation: households stating the field, the gaps' median and 90th percentile, the largest change in
    shortfall years and the households whose shortfall status changes."""
    by: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by.setdefault(row["ablation"], []).append(row)
    out = []
    for ablation in ABLATIONS:
        group = by.get(ablation.name, [])
        measured = [r for r in group if "gap" in r]
        nw = [abs(r["gap"]["net_worth_10y_relative"]) for r in measured]
        tax = [abs(r["gap"]["lifetime_taxes_relative"]) for r in measured]
        out.append(
            {
                "ablation": ablation.name,
                "present": len(group),
                "present_share": len(group) / households if households else 0.0,
                "asked_already": len(group) - len(measured),
                "net_worth_median": _quantile(nw, 0.5),
                "net_worth_p90": _quantile(nw, 0.9),
                "taxes_median": _quantile(tax, 0.5),
                "taxes_p90": _quantile(tax, 0.9),
                "shortfall_years_max": max((abs(r["gap"]["shortfall_years"]) for r in measured), default=0.0),
                "status_changes": sum(
                    1
                    for r in measured
                    if (r["original"]["shortfall_years"] > 0) != (r["rebuilt"]["shortfall_years"] > 0)
                ),
            }
        )
    return out


#: The rule a default is asked for by: it changes whether any household runs short, or its median gap in net worth
#: ten years in or in lifetime taxes exceeds this share.
PROMOTE_MEDIAN_GAP = 0.02


def promoted(rows: Iterable[dict[str, Any]]) -> list[str]:
    """The ablations the rule promotes (:data:`PROMOTE_MEDIAN_GAP`, or any change of shortfall status)."""
    return [
        r["ablation"]
        for r in rows
        if r["present"]
        and (
            r["status_changes"] > 0
            or r["net_worth_median"] > PROMOTE_MEDIAN_GAP
            or r["taxes_median"] > PROMOTE_MEDIAN_GAP
        )
    ]


def table_text(rows: list[dict[str, Any]]) -> str:
    header = (
        f"{'default blanked':<66} {'present':>8} {'nw med':>7} {'nw p90':>7} {'tax med':>7} {'tax p90':>7} "
        f"{'short max':>9} {'status':>6} {'asked':>5}"
    )
    lines = [header]
    for r in rows:
        if not r["present"]:
            continue
        lines.append(
            f"{r['ablation']:<66} {r['present']:>4} {r['present_share']:>3.0%} {r['net_worth_median']:>7.2%} "
            f"{r['net_worth_p90']:>7.2%} {r['taxes_median']:>7.2%} {r['taxes_p90']:>7.2%} "
            f"{r['shortfall_years_max']:>9.0f} {r['status_changes']:>6} {r['asked_already']:>5}"
        )
    lines.append("")
    lines.append(
        f"Promoted (status change, or a median gap over {PROMOTE_MEDIAN_GAP:.0%}): " + ", ".join(promoted(rows))
    )
    return "\n".join(lines) + "\n"


def default_seeds(per_split: int, root_seed: int = 0) -> dict[str, list[int]]:
    from ..households.splits import split_household_seeds

    return {split: split_household_seeds(split, root_seed, per_split) for split in ROUND_TRIP_SPLITS}
