# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The intake form: the facts a person states about their household, and the household spec built from them.

:class:`IntakeForm` is a tree of dataclasses in which **every field is optional** (``None`` is "not stated").
It covers every fact a generated household (:mod:`life_model_gym.households.build`) puts in its spec: the adults (age,
birth month, sex, work and pay, bonus, stock pay, payroll premiums, retirement plans, every account kind, a
pension, Social Security, insurance, upcoming job changes), the children, the home and mortgage, other debts,
cash, a brokerage account, fixed-income holdings, the asset allocation, living spending and how it changes,
planned purchases and costs, and assumed economy rates. It serialises to plain JSON (:func:`form_to_dict`,
:func:`form_from_dict`).

Two kinds of field sit side by side:

* **what a person says** ("we owe about 180,000 on the mortgage, 22 years left at 6.1%"): balances, rates, ages,
  amounts a month or a year;
* **statement detail** (``metadata["detail"]``): what only a statement or a contract carries (an earnings
  record by year, tax lots, each earner's share of the retirement spending change). Where both are given the
  detail wins, so a form read from a spec rebuilds that spec exactly.

:func:`form_to_spec` returns an :class:`IntakeResult`: the spec, the required fields that are missing (each with
the question to ask; then there is no spec) and the **assumptions** made for optional fields that were not
stated, each named with the value used. Nothing is filled in silently: a field is stated, required and asked
for, or defaulted and listed. An optional field whose default can change the advice (:data:`ASKED`, chosen by
measurement in :mod:`life_model_gym.intake_lab.ablation`) is asked for whenever the thing it describes is stated; 0 or
``[]`` answers "none". What is not a fact about the household (identifiers and placeholder labels, the
engine's modelling choices that hold for every household, such as stochastic mortality or growth with the
economy) follows fixed rules listed in :data:`CONVENTIONS`.

:func:`spec_to_form` reads a generated household's spec into a form (summaries and detail both), and
``form_to_spec(spec_to_form(spec), meta=...)`` reproduces the spec exactly; ``meta`` carries the provenance
fields (name, description, seed) a person never states.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from life_model_gym.actions.spec_tools import (
    EARLIEST_CLAIM_AGE,
    FIRST_EARNINGS_YEAR,
    MEDICARE_AGE,
    RUN_TO_AGE,
    SPOUSE_SPENDING_SHARE,
    START_YEAR,
    economy_block,
)

FORM_VERSION = 2

_LETTERS = "ABCDEFGH"
_INSTRUMENT_NAMES = {
    "cd": "Example CD",
    "treasury": "Example Treasury",
    "i_bond": "Example I Bond",
    "bond_fund": "Example Bond Fund",
}
_YEAR_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class FormError(ValueError):
    """A form-shaped value that is not a valid form; :attr:`problems` lists every problem found."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


class UnsupportedSpec(ValueError):
    """A spec holds something the form cannot carry (raised by :func:`spec_to_form`)."""


# --------------------------------------------------------------------------------------------------
# Field metadata
# --------------------------------------------------------------------------------------------------

#: Field kinds: how a value is checked and, in the harness, compared.
KINDS = ("category", "bool", "int", "age", "amount", "pct", "yearmonth", "record", "pair", "object", "list")


def _m(
    kind: str,
    doc: str,
    *,
    choices: tuple[str, ...] | None = None,
    item: type | None = None,
    key: str | None = None,
    detail: bool = False,
) -> dict[str, Any]:
    """A field's metadata: its kind, description, allowed values, item class and list key, and whether it is
    statement detail."""
    return {"kind": kind, "doc": doc, "choices": choices, "item": item, "key": key, "detail": detail}


def _m_obj(cls: type, doc: str) -> dict[str, Any]:
    return _m("object", doc, item=cls)


def _m_list(cls: type, doc: str, *, key: str | None = None) -> dict[str, Any]:
    return _m("list", doc, item=cls, key=key)


# --------------------------------------------------------------------------------------------------
# The form
# --------------------------------------------------------------------------------------------------


@dataclass
class MatchTier:
    match_pct: float | None = field(
        default=None, metadata=_m("pct", "Percent of the deferral the employer matches on this tier.")
    )
    up_to_pay_pct: float | None = field(
        default=None, metadata=_m("pct", "The tier covers deferrals up to this percent of pay.")
    )


@dataclass
class Grant:
    year: int | None = field(default=None, metadata=_m("int", "Year the stock grant was made."))
    value: float | None = field(default=None, metadata=_m("amount", "The grant's value when made."))


@dataclass
class Stock:
    refresher_annual: float | None = field(
        default=None, metadata=_m("amount", "Value of the stock grant made each year.")
    )
    vesting_years: int | None = field(default=None, metadata=_m("int", "Years a grant vests over, in equal parts."))
    grants: list[Grant] | None = field(default=None, metadata=_m_list(Grant, "Earlier grants still vesting."))
    espp_discount_pct: float | None = field(default=None, metadata=_m("pct", "Employee stock purchase plan discount."))
    espp_contribution_pct: float | None = field(
        default=None, metadata=_m("pct", "Percent of pay put into the stock purchase plan.")
    )


@dataclass
class K401:
    pretax_balance: float | None = field(default=None, metadata=_m("amount", "Pre-tax 401(k) balance."))
    roth_balance: float | None = field(default=None, metadata=_m("amount", "Roth 401(k) balance."))
    pretax_contrib_pct: float | None = field(default=None, metadata=_m("pct", "Pre-tax deferral, percent of pay."))
    roth_contrib_pct: float | None = field(default=None, metadata=_m("pct", "Roth deferral, percent of pay."))
    match: list[MatchTier] | None = field(
        default=None, metadata=_m_list(MatchTier, "Employer match tiers ([] for no match).")
    )


@dataclass
class Ira:
    balance: float | None = field(default=None, metadata=_m("amount", "Traditional (or rollover) IRA balance."))
    sep_contrib_pct: float | None = field(
        default=None, metadata=_m("pct", "SEP contribution into this IRA, percent of net business profit.")
    )


@dataclass
class RothIra:
    balance: float | None = field(default=None, metadata=_m("amount", "Roth IRA balance."))
    max_out: bool | None = field(default=None, metadata=_m("bool", "Contributes the yearly maximum."))
    contribution_annual: float | None = field(default=None, metadata=_m("amount", "Contributes this much a year."))


@dataclass
class Hsa:
    balance: float | None = field(default=None, metadata=_m("amount", "HSA balance."))
    coverage: str | None = field(
        default=None, metadata=_m("category", "HSA coverage.", choices=("individual", "family"))
    )
    contribution_annual: float | None = field(default=None, metadata=_m("amount", "Own HSA contribution a year."))


@dataclass
class Pension:
    benefit_annual: float | None = field(
        default=None, metadata=_m("amount", "Pension paid a year (a pension already in pay).")
    )
    multiplier_pct: float | None = field(
        default=None, metadata=_m("pct", "Percent of final salary earned per year of service.")
    )
    years_of_service: int | None = field(default=None, metadata=_m("int", "Years of service so far."))
    final_salary_annual: float | None = field(default=None, metadata=_m("amount", "Final salary the formula uses."))
    start_age: float | None = field(default=None, metadata=_m("age", "Age the pension starts."))
    cola_pct: float | None = field(default=None, metadata=_m("pct", "Yearly cost-of-living increase."))
    survivor_pct: float | None = field(default=None, metadata=_m("pct", "Percent paid on to a surviving spouse."))
    vesting_years: int | None = field(default=None, metadata=_m("int", "Years of service needed to vest."))


@dataclass
class SocialSecurityFacts:
    claim_age: float | None = field(default=None, metadata=_m("age", "Age Social Security is (or was) claimed."))
    career_start_age: int | None = field(default=None, metadata=_m("int", "Age covered work started."))
    career_end_age: int | None = field(
        default=None, metadata=_m("int", "Last age with covered earnings (for someone no longer working).")
    )
    final_pay_annual: float | None = field(
        default=None, metadata=_m("amount", "Pay in the last working years (today's money).")
    )
    earnings_record: dict[str, float] | None = field(
        default=None, metadata=_m("record", "Covered earnings by year, as on the statement ({} for none).", detail=True)
    )
    spousal_benefit: bool | None = field(default=None, metadata=_m("bool", "Takes the spousal benefit."))


@dataclass
class LifePolicy:
    policy: str | None = field(default=None, metadata=_m("category", "Term or whole life.", choices=("term", "whole")))
    death_benefit: float | None = field(default=None, metadata=_m("amount", "Death benefit."))
    premium_monthly: float | None = field(default=None, metadata=_m("amount", "Premium a month."))
    term_years: int | None = field(default=None, metadata=_m("int", "Term length in years (term policy)."))
    issue_year: int | None = field(default=None, metadata=_m("int", "Year the policy was issued."))
    cash_value: float | None = field(default=None, metadata=_m("amount", "Cash value now (whole life)."))
    cash_value_growth_pct: float | None = field(
        default=None, metadata=_m("pct", "Cash value growth a year (whole life).")
    )
    loan_interest_pct: float | None = field(default=None, metadata=_m("pct", "Policy loan interest (whole life)."))


@dataclass
class Disability:
    premium_annual: float | None = field(default=None, metadata=_m("amount", "Premium a year."))
    benefit_pct: float | None = field(default=None, metadata=_m("pct", "Percent of pay replaced."))
    benefit_max_monthly: float | None = field(default=None, metadata=_m("amount", "Most the policy pays a month."))
    coverage_amount: float | None = field(default=None, metadata=_m("amount", "Yearly benefit covered.", detail=True))
    elimination_months: int | None = field(default=None, metadata=_m("int", "Waiting period in months."))
    coverage_end_age: int | None = field(default=None, metadata=_m("int", "Age the cover ends."))


@dataclass
class LongTermCare:
    premium_annual: float | None = field(default=None, metadata=_m("amount", "Premium a year."))
    benefit_annual: float | None = field(default=None, metadata=_m("amount", "Benefit a year while in care."))
    elimination_months: int | None = field(default=None, metadata=_m("int", "Waiting period in months."))
    benefit_growth_pct: float | None = field(default=None, metadata=_m("pct", "Yearly growth of the benefit."))


@dataclass
class MarketplacePlan:
    premium_annual: float | None = field(
        default=None, metadata=_m("amount", "Marketplace (ACA) premium a year before the tax credit.")
    )
    deductible: float | None = field(default=None, metadata=_m("amount", "Deductible."))
    oop_max_annual: float | None = field(default=None, metadata=_m("amount", "Out-of-pocket maximum a year."))
    benchmark_monthly: float | None = field(
        default=None, metadata=_m("amount", "Benchmark (second-lowest silver) premium a month.")
    )
    covered_now: bool | None = field(default=None, metadata=_m("bool", "Already covered by it now."))
    start_age: float | None = field(default=None, metadata=_m("age", "Age the coverage starts, when it starts later."))


@dataclass
class PayChange:
    year: int | None = field(default=None, metadata=_m("int", "Year the pay changes."))
    pay_annual: float | None = field(default=None, metadata=_m("amount", "New pay a year."))


@dataclass
class JobEnd:
    year: int | None = field(default=None, metadata=_m("int", "Year the job (or business) ends."))
    month: int | None = field(default=None, metadata=_m("int", "Month it ends."))
    reason: str | None = field(
        default=None, metadata=_m("category", "Why it ends.", choices=("laid_off", "closes_business", "leaves"))
    )
    severance: float | None = field(default=None, metadata=_m("amount", "Severance paid."))


@dataclass
class NextJob:
    year: int | None = field(default=None, metadata=_m("int", "Year the next job starts."))
    month: int | None = field(default=None, metadata=_m("int", "Month it starts."))
    pay_annual: float | None = field(default=None, metadata=_m("amount", "Its pay a year."))


@dataclass
class Adult:
    age: int | None = field(default=None, metadata=_m("age", "Age now (completed years)."))
    birth_month: int | None = field(default=None, metadata=_m("int", "Birth month (1-12)."))
    sex: str | None = field(
        default=None, metadata=_m("category", "Sex, for the mortality table.", choices=("female", "male"))
    )
    work: str | None = field(
        default=None,
        metadata=_m("category", "Work now.", choices=("employee", "self_employed", "not_working", "retired")),
    )
    pay_annual: float | None = field(default=None, metadata=_m("amount", "Salary, or a business's net profit, a year."))
    bonus_pct: float | None = field(default=None, metadata=_m("pct", "Bonus, percent of salary."))
    bonus_range_pct: list[float] | None = field(
        default=None, metadata=_m("pair", "Bonus range, percent of the target bonus.", detail=True)
    )
    stock: Stock | None = field(default=None, metadata=_m_obj(Stock, "Stock pay."))
    health_premium_monthly: float | None = field(
        default=None, metadata=_m("amount", "Health premium paid through payroll a month.")
    )
    employer_hsa_annual: float | None = field(default=None, metadata=_m("amount", "Employer HSA contribution a year."))
    retirement_age: float | None = field(default=None, metadata=_m("age", "Planned (or past) retirement age."))
    early_retirement_age: float | None = field(
        default=None, metadata=_m("age", "Age of a planned early retirement, before the planned age.")
    )
    retirement_spending_change_pct: float | None = field(
        default=None,
        metadata=_m("pct", "This earner's step in household living spending at retirement, percent.", detail=True),
    )
    k401: K401 | None = field(default=None, metadata=_m_obj(K401, "Workplace 401(k)."))
    ira: Ira | None = field(default=None, metadata=_m_obj(Ira, "Traditional or rollover IRA."))
    roth_ira: RothIra | None = field(default=None, metadata=_m_obj(RothIra, "Roth IRA."))
    hsa: Hsa | None = field(default=None, metadata=_m_obj(Hsa, "Health savings account."))
    pension: Pension | None = field(default=None, metadata=_m_obj(Pension, "Defined-benefit pension."))
    social_security: SocialSecurityFacts | None = field(
        default=None, metadata=_m_obj(SocialSecurityFacts, "Social Security.")
    )
    life_insurance: LifePolicy | None = field(
        default=None, metadata=_m_obj(LifePolicy, "Life insurance on this person.")
    )
    disability_insurance: Disability | None = field(
        default=None, metadata=_m_obj(Disability, "Long-term disability cover.")
    )
    ltc_insurance: LongTermCare | None = field(default=None, metadata=_m_obj(LongTermCare, "Long-term-care insurance."))
    marketplace_plan: MarketplacePlan | None = field(
        default=None, metadata=_m_obj(MarketplacePlan, "Marketplace health coverage before Medicare.")
    )
    pay_change: PayChange | None = field(
        default=None, metadata=_m_obj(PayChange, "An upcoming change of pay in the same job.")
    )
    job_end: JobEnd | None = field(default=None, metadata=_m_obj(JobEnd, "An upcoming end of the job or business."))
    next_job: NextJob | None = field(default=None, metadata=_m_obj(NextJob, "The job that follows it."))


@dataclass
class Child:
    age: int | None = field(default=None, metadata=_m("int", "Age now (born children)."))
    due_year: int | None = field(default=None, metadata=_m("int", "Year a planned child is due."))
    birth_month: int | None = field(default=None, metadata=_m("int", "Birth month (1-12)."))
    annual_cost: float | None = field(
        default=None, metadata=_m("amount", "What the child costs a year on top of living spending.")
    )
    care_annual: float | None = field(
        default=None, metadata=_m("amount", "Child care (after school, camps) a year until 13.")
    )
    college_annual: float | None = field(default=None, metadata=_m("amount", "College cost a year (0: none planned)."))
    plan_529_balance: float | None = field(default=None, metadata=_m("amount", "529 plan balance for this child."))
    plan_529_contribution_annual: float | None = field(default=None, metadata=_m("amount", "529 contribution a year."))


@dataclass
class Mortgage:
    balance: float | None = field(default=None, metadata=_m("amount", "Balance owed now."))
    months_left: int | None = field(default=None, metadata=_m("int", "Payments left."))
    rate_pct: float | None = field(default=None, metadata=_m("pct", "Interest rate."))
    original_amount: float | None = field(default=None, metadata=_m("amount", "Amount borrowed."))
    term_years: int | None = field(default=None, metadata=_m("int", "Original term in years."))
    origination: str | None = field(default=None, metadata=_m("yearmonth", "Month the loan was taken out (YYYY-MM)."))


@dataclass
class Housing:
    kind: str | None = field(default=None, metadata=_m("category", "Rents or owns.", choices=("rent", "own")))
    rent_monthly: float | None = field(default=None, metadata=_m("amount", "Rent a month."))
    home_value: float | None = field(default=None, metadata=_m("amount", "The home's value now."))
    purchase_price: float | None = field(default=None, metadata=_m("amount", "What the home cost."))
    down_payment: float | None = field(default=None, metadata=_m("amount", "Down payment made on it."))
    property_tax_pct: float | None = field(default=None, metadata=_m("pct", "Property tax, percent of value a year."))
    insurance_pct: float | None = field(default=None, metadata=_m("pct", "Home insurance, percent of value a year."))
    maintenance_annual: float | None = field(default=None, metadata=_m("amount", "Upkeep a year."))
    hoa_monthly: float | None = field(default=None, metadata=_m("amount", "HOA dues a month."))
    has_mortgage: bool | None = field(default=None, metadata=_m("bool", "Whether there is a mortgage."))
    mortgage: Mortgage | None = field(default=None, metadata=_m_obj(Mortgage, "The mortgage."))


@dataclass
class Debt:
    kind: str | None = field(
        default=None, metadata=_m("category", "What kind of debt.", choices=("car_loan", "credit_card", "student_loan"))
    )
    balance: float | None = field(default=None, metadata=_m("amount", "Balance owed now."))
    rate_pct: float | None = field(default=None, metadata=_m("pct", "Interest rate."))
    months_left: int | None = field(default=None, metadata=_m("int", "Payments left (a loan)."))
    original_amount: float | None = field(default=None, metadata=_m("amount", "Amount borrowed (a loan)."))
    term_years: int | None = field(default=None, metadata=_m("int", "Original term in years (a student loan)."))
    term_months: int | None = field(default=None, metadata=_m("int", "Original term in months (a car loan)."))
    origination: str | None = field(default=None, metadata=_m("yearmonth", "Month the loan was taken out (YYYY-MM)."))
    loan_type: str | None = field(
        default=None,
        metadata=_m(
            "category",
            "Student loan type.",
            choices=("federal_unsubsidized", "federal_subsidized", "private", "plus"),
        ),
    )
    credit_limit: float | None = field(default=None, metadata=_m("amount", "Card credit limit."))
    payment_monthly: float | None = field(default=None, metadata=_m("amount", "Paid on the card each month."))


@dataclass
class Cash:
    checking_balance: float | None = field(default=None, metadata=_m("amount", "Checking balance."))
    checking_interest_pct: float | None = field(default=None, metadata=_m("pct", "Checking interest rate."))
    savings_balance: float | None = field(default=None, metadata=_m("amount", "Savings account balance."))
    savings_interest_pct: float | None = field(default=None, metadata=_m("pct", "Savings interest rate."))
    keep_in_checking: float | None = field(
        default=None, metadata=_m("amount", "Cash kept in checking; the surplus is moved to savings each year.")
    )


@dataclass
class Lot:
    value: float | None = field(default=None, metadata=_m("amount", "Value now."))
    cost_basis: float | None = field(default=None, metadata=_m("amount", "What was paid."))
    acquired_year: int | None = field(default=None, metadata=_m("int", "Year bought."))


@dataclass
class Brokerage:
    value: float | None = field(default=None, metadata=_m("amount", "Value of the taxable brokerage account."))
    cost_basis: float | None = field(default=None, metadata=_m("amount", "What was paid in (the cost basis)."))
    lots: list[Lot] | None = field(default=None, metadata=_m_list(Lot, "Tax lots, as on the statement."))
    dividend_yield_pct: float | None = field(default=None, metadata=_m("pct", "Dividend yield."))


@dataclass
class Bond:
    instrument: str | None = field(
        default=None, metadata=_m("category", "The holding.", choices=("cd", "treasury", "i_bond", "bond_fund"))
    )
    face: float | None = field(default=None, metadata=_m("amount", "Face value (amount held)."))
    rate_pct: float | None = field(
        default=None, metadata=_m("pct", "Interest rate (an I bond's fixed rate, a fund's yield).")
    )
    maturity: str | None = field(default=None, metadata=_m("yearmonth", "Maturity month (a CD or Treasury, YYYY-MM)."))
    penalty_months: int | None = field(
        default=None, metadata=_m("int", "Early-withdrawal penalty in months of interest (a CD).")
    )
    purchased: str | None = field(default=None, metadata=_m("yearmonth", "Purchase month (an I bond, YYYY-MM)."))
    cost_basis: float | None = field(default=None, metadata=_m("amount", "What was paid (a bond fund)."))


@dataclass
class Allocation:
    equity_pct: float | None = field(default=None, metadata=_m("pct", "Percent in stocks."))
    bond_pct: float | None = field(default=None, metadata=_m("pct", "Percent in bonds."))
    cash_pct: float | None = field(default=None, metadata=_m("pct", "Percent in cash."))


@dataclass
class Economy:
    inflation_pct: float | None = field(default=None, metadata=_m("pct", "Assumed inflation a year."))
    wage_growth_pct: float | None = field(default=None, metadata=_m("pct", "Assumed wage growth a year."))
    equity_return_pct: float | None = field(default=None, metadata=_m("pct", "Assumed stock return a year."))
    bond_return_pct: float | None = field(default=None, metadata=_m("pct", "Assumed bond return a year."))
    cash_yield_pct: float | None = field(default=None, metadata=_m("pct", "Assumed cash yield a year."))
    home_appreciation_pct: float | None = field(default=None, metadata=_m("pct", "Assumed home price growth a year."))


@dataclass
class SpendingStep:
    age: float | None = field(default=None, metadata=_m("age", "Age at the step (each adult's own)."))
    pct: float | None = field(default=None, metadata=_m("pct", "Spending becomes this percent of what it was."))


@dataclass
class Spending:
    living_annual: float | None = field(
        default=None, metadata=_m("amount", "Household living spending a year (not housing, debts or children).")
    )
    retirement_ratio_pct: float | None = field(
        default=None, metadata=_m("pct", "Living spending once retired, percent of today's.")
    )
    survivor_keeps_pct: float | None = field(
        default=None, metadata=_m("pct", "A surviving spouse's spending, percent of the couple's.")
    )
    later_steps: list[SpendingStep] | None = field(
        default=None, metadata=_m_list(SpendingStep, "Later steps in spending (a retiree's).")
    )


@dataclass
class HomePlan:
    year: int | None = field(default=None, metadata=_m("int", "Year of the purchase."))
    price: float | None = field(default=None, metadata=_m("amount", "Price of the home."))
    down_payment: float | None = field(default=None, metadata=_m("amount", "Down payment."))
    rate_pct: float | None = field(default=None, metadata=_m("pct", "Mortgage rate."))
    term_years: int | None = field(default=None, metadata=_m("int", "Mortgage term in years."))
    property_tax_pct: float | None = field(default=None, metadata=_m("pct", "Property tax, percent of value a year."))
    insurance_pct: float | None = field(default=None, metadata=_m("pct", "Home insurance, percent of value a year."))
    maintenance_annual: float | None = field(default=None, metadata=_m("amount", "Upkeep a year."))
    hoa_monthly: float | None = field(default=None, metadata=_m("amount", "HOA dues a month."))


@dataclass
class OneTimeExpense:
    year: int | None = field(default=None, metadata=_m("int", "Year of the cost."))
    amount: float | None = field(default=None, metadata=_m("amount", "The cost."))


@dataclass
class RecurringExpense:
    first_year: int | None = field(default=None, metadata=_m("int", "First year of the cost."))
    last_year: int | None = field(default=None, metadata=_m("int", "Last year of the cost."))
    amount_annual: float | None = field(default=None, metadata=_m("amount", "The cost a year."))


@dataclass
class Plans:
    home_purchase: HomePlan | None = field(
        default=None, metadata=_m_obj(HomePlan, "A planned home purchase (selling the home owned now, if any).")
    )
    one_time_expense: OneTimeExpense | None = field(
        default=None, metadata=_m_obj(OneTimeExpense, "A planned one-time cost.")
    )
    recurring_expense: RecurringExpense | None = field(
        default=None, metadata=_m_obj(RecurringExpense, "A planned cost lasting a few years.")
    )


@dataclass
class IntakeForm:
    state: str | None = field(default=None, metadata=_m("category", "State of residence (two-letter code)."))
    adults: list[Adult] | None = field(
        default=None, metadata=_m_list(Adult, "The adults: the person describing first, then a spouse.")
    )
    children: list[Child] | None = field(
        default=None, metadata=_m_list(Child, "Children, born and planned ([] for none).")
    )
    housing: Housing | None = field(default=None, metadata=_m_obj(Housing, "Where the household lives."))
    debts: list[Debt] | None = field(
        default=None, metadata=_m_list(Debt, "Debts other than the mortgage ([] for none).", key="kind")
    )
    spending: Spending | None = field(default=None, metadata=_m_obj(Spending, "Living spending."))
    cash: Cash | None = field(default=None, metadata=_m_obj(Cash, "Bank accounts."))
    brokerage: Brokerage | None = field(default=None, metadata=_m_obj(Brokerage, "Taxable brokerage account."))
    bonds: list[Bond] | None = field(default=None, metadata=_m_list(Bond, "Fixed-income holdings.", key="instrument"))
    allocation: Allocation | None = field(
        default=None, metadata=_m_obj(Allocation, "Asset allocation of the investment accounts.")
    )
    economy: Economy | None = field(default=None, metadata=_m_obj(Economy, "Assumed economy rates."))
    plans: Plans | None = field(default=None, metadata=_m_obj(Plans, "Planned purchases and costs."))


# --------------------------------------------------------------------------------------------------
# Serialising, parsing, checking
# --------------------------------------------------------------------------------------------------


def form_to_dict(obj: Any, *, compact: bool = True) -> Any:
    """A form (or part of one) as plain JSON data; ``compact`` leaves out fields that are not stated."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out = {}
        for f in dataclasses.fields(obj):
            value = getattr(obj, f.name)
            if value is None and compact:
                continue
            out[f.name] = form_to_dict(value, compact=compact)
        return out
    if isinstance(obj, list):
        return [form_to_dict(item, compact=compact) for item in obj]
    if isinstance(obj, dict):
        return dict(obj)
    return obj


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _parse(cls: type, data: Any, path: str, problems: list[str]) -> Any:
    if not isinstance(data, Mapping):
        problems.append(f"{path or 'form'}: expected an object, got {type(data).__name__}")
        return None
    names = {f.name: f for f in dataclasses.fields(cls)}
    for key in data:
        if key not in names:
            problems.append(f"{path + '.' if path else ''}{key}: not a field of the form")
    values = {}
    for name, f in names.items():
        here = f"{path}.{name}" if path else name
        value = data.get(name)
        values[name] = None if value is None else _parse_value(f.metadata, value, here, problems)
    return cls(**values)


def _parse_value(meta: Mapping[str, Any], value: Any, path: str, problems: list[str]) -> Any:
    kind = meta["kind"]
    if kind == "object":
        return _parse(meta["item"], value, path, problems)
    if kind == "list":
        if not isinstance(value, list):
            problems.append(f"{path}: expected a list")
            return None
        return [_parse(meta["item"], item, f"{path}[{n}]", problems) for n, item in enumerate(value)]
    if kind == "category":
        if not isinstance(value, str) or (meta["choices"] and value not in meta["choices"]):
            problems.append(f"{path}: {value!r} is not one of {meta['choices'] or 'the allowed values'}")
            return None
        return value
    if kind == "bool":
        if not isinstance(value, bool):
            problems.append(f"{path}: expected true or false")
            return None
        return value
    if kind in ("int", "age", "amount", "pct"):
        if not _number(value):
            problems.append(f"{path}: expected a number")
            return None
        if kind == "int":
            if float(value) != int(value):
                problems.append(f"{path}: expected a whole number")
                return None
            return int(value)
        if kind == "amount" and value < 0:
            problems.append(f"{path}: an amount cannot be negative")
            return None
        return value
    if kind == "yearmonth":
        if not isinstance(value, str) or not _YEAR_MONTH.match(value):
            problems.append(f"{path}: expected YYYY-MM")
            return None
        return value
    if kind == "record":
        if not isinstance(value, Mapping) or not all(
            isinstance(k, str) and k.isdigit() and _number(v) and v >= 0 for k, v in value.items()
        ):
            problems.append(f"{path}: expected {{year: amount}}")
            return None
        return dict(value)
    if kind == "pair":
        if not isinstance(value, list) or len(value) != 2 or not all(_number(v) for v in value):
            problems.append(f"{path}: expected [low, high]")
            return None
        return list(value)
    raise AssertionError(kind)


def form_from_dict(data: Any) -> IntakeForm:
    """Parse form-shaped JSON data (missing keys and ``null`` are "not stated"). Raises :class:`FormError` for
    an unknown key, a value of the wrong type, or a value that cannot hold (:func:`form_problems`)."""
    problems: list[str] = []
    form = _parse(IntakeForm, data, "", problems)
    if problems:
        raise FormError(problems)
    problems = form_problems(form)
    if problems:
        raise FormError(problems)
    return form


def _state_codes() -> frozenset[str]:
    from life_model.config.models import US_STATE_CODES

    return frozenset(US_STATE_CODES)


def form_problems(form: IntakeForm) -> list[str]:
    """Values that cannot hold together: a second adult past the spouse, a 401(k) without a job, a child both
    born and due, a pay change for someone without a job, a percentage outside 0-100, and the like."""
    p: list[str] = []
    if form.state is not None and form.state not in _state_codes():
        p.append(f"state: {form.state!r} is not a U.S. state code with a tax pack")
    adults = form.adults or []
    if form.adults is not None and not 1 <= len(adults) <= 2:
        p.append("adults: one adult, or a married couple")
    for i, a in enumerate(adults):
        at = f"adults[{i}]"
        if a.age is not None and not 18 <= a.age <= 110:
            p.append(f"{at}.age: outside 18-110")
        if a.birth_month is not None and not 1 <= a.birth_month <= 12:
            p.append(f"{at}.birth_month: outside 1-12")
        working = a.work in ("employee", "self_employed")
        if a.work is not None and not working:
            for name in ("pay_annual", "bonus_pct", "stock", "pay_change", "job_end", "next_job"):
                if getattr(a, name) is not None:
                    p.append(f"{at}.{name}: given for someone who does not work")
        if a.work is not None and a.work != "employee":
            for name in ("k401", "health_premium_monthly", "employer_hsa_annual", "bonus_pct", "stock", "pay_change"):
                if getattr(a, name) is not None:
                    p.append(f"{at}.{name}: needs a job with an employer")
        if a.ira is not None and a.ira.sep_contrib_pct is not None and a.work not in (None, "self_employed"):
            p.append(f"{at}.ira.sep_contrib_pct: a SEP needs a business")
        if a.next_job is not None and a.job_end is None:
            p.append(f"{at}.next_job: given without the end of the current job")
        early, planned = a.early_retirement_age, a.retirement_age
        if early is not None and planned is not None and early >= planned:
            p.append(f"{at}.early_retirement_age: not before the planned retirement age")
        if a.work == "retired" and a.early_retirement_age is not None:
            p.append(f"{at}.early_retirement_age: given for someone already retired")
        if a.job_end is not None and a.job_end.month is not None and not 1 <= a.job_end.month <= 12:
            p.append(f"{at}.job_end.month: outside 1-12")
        if a.next_job is not None and a.next_job.month is not None and not 1 <= a.next_job.month <= 12:
            p.append(f"{at}.next_job.month: outside 1-12")
        pension = a.pension
        if pension is not None and pension.benefit_annual is not None and pension.multiplier_pct is not None:
            p.append(f"{at}.pension: give the benefit in pay or the formula, not both")
        roth = a.roth_ira
        if roth is not None and roth.max_out and roth.contribution_annual is not None:
            p.append(f"{at}.roth_ira: give max_out or a yearly contribution, not both")
        claim = a.social_security.claim_age if a.social_security is not None else None
        if claim is not None and not 62 <= claim <= 70:
            p.append(f"{at}.social_security.claim_age: outside 62-70")
    if len(adults) < 2:
        for i, a in enumerate(adults):
            if a.social_security is not None and a.social_security.spousal_benefit:
                p.append(f"adults[{i}].social_security.spousal_benefit: needs a spouse")
    for n, child in enumerate(form.children or []):
        if child.age is not None and child.due_year is not None:
            p.append(f"children[{n}]: give an age or a due year, not both")
        if child.age is not None and not 0 <= child.age <= 30:
            p.append(f"children[{n}].age: outside 0-30")
        if child.birth_month is not None and not 1 <= child.birth_month <= 12:
            p.append(f"children[{n}].birth_month: outside 1-12")
    housing = form.housing
    if housing is not None:
        if housing.kind == "rent":
            for name in ("home_value", "purchase_price", "down_payment", "mortgage", "has_mortgage"):
                if getattr(housing, name) is not None:
                    p.append(f"housing.{name}: given for a renter")
        if housing.kind == "own" and housing.rent_monthly is not None:
            p.append("housing.rent_monthly: given for an owner")
        if housing.has_mortgage is False and housing.mortgage is not None:
            p.append("housing.mortgage: given with has_mortgage false")
    kinds = [d.kind for d in form.debts or []]
    if None in kinds:
        p.append("debts: every debt needs its kind")
    if len([k for k in kinds if k]) != len({k for k in kinds if k}):
        p.append("debts: at most one debt of each kind")
    for d in form.debts or []:
        if d.kind == "credit_card":
            for name in ("months_left", "original_amount", "term_years", "term_months", "origination", "loan_type"):
                if getattr(d, name) is not None:
                    p.append(f"debts[credit_card].{name}: not a card's field")
        elif d.kind is not None:
            for name in ("credit_limit", "payment_monthly"):
                if getattr(d, name) is not None:
                    p.append(f"debts[{d.kind}].{name}: a card's field")
            if d.kind == "car_loan" and (d.loan_type is not None or d.term_years is not None):
                p.append("debts[car_loan]: loan_type and term_years are a student loan's")
            if d.kind == "student_loan" and d.term_months is not None:
                p.append("debts[student_loan].term_months: use term_years")
    instruments = [b.instrument for b in form.bonds or []]
    if None in instruments:
        p.append("bonds: every holding needs its instrument")
    if len([k for k in instruments if k]) != len({k for k in instruments if k}):
        p.append("bonds: at most one holding of each instrument")
    allocation = form.allocation
    if allocation is not None:
        parts = [v for v in (allocation.equity_pct, allocation.bond_pct, allocation.cash_pct) if v is not None]
        if any(v < 0 or v > 100 for v in parts) or sum(parts) > 100 + 1e-9:
            p.append("allocation: percentages must lie in 0-100 and add to at most 100")
        if len(parts) == 3 and abs(sum(parts) - 100) > 1e-9:
            p.append("allocation: the three percentages must add to 100")
    spending = form.spending
    if spending is not None:
        if spending.survivor_keeps_pct is not None and not 50 <= spending.survivor_keeps_pct <= 100:
            p.append("spending.survivor_keeps_pct: outside 50-100")
        if spending.survivor_keeps_pct is not None and len(adults) < 2 and form.adults is not None:
            p.append("spending.survivor_keeps_pct: needs a spouse")
        if spending.retirement_ratio_pct is not None and not 0 < spending.retirement_ratio_pct <= 200:
            p.append("spending.retirement_ratio_pct: outside 0-200")
    return p


# --------------------------------------------------------------------------------------------------
# Flattening (the harness compares forms field by field)
# --------------------------------------------------------------------------------------------------


def _child_order(child: Child) -> tuple:
    if child.age is not None:
        return (0, -child.age)
    if child.due_year is not None:
        return (1, child.due_year)
    return (2, 0)


def canonical(form: IntakeForm) -> IntakeForm:
    """A copy with lists in a fixed order: children oldest first (planned ones last, by due year), debts and
    bonds by kind, grants by year, later spending steps by age. Two forms that state the same facts in another
    order flatten alike."""
    form = dataclasses.replace(form)
    if form.children is not None:
        form.children = sorted(form.children, key=_child_order)
    if form.debts is not None:
        form.debts = sorted(form.debts, key=lambda d: d.kind or "")
    if form.bonds is not None:
        form.bonds = sorted(form.bonds, key=lambda b: b.instrument or "")
    if form.spending is not None and form.spending.later_steps is not None:
        steps = sorted(form.spending.later_steps, key=lambda s: (s.age is None, s.age or 0))
        form.spending = dataclasses.replace(form.spending, later_steps=steps)
    for a in form.adults or []:
        if a.stock is not None and a.stock.grants is not None:
            a.stock = dataclasses.replace(a.stock, grants=sorted(a.stock.grants, key=lambda g: g.year or 0))
    return form


def flatten(form: IntakeForm) -> dict[str, Any]:
    """The stated facts of a form as ``{path: value}``, on :func:`canonical` order.

    A stated object gives a leaf at its own path (``adults[0].k401``: ``True``) besides its fields' leaves; a
    stated list gives ``<path>.count`` (``children.count``: 0 for "no children"); items of a list with a key are
    addressed by it (``debts[credit_card].balance``), others by position (``children[1].age``). A record or a
    pair is one leaf."""
    out: dict[str, Any] = {}
    _flatten_obj(canonical(form), "", out)
    return out


def _flatten_obj(obj: Any, path: str, out: dict[str, Any]) -> None:
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if value is None:
            continue
        here = f"{path}.{f.name}" if path else f.name
        kind = f.metadata["kind"]
        if kind == "object":
            out[here] = True
            _flatten_obj(value, here, out)
        elif kind == "list":
            out[f"{here}.count"] = len(value)
            key = f.metadata["key"]
            for n, item in enumerate(value):
                label = getattr(item, key) if key else None
                _flatten_obj(item, f"{here}[{label if label is not None else n}]", out)
        else:
            out[here] = value


_TOKEN = re.compile(r"^([a-z_0-9]+)(?:\[([^\]]+)\])?$")


def unflatten(leaves: Mapping[str, Any]) -> IntakeForm:
    """The form whose :func:`flatten` holds ``leaves`` (the inverse of :func:`flatten` on canonical forms).

    A presence leaf creates its object, ``<list>.count`` makes a list that long, a keyed item is found by its
    key (and created with it), a positional one is padded up to."""
    form = IntakeForm()
    for path, value in leaves.items():
        _set_leaf(form, path.split("."), value, path)
    return form


def _set_leaf(obj: Any, tokens: list[str], value: Any, path: str) -> None:
    match = _TOKEN.match(tokens[0])
    if match is None:
        raise KeyError(path)
    name, sub = match.groups()
    fields = {f.name: f for f in dataclasses.fields(obj)}
    if name not in fields:
        raise KeyError(path)
    meta = fields[name].metadata
    kind = meta["kind"]
    rest = tokens[1:]
    if kind == "list":
        items = getattr(obj, name)
        if items is None:
            items = []
            setattr(obj, name, items)
        if sub is None:
            if rest != ["count"]:
                raise KeyError(path)
            while not meta["key"] and len(items) < value:
                items.append(meta["item"]())
            return
        if meta["key"]:
            item = next((it for it in items if getattr(it, meta["key"]) == sub), None)
            if item is None:
                item = meta["item"](**{meta["key"]: sub})
                items.append(item)
        else:
            index = int(sub)
            while len(items) <= index:
                items.append(meta["item"]())
            item = items[index]
        if rest:
            _set_leaf(item, rest, value, path)
        return
    if sub is not None:
        raise KeyError(path)
    if kind == "object":
        child = getattr(obj, name)
        if child is None:
            child = meta["item"]()
            setattr(obj, name, child)
        if rest:
            _set_leaf(child, rest, value, path)
        return
    if rest:
        raise KeyError(path)
    setattr(obj, name, value)


_INDEX = re.compile(r"\[(\d+)\]")


def generic_path(path: str) -> str:
    """A flattened path with list positions dropped (``adults[1].age`` -> ``adults[].age``); keyed items keep
    their key (``debts[credit_card].balance``)."""
    return _INDEX.sub("[]", path)


def _metadata_for(path: str) -> Mapping[str, Any] | None:
    cls: Any = IntakeForm
    parts = re.sub(r"\[[^\]]*\]", "", path).split(".")
    meta = None
    for n, part in enumerate(parts):
        if part == "count" and n == len(parts) - 1 and meta is not None and meta["kind"] == "list":
            return {"kind": "count"}
        fields = {f.name: f for f in dataclasses.fields(cls)} if cls is not None else {}
        if part not in fields:
            return None
        meta = fields[part].metadata
        cls = meta["item"]
    return meta


def field_kind(path: str) -> str | None:
    """The kind of a flattened path: a field kind, ``count`` for a list's count, ``structure`` for an object's
    presence leaf; ``None`` for a path that is not in the form."""
    meta = _metadata_for(path)
    if meta is None:
        return None
    if meta["kind"] == "object":
        return "structure"
    return meta["kind"]


def is_detail(path: str) -> bool:
    """Whether a flattened path is statement detail (an earnings record, tax lots, ...)."""
    if ".lots" in path:
        return True
    meta = _metadata_for(path)
    return bool(meta and meta.get("detail"))


# --------------------------------------------------------------------------------------------------
# Building a spec
# --------------------------------------------------------------------------------------------------

#: Modelling rules applied to every household built from a form, whatever it states. None is a fact about the
#: household; each matches what the scenario generator writes.
CONVENTIONS: tuple[str, ...] = (
    (
        "Ids and labels follow fixed rules: adult1/adult2 ('Adult 1'), job1 ('Employer A'), child1 ('Child 1'), "
        "checking, savings, k401_1, ira_1, roth1, hsa1, brokerage1, fixed1, plan529_child1, pension1, home1, rental1, "
        "and the 'Example ...' institution names."
    ),
    (
        "Two adults are a married couple filing jointly; the run starts in January of the start year and follows the "
        f"youngest adult to age {RUN_TO_AGE}; meta.seed is 0 unless given."
    ),
    (
        "Mortality is stochastic, and every adult has age-banded medical costs and Medicare from 65 (with the "
        "long-term-care hazard and Medicaid when they hold long-term-care insurance)."
    ),
    (
        "Living spending, pay, rent and home costs grow with the economy; jobs withhold tax with the default W-4, a "
        "business pays estimated tax for the current year, and full retirement age follows the birth year."
    ),
    (
        "A couple's living spending is split evenly between the two adults, both passing the same share to the "
        "survivor; each earner's step down at retirement applies to both shares."
    ),
    (
        "Surplus cash is swept once a year above the cash kept in checking into the brokerage account, else into "
        "savings (opened at 0 when none is stated)."
    ),
    (
        "Checking, savings and the brokerage account belong to the first adult (jointly with a spouse), as do the "
        "children, the home, the debts, fixed-income holdings and 529 plans."
    ),
    (
        "The stock, bond and cash mix applies to every investment account (401(k), IRA, Roth IRA, HSA, brokerage, "
        "529); a stock grant vests in equal parts each year."
    ),
    (
        "A marketplace policy covers 1,000,000 with 20% coinsurance until 64 and takes the advance premium tax credit "
        "by estimate; disability and long-term-care policies are with 'Example Insurer'."
    ),
    "A life insurance policy names the spouse as beneficiary in a couple.",
    (
        "A planned home is bought with a mortgage of its price less the down payment, starting that year; a renter "
        "leaves the rental, an owner sells the home owned now."
    ),
)

#: Values used for optional facts that are not stated (each use is listed as an assumption). Round planning
#: placeholders chosen to be visible in a report, not estimates of anything.
#: Optional fields whose default can change the advice, so they are asked for (required whenever the thing they
#: describe is stated), with the question; chosen by :mod:`life_model_gym.intake_lab.ablation`, and since by what they
#: cost (:mod:`life_model_gym.intake_lab.regret`): the employer's match, a pension's survivor share and the rate of the
#: account spare cash is swept into, opened empty or not. Generic paths (``adults[].k401.match``); a field stated as 0
#: or ``[]`` answers "none".
ASKED: dict[str, str] = {
    "adults[].birth_month": "What is {whose} birth month?",
    "adults[].sex": "What is {whose} sex (it sets the life expectancy)?",
    "adults[].bonus_pct": "Does {whose} job pay a bonus, and about what percent of salary (0 if none)?",
    "adults[].stock.refresher_annual": "What are {whose} yearly stock grants worth?",
    "adults[].stock.espp_contribution_pct": "What percent of pay goes into {whose} stock purchase plan?",
    "adults[].health_premium_monthly": "What does {whose} health coverage through work cost a month (0 if none)?",
    "adults[].k401.pretax_contrib_pct": "What percent of pay goes into {whose} 401(k)?",
    "adults[].k401.match": (
        "Does {whose} employer match 401(k) contributions: what percent, on up to what percent of pay (or none)?"
    ),
    "adults[].pension.survivor_pct": "What percent of {whose} pension goes on to a surviving spouse (0 if none)?",
    "adults[].pension.cola_pct": (
        "By what percent a year does {whose} pension rise (0 if it has no cost-of-living increase)?"
    ),
    "adults[].social_security.claim_age": "At what age will (or did) {who} claim Social Security?",
    "adults[].social_security.spousal_benefit": "Will {who} take the Social Security spousal benefit?",
    "adults[].ltc_insurance.benefit_growth_pct": (
        "Does {whose} long-term-care benefit grow each year, and by what percent (0 if not)?"
    ),
    "adults[].marketplace_plan": (
        "What health coverage will {who} have between stopping work and Medicare, and what does it cost?"
    ),
    "adults[].marketplace_plan.premium_annual": (
        "What does {whose} marketplace health plan cost a year before the subsidy?"
    ),
    "adults[].job_end.month": "In what month does {whose} job end?",
    "adults[].job_end.severance": "Is there severance when {whose} job ends, and how much (0 if none)?",
    "adults[].next_job.month": "In what month does {whose} next job start?",
    "children": "Do you have children, or any planned (their ages, or none)?",
    "children[].annual_cost": "What does {child} cost a year on top of everyday spending?",
    "children[].college_annual": "What will college cost a year for {child} (0 if none is planned)?",
    "housing.property_tax_pct": "What is the property tax, as a percent of the home's value a year?",
    "housing.hoa_monthly": "Are there HOA dues on the home, and how much a month (0 if none)?",
    "debts": "Do you have any debts besides a mortgage: a credit card balance, a car loan or a student loan (or none)?",
    "debts[credit_card].payment_monthly": "How much do you pay on the credit card each month?",
    "debts[car_loan].term_months": "How many months was the car loan for?",
    "debts[student_loan].term_years": "How many years was the student loan for?",
    "cash.savings_balance": "How much is in your savings account (0 if none)?",
    "cash.savings_interest_pct": (
        "What interest rate does the savings account pay, or the account you would move spare cash into?"
    ),
    "brokerage.dividend_yield_pct": "What dividend yield do the brokerage holdings pay (0 if none)?",
    "allocation": "How are the investments split between stocks, bonds and cash?",
    "spending.retirement_ratio_pct": "Once retired, how much will you spend compared with today, as a percent?",
    "spending.later_steps": (
        "Do you expect your spending to step down at later ages (by how much, and when), or to stay level?"
    ),
}
#: The asked fields added for what leaving them out costs (:mod:`life_model_gym.intake_lab.regret`), after the
#: descriptions and the fine-tuned model were made: a generated description may leave them unsaid without counting it as
#: an omission.
ASKED_FOR_COST: frozenset[str] = frozenset({"adults[].k401.match", "adults[].pension.survivor_pct"})
#: Promoted by the rule but kept as a listed default: the economy block is the projection's assumption about
#: markets, the adviser's choice (the engine's packaged economy unless the person asks for another), not a fact
#: about the household.
NOT_ASKED: dict[str, str] = {
    "economy": "the projection's market assumption, not a fact about the household",
}

DEFAULTS: dict[str, Any] = {
    "birth_month": 1,
    "sex": "other",
    "career_start_age": 22,
    "survivor_keeps_pct": 70.0,
    "retirement_ratio_pct": 100.0,
    "cash_floor_months": 3,
    "property_tax_pct": 1.0,
    "home_insurance_pct": 0.5,
    "maintenance_share": 0.01,
    "mortgage_term_years": 30,
    "down_payment_share": 0.2,
    "car_term_months": 60,
    "student_term_years": 10,
    "marketplace_premium_annual": 8000,
    "marketplace_deductible": 3500,
    "marketplace_oop_max_annual": 8000,
    "disability_benefit_pct": 60,
    "disability_end_age": 65,
    "elimination_months": 3,
    "whole_life_growth_pct": 3.0,
    "whole_life_loan_pct": 6.0,
    "life_term_years": 20,
    "pension_vesting_years": 5,
    "stock_vesting_years": 4,
    "espp_contribution_pct": 5,
    "job_change_month": 1,
    "cd_penalty_months": 3,
}


@dataclass(frozen=True)
class Missing:
    """A required field that was not stated, and the question that asks for it."""

    field: str
    question: str


@dataclass(frozen=True)
class Assumption:
    """An optional field that was not stated and the value used for it.

    ``kind`` is ``"value"`` (a value filled in) or ``"absent"`` (taken not to exist: no bonus, no debts, no
    planned purchase)."""

    field: str
    value: Any
    note: str
    kind: str = "value"


@dataclass
class IntakeResult:
    """What :func:`form_to_spec` returns: the spec (``None`` when something required is missing), the missing
    required fields, the assumptions made, and the fixed :data:`CONVENTIONS`."""

    spec: dict[str, Any] | None
    missing: list[Missing]
    assumptions: list[Assumption]
    conventions: tuple[str, ...] = CONVENTIONS

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "missing": [dataclasses.asdict(m) for m in self.missing],
            "assumptions": [dataclasses.asdict(a) for a in self.assumptions],
            "conventions": list(self.conventions),
        }


def _round(value: float, step: int = 100) -> int:
    return int(round(value / step) * step)


def _birth(age: int, month: int, start_year: int) -> str:
    year = start_year - age - (1 if month > 1 else 0)
    return f"{year:04d}-{month:02d}"


def _career_factor(work_age: int, career_start: int) -> float:
    return 0.6 + 0.4 * min(1.0, (work_age - career_start) / 25)


def synthesize_earnings(final_pay: float, career_start: int, last_age: int, age: int, start_year: int) -> dict:
    """An earnings record from a career summary: pay rising through the career to ``final_pay`` (today's money)
    at ``last_age``, deflated 3.5% a year back, years before 1978 dropped (the generator's own record)."""
    history: dict[str, int] = {}
    birth_year = start_year - age
    for work_age in range(career_start, last_age + 1):
        year = birth_year + work_age
        if year >= start_year:
            break
        if year < FIRST_EARNINGS_YEAR:
            continue
        history[str(year)] = _round(
            final_pay * _career_factor(work_age, career_start) * 1.035 ** -(start_year - 1 - year), 10
        )
    return history


def _vesting(years: int) -> list:
    return [100 // years if 100 % years == 0 else round(100 / years, 4)] * years


class _Builder:
    def __init__(self, form: IntakeForm, start_year: int, accepted: frozenset[str] = frozenset(), promote: bool = True):
        self.form = form
        self.accepted = accepted
        self.promote = promote
        self.S = start_year
        self.missing: list[Missing] = []
        self.assumptions: list[Assumption] = []

    # --- bookkeeping -----------------------------------------------------------------------------------------

    def need(self, path: str, value: Any, question: str, placeholder: Any = 0) -> Any:
        if value is None:
            self.missing.append(Missing(path, question))
            return placeholder
        return value

    def asked(self, path: str) -> bool:
        """Whether ``path`` is a field :data:`ASKED` promotes; if so, record it as missing with its question."""
        question = ASKED.get(generic_path(path))
        if question is None or not self.promote or path in self.accepted:
            return False
        adult = re.match(r"adults\[(\d+)\]", path)
        child = re.match(r"children\[(\d+)\]", path)
        i = int(adult.group(1)) if adult else 0
        question = question.format(
            who="you" if i == 0 else "your spouse",
            whose="your" if i == 0 else "your spouse's",
            child=f"child {int(child.group(1)) + 1}" if child else "the child",
        )
        self.missing.append(Missing(path, question))
        return True

    def assume(self, path: str, value: Any, default: Any, note: str) -> Any:
        """``value``, or else ``default``: listed as an assumption, or for a field of :data:`ASKED` as missing."""
        if value is not None:
            return value
        if not self.asked(path):
            self.assumptions.append(Assumption(path, default, note))
        return default

    def absent(self, path: str, value: Any, note: str) -> bool:
        """Whether ``value`` is stated; when it is not, list it as taken not to exist (or, for a field of
        :data:`ASKED`, as missing)."""
        if value is None:
            if not self.asked(path):
                self.assumptions.append(Assumption(path, None, note, kind="absent"))
            return False
        return True

    # --- the household ---------------------------------------------------------------------------------------

    def build(self, meta: Mapping[str, Any]) -> dict[str, Any] | None:
        f = self.form
        state = self.need("state", f.state, "Which state do you live in?", "DEFAULT")
        adults = f.adults or []
        if not adults:
            self.need("adults", None, "How old are you, and are you married (and your spouse's age)?")
            return None
        self.adults = adults
        self.couple = len(adults) == 2
        self.ids = [f"adult{i + 1}" for i in range(len(adults))]
        self.ages = [
            self.need(f"adults[{i}].age", a.age, self.ask(i, "How old are you?", "How old is your spouse?"), 40)
            for i, a in enumerate(adults)
        ]
        self.works = [
            self.need(
                f"adults[{i}].work",
                a.work,
                self.ask(
                    i,
                    "Do you work for an employer, run a business, not work, or are you retired?",
                    "Does your spouse work for an employer, run a business, not work, or are they retired?",
                ),
                "not_working",
            )
            for i, a in enumerate(adults)
        ]
        self.pays = []
        for i, a in enumerate(adults):
            working = self.works[i] in ("employee", "self_employed")
            question = self.ask(i, "What do you earn a year?", "What does your spouse earn a year?")
            pay = self.need(f"adults[{i}].pay_annual", a.pay_annual, question) if working else 0
            self.pays.append(pay)
        self.retirement = self.retirement_ages()
        self.stops = [
            a.early_retirement_age if a.early_retirement_age is not None else self.retirement[i]
            for i, a in enumerate(adults)
        ]
        people = [self.person(i, state) for i in range(len(adults))]
        self.people = people
        self.children()
        self.accounts()
        self.social_security()
        self.housing()
        self.debts()
        self.insurance()
        events = self.events()
        self.spending()
        events += self.retirement_spending()
        spec: dict[str, Any] = {"spec_version": 1, "meta": self.meta(meta, state)}
        economy = self.economy()
        if economy is not None:
            spec["economy"] = economy
        spec["people"] = people
        if self.couple:
            spec["relationships"] = {"marriages": [{"spouses": list(self.ids), "filing_status": "joint"}]}
        if events:
            spec["events"] = events
        return spec

    def who(self, i: int) -> str:
        return "you" if i == 0 else "your spouse"

    def ask(self, i: int, you: str, spouse: str) -> str:
        return you if i == 0 else spouse

    def meta(self, given: Mapping[str, Any], state: str) -> dict[str, Any]:
        meta: dict[str, Any] = {"name": given.get("name", "Household from intake")}
        if given.get("description") is not None:
            meta["description"] = given["description"]
        meta["as_of"] = f"{self.S}-01"
        meta["start_year"] = self.S
        meta["end_year"] = self.S + (RUN_TO_AGE - min(self.ages))
        meta["seed"] = given.get("seed", 0)
        meta["default_state"] = state
        return meta

    def economy(self) -> dict[str, Any] | None:
        e = self.form.economy
        rates = {}
        if e is not None:
            for f in dataclasses.fields(e):
                if getattr(e, f.name) is not None:
                    rates[f.name] = getattr(e, f.name)
        if not rates:
            self.absent("economy", None, "no economy rates stated: the engine's packaged economy")
            return None
        return economy_block(rates)

    # --- people ----------------------------------------------------------------------------------------------

    def retirement_ages(self) -> list[float]:
        out: list[Any] = [None] * len(self.adults)
        for i, a in enumerate(self.adults):
            work = self.works[i]
            if work in ("employee", "self_employed"):
                out[i] = self.need(
                    f"adults[{i}].retirement_age",
                    a.retirement_age,
                    self.ask(i, "At what age do you plan to retire?", "At what age does your spouse plan to retire?"),
                    65,
                )
            elif work == "retired":
                out[i] = self.assume(
                    f"adults[{i}].retirement_age",
                    a.retirement_age,
                    self.ages[i],
                    "retirement age not stated: retired as of now",
                )
        for i, a in enumerate(self.adults):
            if out[i] is None:
                earners = [
                    j for j in range(len(self.adults)) if j != i and self.works[j] in ("employee", "self_employed")
                ]
                if earners:
                    j = earners[0]
                    default = self.ages[i] + (out[j] - self.ages[j])
                    note = "not working: stops being covered by the spouse's job when the spouse retires"
                else:
                    default, note = self.ages[i], "not working: retired as of now"
                out[i] = self.assume(f"adults[{i}].retirement_age", a.retirement_age, default, note)
        return out

    def person(self, i: int, state: str) -> dict[str, Any]:
        a = self.adults[i]
        at = f"adults[{i}]"
        month = self.assume(f"{at}.birth_month", a.birth_month, DEFAULTS["birth_month"], "birth month: January")
        gender = self.assume(f"{at}.sex", a.sex, DEFAULTS["sex"], "sex not stated: the mortality table blends both")
        person: dict[str, Any] = {
            "id": self.ids[i],
            "name": f"Adult {i + 1}",
            "age": self.ages[i],
            "birth": _birth(self.ages[i], month, self.S),
            "gender": gender,
            "state": state,
            "mortality": "stochastic",
            "accounts": [],
            "healthcare": {"medical_costs": True, "medicare": True},
            "retirement_age": self.retirement[i],
        }
        if self.works[i] == "employee":
            person["jobs"] = [self.job(i)]
        elif self.works[i] == "self_employed":
            business: dict[str, Any] = {
                "id": f"business{i + 1}",
                "business": f"Business {_LETTERS[i]}",
                "net_profit_annual": self.pays[i],
                "growth_pct": "economy",
            }
            person["self_employment"] = business
            person["estimated_payments"] = {"policy": "current_year"}
        if a.early_retirement_age is None and self.works[i] in ("employee", "self_employed"):
            self.absent(f"{at}.early_retirement_age", None, "no early retirement planned")
        return person

    def job(self, i: int) -> dict[str, Any]:
        a = self.adults[i]
        at = f"adults[{i}]"
        job: dict[str, Any] = {
            "id": f"job{i + 1}",
            "company": f"Employer {_LETTERS[i]}",
            "salary_annual": self.pays[i],
            "raise_pct": "economy",
            "payroll": {"withholding": "w4_default"},
        }
        if (
            self.absent(f"{at}.health_premium_monthly", a.health_premium_monthly, "no health premium through payroll")
            and a.health_premium_monthly
        ):
            job["payroll"]["health_premium_monthly"] = a.health_premium_monthly
        if a.employer_hsa_annual is not None:
            job["payroll"]["hsa_employer_annual"] = a.employer_hsa_annual
        elif a.hsa is not None:
            self.absent(f"{at}.employer_hsa_annual", None, "no employer HSA contribution")
        if self.absent(f"{at}.bonus_pct", a.bonus_pct, "no bonus") and a.bonus_pct:
            job["bonus_pct"] = a.bonus_pct
            if a.bonus_range_pct is not None:
                job["bonus_range_pct"] = list(a.bonus_range_pct)
            else:
                self.absent(f"{at}.bonus_range_pct", None, "no bonus range: the target bonus every year")
        if self.absent(f"{at}.stock", a.stock, "no stock pay"):
            job["stock_plan"] = self.stock_plan(i, a.stock)
        return job

    def stock_plan(self, i: int, s: Stock) -> dict[str, Any]:
        at = f"adults[{i}].stock"
        years = self.assume(
            f"{at}.vesting_years", s.vesting_years, DEFAULTS["stock_vesting_years"], "grants vest over 4 years"
        )
        schedule = _vesting(years)
        plan: dict[str, Any] = {
            "refresher_value": self.assume(f"{at}.refresher_annual", s.refresher_annual, 0, "no yearly grant"),
            "vesting_schedule_pct": list(schedule),
        }
        if self.absent(f"{at}.grants", s.grants, "no earlier grants still vesting") and s.grants:
            plan["existing_grants"] = [
                {
                    "grant_year": self.need(
                        f"{at}.grants[{n}].year", g.year, "When was this stock grant made?", self.S - 1
                    ),
                    "value": self.need(f"{at}.grants[{n}].value", g.value, "What was this stock grant worth?"),
                    "vesting_schedule_pct": list(schedule),
                }
                for n, g in enumerate(s.grants)
            ]
        if s.espp_discount_pct is not None or s.espp_contribution_pct is not None:
            plan["espp_discount_pct"] = self.need(
                f"{at}.espp_discount_pct", s.espp_discount_pct, "What discount does the stock purchase plan give?"
            )
            plan["espp_contribution_pct"] = self.assume(
                f"{at}.espp_contribution_pct",
                s.espp_contribution_pct,
                DEFAULTS["espp_contribution_pct"],
                "5% of pay into the stock purchase plan",
            )
        return plan

    # --- children --------------------------------------------------------------------------------------------

    def children(self) -> None:
        kids = self.form.children
        self.kids: list[dict[str, Any]] = []
        if kids is None:
            self.absent("children", None, "no children mentioned: none")
            return
        for n, c in enumerate(kids):
            at = f"children[{n}]"
            if c.age is None and c.due_year is None:
                self.need(f"{at}.age", None, f"How old is child {n + 1}?")
                birth_year = self.S
            else:
                birth_year = self.S - c.age if c.age is not None else c.due_year
            child: dict[str, Any] = {"id": f"child{n + 1}", "name": f"Child {n + 1}", "birth_year": birth_year}
            if self.absent(f"{at}.birth_month", c.birth_month, "birth month: January"):
                child["birth_month"] = c.birth_month
            if self.absent(f"{at}.annual_cost", c.annual_cost, "child costs: the engine's default bands by age"):
                child["cost_override_annual"] = c.annual_cost
            if self.absent(f"{at}.college_annual", c.college_annual, "college cost: the engine's default band"):
                child["college_cost_annual"] = c.college_annual
            if c.care_annual is not None:
                child["care_expenses_annual"] = c.care_annual
            self.kids.append(child)
        if self.kids:
            self.people[0]["children"] = self.kids

    # --- accounts --------------------------------------------------------------------------------------------

    def allocation(self) -> dict[str, float] | None:
        if hasattr(self, "_allocation"):
            return self._allocation
        a = self.form.allocation
        result = None
        if a is None or all(v is None for v in (a.equity_pct, a.bond_pct, a.cash_pct)):
            self.absent("allocation", None, "no stock and bond mix stated: the engine's default mix")
        else:
            given = {"equity": a.equity_pct, "bond": a.bond_pct, "cash": a.cash_pct}
            rest = 100 - sum(v for v in given.values() if v is not None)
            if given["bond"] is None:
                given["bond"] = self.assume("allocation.bond_pct", None, rest, "the rest of the mix in bonds")
                given["cash"] = 0 if given["cash"] is None else given["cash"]
            elif given["cash"] is None:
                given["cash"] = self.assume("allocation.cash_pct", None, rest, "the rest of the mix in cash")
            if given["equity"] is None:
                given["equity"] = self.assume(
                    "allocation.equity_pct", None, 100 - given["bond"] - given["cash"], "the rest of the mix in stocks"
                )
            result = {k: v for k, v in given.items() if v}
        self._allocation = result
        return result

    def with_allocation(self, account: dict[str, Any]) -> dict[str, Any]:
        allocation = self.allocation()
        if allocation is not None:
            account["allocation_pct"] = dict(allocation)
        return account

    def accounts(self) -> None:
        f = self.form
        cash = f.cash or Cash()
        first = self.people[0]
        checking: dict[str, Any] = {
            "kind": "bank",
            "id": "checking",
            "company": "Example Bank",
            "type": "Checking",
            "balance": self.need(
                "cash.checking_balance", cash.checking_balance, "How much is in your checking account?"
            ),
        }
        if self.absent(
            "cash.checking_interest_pct", cash.checking_interest_pct, "checking interest: the economy's cash yield"
        ):
            checking["interest_pct"] = cash.checking_interest_pct
        checking["primary"] = True
        if self.couple:
            checking["joint"] = True
        first["accounts"].append(checking)
        self.contribution_plans: list[list[dict[str, Any]]] = [[] for _ in self.people]
        counters = {"roth": 0, "hsa": 0, "pension": 0}
        for i, a in enumerate(self.adults):
            self.adult_accounts(i, a, counters)
        if f.brokerage is None:
            self.absent("brokerage", None, "no taxable brokerage account")
        if f.bonds is None:
            self.absent("bonds", None, "no CDs, Treasuries, I bonds or bond funds")
        savings_needed = f.brokerage is None or cash.savings_balance is not None
        if savings_needed:
            if cash.savings_balance is None:
                self.assume(
                    "cash.savings_balance", None, 0, "no savings account stated: one opened at 0 for the yearly sweep"
                )
            savings: dict[str, Any] = {
                "kind": "bank",
                "id": "savings",
                "company": "Example Savings",
                "type": "Savings",
                "balance": cash.savings_balance if cash.savings_balance is not None else 0,
            }
            note = "savings interest: the economy's cash yield"
            # Asked of an account opened empty too: every year's spare cash is swept into it.
            if self.absent("cash.savings_interest_pct", cash.savings_interest_pct, note):
                savings["interest_pct"] = cash.savings_interest_pct
            if self.couple:
                savings["joint"] = True
            self.insert_before_pension(first, savings)
        for i, plans in enumerate(self.contribution_plans):
            if plans:
                self.people[i]["contribution_plans"] = plans
        living = self.living_estimate()
        floor = self.assume(
            "cash.keep_in_checking",
            cash.keep_in_checking,
            _round(living / 12 * DEFAULTS["cash_floor_months"]),
            "cash kept in checking: 3 months of living spending",
        )
        first["savings_policy"] = {
            "cash_floor": floor,
            "sweep_to": "brokerage1" if f.brokerage is not None else "savings",
            "source_bank": "checking",
        }

    def living_estimate(self) -> float:
        s = self.form.spending
        return s.living_annual if s is not None and s.living_annual is not None else 0

    @staticmethod
    def insert_before_pension(person: dict[str, Any], account: dict[str, Any]) -> None:
        accounts = person["accounts"]
        at = next((n for n, acct in enumerate(accounts) if acct["kind"] == "pension"), len(accounts))
        accounts.insert(at, account)

    def adult_accounts(self, i: int, a: Adult, counters: dict[str, int]) -> None:
        f = self.form
        at = f"adults[{i}]"
        person = self.people[i]
        accounts = person["accounts"]
        if a.k401 is not None:
            k = a.k401
            account: dict[str, Any] = {
                "kind": "401k",
                "id": f"k401_{i + 1}",
                "job": f"job{i + 1}",
                "pretax_balance": self.need(
                    f"{at}.k401.pretax_balance", k.pretax_balance, f"How much is in {self.whose(i)} 401(k)?"
                ),
                "roth_balance": self.assume(f"{at}.k401.roth_balance", k.roth_balance, 0, "no Roth 401(k) money"),
            }
            self.with_allocation(account)
            account["pretax_contrib_pct"] = self.assume(
                f"{at}.k401.pretax_contrib_pct", k.pretax_contrib_pct, 0, "no pre-tax 401(k) deferral"
            )
            if k.roth_contrib_pct is not None:
                account["roth_contrib_pct"] = k.roth_contrib_pct
            if self.absent(f"{at}.k401.match", k.match, "no employer match") and k.match:
                account["match_tiers"] = [
                    {
                        "match_pct": self.need(
                            f"{at}.k401.match[{n}].match_pct", t.match_pct, "What percent does the employer match?"
                        ),
                        "up_to_pay_pct": self.need(
                            f"{at}.k401.match[{n}].up_to_pay_pct",
                            t.up_to_pay_pct,
                            "Up to what percent of pay is matched?",
                        ),
                    }
                    for n, t in enumerate(k.match)
                ]
            accounts.append(account)
        if a.ira is not None:
            ira = self.with_allocation(
                {
                    "kind": "traditional_ira",
                    "id": f"ira_{i + 1}",
                    "balance": self.need(f"{at}.ira.balance", a.ira.balance, f"How much is in {self.whose(i)} IRA?"),
                }
            )
            accounts.append(ira)
            if a.ira.sep_contrib_pct is not None and "self_employment" in person:
                person["self_employment"]["sep_ira_contrib_pct"] = a.ira.sep_contrib_pct
                person["self_employment"]["sep_account"] = ira["id"]
        if a.roth_ira is not None:
            counters["roth"] += 1
            roth_id = f"roth{counters['roth']}"
            accounts.append(
                self.with_allocation(
                    {
                        "kind": "roth_ira",
                        "id": roth_id,
                        "balance": self.need(
                            f"{at}.roth_ira.balance", a.roth_ira.balance, f"How much is in {self.whose(i)} Roth IRA?"
                        ),
                    }
                )
            )
            if a.roth_ira.max_out:
                self.contribution_plans[i].append({"account": roth_id, "max_out": True})
            elif a.roth_ira.contribution_annual is not None:
                self.contribution_plans[i].append({"account": roth_id, "amount_annual": a.roth_ira.contribution_annual})
            else:
                self.absent(f"{at}.roth_ira.contribution_annual", None, "no Roth IRA contributions")
        if i == 0 and f.brokerage is not None:
            accounts.append(self.brokerage(f.brokerage))
        hsa_plan = None
        if a.hsa is not None:
            counters["hsa"] += 1
            hsa_id = f"hsa{counters['hsa']}"
            default = "family" if (self.couple or self.kids) else "individual"
            accounts.append(
                self.with_allocation(
                    {
                        "kind": "hsa",
                        "id": hsa_id,
                        "coverage": self.assume(
                            f"{at}.hsa.coverage", a.hsa.coverage, default, "HSA coverage from who is in the household"
                        ),
                        "balance": self.need(
                            f"{at}.hsa.balance", a.hsa.balance, f"How much is in {self.whose(i)} HSA?"
                        ),
                    }
                )
            )
            if self.absent(f"{at}.hsa.contribution_annual", a.hsa.contribution_annual, "no own HSA contributions"):
                hsa_plan = {"account": hsa_id, "amount_annual": a.hsa.contribution_annual}
                if self.works[i] == "employee":
                    hsa_plan["source"] = "payroll"
        if i == 0:
            for n, b in enumerate(f.bonds or []):
                accounts.append(self.bond(n, b))
            for n, c in enumerate(f.children or []):
                if c.plan_529_balance is None and c.plan_529_contribution_annual is None:
                    continue
                child_id = f"child{n + 1}"
                account_id = f"plan529_{child_id}"
                accounts.append(
                    self.with_allocation(
                        {
                            "kind": "529",
                            "id": account_id,
                            "beneficiary": child_id,
                            "balance": self.assume(
                                f"children[{n}].plan_529_balance", c.plan_529_balance, 0, "529 plan opened at 0"
                            ),
                        }
                    )
                )
                if c.plan_529_contribution_annual is not None:
                    self.contribution_plans[0].append(
                        {"account": account_id, "amount_annual": c.plan_529_contribution_annual}
                    )
        if a.pension is not None:
            counters["pension"] += 1
            accounts.append(self.pension(i, a.pension, counters["pension"]))
        if hsa_plan is not None:
            self.contribution_plans[i].append(hsa_plan)
        for name, label in (
            ("k401", "401(k)"),
            ("ira", "IRA"),
            ("roth_ira", "Roth IRA"),
            ("hsa", "HSA"),
            ("pension", "pension"),
        ):
            if getattr(a, name) is None and not (name == "k401" and self.works[i] != "employee"):
                self.absent(f"{at}.{name}", None, f"no {label}")

    def whose(self, i: int) -> str:
        return "your" if i == 0 else "your spouse's"

    def brokerage(self, b: Brokerage) -> dict[str, Any]:
        if b.lots:
            lots = []
            for n, lot in enumerate(b.lots):
                item: dict[str, Any] = {
                    "value": self.need(f"brokerage.lots[{n}].value", lot.value, "What is this tax lot worth?"),
                    "cost_basis": self.need(
                        f"brokerage.lots[{n}].cost_basis", lot.cost_basis, "What was paid for this tax lot?"
                    ),
                }
                if lot.acquired_year is not None:
                    item["acquired_year"] = lot.acquired_year
                lots.append(item)
        else:
            value = self.need("brokerage.value", b.value, "What is the brokerage account worth?")
            basis = self.assume("brokerage.cost_basis", b.cost_basis, value, "cost basis: the value (no gain to tax)")
            lots = [{"value": value, "cost_basis": basis}]
        account: dict[str, Any] = {
            "kind": "brokerage",
            "id": "brokerage1",
            "company": "Example Brokerage",
            "lots": lots,
        }
        self.with_allocation(account)
        if self.absent("brokerage.dividend_yield_pct", b.dividend_yield_pct, "no dividends") and b.dividend_yield_pct:
            account["dividend_yield_pct"] = b.dividend_yield_pct
        if self.couple:
            account["joint"] = True
        return account

    def bond(self, n: int, b: Bond) -> dict[str, Any]:
        at = f"bonds[{b.instrument or n}]"
        instrument = b.instrument or "cd"
        holding: dict[str, Any] = {
            "kind": "fixed_income",
            "id": f"fixed{n + 1}",
            "instrument": instrument,
            "name": _INSTRUMENT_NAMES[instrument],
            "face": self.need(f"{at}.face", b.face, "How much is in this holding?"),
            "rate_pct": self.need(f"{at}.rate_pct", b.rate_pct, "What rate does this holding pay?"),
        }
        if instrument in ("cd", "treasury"):
            holding["maturity"] = self.need(f"{at}.maturity", b.maturity, "When does it mature?", f"{self.S + 1}-01")
        if instrument == "cd":
            holding["early_withdrawal_penalty_months"] = self.assume(
                f"{at}.penalty_months",
                b.penalty_months,
                DEFAULTS["cd_penalty_months"],
                "early-withdrawal penalty: 3 months of interest",
            )
        elif instrument == "i_bond":
            if self.absent(f"{at}.purchased", b.purchased, "purchase month: the start of the run"):
                holding["purchased"] = b.purchased
        elif instrument == "bond_fund":
            holding["cost_basis"] = self.assume(
                f"{at}.cost_basis", b.cost_basis, holding["face"], "cost basis: the value (no gain to tax)"
            )
        return holding

    def pension(self, i: int, p: Pension, n: int) -> dict[str, Any]:
        at = f"adults[{i}].pension"
        account: dict[str, Any] = {"kind": "pension", "id": f"pension{n}", "company": f"Employer {_LETTERS[i]}"}
        in_pay = p.multiplier_pct is None and (
            p.benefit_annual is not None or self.works[i] not in ("employee", "self_employed")
        )
        if not in_pay and self.works[i] == "employee":
            account["job"] = f"job{i + 1}"
        account["vesting_years"] = self.assume(
            f"{at}.vesting_years", p.vesting_years, DEFAULTS["pension_vesting_years"], "vests after 5 years"
        )
        if in_pay:
            account["years_of_service"] = self.assume(
                f"{at}.years_of_service", p.years_of_service, account["vesting_years"], "vested"
            )
            account["benefit_annual"] = self.need(
                f"{at}.benefit_annual", p.benefit_annual, "How much does the pension pay a year?"
            )
            start = self.assume(f"{at}.start_age", p.start_age, self.retirement[i], "starts at retirement")
        else:
            account["years_of_service"] = self.need(
                f"{at}.years_of_service", p.years_of_service, "How many years of service does the pension count so far?"
            )
            account["benefit_multiplier_pct"] = self.need(
                f"{at}.multiplier_pct", p.multiplier_pct, "What percent of final pay does each year earn?"
            )
            account["final_salary_annual"] = self.assume(
                f"{at}.final_salary_annual", p.final_salary_annual, self.pays[i], "final salary: today's pay"
            )
            start = self.assume(
                f"{at}.start_age",
                p.start_age,
                max(self.retirement[i], EARLIEST_CLAIM_AGE),
                "starts at retirement, not before 62",
            )
        account["start_age"] = start
        account["cola_pct"] = self.assume(f"{at}.cola_pct", p.cola_pct, 0.0, "no cost-of-living increase")
        if p.survivor_pct is None and not self.couple:  # nobody to pass it to: not asked
            self.assumptions.append(Assumption(f"{at}.survivor_pct", None, "no survivor benefit", kind="absent"))
        elif self.absent(f"{at}.survivor_pct", p.survivor_pct, "no survivor benefit"):
            account["survivor_pct"] = p.survivor_pct
        return account

    # --- Social Security -------------------------------------------------------------------------------------

    def social_security(self) -> None:
        for i, a in enumerate(self.adults):
            at = f"adults[{i}].social_security"
            s = a.social_security or SocialSecurityFacts()
            age = self.ages[i]
            claim = self.assume(
                f"{at}.claim_age",
                s.claim_age,
                min(70, max(EARLIEST_CLAIM_AGE, self.stops[i])),
                "claims at retirement, not before 62 or after 70",
            )
            ss: dict[str, Any] = {"fra_from_birth_year": True, "claim_age": claim}
            own = True
            not_yet = s.career_start_age is not None and s.career_start_age >= age
            if s.earnings_record is not None:
                ss["earnings_history"] = dict(s.earnings_record)
                own = bool(s.earnings_record)
            elif not_yet:
                own = False
            elif self.works[i] == "employee":
                start = self.assume(
                    f"{at}.career_start_age",
                    s.career_start_age,
                    DEFAULTS["career_start_age"],
                    "covered work since 22 at today's pay",
                )
                if age > start:
                    ss["assumed_career_start_age"] = start
                else:
                    own = False
            elif s.final_pay_annual is not None or self.works[i] == "self_employed":
                start = self.assume(
                    f"{at}.career_start_age", s.career_start_age, DEFAULTS["career_start_age"], "covered work since 22"
                )
                final = self.assume(
                    f"{at}.final_pay_annual",
                    s.final_pay_annual,
                    self.pays[i],
                    "earnings record at today's business profit",
                )
                default_end = (self.retirement[i] - 1) if self.works[i] == "retired" else age - 1
                end = self.assume(
                    f"{at}.career_end_age", s.career_end_age, int(default_end), "worked until the year before retiring"
                )
                history = synthesize_earnings(final, start, end, age, self.S)
                if history:
                    ss["earnings_history"] = history
                else:
                    own = False
            else:
                own = False
            spousal = s.spousal_benefit
            if spousal is None and self.couple and not own:
                spousal = self.assume(f"{at}.spousal_benefit", None, True, "no own work record: the spousal benefit")
            if s.earnings_record is None and not not_yet and not own and not spousal and self.works[i] == "retired":
                self.need(
                    f"{at}.final_pay_annual",
                    None,
                    self.ask(
                        i,
                        "What did you earn a year in your last working years (for Social Security)?",
                        "What did your spouse earn a year in their last working years?",
                    ),
                )
            if spousal:
                ss["spousal_benefit"] = True
            self.people[i]["social_security"] = ss

    # --- home and debts --------------------------------------------------------------------------------------

    def home_expenses(
        self,
        at: str,
        value: float,
        tax: float | None,
        insurance: float | None,
        maintenance: float | None,
        hoa: float | None,
    ) -> dict[str, Any]:
        expenses: dict[str, Any] = {
            "property_tax_pct": self.assume(
                f"{at}.property_tax_pct", tax, DEFAULTS["property_tax_pct"], "property tax: 1% of value a year"
            ),
            "insurance_pct": self.assume(
                f"{at}.insurance_pct", insurance, DEFAULTS["home_insurance_pct"], "home insurance: 0.5% of value a year"
            ),
            "maintenance_annual": self.assume(
                f"{at}.maintenance_annual",
                maintenance,
                _round(value * DEFAULTS["maintenance_share"]),
                "upkeep: 1% of value a year",
            ),
            "maintenance_growth_pct": "economy",
        }
        if self.absent(f"{at}.hoa_monthly", hoa, "no HOA dues") and hoa:
            expenses["hoa_monthly"] = hoa
            expenses["hoa_growth_pct"] = "economy"
        return expenses

    def housing(self) -> None:
        h = self.form.housing
        first = self.people[0]
        if h is None or h.kind is None:
            self.need("housing.kind", None, "Do you rent or own your home?")
            return
        if h.kind == "rent":
            first["housing"] = [
                {
                    "kind": "rental",
                    "id": "rental1",
                    "name": "Apartment",
                    "rent_monthly": self.need("housing.rent_monthly", h.rent_monthly, "What is your rent a month?"),
                    "rent_growth_pct": "economy",
                }
            ]
            return
        value = self.need("housing.home_value", h.home_value, "What is your home worth?")
        price = self.assume("housing.purchase_price", h.purchase_price, value, "purchase price: today's value")
        home: dict[str, Any] = {
            "kind": "home",
            "id": "home1",
            "name": "Home",
            "purchase_price": price,
            "current_value": value,
            "expenses": self.home_expenses(
                "housing", value, h.property_tax_pct, h.insurance_pct, h.maintenance_annual, h.hoa_monthly
            ),
        }
        if h.mortgage is None and h.has_mortgage is None:
            self.need("housing.has_mortgage", None, "Is there a mortgage on the home?")
        elif h.mortgage is not None or h.has_mortgage:
            mortgage = self.loan_terms("housing.mortgage", h.mortgage or Mortgage(), "mortgage")
            if h.down_payment is not None:
                home["down_payment"] = h.down_payment
            elif "original_amount" in mortgage:
                home["down_payment"] = self.assume(
                    "housing.down_payment",
                    None,
                    max(0, price - mortgage["original_amount"]),
                    "down payment: the price less the amount borrowed",
                )
            else:
                self.absent("housing.down_payment", None, "down payment not stated: none")
            home["mortgage"] = mortgage
        first["housing"] = [home]

    def loan_terms(self, at: str, loan: Any, what: str, *, months: bool = False, default_term: int = 30) -> dict:
        terms: dict[str, Any] = {}
        if loan.original_amount is not None:
            terms["original_amount"] = loan.original_amount
            terms["rate_pct"] = self.need(f"{at}.rate_pct", loan.rate_pct, f"What is the {what}'s interest rate?")
            if months:
                terms["term_months"] = self.assume(
                    f"{at}.term_months", loan.term_months, default_term, f"{default_term}-month term"
                )
            else:
                terms["term_years"] = self.assume(
                    f"{at}.term_years", loan.term_years, default_term, f"{default_term}-year term"
                )
            terms["origination"] = self.need(
                f"{at}.origination", loan.origination, f"When was the {what} taken out?", f"{self.S - 1}-01"
            )
        else:
            terms["balance"] = self.need(f"{at}.balance", loan.balance, f"How much is owed on the {what}?")
            terms["rate_pct"] = self.need(f"{at}.rate_pct", loan.rate_pct, f"What is the {what}'s interest rate?")
            terms["remaining_months"] = self.need(
                f"{at}.months_left", loan.months_left, f"How many months are left on the {what}?", 12
            )
        return terms

    def debts(self) -> None:
        debts = self.form.debts
        if debts is None:
            self.absent("debts", None, "no debts mentioned besides any mortgage: none")
            return
        out = []
        for d in sorted(debts, key=lambda d: d.kind or ""):
            at = f"debts[{d.kind}]"
            if d.kind == "credit_card":
                balance = self.need(f"{at}.balance", d.balance, "How much is owed on the credit card?")
                card: dict[str, Any] = {
                    "kind": "credit_card",
                    "id": "credit_card",
                    "name": "Example Card",
                    "credit_limit": self.assume(
                        f"{at}.credit_limit", d.credit_limit, balance, "credit limit: the balance"
                    ),
                    "balance": balance,
                    "rate_pct": self.need(f"{at}.rate_pct", d.rate_pct, "What is the card's interest rate?"),
                }
                if d.payment_monthly is not None:
                    card["payment_strategy"] = "fixed"
                    card["payment_monthly"] = d.payment_monthly
                else:
                    card["payment_strategy"] = self.assume(
                        f"{at}.payment_monthly", None, "minimum", "pays the minimum each month"
                    )
                out.append(card)
            elif d.kind == "student_loan":
                loan: dict[str, Any] = {"kind": "student", "id": "student_loan"}
                if self.absent(f"{at}.loan_type", d.loan_type, "loan type: unknown"):
                    loan["loan_type"] = d.loan_type
                loan["school"] = "Example University"
                loan.update(self.loan_terms(at, d, "student loan", default_term=DEFAULTS["student_term_years"]))
                out.append(loan)
            elif d.kind == "car_loan":
                loan = {"kind": "car", "id": "car_loan", "name": "Car"}
                loan.update(self.loan_terms(at, d, "car loan", months=True, default_term=DEFAULTS["car_term_months"]))
                out.append(loan)
        if out:
            self.people[0]["debts"] = out

    # --- insurance -------------------------------------------------------------------------------------------

    def insurance(self) -> None:
        for i, a in enumerate(self.adults):
            at = f"adults[{i}]"
            person = self.people[i]
            policies: list[dict[str, Any]] = []
            later: list[dict[str, Any]] = []
            plan = a.marketplace_plan
            if plan is None and self.stops[i] < MEDICARE_AGE and self.ages[i] < MEDICARE_AGE:
                if not self.asked(f"{at}.marketplace_plan"):
                    note = "stops work before 65: marketplace cover until Medicare at the default premium"
                    self.assumptions.append(Assumption(f"{at}.marketplace_plan", "default", note))
                    plan = MarketplacePlan()
            elif plan is None:
                # Not asked: without a stop before 65 no marketplace cover is needed.
                self.assumptions.append(Assumption(f"{at}.marketplace_plan", None, "no marketplace cover", "absent"))
            if plan is not None:
                policy = self.marketplace(i, plan)
                # Cover in force now is listed first when it is the household's coverage (this adult and the first
                # both under 65), after the other policies otherwise: the order the generator writes.
                first = "coverage_start_age" not in policy and max(self.ages[0], self.ages[i]) < MEDICARE_AGE
                (policies if first else later).append(policy)
            if self.absent(f"{at}.life_insurance", a.life_insurance, "no life insurance"):
                policies.append(self.life(i, a.life_insurance))
            if self.absent(f"{at}.disability_insurance", a.disability_insurance, "no disability insurance"):
                policies.append(self.disability(i, a.disability_insurance))
            if self.absent(f"{at}.ltc_insurance", a.ltc_insurance, "no long-term-care insurance"):
                policies.append(self.ltc(i, a.ltc_insurance))
                person["healthcare"]["long_term_care"] = True
                person["healthcare"]["medicaid"] = True
            policies += later
            if policies:
                person["insurance"] = policies

    def marketplace(self, i: int, m: MarketplacePlan) -> dict[str, Any]:
        at = f"adults[{i}].marketplace_plan"
        premium = self.assume(
            f"{at}.premium_annual",
            m.premium_annual,
            DEFAULTS["marketplace_premium_annual"],
            "marketplace premium: 8,000 a year",
        )
        policy: dict[str, Any] = {
            "kind": "health",
            "company": "Example Health",
            "premium_annual": premium,
            "coverage_amount": 1_000_000,
            "deductible": self.assume(
                f"{at}.deductible", m.deductible, DEFAULTS["marketplace_deductible"], "deductible: 3,500"
            ),
            "oop_max_annual": self.assume(
                f"{at}.oop_max_annual",
                m.oop_max_annual,
                DEFAULTS["marketplace_oop_max_annual"],
                "out-of-pocket maximum: 8,000",
            ),
            "coinsurance_pct": 20,
            "coverage_end_age": MEDICARE_AGE - 1,
            "marketplace": {
                "slcsp_monthly": self.assume(
                    f"{at}.benchmark_monthly",
                    m.benchmark_monthly,
                    _round(premium / 12, 10),
                    "benchmark premium: the plan's own",
                ),
                "advance_monthly": "estimate",
            },
        }
        if not m.covered_now:
            default_start = max(self.ages[i], self.stops[i])
            start = self.assume(f"{at}.start_age", m.start_age, default_start, "cover starts when work stops")
            if start > self.ages[i]:
                policy["coverage_start_age"] = int(start) if float(start).is_integer() else start
        return policy

    def life(self, i: int, p: LifePolicy) -> dict[str, Any]:
        at = f"adults[{i}].life_insurance"
        kind = self.need(f"{at}.policy", p.policy, "Is the life insurance term or whole life?", "term")
        policy: dict[str, Any] = {
            "kind": "life",
            "policy": kind,
            "death_benefit": self.need(f"{at}.death_benefit", p.death_benefit, "What does the life policy pay out?"),
            "premium_monthly": self.need(
                f"{at}.premium_monthly", p.premium_monthly, "What is the life insurance premium a month?"
            ),
        }
        if kind == "term":
            policy["term_years"] = self.assume(
                f"{at}.term_years", p.term_years, DEFAULTS["life_term_years"], "a 20-year term"
            )
            policy["issue_year"] = self.assume(f"{at}.issue_year", p.issue_year, self.S, "issued this year")
        else:
            policy["issue_year"] = self.assume(f"{at}.issue_year", p.issue_year, self.S, "issued this year")
            policy["cash_value"] = self.assume(f"{at}.cash_value", p.cash_value, 0, "no cash value yet")
            policy["cash_value_growth_pct"] = self.assume(
                f"{at}.cash_value_growth_pct",
                p.cash_value_growth_pct,
                DEFAULTS["whole_life_growth_pct"],
                "cash value grows 3%",
            )
            policy["loan_interest_pct"] = self.assume(
                f"{at}.loan_interest_pct", p.loan_interest_pct, DEFAULTS["whole_life_loan_pct"], "policy loans at 6%"
            )
        if self.couple:
            policy["beneficiary"] = self.ids[1 - i]
        return policy

    def disability(self, i: int, d: Disability) -> dict[str, Any]:
        at = f"adults[{i}].disability_insurance"
        pct = self.assume(f"{at}.benefit_pct", d.benefit_pct, DEFAULTS["disability_benefit_pct"], "replaces 60% of pay")
        policy: dict[str, Any] = {
            "kind": "disability",
            "company": "Example Insurer",
            "premium_annual": self.need(
                f"{at}.premium_annual", d.premium_annual, "What is the disability premium a year?"
            ),
            "coverage_amount": self.assume(
                f"{at}.coverage_amount",
                d.coverage_amount,
                _round(self.pays[i] * pct / 100),
                "covers the stated share of pay",
            ),
            "benefit_pct": pct,
        }
        if self.absent(f"{at}.benefit_max_monthly", d.benefit_max_monthly, "no monthly cap on the benefit"):
            policy["benefit_max_monthly"] = d.benefit_max_monthly
        policy["elimination_months"] = self.assume(
            f"{at}.elimination_months", d.elimination_months, DEFAULTS["elimination_months"], "a 3-month wait"
        )
        policy["coverage_end_age"] = self.assume(
            f"{at}.coverage_end_age", d.coverage_end_age, DEFAULTS["disability_end_age"], "cover ends at 65"
        )
        return policy

    def ltc(self, i: int, c: LongTermCare) -> dict[str, Any]:
        at = f"adults[{i}].ltc_insurance"
        return {
            "kind": "ltc",
            "company": "Example Insurer",
            "premium_annual": self.need(
                f"{at}.premium_annual", c.premium_annual, "What is the long-term-care premium a year?"
            ),
            "coverage_amount": self.need(
                f"{at}.benefit_annual", c.benefit_annual, "What does the long-term-care policy pay a year?"
            ),
            "elimination_months": self.assume(
                f"{at}.elimination_months", c.elimination_months, DEFAULTS["elimination_months"], "a 3-month wait"
            ),
            "benefit_growth_pct": self.assume(
                f"{at}.benefit_growth_pct", c.benefit_growth_pct, 0, "the benefit does not grow"
            ),
        }

    # --- events ----------------------------------------------------------------------------------------------

    def events(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        used: dict[str, int] = {}

        def add(event: dict[str, Any]) -> None:
            base = event["id"]
            used[base] = used.get(base, 0) + 1
            if used[base] > 1:
                event["id"] = f"{base}_{used[base]}"
            events.append(event)

        plans = self.form.plans or Plans()
        if self.form.plans is None:
            self.absent("plans", None, "no planned home purchase or large cost")
        if plans.home_purchase is not None:
            add(self.home_plan(plans.home_purchase))
        for i, a in enumerate(self.adults):
            at = f"adults[{i}]"
            pid = self.ids[i]
            job_id = f"job{i + 1}" if self.works[i] == "employee" else f"business{i + 1}"
            if a.pay_change is not None:
                add(
                    {
                        "id": "job_change",
                        "at": {
                            "year": self.need(
                                f"{at}.pay_change.year",
                                a.pay_change.year,
                                "In what year does the pay change?",
                                self.S + 1,
                            )
                        },
                        "person": pid,
                        "name": "Change of pay",
                        "action": "change_job",
                        "job": job_id,
                        "salary_annual": self.need(
                            f"{at}.pay_change.pay_annual", a.pay_change.pay_annual, "What will the new pay be?"
                        ),
                    }
                )
            if a.job_end is not None:
                e = a.job_end
                reason = self.assume(f"{at}.job_end.reason", e.reason, "leaves", "leaves the job")
                names = {
                    "laid_off": "Laid off",
                    "closes_business": "Close the business for a salaried job",
                    "leaves": "Leave the job",
                }
                event: dict[str, Any] = {
                    "id": "leave_job",
                    "at": {
                        "year": self.need(f"{at}.job_end.year", e.year, "In what year does the job end?", self.S + 1),
                        "month": self.assume(f"{at}.job_end.month", e.month, DEFAULTS["job_change_month"], "January"),
                    },
                    "person": pid,
                    "name": names[reason],
                    "action": "change_job",
                    "job": job_id,
                    "stop": True,
                }
                if self.absent(f"{at}.job_end.severance", e.severance, "no severance") and e.severance:
                    event["severance"] = e.severance
                add(event)
                if a.next_job is not None:
                    n = a.next_job
                    add(
                        {
                            "id": "next_job",
                            "at": {
                                "year": self.need(
                                    f"{at}.next_job.year", n.year, "When does the next job start?", self.S + 1
                                ),
                                "month": self.assume(
                                    f"{at}.next_job.month", n.month, DEFAULTS["job_change_month"], "January"
                                ),
                            },
                            "person": pid,
                            "name": "Start a new job",
                            "action": "change_job",
                            "new_job": {
                                "id": f"job{i + 1}b",
                                "company": f"Employer {_LETTERS[i + 2]}",
                                "salary_annual": self.need(
                                    f"{at}.next_job.pay_annual", n.pay_annual, "What will the next job pay a year?"
                                ),
                                "raise_pct": "economy",
                                "payroll": {"withholding": "w4_default"},
                            },
                        }
                    )
                else:
                    self.absent(f"{at}.next_job", None, "no next job")
        if plans.one_time_expense is not None:
            e = plans.one_time_expense
            add(
                {
                    "id": "large_expense",
                    "at": {
                        "year": self.need(
                            "plans.one_time_expense.year", e.year, "In what year is the cost?", self.S + 1
                        )
                    },
                    "person": self.ids[0],
                    "name": "A large one-time cost",
                    "action": "one_time_expense",
                    "amount": self.need("plans.one_time_expense.amount", e.amount, "How large is the cost?"),
                }
            )
        if plans.recurring_expense is not None:
            e = plans.recurring_expense
            first = self.need(
                "plans.recurring_expense.first_year", e.first_year, "In what year does the cost start?", self.S + 1
            )
            add(
                {
                    "id": "large_expense",
                    "at": {"year": first},
                    "person": self.ids[0],
                    "name": "A cost lasting a few years",
                    "action": "recurring_expense",
                    "amount_annual": self.need(
                        "plans.recurring_expense.amount_annual", e.amount_annual, "How much is the cost a year?"
                    ),
                    "until": {
                        "year": self.need(
                            "plans.recurring_expense.last_year", e.last_year, "In what year does the cost end?", first
                        )
                    },
                }
            )
        for i, a in enumerate(self.adults):
            if a.early_retirement_age is not None:
                add(
                    {
                        "id": "early_retirement",
                        "at": {"age": a.early_retirement_age},
                        "person": self.ids[i],
                        "name": "Retire early",
                        "action": "retire",
                    }
                )
        return events

    def home_plan(self, p: HomePlan) -> dict[str, Any]:
        at = "plans.home_purchase"
        year = self.need(f"{at}.year", p.year, "In what year do you plan to buy the home?", self.S + 1)
        price = self.need(f"{at}.price", p.price, "What price of home are you planning on?")
        down = self.assume(
            f"{at}.down_payment",
            p.down_payment,
            _round(price * DEFAULTS["down_payment_share"]),
            "down payment: 20% of the price",
        )
        renter = self.form.housing is not None and self.form.housing.kind == "rent"
        event: dict[str, Any] = {
            "id": "buy_home" if renter else "move_home",
            "at": {"year": year},
            "person": self.ids[0],
            "name": "Leave the rental and buy a home" if renter else "Sell the home and buy another",
            "action": "move",
        }
        if renter:
            event["end_rental"] = "rental1"
        else:
            event["sell_home"] = "home1"
        event["buy_home"] = {
            "kind": "home",
            "id": "home2",
            "name": "New home" if renter else "Next home",
            "purchase_price": price,
            "down_payment": down,
            "mortgage": {
                "original_amount": price - down,
                "rate_pct": self.need(f"{at}.rate_pct", p.rate_pct, "What mortgage rate do you expect?"),
                "term_years": self.assume(
                    f"{at}.term_years", p.term_years, DEFAULTS["mortgage_term_years"], "a 30-year mortgage"
                ),
                "start_year": year,
            },
            "expenses": self.home_expenses(
                at, price, p.property_tax_pct, p.insurance_pct, p.maintenance_annual, p.hoa_monthly
            ),
        }
        return event

    # --- spending --------------------------------------------------------------------------------------------

    def spending(self) -> None:
        s = self.form.spending or Spending()
        living = self.need(
            "spending.living_annual",
            s.living_annual,
            "How much does the household spend a year on everyday living (not housing, debts or children)?",
        )
        spending: dict[str, Any] = {"amount_annual": living, "growth_pct": "economy"}
        if s.later_steps is None:
            retired = all(work == "retired" for work in self.works)
            if not (retired and self.asked("spending.later_steps")):
                note = "spending stays level at later ages"
                self.assumptions.append(Assumption("spending.later_steps", [], note, kind="absent"))
        if s.later_steps:
            spending["schedule"] = [[step.age, step.pct] for step in s.later_steps]
        if self.couple:
            keeps = self.assume(
                "spending.survivor_keeps_pct",
                s.survivor_keeps_pct,
                DEFAULTS["survivor_keeps_pct"],
                "a survivor keeps 70% of the couple's spending",
            )
            passed = round((keeps - 50) * 2, 1)
            first = _round(living * SPOUSE_SPENDING_SHARE, 50)
            self.people[0]["spending"] = {**spending, "amount_annual": first, "survivor_pct": passed}
            self.people[1]["spending"] = {**spending, "amount_annual": living - first, "survivor_pct": passed}
        else:
            self.people[0]["spending"] = spending

    def retirement_spending(self) -> list[dict[str, Any]]:
        earners = [
            i for i in range(len(self.adults)) if self.works[i] in ("employee", "self_employed") and self.pays[i] > 0
        ]
        if not earners:
            return []
        s = self.form.spending or Spending()
        detail = {i: self.adults[i].retirement_spending_change_pct for i in earners}
        total = sum(self.pays[i] for i in earners)
        ratio = None
        if any(v is None for v in detail.values()):
            ratio = self.assume(
                "spending.retirement_ratio_pct",
                s.retirement_ratio_pct,
                DEFAULTS["retirement_ratio_pct"],
                "living spending does not change at retirement",
            )
        events = []
        for i in earners:
            change = detail[i]
            if change is None:
                if ratio == 100:
                    continue
                factor = (ratio / 100) ** (self.pays[i] / total)
                change = round((factor - 1) * 100, 1)
            pid = self.ids[i]
            for holder in self.ids:
                suffix = "" if len(self.ids) == 1 else f"__{holder}"
                events.append(
                    {
                        "id": f"retirement_spending_{pid}{suffix}",
                        "at": {"age": self.stops[i], "person": pid},
                        "person": holder,
                        "name": f"Adult {i + 1} retires: spend less",
                        "action": "change_spending",
                        "change_pct": change,
                    }
                )
        return events


def form_to_spec(
    form: IntakeForm,
    *,
    start_year: int = START_YEAR,
    meta: Mapping[str, Any] | None = None,
    validate: bool = False,
    accept_defaults: Iterable[str] = (),
) -> IntakeResult:
    """Build the household spec a form states.

    Args:
        form: The form (problems raise :class:`FormError`).
        start_year: The year the form describes (ages are completed years in its January).
        meta: Provenance a person never states: ``name``, ``description``, ``seed`` for ``meta``.
        validate: Also validate the spec with ``life_model`` and raise ``ValueError`` on any error.
        accept_defaults: Paths of asked defaults (:data:`ASKED`) the person chose to leave at their listed default
            (:func:`asked_defaults`): each is used and listed as an assumption instead of asked for.

    Returns:
        The spec (``None`` when a required field is missing), the missing required fields with their questions,
        and the assumptions made for every optional field that was not stated.
    """
    problems = form_problems(form)
    if problems:
        raise FormError(problems)
    builder = _Builder(form, start_year, frozenset(accept_defaults))
    spec = builder.build(meta or {})
    if builder.missing:
        spec = None
    if spec is not None and validate:
        from life_model import api

        errors = [f for f in api.validate(spec) if f.level == "error"]
        if errors:
            raise ValueError("the built spec does not validate: " + "; ".join(f"{e.path}: {e.message}" for e in errors))
    return IntakeResult(spec, builder.missing, builder.assumptions)


# --------------------------------------------------------------------------------------------------
# Reading a generated spec
# --------------------------------------------------------------------------------------------------


def asked_defaults(form: IntakeForm, *, start_year: int = START_YEAR) -> dict[str, Assumption]:
    """For each asked default (:data:`ASKED`) the form leaves unstated, what :func:`form_to_spec` would use if it
    were not asked: the listed default to show beside its question (``kind`` ``"absent"``: taken not to exist).
    The form must have no problems (:func:`form_problems`)."""
    asked = _Builder(form, start_year)
    asked.build({})
    wanted = {m.field for m in asked.missing if generic_path(m.field) in ASKED}
    unasked = _Builder(form, start_year, promote=False)
    unasked.build({})
    return {a.field: a for a in unasked.assumptions if a.field in wanted}


def _check_keys(obj: Mapping[str, Any], allowed: set[str], where: str) -> None:
    extra = set(obj) - allowed
    if extra:
        raise UnsupportedSpec(f"{where}: the form cannot carry {sorted(extra)}")


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise UnsupportedSpec(message)


def _amortized(original: float, rate_pct: float, term_months: int, origination: str, start_year: int) -> tuple:
    """A loan's balance and payments left at the start of ``start_year`` on its original schedule (the first
    payment the month after origination)."""
    year, month = int(origination[:4]), int(origination[5:7])
    elapsed = (start_year - year) * 12 + (1 - month)
    made = min(term_months, max(0, elapsed - 1))
    rate = rate_pct / 100 / 12
    if rate == 0:
        balance = original * (1 - made / term_months)
    else:
        payment = original * rate / (1 - (1 + rate) ** -term_months)
        balance = original * (1 + rate) ** made - payment * ((1 + rate) ** made - 1) / rate
    return max(0.0, balance), term_months - made


def _career_summary(history: Mapping[str, float], age: int, start_year: int) -> tuple[int, int, float] | None:
    """The career summary (start age, last working age, final pay) that best explains an earnings record built by
    :func:`synthesize_earnings`, final pay to the nearest 100."""
    if not history:
        return None
    birth_year = start_year - age
    years = sorted(int(y) for y in history)
    last = years[-1]
    end = last - birth_year
    best = None
    first_age = years[0] - birth_year
    candidates = range(16, first_age + 1) if years[0] == FIRST_EARNINGS_YEAR else [first_age]
    for start in candidates:
        deflator = _career_factor(end, start) * 1.035 ** -(start_year - 1 - last)
        pay = history[str(last)] / deflator
        error = sum(
            abs(history[str(y)] - pay * _career_factor(y - birth_year, start) * 1.035 ** -(start_year - 1 - y))
            for y in years
        )
        if best is None or error < best[0]:
            best = (error, start, pay)
    _, start, pay = best
    return start, end, float(_round(pay, 100))


def spec_to_form(spec: Mapping[str, Any]) -> IntakeForm:
    """The form of a generated household's spec: every fact it states, as summaries and as detail.

    Raises :class:`UnsupportedSpec` for anything outside what the generator writes (another country, a
    second job, an account kind or event the form has no field for)."""
    S = spec["meta"]["start_year"]
    people = spec["people"]
    _expect(1 <= len(people) <= 2, "one or two adults")
    first = people[0]
    form = IntakeForm(state=first.get("state") or spec["meta"].get("default_state"))
    events = {e["id"]: e for e in spec.get("events", [])}
    adults = []
    pays = []
    for i, p in enumerate(people):
        _check_keys(
            p,
            {
                "id",
                "name",
                "age",
                "birth",
                "gender",
                "state",
                "mortality",
                "accounts",
                "healthcare",
                "retirement_age",
                "jobs",
                "self_employment",
                "estimated_payments",
                "children",
                "contribution_plans",
                "savings_policy",
                "social_security",
                "housing",
                "debts",
                "insurance",
                "spending",
            },
            p["id"],
        )
        _expect(p["id"] == f"adult{i + 1}", "adult ids adult1, adult2")
        a = Adult(age=p["age"], birth_month=int(p["birth"][5:7]) if p.get("birth") else None)
        if p.get("gender") in ("female", "male"):
            a.sex = p["gender"]
        a.retirement_age = p["retirement_age"]
        jobs = p.get("jobs", [])
        _expect(len(jobs) <= 1, "at most one job each")
        if jobs:
            job = jobs[0]
            _check_keys(
                job,
                {
                    "id",
                    "company",
                    "salary_annual",
                    "raise_pct",
                    "payroll",
                    "bonus_pct",
                    "bonus_range_pct",
                    "stock_plan",
                },
                job["id"],
            )
            a.work, a.pay_annual = "employee", job["salary_annual"]
            payroll = job.get("payroll", {})
            _check_keys(payroll, {"withholding", "health_premium_monthly", "hsa_employer_annual"}, "payroll")
            a.health_premium_monthly = payroll.get("health_premium_monthly", 0)
            a.employer_hsa_annual = payroll.get("hsa_employer_annual")
            a.bonus_pct = job.get("bonus_pct", 0)
            a.bonus_range_pct = list(job["bonus_range_pct"]) if "bonus_range_pct" in job else None
            if "stock_plan" in job:
                plan = job["stock_plan"]
                _check_keys(
                    plan,
                    {
                        "refresher_value",
                        "vesting_schedule_pct",
                        "existing_grants",
                        "espp_discount_pct",
                        "espp_contribution_pct",
                    },
                    "stock_plan",
                )
                a.stock = Stock(
                    refresher_annual=plan.get("refresher_value"),
                    vesting_years=len(plan["vesting_schedule_pct"]),
                    grants=[Grant(g["grant_year"], g["value"]) for g in plan.get("existing_grants", [])] or None,
                    espp_discount_pct=plan.get("espp_discount_pct"),
                    espp_contribution_pct=plan.get("espp_contribution_pct"),
                )
        elif "self_employment" in p:
            business = p["self_employment"]
            _check_keys(
                business,
                {"id", "business", "net_profit_annual", "growth_pct", "sep_ira_contrib_pct", "sep_account"},
                "self_employment",
            )
            a.work, a.pay_annual = "self_employed", business["net_profit_annual"]
        else:
            a.work = "retired" if p["retirement_age"] <= p["age"] else "not_working"
        pays.append(a.pay_annual or 0)
        adults.append(a)
        _expect(p.get("healthcare", {}).get("medical_costs") and p["healthcare"].get("medicare"), "healthcare")
    form.adults = adults
    child_529 = _read_accounts(form, people)
    _read_social_security(form, people, S)
    _read_children(form, first, S, child_529)
    _read_housing(form, first, S)
    _read_debts(form, first, S)
    _read_insurance(form, people)
    _read_spending(form, people)
    _read_events(form, spec, events, pays)
    economy = spec.get("economy")
    if economy is not None:
        rates = {k: v for k, v in economy.items() if k != "stochastic"}
        _expect(economy == economy_block(rates), "an economy block that sets fixed rates and stochastic means alike")
        form.economy = Economy(**rates)
    return form


def _read_accounts(form: IntakeForm, people: list[dict]) -> dict[str, tuple]:
    cash = Cash()
    allocation = None
    plans = {}
    for p in people:
        for plan in p.get("contribution_plans", []):
            plans[plan["account"]] = plan
    child_529: dict[str, tuple] = {}
    for i, p in enumerate(people):
        a = form.adults[i]
        for acct in p["accounts"]:
            kind = acct["kind"]
            if "allocation_pct" in acct:
                allocation = acct["allocation_pct"]
            if kind == "bank":
                if acct["id"] == "checking":
                    cash.checking_balance = acct["balance"]
                    cash.checking_interest_pct = acct.get("interest_pct")
                else:
                    _expect(acct["id"] == "savings", "bank accounts checking and savings")
                    cash.savings_balance = acct["balance"]
                    cash.savings_interest_pct = acct.get("interest_pct")
            elif kind == "401k":
                a.k401 = K401(
                    pretax_balance=acct["pretax_balance"],
                    roth_balance=acct.get("roth_balance"),
                    pretax_contrib_pct=acct.get("pretax_contrib_pct"),
                    roth_contrib_pct=acct.get("roth_contrib_pct"),
                    match=[MatchTier(t["match_pct"], t["up_to_pay_pct"]) for t in acct.get("match_tiers", [])],
                )
            elif kind == "traditional_ira":
                a.ira = Ira(balance=acct["balance"])
                business = p.get("self_employment", {})
                if business.get("sep_account") == acct["id"]:
                    a.ira.sep_contrib_pct = business["sep_ira_contrib_pct"]
            elif kind == "roth_ira":
                plan = plans.get(acct["id"], {})
                a.roth_ira = RothIra(
                    balance=acct["balance"],
                    max_out=True if plan.get("max_out") else None,
                    contribution_annual=plan.get("amount_annual"),
                )
            elif kind == "hsa":
                plan = plans.get(acct["id"], {})
                a.hsa = Hsa(
                    balance=acct["balance"], coverage=acct["coverage"], contribution_annual=plan.get("amount_annual")
                )
            elif kind == "brokerage":
                lots = [Lot(lot["value"], lot["cost_basis"], lot.get("acquired_year")) for lot in acct["lots"]]
                form.brokerage = Brokerage(
                    value=sum(lot.value for lot in lots),
                    cost_basis=sum(lot.cost_basis for lot in lots),
                    lots=lots,
                    dividend_yield_pct=acct.get("dividend_yield_pct", 0),
                )
            elif kind == "fixed_income":
                form.bonds = (form.bonds or []) + [
                    Bond(
                        instrument=acct["instrument"],
                        face=acct["face"],
                        rate_pct=acct["rate_pct"],
                        maturity=acct.get("maturity"),
                        penalty_months=acct.get("early_withdrawal_penalty_months"),
                        purchased=acct.get("purchased"),
                        cost_basis=acct.get("cost_basis"),
                    )
                ]
            elif kind == "529":
                child_529[acct["beneficiary"]] = (acct["balance"], plans.get(acct["id"], {}).get("amount_annual"))
            elif kind == "pension":
                a.pension = Pension(
                    benefit_annual=acct.get("benefit_annual"),
                    multiplier_pct=acct.get("benefit_multiplier_pct"),
                    years_of_service=acct.get("years_of_service"),
                    final_salary_annual=acct.get("final_salary_annual"),
                    start_age=acct.get("start_age"),
                    cola_pct=acct.get("cola_pct"),
                    survivor_pct=acct.get("survivor_pct"),
                    vesting_years=acct.get("vesting_years"),
                )
            else:
                raise UnsupportedSpec(f"account kind {kind}")
    policy = people[0].get("savings_policy")
    if policy is not None:
        cash.keep_in_checking = policy["cash_floor"]
    form.cash = cash
    if allocation is not None:
        form.allocation = Allocation(allocation.get("equity", 0), allocation.get("bond", 0), allocation.get("cash", 0))
    return child_529


def _read_social_security(form: IntakeForm, people: list[dict], S: int) -> None:
    for i, p in enumerate(people):
        ss = p["social_security"]
        _check_keys(
            ss,
            {"fra_from_birth_year", "claim_age", "earnings_history", "assumed_career_start_age", "spousal_benefit"},
            "social_security",
        )
        s = SocialSecurityFacts(
            claim_age=ss.get("claim_age"), spousal_benefit=True if ss.get("spousal_benefit") else None
        )
        if "assumed_career_start_age" in ss:
            s.career_start_age = ss["assumed_career_start_age"]
        elif "earnings_history" in ss:
            s.earnings_record = {str(k): v for k, v in ss["earnings_history"].items()}
            summary = _career_summary(s.earnings_record, p["age"], S)
            if summary is not None:
                s.career_start_age, s.career_end_age, s.final_pay_annual = summary
        elif form.adults[i].work in ("employee", "self_employed"):
            s.career_start_age = p["age"]  # no covered earnings before this year
        if not s.spousal_benefit and len(people) == 2:
            s.spousal_benefit = False
        form.adults[i].social_security = s


def _read_children(form: IntakeForm, first: dict, S: int, child_529: Mapping[str, tuple]) -> None:
    kids = first.get("children")
    if not kids:
        form.children = []
        return
    children = []
    for n, c in enumerate(kids):
        _expect(c["id"] == f"child{n + 1}", "child ids child1, child2, ...")
        child = Child(
            birth_month=c.get("birth_month"),
            annual_cost=c.get("cost_override_annual"),
            care_annual=c.get("care_expenses_annual"),
            college_annual=c.get("college_cost_annual"),
        )
        if c["birth_year"] > S:
            child.due_year = c["birth_year"]
        else:
            child.age = S - c["birth_year"]
        if c["id"] in child_529:
            child.plan_529_balance, child.plan_529_contribution_annual = child_529[c["id"]]
        children.append(child)
    form.children = children


def _home_fields(target: Any, expenses: Mapping[str, Any]) -> None:
    target.property_tax_pct = expenses["property_tax_pct"]
    target.insurance_pct = expenses["insurance_pct"]
    target.maintenance_annual = expenses["maintenance_annual"]
    target.hoa_monthly = expenses.get("hoa_monthly")


def _read_housing(form: IntakeForm, first: dict, S: int) -> None:
    housing = first.get("housing", [])
    _expect(len(housing) == 1, "one home or rental now")
    item = housing[0]
    if item["kind"] == "rental":
        form.housing = Housing(kind="rent", rent_monthly=item["rent_monthly"])
        return
    h = Housing(
        kind="own",
        home_value=item.get("current_value", item["purchase_price"]),
        purchase_price=item["purchase_price"],
        down_payment=item.get("down_payment"),
    )
    _home_fields(h, item["expenses"])
    if h.hoa_monthly is None:
        h.hoa_monthly = 0
    m = item.get("mortgage")
    h.has_mortgage = m is not None
    if m is not None:
        balance, left = _amortized(m["original_amount"], m["rate_pct"], m["term_years"] * 12, m["origination"], S)
        h.mortgage = Mortgage(
            balance=float(_round(balance, 1)),
            months_left=left,
            rate_pct=m["rate_pct"],
            original_amount=m["original_amount"],
            term_years=m["term_years"],
            origination=m["origination"],
        )
    form.housing = h


def _read_debts(form: IntakeForm, first: dict, S: int) -> None:
    debts = []
    for d in first.get("debts", []):
        if d["kind"] == "credit_card":
            debts.append(
                Debt(
                    kind="credit_card",
                    balance=d["balance"],
                    rate_pct=d["rate_pct"],
                    credit_limit=d["credit_limit"],
                    payment_monthly=d.get("payment_monthly"),
                )
            )
            continue
        months = d.get("term_months") or d["term_years"] * 12
        balance, left = _amortized(d["original_amount"], d["rate_pct"], months, d["origination"], S)
        debt = Debt(
            balance=float(_round(balance, 1)),
            rate_pct=d["rate_pct"],
            months_left=left,
            original_amount=d["original_amount"],
            origination=d["origination"],
        )
        if d["kind"] == "student":
            debt.kind, debt.term_years, debt.loan_type = "student_loan", d["term_years"], d.get("loan_type")
        elif d["kind"] == "car":
            debt.kind, debt.term_months = "car_loan", d["term_months"]
        else:
            raise UnsupportedSpec(f"debt kind {d['kind']}")
        debts.append(debt)
    form.debts = debts


def _read_insurance(form: IntakeForm, people: list[dict]) -> None:
    for i, p in enumerate(people):
        a = form.adults[i]
        for policy in p.get("insurance", []):
            kind = policy["kind"]
            if kind == "health":
                a.marketplace_plan = MarketplacePlan(
                    premium_annual=policy["premium_annual"],
                    deductible=policy["deductible"],
                    oop_max_annual=policy["oop_max_annual"],
                    benchmark_monthly=policy["marketplace"]["slcsp_monthly"],
                    covered_now=True if "coverage_start_age" not in policy else None,
                    start_age=policy.get("coverage_start_age"),
                )
            elif kind == "life":
                a.life_insurance = LifePolicy(
                    policy=policy["policy"],
                    death_benefit=policy["death_benefit"],
                    premium_monthly=policy["premium_monthly"],
                    term_years=policy.get("term_years"),
                    issue_year=policy.get("issue_year"),
                    cash_value=policy.get("cash_value"),
                    cash_value_growth_pct=policy.get("cash_value_growth_pct"),
                    loan_interest_pct=policy.get("loan_interest_pct"),
                )
            elif kind == "disability":
                a.disability_insurance = Disability(
                    premium_annual=policy["premium_annual"],
                    benefit_pct=policy["benefit_pct"],
                    benefit_max_monthly=policy.get("benefit_max_monthly"),
                    coverage_amount=policy["coverage_amount"],
                    elimination_months=policy["elimination_months"],
                    coverage_end_age=policy["coverage_end_age"],
                )
            elif kind == "ltc":
                a.ltc_insurance = LongTermCare(
                    premium_annual=policy["premium_annual"],
                    benefit_annual=policy["coverage_amount"],
                    elimination_months=policy["elimination_months"],
                    benefit_growth_pct=policy["benefit_growth_pct"],
                )
            else:
                raise UnsupportedSpec(f"insurance kind {kind}")


def _read_spending(form: IntakeForm, people: list[dict]) -> None:
    first = people[0]["spending"]
    total = sum(p.get("spending", {}).get("amount_annual", 0) for p in people)
    spending = Spending(living_annual=total)
    if "schedule" in first:
        spending.later_steps = [SpendingStep(age, pct) for age, pct in first["schedule"]]
    elif all(p["retirement_age"] <= p["age"] and not p.get("jobs") and "self_employment" not in p for p in people):
        spending.later_steps = []
    if len(people) == 2:
        spending.survivor_keeps_pct = 50 + first.get("survivor_pct", 0) / 2
    form.spending = spending


def _read_events(form: IntakeForm, spec: Mapping[str, Any], events: Mapping[str, Any], pays: list[float]) -> None:
    plans = Plans()
    ids = [p["id"] for p in spec["people"]]
    known = set()
    for event in spec.get("events", []):
        eid = event["id"]
        who = ids.index(event["person"]) if event.get("person") in ids else 0
        a = form.adults[who]
        if eid in ("buy_home", "move_home"):
            home = event["buy_home"]
            mortgage = home["mortgage"]
            _expect(
                mortgage["original_amount"] == home["purchase_price"] - home["down_payment"],
                "a planned mortgage of the price less the down payment",
            )
            p = HomePlan(
                year=event["at"]["year"],
                price=home["purchase_price"],
                down_payment=home["down_payment"],
                rate_pct=mortgage["rate_pct"],
                term_years=mortgage["term_years"],
            )
            _home_fields(p, home["expenses"])
            plans.home_purchase = p
        elif eid == "job_change":
            a.pay_change = PayChange(year=event["at"]["year"], pay_annual=event["salary_annual"])
        elif eid == "leave_job":
            reasons = {
                "Laid off": "laid_off",
                "Close the business for a salaried job": "closes_business",
                "Leave the job": "leaves",
            }
            a.job_end = JobEnd(
                year=event["at"]["year"],
                month=event["at"]["month"],
                reason=reasons[event["name"]],
                severance=event.get("severance", 0),
            )
        elif eid == "next_job":
            a.next_job = NextJob(
                year=event["at"]["year"], month=event["at"]["month"], pay_annual=event["new_job"]["salary_annual"]
            )
        elif eid == "large_expense":
            if event["action"] == "one_time_expense":
                plans.one_time_expense = OneTimeExpense(year=event["at"]["year"], amount=event["amount"])
            else:
                plans.recurring_expense = RecurringExpense(
                    first_year=event["at"]["year"],
                    last_year=event["until"]["year"],
                    amount_annual=event["amount_annual"],
                )
        elif eid == "early_retirement":
            a.early_retirement_age = event["at"]["age"]
        elif eid.startswith("retirement_spending_"):
            earner = ids.index(event["at"]["person"])
            if earner in known:
                _expect(
                    form.adults[earner].retirement_spending_change_pct == event["change_pct"],
                    "the same retirement spending change for every holder",
                )
            known.add(earner)
            form.adults[earner].retirement_spending_change_pct = event["change_pct"]
        else:
            raise UnsupportedSpec(f"event {eid}")
    if any(v is not None for v in (plans.home_purchase, plans.one_time_expense, plans.recurring_expense)):
        form.plans = plans
    else:
        form.plans = Plans()
    if known:
        ratio = 1.0
        for i in known:
            ratio *= 1 + form.adults[i].retirement_spending_change_pct / 100
        form.spending.retirement_ratio_pct = round(ratio * 100, 1)
    elif any(a.work in ("employee", "self_employed") and (a.pay_annual or 0) > 0 for a in form.adults):
        form.spending.retirement_ratio_pct = 100.0


#: Relative tolerance on amounts and percentages, and their absolute floors.
AMOUNT_TOLERANCE = 0.01
AMOUNT_FLOOR = 1.0
PCT_FLOOR = 0.01


def values_match(kind: str | None, got: Any, want: Any) -> bool:
    """Whether a filled value matches the stated one (see the module docstring for the tolerances)."""
    if kind in ("amount", "pct"):
        if isinstance(got, bool) or not isinstance(got, (int, float)) or not math.isfinite(got):
            return False
        floor = AMOUNT_FLOOR if kind == "amount" else PCT_FLOOR
        return abs(got - want) <= max(floor, AMOUNT_TOLERANCE * abs(want))
    if isinstance(got, bool) != isinstance(want, bool):
        return False
    return got == want
