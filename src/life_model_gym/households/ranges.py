# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The numeric ranges the sampler draws from.

Every range here is a **design range chosen for coverage**, not a population estimate: it is wide enough
that the generated households span cheap and expensive, thin and thick balance sheets, and narrow enough
that a household stays coherent (a renter's rent is a share of their pay, a mortgage is a share of the
home's price). None of them is anchored to a published table, so none carries a citation, and no
statistic about the generated mix should be read as a statement about real households.

Tax brackets, contribution limits, the Social Security wage base and other statutory numbers are the
engine's: the sampler never restates them. Contributions are drawn as percentages of pay or as the
engine's own ``max_out``, and the engine caps them at each year's room. The budget estimates below (taxes,
Social Security, medical costs, a lasting draw on savings) are rough figures used only to size a household's
spending and costs to its income; the engine computes the real ones when the household runs.

The caps and shares that keep a household coherent (``HOUSING_COST_MAX_SHARE``, ``FIXED_COST_MAX_SHARE``,
``SUSTAINABLE_SHARE``, ...) were tuned so that the training mix meets the calibration targets of
:mod:`life_model_gym.households.calibration` on the stochastic economy; a slow test checks them on a fixed sample.
"""

from __future__ import annotations

from life_model_gym.actions.spec_tools import (  # noqa: F401 - conventions of every household, read as ranges.<NAME>
    EARLIEST_CLAIM_AGE,
    FIRST_EARNINGS_YEAR,
    MEDICARE_AGE,
    RUN_TO_AGE,
    SPOUSE_SPENDING_SHARE,
    START_YEAR,
)

#: Age ranges of the first adult by life stage (a retiree under Medicare age is an early retiree on
#: marketplace coverage; one on Medicare is 65 or over).
STAGE_AGES = {
    "early_career": (23, 32),
    "mid_career": (33, 45),
    "late_career": (46, 56),
    "pre_retirement": (57, 64),
    "retired_marketplace": (60, 64),
    "retired_medicare": (65, 82),
}
#: The planned retirement age of a worker, by life stage (a pre-retiree's is at least a year away), and its least
#: value by savings level (with little saved, no sooner than Social Security can start).
RETIREMENT_AGES = {
    "early_career": (58, 68),
    "mid_career": (58, 68),
    "late_career": (60, 68),
    "pre_retirement": (61, 68),
}
RETIREMENT_AGE_MIN = {"none": 64, "behind": 62, "on_track": 58, "ahead": 58}
#: Child ages by the children facet, and how many children.
CHILD_AGES = {"young": (0, 5), "school_age": (6, 12), "teens": (13, 17)}
CHILD_COUNTS = {"young": (1, 2), "school_age": (1, 3), "teens": (1, 2)}
#: A parent is this many years older than their child, at least and at most.
PARENT_GAP = (18, 50)

#: Household earnings a year (start-year dollars) by income level: a worker household's pay, a retiree's
#: final career pay.
INCOME = {
    "low": (24_000, 45_000),
    "moderate": (45_000, 95_000),
    "high": (95_000, 200_000),
    "very_high": (200_000, 450_000),
}
#: The first earner's share of a two-earner household's pay.
EARNER_SHARE = (0.35, 0.75)

#: Living spending (everything but housing, debts, taxes, insurance, health premiums and modeled child
#: costs) is sized by the ``spending_pressure`` facet. A worker household's is a share (``SUSTAINABLE_SHARE``) of
#: what its expected retirement resources carry over its whole life, held to a ceiling of its take-home budget
#: after fixed costs and planned saving (``BUDGET_SHARE`` of that budget), past which a stretched or
#: overextended household saves less (``SAVING_CUT_MAX``). A retiree's is a share (``RETIREE_BUDGET_SHARE``)
#: of its income and lasting draw on savings after fixed costs. The tax and benefit estimates below are rough
#: design heuristics used only to size spending; the engine computes the real taxes, Social Security and
#: premium credits when the household runs.
BUDGET_SHARE = {
    "comfortable": (0.85, 0.95),
    "balanced": (0.95, 1.0),
    "stretched": (1.0, 1.0),
    "overextended": (1.0, 1.0),
}
RETIREE_BUDGET_SHARE = {
    "comfortable": (0.65, 0.85),
    "balanced": (0.85, 1.0),
    "stretched": (1.0, 1.12),
    "overextended": (1.12, 1.3),
}
#: The most of its planned saving a worker household gives up to spend more, by spending pressure.
SAVING_CUT_MAX = {"comfortable": 0.0, "balanced": 0.25, "stretched": 0.6, "overextended": 1.0}
#: Taxes (income and payroll) as a share of a worker household's pay, by income level, and of a retiree's
#: income.
TAX_SHARE = {"low": 0.12, "moderate": 0.18, "high": 0.25, "very_high": 0.32}
RETIREE_TAX_SHARE = 0.10
#: A yearly Social Security estimate from career pay (start-year money), for sizing the budget only: ``base``
#: plus each band's rate times the pay within it, at most the pay; a rough fit to a full career's benefit at
#: full retirement age (``SS_FULL_AGE``), which rises with pay but more slowly, then levels off. Claiming earlier
#: or later moves it by ``SS_CLAIM_ADJUST`` a year. A non-earning spouse's is ``SPOUSAL_SHARE`` of the earner's.
#: The engine computes the real benefits from the earnings record when the household runs.
SS_ESTIMATE = {"base": 8_000, "bands": ((100_000, 0.32), (176_000, 0.10))}
SS_FULL_AGE = 67
SS_CLAIM_ADJUST = 0.07
SPOUSAL_SHARE = 0.5
#: How many years past the soonest age (a retiree's, or a worker's retirement age up to 67) a person may plan to
#: claim Social Security, by savings level (savings bridge the delay).
CLAIM_DELAY = {"none": 0, "behind": 2, "on_track": 8, "ahead": 8}
#: The real returns a budget estimate expects of equity and of everything else (bonds, cash), weighted by a
#: household's allocation: its savings' growth until retirement and the level draw on them that lasts to
#: ``RUN_TO_AGE``. Design estimates, not the engine's economy.
REAL_RETURN = {"equity": 0.04, "other": 0.005}
#: Out-of-pocket medical costs a year per adult, under and over Medicare age (a budget estimate).
MEDICAL_ESTIMATE = (1_500, 6_500)
#: The share of a marketplace premium the household pays after the premium tax credit, by income level (a
#: budget estimate).
MARKETPLACE_NET_SHARE = {"low": 0.2, "moderate": 0.5, "high": 0.9, "very_high": 1.0}
#: The least living spending a year per adult (a household whose fixed costs exceed its income still eats).
SPENDING_FLOOR_PER_ADULT = 6_000
#: The most a household's fixed costs (housing, debts, children, insurance, premiums, medical costs) take of its
#: take-home income; past it, every one but medical costs and marketplace premiums is scaled down alike, by no
#: less than ``FIT_MIN_SCALE``.
FIXED_COST_MAX_SHARE = 0.6
#: The most a worker household's housing may still cost once it retires, as a share of its expected retirement
#: income before tax; past it, its homes (today's and a planned one) are scaled down alike.
RETIREMENT_HOUSING_MAX_SHARE = 0.35
FIT_MIN_SCALE = 0.25
#: The least share of take-home pay a worker household's fixed costs and planned saving leave for living
#: spending; a saving plan that does not leave it is scaled down.
MIN_LIVING_SHARE = 0.3

#: The share of a couple's living spending a surviving spouse keeps, drawn per household. Design range: a survivor
#: commonly needs well over half of what the couple spent, but less than all of it; not a population estimate.
SURVIVOR_SPENDING_SHARE = (0.6, 0.8)
#: Planned retirement spending: living spending in retirement as a share of the working years' level. A worker
#: household plans this step down for the month each earner retires (split between two earners by pay). Design
#: range around the 70-90% "replacement" share retirement planners commonly assume; not a population estimate.
RETIREMENT_SPENDING_RATIO = (0.70, 0.90)
#: A worker household's living spending as a share of what its expected retirement resources carry at its
#: planned ratio (``_Builder.sustainable_living``), by spending pressure: a comfortable household keeps a
#: margin, an overextended one plans well beyond its means. Applied as a cap on the working budget.
SUSTAINABLE_SHARE = {
    "comfortable": (0.6, 0.85),
    "balanced": (0.85, 1.05),
    "stretched": (1.05, 1.25),
    "overextended": (1.25, 1.5),
}

#: A worker's savings target in multiples of pay: ``TARGET_PER_YEAR`` times the years past
#: ``TARGET_FROM_AGE``, at least ``TARGET_MIN``; each savings level draws a multiple of that target.
TARGET_PER_YEAR = 0.3
TARGET_FROM_AGE = 25
TARGET_MIN = 0.3
WORKER_SAVINGS = {"none": (0.0, 0.0), "behind": (0.15, 0.5), "on_track": (0.7, 1.3), "ahead": (1.5, 2.5)}
#: A retiree's investable savings in multiples of the household's final career pay.
RETIREE_SAVINGS = {"none": (0.0, 0.5), "behind": (1.0, 4.0), "on_track": (5.0, 10.0), "ahead": (11.0, 18.0)}
#: Months of living spending held in the checking account, by savings level.
CASH_MONTHS = {"none": (0.3, 1.0), "behind": (0.5, 2.0), "on_track": (2.0, 6.0), "ahead": (3.0, 9.0)}

#: Interest on checking and on a high-yield savings account, percent.
CHECKING_INTEREST_PCT = (0.01, 0.5)
SAVINGS_INTEREST_PCT = (2.5, 4.5)

#: Workplace plan deferrals, percent of pay.
DEFERRAL_PCT = {"none": (0, 2), "behind": (2, 6), "on_track": (5, 12), "ahead": (10, 20)}
#: Employer match formulas as tiers (match_pct of deferrals on the next up_to_pay_pct of pay).
MATCH_FORMULAS = (
    (),
    ((50, 6),),
    ((100, 3), (50, 2)),
    ((100, 4),),
    ((100, 6),),
)

#: Rent a month as a share of a worker household's pay (a twelfth of the yearly share); a retiree's share
#: of final career pay.
RENT_SHARE = (0.12, 0.25)
RETIREE_RENT_SHARE = (0.12, 0.25)
#: A retiree's housing (rent, home price) is sized to this share of final career pay.
RETIREE_HOUSING_SHARE = 0.5
RENT_FLOOR_MONTHLY = 500
#: The most a household's yearly housing costs (rent, or a home's payment, property tax, insurance, upkeep and
#: dues) come to, as a share of its gross income (a worker household's pay, a retiree's expected income).
HOUSING_COST_MAX_SHARE = 0.32
#: A home's yearly costs as a share of its price, to size a home to that cap (a budget estimate: with a
#: mortgage, the payment on a high loan-to-value loan plus upkeep; owned outright, the upkeep alone).
HOME_COST_RATE = {"mortgaged": 0.095, "owned": 0.03}
#: The least price of a home when the cap is below the floor.
HOME_PRICE_MIN = 40_000
#: A home's price as a multiple of household pay (a retiree's: of final career pay), and its floor.
HOME_PRICE_MULTIPLE = (1.8, 4.0)
HOME_PRICE_FLOOR = 90_000
#: Home price growth a year since purchase, used only to state today's value of an owned home.
PAST_HOME_GROWTH_PCT = (2.0, 5.0)
#: Home carrying costs: property tax and insurance in percent of value a year, maintenance in percent of
#: value a year, HOA dues a month.
PROPERTY_TAX_PCT = (0.5, 2.2)
HOME_INSURANCE_PCT = (0.3, 0.9)
MAINTENANCE_PCT = (0.5, 1.5)
HOA_MONTHLY = (100, 450)
#: Loan-to-value of a mortgage at origination, and the down payment share of a planned purchase.
LTV = (0.75, 0.95)
PLANNED_DOWN_SHARE = (0.05, 0.20)
#: An owner's move: the down payment on the next home as a share of its price, and the selling costs of the old
#: one as a share of its value (a budget estimate of the equity the sale frees).
MOVE_DOWN_SHARE = (0.10, 0.40)
SELLING_COST_SHARE = 0.06
#: The share of a planned cost (a down payment beyond the equity, a large expense) already set aside in cash.
SAVED_AHEAD_SHARE = (0.5, 1.0)
#: Mortgage APRs by origination year (rates of the era a loan was taken out in, roughly; design ranges).
MORTGAGE_RATE_PCT = ((2021, (2.6, 4.5)), (2022, (4.0, 6.5)), (9999, (5.8, 7.6)))

#: Debts: amounts as a share of household pay (credit limits too), clamped to the bounds; then all scaled down
#: alike when their yearly payments exceed ``DEBT_SERVICE_MAX_SHARE`` of gross income (to at least ``LOAN_MIN``
#: and ``CARD_PAYMENT_MIN`` a month).
DEBT_SERVICE_MAX_SHARE = 0.15
LOAN_MIN = 2_000
CARD_PAYMENT_MIN = 50
STUDENT_LOAN = {"share": (0.3, 1.0), "bounds": (8_000, 120_000), "rate_pct": (3.0, 8.0), "years_ago": (0, 6)}
CAR_LOAN = {"share": (0.2, 0.55), "bounds": (8_000, 70_000), "rate_pct": (3.0, 11.0), "years_ago": (0, 3)}
CREDIT_CARD = {
    "share": (0.08, 0.3),
    "bounds": (2_000, 40_000),
    "used": (0.15, 0.7),
    "rate_pct": (17.0, 29.0),
    "payment_share": (0.03, 0.08),
}

#: Insurance.
TERM_LIFE_MULTIPLE = (5, 12)
TERM_PREMIUM_PER_1000_MONTHLY = (0.04, 0.12)
WHOLE_LIFE_MULTIPLE = (2, 6)
WHOLE_LIFE_BENEFIT_BOUNDS = (50_000, 1_000_000)
WHOLE_LIFE_PREMIUM_PER_1000_MONTHLY = (0.6, 1.2)
DISABILITY_PREMIUM_SHARE = (0.01, 0.025)
LTC_PREMIUM_ANNUAL = (1_500, 5_000)
LTC_BENEFIT_ANNUAL = (50_000, 120_000)
#: A marketplace (ACA) policy: the yearly premium per adult, and the benchmark plan's premium as a share of
#: it.
MARKETPLACE_PREMIUM_ANNUAL = (5_000, 11_000)
BENCHMARK_SHARE = (0.9, 1.25)
#: Payroll health premiums a month (employee share).
EMPLOYER_PREMIUM_MONTHLY = {"employer": (80, 550), "employer_hdhp": (30, 300)}
#: The most a health premium paid through payroll, or a long-term-care premium, comes to as a share of income.
PREMIUM_MAX_SHARE = 0.06

#: Children: yearly cost on top of spending as a share of household pay (floored and capped).
CHILD_COST_SHARE = (0.04, 0.09)
CHILD_COST_FLOOR = 3_000
CHILD_COST_CAP = 25_000
#: The most all children's costs and care come to together, as a share of household pay.
CHILD_COST_MAX_SHARE = 0.2
#: College a year as a share of household pay (at most ``COLLEGE_ANNUAL_MAX``), for ``COLLEGE_YEARS`` years
#: from ``COLLEGE_AGE`` (a budget estimate of when the engine charges it).
COLLEGE_SHARE = (0.0, 0.3)
COLLEGE_ANNUAL_MAX = 40_000
COLLEGE_AGE = 18
COLLEGE_YEARS = 4

#: Upcoming events: years from the start, and their sizes.
EVENT_YEARS = (1, 6)
JOB_CHANGE_PAY = (0.85, 1.35)
JOB_LOSS_SEVERANCE_MONTHS = (0, 6)
JOB_LOSS_NEW_PAY = (0.7, 1.0)
#: Months between a layoff and the next job.
JOB_LOSS_GAP_MONTHS = (2, 12)
LARGE_EXPENSE_SHARE = (0.15, 1.0)
#: How many years before the planned age an early retirement comes, by savings level (savings make it possible).
EARLY_RETIREMENT_YEARS = {"none": (1, 3), "behind": (2, 5), "on_track": (3, 8), "ahead": (3, 10)}
#: The earliest age an early retirement comes at, by savings level (always before the planned age).
EARLY_RETIREMENT_MIN_AGE = {"none": 62, "behind": 60, "on_track": 50, "ahead": 50}

#: Asset allocations, percent equity (the rest bonds, with a little cash in the conservative mix).
ALLOCATION_EQUITY = {"all_equity": (100, 100), "equity_heavy": (75, 90), "balanced": (50, 65), "conservative": (20, 40)}

#: The economy facet's overrides, percent a year: each sets the fixed rate and the stochastic mean alike.
ECONOMIES: dict[str, dict[str, float]] = {
    "baseline": {},
    "lower_returns": {"equity_return_pct": 5.0, "bond_return_pct": 2.0},
    "higher_returns": {"equity_return_pct": 8.5, "bond_return_pct": 3.5},
    "low_inflation": {"inflation_pct": 2.0, "wage_growth_pct": 2.5},
}
