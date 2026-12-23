# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Turn one facet combination and a seeded random stream into a household spec (plain JSON data).

:func:`build_spec` is deterministic in its inputs: the facet values and the ``random.Random`` it draws
from, consumed in a fixed order. The numbers come from :mod:`life_model_gym.households.ranges` (design ranges,
not population estimates). Names are synthetic labels ("Adult 1", "Employer A").

Modeling choices made for every household, so the validator's assumption warnings do not apply:

* growth follows the economy (spending, raises, rent and home costs: ``economy``), so it varies under
  stochastic and path economies;
* mortality is stochastic, with a ``healthcare`` block (age-banded medical costs and Medicare from 65)
  so death carries its end-of-life costs;
* the state is explicit on every person;
* anyone who stops working before Medicare age has a marketplace policy for the years in between, and a
  retiree under 65 is on one now;
* surplus cash is swept once a year above a cash floor into the brokerage account, or into a high-yield
  savings account when there is none;
* children's costs and college are explicit (``cost_override_annual``, ``college_cost_annual``), sized to
  the household's pay, rather than the engine's default bands;
* jobs withhold tax (``w4_default``) and a business pays estimated tax, so taxes are paid through the year.

No validator warning is kept on purpose (``meta.accepted_warnings`` stays unset): every generated spec
validates with no errors and no warnings.

**A coherent household.** Every amount is drawn from a design range, then held to what the household's
income can carry, so that the facets describe its circumstances rather than make it hopeless as written:

* housing costs (rent, or a home's payment and upkeep) to at most ``HOUSING_COST_MAX_SHARE`` of gross income,
  debt payments to ``DEBT_SERVICE_MAX_SHARE``, children's costs to ``CHILD_COST_MAX_SHARE`` of pay, payroll
  health and long-term-care premiums to ``PREMIUM_MAX_SHARE`` (a retiree's gross income is its expected
  Social Security, pension and draw on savings);
* all fixed costs together to ``FIXED_COST_MAX_SHARE`` of take-home income (:meth:`_Builder.fit_fixed_costs`
  scales the scalable ones down alike), and a saving plan that leaves too little to live on is scaled down;
* a planned cost (a down payment beyond a sold home's equity, a large expense) is partly or wholly saved
  already, and a household budgets for the home a planned purchase brings;
* a household plans to retire, retires early and claims Social Security when its savings level makes it
  possible (with little saved, not before Social Security can start, and claiming as soon as it can);
* college is budgeted ahead and sized to pay, and cash floats the first year's marketplace premiums until
  the premium tax credit comes with the return.

Living spending is sized last (:meth:`_Builder.budget`): the household's expected income after tax, less its
fixed costs and planned saving, times a share drawn by spending pressure. A worker household's spending is also
held to a share (by spending pressure) of what its expected retirement resources carry
(:meth:`_Builder.sustainable_living`), and steps down by a drawn ratio the month each earner retires
(:meth:`_Builder.retirement_spending`). A retiree's spending is its retired level from the start. A couple's
spending is split evenly between the two adults, each passing ``survivor_pct`` of theirs to the survivor, so a
survivor keeps a drawn share of the couple's (``SURVIVOR_SPENDING_SHARE``). Cash in
checking covers months of spending plus the first bills of the year. The tax, benefit and cost figures used
to size the budget are rough estimates; the engine computes the real ones when the household runs.
"""

from __future__ import annotations

import random
from typing import Any

from life_model_gym.actions.spec_tools import economy_block

from . import ranges as r

_LETTERS = "ABCDEFGH"
_INSTRUMENT_NAMES = {
    "cd": "Example CD",
    "treasury": "Example Treasury",
    "i_bond": "Example I Bond",
    "bond_fund": "Example Bond Fund",
}


def _round(value: float, step: int = 100) -> int:
    return int(round(value / step) * step)


def _birth(age: int, month: int) -> str:
    """The birth month that makes a person ``age`` (completed years) in January of the start year."""
    year = r.START_YEAR - age - (1 if month > 1 else 0)
    return f"{year:04d}-{month:02d}"


class _Builder:
    """One household under construction (see :func:`build_spec`)."""

    def __init__(self, facets: dict[str, str], rng: random.Random, seed: int):
        self.f = facets
        self.rng = rng
        self.seed = seed
        self.retired = facets["life_stage"] == "retired"
        self.couple = facets["household"] != "single"
        self.two_earners = facets["household"] == "couple_two_earners"
        self.people: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        # Who is on marketplace coverage now, and the age each person stops working when an event moves it.
        self.bridged: set[int] = set()
        self.stops_at: dict[int, int] = {}

    # --- random helpers ---------------------------------------------------------------------------

    def u(self, bounds: tuple[float, float]) -> float:
        return self.rng.uniform(*bounds)

    def i(self, bounds: tuple[int, int]) -> int:
        return self.rng.randint(*bounds)

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    # --- people -----------------------------------------------------------------------------------

    def ages(self) -> None:
        stage = self.f["life_stage"]
        children = self.f["children"]
        if self.retired:
            lo, hi = r.STAGE_AGES["retired_marketplace" if self.f["health"] == "marketplace" else "retired_medicare"]
            if self.f["savings_level"] == "none":
                # Retired with nothing saved: old enough to draw Social Security.
                lo = max(lo, r.EARLIEST_CLAIM_AGE)
        else:
            lo, hi = r.STAGE_AGES[stage]
        if children != "none":
            child_lo, child_hi = r.CHILD_AGES[children]
            lo, hi = max(lo, child_lo + r.PARENT_GAP[0]), min(hi, child_hi + r.PARENT_GAP[1])
        self.age = self.i((lo, hi))
        self.child_ages: list[int] = []
        if children != "none":
            child_lo, child_hi = r.CHILD_AGES[children]
            lo_c, hi_c = max(child_lo, self.age - r.PARENT_GAP[1]), min(child_hi, self.age - r.PARENT_GAP[0])
            self.child_ages = sorted(
                (self.i((lo_c, hi_c)) for _ in range(self.i(r.CHILD_COUNTS[children]))), reverse=True
            )
        self.spouse_age = None
        if self.couple:
            gap = self.i((-6, 6))
            if self.retired:
                spouse_lo, spouse_hi = 58, 85
                if self.f["health"] == "marketplace":
                    spouse_hi = r.MEDICARE_AGE + 2
            else:
                spouse_lo, spouse_hi = 23, r.MEDICARE_AGE - 1
            self.spouse_age = min(max(self.age + gap, spouse_lo), spouse_hi)

    def income(self) -> None:
        level = self.f["income_level"]
        self.household_pay = _round(self.u(r.INCOME[level]), 500)
        if self.two_earners:
            share = self.u(r.EARNER_SHARE)
            self.pay = [_round(self.household_pay * share, 500), _round(self.household_pay * (1 - share), 500)]
        else:
            self.pay = [self.household_pay, 0]

    def person(self, index: int, age: int) -> dict[str, Any]:
        month = self.i((1, 12))
        person: dict[str, Any] = {
            "id": f"adult{index + 1}",
            "name": f"Adult {index + 1}",
            "age": age,
            "birth": _birth(age, month),
            "gender": self.rng.choice(("female", "male")),
            "state": self.f["state"],
            "mortality": "stochastic",
            "accounts": [],
            "healthcare": {"medical_costs": True, "medicare": True},
        }
        return person

    # --- the household ------------------------------------------------------------------------------

    def build(self) -> dict[str, Any]:
        self.ages()
        self.income()
        primary = self.person(0, self.age)
        self.people.append(primary)
        if self.couple:
            self.people.append(self.person(1, self.spouse_age))
        self.retirement_ages()
        self.jobs()
        self.children()
        self.accounts()
        if self.f["income_type"] == "pension":
            self.pension()
        self.social_security()
        self.housing()
        self.debts()
        self.health()
        self.insurance()
        self.upcoming_event()
        self.bridge_health_coverage()
        self.budget()
        self.retirement_spending()
        return self.spec()

    def retirement_ages(self) -> None:
        for index, person in enumerate(self.people):
            age = person["age"]
            if self.retired:
                person["retirement_age"] = self.i((max(55, age - 18), age - 1)) if age > 55 else age - 1
            elif index == 0 or self.two_earners:
                lo, hi = r.RETIREMENT_AGES[self.f["life_stage"]]
                # A household plans to stop no sooner than its savings can carry it (with little saved, not before
                # Social Security can start).
                lo = max(lo, r.RETIREMENT_AGE_MIN[self.f["savings_level"]])
                # An upcoming job event needs a few working years left to happen in.
                soonest = age + (3 if self.f["event"] in ("job_change", "job_loss", "early_retirement") else 1)
                person["retirement_age"] = self.i((max(lo, soonest), max(hi, soonest)))
            else:
                # A spouse without a job stops being covered by the earner's plan when the earner retires.
                years_left = self.people[0]["retirement_age"] - self.people[0]["age"]
                person["retirement_age"] = age + years_left

    # --- pay ------------------------------------------------------------------------------------------

    def jobs(self) -> None:
        self.job_ids: list[str | None] = [None, None]
        self.w2: list[bool] = [False, False]
        if self.retired:
            return
        kind = self.f["income_type"]
        primary = self.people[0]
        if kind == "self_employed":
            business_id = "business1"
            primary["self_employment"] = {
                "id": business_id,
                "business": "Business A",
                "net_profit_annual": self.pay[0],
                "growth_pct": "economy",
            }
            primary["estimated_payments"] = {"policy": "current_year"}
            self.job_ids[0] = business_id
        else:
            primary["jobs"] = [self.w2_job(0, kind)]
            self.w2[0] = True
        if self.two_earners:
            spouse_kind = "bonus" if self.chance(0.3) else "salary"
            self.people[1]["jobs"] = [self.w2_job(1, spouse_kind)]
            self.w2[1] = True

    def w2_job(self, index: int, kind: str) -> dict[str, Any]:
        job_id = f"job{index + 1}"
        self.job_ids[index] = job_id
        job: dict[str, Any] = {
            "id": job_id,
            "company": f"Employer {_LETTERS[index]}",
            "salary_annual": self.pay[index],
            "raise_pct": "economy",
            "payroll": {"withholding": "w4_default"},
        }
        if kind == "bonus":
            job["bonus_pct"] = _round(self.u((5, 25)), 1)
            if self.chance(0.5):
                job["bonus_range_pct"] = [_round(self.u((30, 80)), 5), _round(self.u((110, 160)), 5)]
        elif kind == "stock_comp":
            refresher = _round(self.pay[index] * self.u((0.1, 0.6)), 1000)
            plan: dict[str, Any] = {
                "refresher_value": refresher,
                "vesting_schedule_pct": [25, 25, 25, 25],
                "existing_grants": [
                    {
                        "grant_year": r.START_YEAR - years_ago,
                        "value": _round(refresher * self.u((0.8, 1.6)), 1000),
                        "vesting_schedule_pct": [25, 25, 25, 25],
                    }
                    for years_ago in range(1, self.i((1, 3)) + 1)
                ],
            }
            if self.chance(0.4):
                plan["espp_discount_pct"] = self.rng.choice((5, 10, 15))
                plan["espp_contribution_pct"] = _round(self.u((3, 10)), 1)
            job["stock_plan"] = plan
        return job

    # --- accounts -------------------------------------------------------------------------------------

    def accounts(self) -> None:
        mix, savings = self.f["account_mix"], self.f["savings_level"]
        primary = self.people[0]
        # The checking balance and the sweep's cash floor are months of spending, set once the budget is known.
        self.cash_months = self.u(r.CASH_MONTHS[savings])
        self.extra_cash = 0
        self.checking: dict[str, Any] = {
            "kind": "bank",
            "id": "checking",
            "company": "Example Bank",
            "type": "Checking",
            "balance": 0,
            "interest_pct": round(self.u(r.CHECKING_INTEREST_PCT), 2),
            "primary": True,
        }
        if self.couple:
            self.checking["joint"] = True
        primary["accounts"].append(self.checking)

        if self.retired:
            target = self.u(r.RETIREE_SAVINGS[savings]) * self.household_pay
        else:
            age = self.people[0]["age"]
            multiple = max(r.TARGET_MIN, r.TARGET_PER_YEAR * (age - r.TARGET_FROM_AGE))
            target = self.u(r.WORKER_SAVINGS[savings]) * multiple * self.household_pay
        self.investable = _round(target, 500)
        weights = self.mix_weights(mix)
        total_weight = sum(weights.values())
        amounts = {name: _round(self.investable * w / total_weight) for name, w in weights.items()}

        self.allocation = self.allocation_pct()
        self.brokerage_id: str | None = None
        self.hsa_owner: int | None = None
        if mix == "cash_only":
            self.savings_bank(amounts.get("cash", 0))
        if "pretax" in amounts:
            self.pretax_accounts(amounts["pretax"], roth=amounts.get("roth", 0) if mix != "cash_only" else 0)
        if "roth" in amounts:
            self.roth_ira(amounts["roth"])
        if "taxable" in amounts:
            self.brokerage(amounts["taxable"])
        if "hsa" in amounts:
            self.hsa(amounts["hsa"])
        if "fixed" in amounts:
            self.fixed_income(amounts["fixed"])
        if mix == "all" and self.kids:
            self.plan_529()
        if self.brokerage_id is None and mix != "cash_only":
            self.savings_bank(0)
        self.savings_policy: dict[str, Any] = {
            "cash_floor": 0,
            "sweep_to": self.brokerage_id or "savings",
            "source_bank": "checking",
        }
        primary["savings_policy"] = self.savings_policy

    def mix_weights(self, mix: str) -> dict[str, float]:
        u = self.u
        if mix == "cash_only":
            return {"cash": 1.0}
        if mix == "pretax":
            return {"pretax": 1.0}
        if mix == "pretax_roth":
            return {"pretax": u((0.55, 0.8)), "roth": u((0.2, 0.45))}
        if mix == "taxable_lots":
            return {"pretax": u((0.4, 0.7)), "taxable": u((0.3, 0.6))}
        if mix == "hsa":
            return {"pretax": u((0.75, 0.95)), "hsa": u((0.05, 0.25))}
        if mix == "fixed_income":
            return {"pretax": u((0.5, 0.8)), "fixed": u((0.2, 0.5))}
        return {
            "pretax": u((0.3, 0.5)),
            "roth": u((0.1, 0.25)),
            "taxable": u((0.1, 0.3)),
            "hsa": u((0.03, 0.08)),
            "fixed": u((0.05, 0.15)),
        }

    def allocation_pct(self) -> dict[str, int]:
        equity = _round(self.u(r.ALLOCATION_EQUITY[self.f["allocation"]]), 5)
        if equity >= 100:
            return {"equity": 100}
        if self.f["allocation"] == "conservative":
            cash = _round(self.u((0, 10)), 5)
            return {k: v for k, v in (("equity", equity), ("bond", 100 - equity - cash), ("cash", cash)) if v}
        return {"equity": equity, "bond": 100 - equity}

    def savings_bank(self, balance: int) -> None:
        self.people[0]["accounts"].append(
            {
                "kind": "bank",
                "id": "savings",
                "company": "Example Savings",
                "type": "Savings",
                "balance": balance,
                "interest_pct": round(self.u(r.SAVINGS_INTEREST_PCT), 2),
                **({"joint": True} if self.couple else {}),
            }
        )

    def owners_by_pay(self) -> list[tuple[int, float]]:
        """The people holding retirement savings and their shares (by pay; a one-earner couple's second
        spouse holds a little from earlier work)."""
        if not self.couple:
            return [(0, 1.0)]
        if self.two_earners:
            total = self.pay[0] + self.pay[1]
            return [(0, self.pay[0] / total), (1, self.pay[1] / total)]
        second = self.u((0.0, 0.2))
        return [(0, 1 - second), (1, second)]

    def pretax_accounts(self, pretax: int, roth: int) -> None:
        mix = self.f["account_mix"]
        deferral = r.DEFERRAL_PCT[self.f["savings_level"]]
        roth_share_of_roth = self.u((0.3, 0.7)) if roth else 0.0
        self.roth_in_401k = _round(roth * roth_share_of_roth)
        for index, share in self.owners_by_pay():
            person = self.people[index]
            balance = _round(pretax * share)
            roth_balance = _round(self.roth_in_401k * share)
            job_id = self.job_ids[index] if self.w2[index] else None
            if job_id is not None:
                account: dict[str, Any] = {
                    "kind": "401k",
                    "id": f"k401_{index + 1}",
                    "job": job_id,
                    "pretax_balance": balance,
                    "roth_balance": roth_balance,
                    "allocation_pct": dict(self.allocation),
                }
                rate = self.i(deferral)
                if mix in ("pretax_roth", "all") and rate:
                    roth_rate = self.i((0, rate))
                    account["pretax_contrib_pct"] = rate - roth_rate
                    account["roth_contrib_pct"] = roth_rate
                else:
                    account["pretax_contrib_pct"] = rate
                tiers = self.rng.choice(r.MATCH_FORMULAS)
                if tiers:
                    account["match_tiers"] = [{"match_pct": m, "up_to_pay_pct": p} for m, p in tiers]
                person["accounts"].append(account)
            else:
                # A rollover IRA (a retiree, a self-employed earner, or a spouse not working now).
                ira: dict[str, Any] = {
                    "kind": "traditional_ira",
                    "id": f"ira_{index + 1}",
                    "balance": balance + roth_balance,
                    "allocation_pct": dict(self.allocation),
                }
                person["accounts"].append(ira)
                if index == 0 and self.job_ids[0] == "business1" and self.f["savings_level"] != "none":
                    business = person["self_employment"]
                    business["sep_ira_contrib_pct"] = _round(self.u((5, 20)), 1)
                    business["sep_account"] = ira["id"]

    def roth_ira(self, total: int) -> None:
        balance = max(0, total - self.roth_in_401k)
        roth: dict[str, Any] = {
            "kind": "roth_ira",
            "id": "roth1",
            "balance": balance,
            "allocation_pct": dict(self.allocation),
        }
        self.people[0]["accounts"].append(roth)
        if not self.retired and self.f["savings_level"] in ("on_track", "ahead"):
            self.people[0].setdefault("contribution_plans", []).append({"account": "roth1", "max_out": True})

    def brokerage(self, total: int) -> None:
        self.brokerage_id = "brokerage1"
        lots = []
        count = self.i((1, 4))
        remaining = total
        for n in range(count):
            value = remaining if n == count - 1 else _round(total * self.u((0.1, 0.5)))
            value = max(0, min(value, remaining))
            remaining -= value
            years_ago = self.i((0, 15))
            basis_share = self.u((0.4, 1.0)) if years_ago else self.u((0.9, 1.05))
            lots.append(
                {
                    "value": value,
                    "cost_basis": _round(value * basis_share),
                    "acquired_year": r.START_YEAR - years_ago,
                }
            )
        lots = [lot for lot in lots if lot["value"] > 0] or lots[-1:]
        account: dict[str, Any] = {
            "kind": "brokerage",
            "id": self.brokerage_id,
            "company": "Example Brokerage",
            "lots": lots,
            "allocation_pct": dict(self.allocation),
        }
        if self.chance(0.5):
            account["dividend_yield_pct"] = round(self.u((1.0, 2.5)), 1)
        if self.couple:
            account["joint"] = True
        self.people[0]["accounts"].append(account)

    def hsa(self, total: int) -> None:
        owner = 0
        if not self.w2[0] and self.two_earners:
            owner = 1  # the spouse with the workplace plan holds the HSA
        self.hsa_owner = owner
        coverage = "family" if (self.couple or self.kids) else "individual"
        self.people[owner]["accounts"].append(
            {
                "kind": "hsa",
                "id": "hsa1",
                "coverage": coverage,
                "balance": total,
                "allocation_pct": dict(self.allocation),
            }
        )

    def fixed_income(self, total: int) -> None:
        count = self.i((1, 3))
        instruments = self.rng.sample(("cd", "treasury", "i_bond", "bond_fund"), count)
        remaining = total
        for n, instrument in enumerate(instruments):
            face = remaining if n == count - 1 else _round(total * self.u((0.2, 0.6)))
            face = max(0, min(face, remaining))
            remaining -= face
            holding: dict[str, Any] = {
                "kind": "fixed_income",
                "id": f"fixed{n + 1}",
                "instrument": instrument,
                "name": _INSTRUMENT_NAMES[instrument],
                "face": face,
            }
            if instrument == "cd":
                holding["rate_pct"] = round(self.u((3.0, 4.8)), 2)
                holding["maturity"] = f"{r.START_YEAR + self.i((1, 5))}-{self.i((1, 12)):02d}"
                holding["early_withdrawal_penalty_months"] = self.rng.choice((3, 6, 12))
            elif instrument == "treasury":
                holding["rate_pct"] = round(self.u((3.0, 4.8)), 2)
                holding["maturity"] = f"{r.START_YEAR + self.i((1, 10))}-{self.i((1, 12)):02d}"
            elif instrument == "i_bond":
                holding["rate_pct"] = round(self.u((0.0, 1.3)), 1)
                holding["purchased"] = f"{r.START_YEAR - self.i((1, 5))}-{self.i((1, 12)):02d}"
            else:
                holding["rate_pct"] = round(self.u((3.0, 4.5)), 2)
                holding["cost_basis"] = _round(face * self.u((0.85, 1.05)))
            self.people[0]["accounts"].append(holding)

    def plan_529(self) -> None:
        primary = self.people[0]
        for child in primary.get("children", []):
            account_id = f"plan529_{child['id']}"
            age = r.START_YEAR - child["birth_year"]
            primary["accounts"].append(
                {
                    "kind": "529",
                    "id": account_id,
                    "beneficiary": child["id"],
                    "balance": _round(self.household_pay * self.u((0.0, 0.04)) * max(1, age)),
                    "allocation_pct": dict(self.allocation),
                }
            )
            if not self.retired and self.f["savings_level"] != "none":
                primary.setdefault("contribution_plans", []).append(
                    {"account": account_id, "amount_annual": _round(self.u((1200, 6000)))}
                )

    # --- Social Security ----------------------------------------------------------------------------

    def earnings_history(self, final_pay: float, career_start: int, last_age: int, age: int) -> dict[str, int]:
        """A synthetic earnings record: pay rising through a career to ``final_pay`` (start-year dollars) at
        ``last_age``, deflated by a flat design rate per year back (the engine caps each year at the wage
        base)."""
        history: dict[str, int] = {}
        birth_year = r.START_YEAR - age
        for work_age in range(career_start, last_age + 1):
            year = birth_year + work_age
            if year >= r.START_YEAR:
                break
            if year < r.FIRST_EARNINGS_YEAR:
                continue
            career = 0.6 + 0.4 * min(1.0, (work_age - career_start) / 25)
            history[str(year)] = _round(final_pay * career * 1.035 ** -(r.START_YEAR - 1 - year), 10)
        return history

    def social_security(self) -> None:
        for index, person in enumerate(self.people):
            age = person["age"]
            ss: dict[str, Any] = {"fra_from_birth_year": True}
            career_start = self.i((21, 25))
            earner = self.pay[index] > 0 or (self.retired and (index == 0 or self.two_earners))
            if self.retired:
                # A retiree claims no later than their savings can bridge: one with little saved claims as soon as
                # they can.
                soonest = max(r.EARLIEST_CLAIM_AGE, min(age, person["retirement_age"], 70))
                ss["claim_age"] = self.i((soonest, min(70, soonest + r.CLAIM_DELAY[self.f["savings_level"]])))
                if earner:
                    ss["earnings_history"] = self.earnings_history(
                        self.retiree_pay(index), career_start, person["retirement_age"] - 1, age
                    )
            else:
                soonest = max(r.EARLIEST_CLAIM_AGE, min(person["retirement_age"], 67))
                ss["claim_age"] = self.i((soonest, min(70, soonest + r.CLAIM_DELAY[self.f["savings_level"]])))
                if self.w2[index] and age > career_start:
                    ss["assumed_career_start_age"] = career_start
                elif earner and age > career_start:
                    ss["earnings_history"] = self.earnings_history(self.pay[index], career_start, age - 1, age)
            if not earner:
                # A spouse who worked a few years before staying home, and takes the spousal benefit.
                years = self.i((0, 10))
                if years and age > career_start + years:
                    ss["earnings_history"] = self.earnings_history(
                        self.household_pay * self.u((0.2, 0.4)), career_start, career_start + years - 1, age
                    )
                ss["spousal_benefit"] = True
            person["social_security"] = ss

    def retiree_pay(self, index: int) -> float:
        if not self.couple:
            return self.household_pay
        if self.two_earners:
            return self.household_pay * (0.55 if index == 0 else 0.45)
        return self.household_pay

    # --- children -----------------------------------------------------------------------------------

    def children(self) -> None:
        self.kids = []
        for n, age in enumerate(self.child_ages):
            self.kids.append(self.child(n, r.START_YEAR - age))
        total = sum(child["cost_override_annual"] + child.get("care_expenses_annual", 0) for child in self.kids)
        cap = r.CHILD_COST_MAX_SHARE * self.household_pay
        if total > cap:
            # Children's costs are scaled down, all alike, to what the household's pay carries.
            for child in self.kids:
                child["cost_override_annual"] = max(500, _round(child["cost_override_annual"] * cap / total))
                if "care_expenses_annual" in child:
                    child["care_expenses_annual"] = max(100, _round(child["care_expenses_annual"] * cap / total))
        if self.kids:
            self.people[0]["children"] = list(self.kids)

    def child(self, n: int, birth_year: int) -> dict[str, Any]:
        cost = min(r.CHILD_COST_CAP, max(r.CHILD_COST_FLOOR, _round(self.household_pay * self.u(r.CHILD_COST_SHARE))))
        college = self.household_pay * self.u(r.COLLEGE_SHARE) if self.chance(0.75) else 0
        college = _round(min(college, r.COLLEGE_ANNUAL_MAX), 1000)
        child: dict[str, Any] = {
            "id": f"child{n + 1}",
            "name": f"Child {n + 1}",
            "birth_year": birth_year,
            "birth_month": self.i((1, 12)),
            "cost_override_annual": cost,
            "college_cost_annual": college,
        }
        if r.START_YEAR - birth_year < 13 and self.chance(0.3):
            child["care_expenses_annual"] = _round(self.u((1500, 6000)))
        return child

    # --- pensions -----------------------------------------------------------------------------------

    def pension(self) -> None:
        primary = self.people[0]
        survivor = {"survivor_pct": 50} if self.couple else {}
        if self.retired:
            primary["accounts"].append(
                {
                    "kind": "pension",
                    "id": "pension1",
                    "company": "Employer A",
                    "vesting_years": 5,
                    "years_of_service": self.i((10, 35)),
                    "benefit_annual": _round(self.household_pay * self.u((0.15, 0.45))),
                    "start_age": primary["retirement_age"],
                    "cola_pct": round(self.u((0.0, 2.0)), 1),
                    **survivor,
                }
            )
            return
        age = primary["age"]
        primary["accounts"].append(
            {
                "kind": "pension",
                "id": "pension1",
                "company": "Employer A",
                "job": "job1",
                "vesting_years": 5,
                "years_of_service": max(0, min(age - 22, self.i((0, 30)))),
                "benefit_multiplier_pct": round(self.u((1.0, 2.2)), 2),
                "final_salary_annual": self.pay[0],
                "start_age": max(primary["retirement_age"], r.EARLIEST_CLAIM_AGE),
                "cola_pct": round(self.u((0.0, 2.0)), 1),
                **survivor,
            }
        )

    # --- housing ------------------------------------------------------------------------------------

    def home_expenses(self, value: float) -> dict[str, Any]:
        expenses: dict[str, Any] = {
            "property_tax_pct": round(self.u(r.PROPERTY_TAX_PCT), 2),
            "insurance_pct": round(self.u(r.HOME_INSURANCE_PCT), 2),
            "maintenance_annual": _round(value * self.u(r.MAINTENANCE_PCT) / 100),
            "maintenance_growth_pct": "economy",
        }
        if self.chance(0.3):
            expenses["hoa_monthly"] = _round(self.u(r.HOA_MONTHLY), 10)
            expenses["hoa_growth_pct"] = "economy"
        return expenses

    def mortgage_rate(self, year: int) -> float:
        for last_year, bounds in r.MORTGAGE_RATE_PCT:
            if year <= last_year:
                return round(self.u(bounds), 3)
        raise AssertionError("unreachable")

    def rental(self, rental_id: str = "rental1") -> dict[str, Any]:
        share = self.u(r.RETIREE_RENT_SHARE if self.retired else r.RENT_SHARE)
        rent = max(r.RENT_FLOOR_MONTHLY, self.housing_base() * share / 12)
        return {
            "kind": "rental",
            "id": rental_id,
            "name": "Apartment",
            "rent_monthly": _round(min(rent, self.housing_cap() / 12), 10),
            "rent_growth_pct": "economy",
        }

    def gross_income(self) -> float:
        """The yearly income housing and debts are sized against (a budget estimate): a worker household's pay,
        a retiree's expected income before tax (Social Security, pension and a draw on savings)."""
        if not self.retired:
            return self.household_pay
        return self.income_estimate() / (1 - r.RETIREE_TAX_SHARE)

    def housing_cap(self) -> float:
        """The most the household's yearly housing costs may come to (rent, or a home's payment and upkeep)."""
        return r.HOUSING_COST_MAX_SHARE * self.gross_income()

    def housing_base(self) -> float:
        """The pay housing is sized to: a worker household's pay, a share of a retiree's final career pay."""
        return self.household_pay * (r.RETIREE_HOUSING_SHARE if self.retired else 1.0)

    def home_price(self, mortgaged: bool = True) -> int:
        """A home's price: a multiple of the housing base, at most what the income carries (its yearly costs
        estimated as a share of the price, :data:`~life_model_gym.households.ranges.HOME_COST_RATE`)."""
        price = max(r.HOME_PRICE_FLOOR, self.housing_base() * self.u(r.HOME_PRICE_MULTIPLE))
        carried = self.housing_cap() / r.HOME_COST_RATE["mortgaged" if mortgaged else "owned"]
        return _round(max(r.HOME_PRICE_MIN, min(price, carried)), 1000)

    def owned_home(self, mortgaged: bool) -> dict[str, Any]:
        age = self.people[0]["age"]
        max_years = max(1, min(35, age - 22))
        price = self.home_price(mortgaged)
        if mortgaged:
            term = 15 if self.chance(0.2) else 30
            years_ago = self.i((0, min(max_years, term - 1)))
        else:
            years_ago = self.i((min(max_years, 3), max_years))
        purchase_price = _round(price / (1 + self.u(r.PAST_HOME_GROWTH_PCT) / 100) ** years_ago, 1000)
        home: dict[str, Any] = {
            "kind": "home",
            "id": "home1",
            "name": "Home",
            "purchase_price": purchase_price,
            "current_value": price,
            "expenses": self.home_expenses(price),
        }
        if mortgaged:
            year = r.START_YEAR - years_ago - 1 if years_ago else r.START_YEAR - 1
            month = self.i((1, 12))
            ltv = self.u(r.LTV)
            home["down_payment"] = _round(purchase_price * (1 - ltv))
            home["mortgage"] = {
                "original_amount": _round(purchase_price * ltv),
                "rate_pct": self.mortgage_rate(year),
                "term_years": term,
                "origination": f"{year}-{month:02d}",
            }
        return home

    def housing(self) -> None:
        housing = self.f["housing"]
        primary = self.people[0]
        if housing in ("renter", "plans_to_buy"):
            primary["housing"] = [self.rental()]
        else:
            primary["housing"] = [self.owned_home(mortgaged=housing == "owner_mortgage")]
        if housing == "plans_to_buy":
            year = r.START_YEAR + self.i(r.EVENT_YEARS)
            price = self.home_price()
            down = _round(price * self.u(r.PLANNED_DOWN_SHARE))
            # They have been saving the down payment.
            self.extra_cash += _round(down * self.u(r.SAVED_AHEAD_SHARE))
            self.events.append(
                {
                    "id": "buy_home",
                    "at": {"year": year},
                    "person": "adult1",
                    "name": "Leave the rental and buy a home",
                    "action": "move",
                    "end_rental": "rental1",
                    "buy_home": {
                        "kind": "home",
                        "id": "home2",
                        "name": "New home",
                        "purchase_price": price,
                        "down_payment": down,
                        "mortgage": {
                            "original_amount": price - down,
                            "rate_pct": self.mortgage_rate(year),
                            "term_years": 30,
                            "start_year": year,
                        },
                        "expenses": self.home_expenses(price),
                    },
                }
            )

    # --- debts --------------------------------------------------------------------------------------

    def debts(self) -> None:
        kind = self.f["debts"]
        if kind == "none":
            return
        if kind == "mixed":
            kinds = self.rng.sample(("student_loan", "car_loan", "credit_card"), self.i((2, 3)))
        else:
            kinds = [kind]
        debts = []
        for debt in sorted(kinds):
            if debt == "student_loan":
                debts.append(self.student_loan())
            elif debt == "car_loan":
                debts.append(self.car_loan())
            else:
                debts.append(self.credit_card())
        self.people[0]["debts"] = debts
        self.cap_debt_service(debts)

    def cap_debt_service(self, debts: list[dict[str, Any]]) -> None:
        """Scale the debts down, all alike, when their yearly payments exceed what the income carries."""
        cap = r.DEBT_SERVICE_MAX_SHARE * self.gross_income()
        service = sum(self.debt_payment(debt) for debt in debts)
        if service > cap:
            self.scale_debts(debts, cap / service)

    @staticmethod
    def scale_debts(debts: list[dict[str, Any]], scale: float) -> None:
        """Scale debts down by ``scale``: a loan's amount, a card's limit, balance and payment."""
        for debt in debts:
            if debt["kind"] == "credit_card":
                debt["credit_limit"] = max(500, _round(debt["credit_limit"] * scale))
                debt["balance"] = min(debt["credit_limit"], _round(debt["balance"] * scale))
                debt["payment_monthly"] = max(r.CARD_PAYMENT_MIN, _round(debt["payment_monthly"] * scale, 10))
            else:
                debt["original_amount"] = max(r.LOAN_MIN, _round(debt["original_amount"] * scale, 500))

    def debt_payment(self, debt: dict[str, Any]) -> float:
        """A debt's yearly payment (a budget estimate: a loan's level payment on its original amount)."""
        if debt["kind"] == "credit_card":
            return debt["payment_monthly"] * 12
        months = debt.get("term_months") or debt["term_years"] * 12
        return 12 * self.payment(debt["original_amount"], debt["rate_pct"], months)

    def origination(self, years_ago_bounds: tuple[int, int]) -> tuple[str, int]:
        years_ago = self.i(years_ago_bounds)
        month = self.i((1, 12))
        year = r.START_YEAR - years_ago - 1
        return f"{year}-{month:02d}", years_ago

    def scaled(self, share: tuple[float, float], bounds: tuple[int, int]) -> int:
        """An amount drawn as a share of household pay, clamped to ``bounds``."""
        return min(bounds[1], max(bounds[0], _round(self.household_pay * self.u(share), 500)))

    def student_loan(self) -> dict[str, Any]:
        b = r.STUDENT_LOAN
        origination, _ = self.origination(b["years_ago"])
        loan_type = (
            "plus" if self.retired else self.rng.choice(("federal_unsubsidized", "federal_subsidized", "private"))
        )
        return {
            "kind": "student",
            "id": "student_loan",
            "loan_type": loan_type,
            "school": "Example University",
            "original_amount": self.scaled(b["share"], b["bounds"]),
            "rate_pct": round(self.u(b["rate_pct"]), 2),
            "term_years": self.rng.choice((10, 10, 15, 20)),
            "origination": origination,
        }

    def car_loan(self) -> dict[str, Any]:
        b = r.CAR_LOAN
        origination, _ = self.origination(b["years_ago"])
        return {
            "kind": "car",
            "id": "car_loan",
            "name": "Car",
            "original_amount": self.scaled(b["share"], b["bounds"]),
            "rate_pct": round(self.u(b["rate_pct"]), 2),
            "term_months": self.rng.choice((48, 60, 72)),
            "origination": origination,
        }

    def credit_card(self) -> dict[str, Any]:
        b = r.CREDIT_CARD
        limit = self.scaled(b["share"], b["bounds"])
        balance = _round(limit * self.u(b["used"]))
        return {
            "kind": "credit_card",
            "id": "credit_card",
            "name": "Example Card",
            "credit_limit": limit,
            "balance": balance,
            "rate_pct": round(self.u(b["rate_pct"]), 2),
            "payment_strategy": "fixed",
            "payment_monthly": max(r.CARD_PAYMENT_MIN, _round(balance * self.u(b["payment_share"]), 10)),
        }

    # --- health and insurance -----------------------------------------------------------------------

    def health(self) -> None:
        health = self.f["health"]
        if health in ("employer", "employer_hdhp"):
            holder = 0 if self.w2[0] else 1
            job = self.people[holder]["jobs"][0]
            premium = self.u(r.EMPLOYER_PREMIUM_MONTHLY[health]) * (2 if (self.couple or self.kids) else 1)
            cap = r.PREMIUM_MAX_SHARE * self.household_pay / 12
            job["payroll"]["health_premium_monthly"] = _round(min(premium, cap), 5)
            if health == "employer_hdhp" and self.hsa_owner == holder:
                job["payroll"]["hsa_employer_annual"] = _round(self.u((250, 1000)), 50)
                self.people[holder].setdefault("contribution_plans", []).append(
                    {"account": "hsa1", "amount_annual": _round(self.u((600, 2400)), 50), "source": "payroll"}
                )
        elif health == "marketplace":
            for person in self.people:
                if person["age"] < r.MEDICARE_AGE:
                    person.setdefault("insurance", []).append(self.marketplace_policy(None))
                    self.bridged.add(self.people.index(person))

    def marketplace_policy(self, start_age: int | None) -> dict[str, Any]:
        premium = _round(self.u(r.MARKETPLACE_PREMIUM_ANNUAL))
        policy: dict[str, Any] = {
            "kind": "health",
            "company": "Example Health",
            "premium_annual": premium,
            "coverage_amount": 1_000_000,
            "deductible": _round(self.u((1000, 6000))),
            "oop_max_annual": _round(self.u((6000, 9500))),
            "coinsurance_pct": 20,
            "coverage_end_age": r.MEDICARE_AGE - 1,
            "marketplace": {
                "slcsp_monthly": _round(premium / 12 * self.u(r.BENCHMARK_SHARE), 10),
                "advance_monthly": "estimate",
            },
        }
        if start_age is not None:
            policy["coverage_start_age"] = start_age
        return policy

    def bridge_health_coverage(self) -> None:
        """A marketplace policy from the end of work to Medicare for anyone stopping before Medicare age."""
        for index, person in enumerate(self.people):
            if index in self.bridged:
                continue
            stop = self.stops_at.get(index, person["retirement_age"])
            if stop >= r.MEDICARE_AGE:
                continue
            start = None if stop <= person["age"] else int(stop)
            person.setdefault("insurance", []).append(self.marketplace_policy(start))

    def insurance(self) -> None:
        kind = self.f["insurance"]
        primary = self.people[0]
        age = primary["age"]
        policies = primary.setdefault("insurance", [])
        if kind in ("term_life", "term_life_disability"):
            benefit = _round(max(self.household_pay, 40_000) * self.u(r.TERM_LIFE_MULTIPLE), 10_000)
            rate = self.u(r.TERM_PREMIUM_PER_1000_MONTHLY) * (1 + max(0, age - 30) / 8)
            term = self.rng.choice((10, 20, 30))
            policies.append(
                {
                    "kind": "life",
                    "policy": "term",
                    "death_benefit": benefit,
                    "premium_monthly": max(10, _round(benefit / 1000 * rate, 1)),
                    "term_years": term,
                    "issue_year": r.START_YEAR - self.i((0, term - 1)),
                    **({"beneficiary": "adult2"} if self.couple else {}),
                }
            )
        if kind == "term_life_disability":
            holder = 0 if self.pay[0] else 1
            pay = self.pay[holder]
            self.people[holder].setdefault("insurance", []).append(
                {
                    "kind": "disability",
                    "company": "Example Insurer",
                    "premium_annual": _round(pay * self.u(r.DISABILITY_PREMIUM_SHARE), 10),
                    "coverage_amount": _round(pay * 0.6),
                    "benefit_pct": 60,
                    "benefit_max_monthly": _round(pay * 0.6 / 12 * self.u((0.8, 1.2)), 100),
                    "elimination_months": self.rng.choice((3, 6)),
                    "coverage_end_age": r.MEDICARE_AGE,
                }
            )
        elif kind == "whole_life":
            lo, hi = r.WHOLE_LIFE_BENEFIT_BOUNDS
            benefit = min(hi, max(lo, _round(self.household_pay * self.u(r.WHOLE_LIFE_MULTIPLE), 10_000)))
            years = self.i((1, max(1, min(30, age - 22))))
            premium = _round(benefit / 1000 * self.u(r.WHOLE_LIFE_PREMIUM_PER_1000_MONTHLY), 5)
            policies.append(
                {
                    "kind": "life",
                    "policy": "whole",
                    "death_benefit": benefit,
                    "premium_monthly": premium,
                    "issue_year": r.START_YEAR - years,
                    "cash_value": _round(premium * 12 * years * self.u((0.3, 0.7))),
                    "cash_value_growth_pct": round(self.u((2.5, 4.0)), 2),
                    "loan_interest_pct": round(self.u((5.0, 8.0)), 2),
                    **({"beneficiary": "adult2"} if self.couple else {}),
                }
            )
        elif kind == "long_term_care":
            for person in self.people if self.couple and self.chance(0.5) else self.people[:1]:
                person.setdefault("insurance", []).append(
                    {
                        "kind": "ltc",
                        "company": "Example Insurer",
                        "premium_annual": _round(
                            min(self.u(r.LTC_PREMIUM_ANNUAL), r.PREMIUM_MAX_SHARE * self.gross_income()), 50
                        ),
                        "coverage_amount": _round(self.u(r.LTC_BENEFIT_ANNUAL), 1000),
                        "elimination_months": self.rng.choice((3, 6)),
                        "benefit_growth_pct": self.rng.choice((0, 0, 3, 5)),
                    }
                )
                person["healthcare"]["long_term_care"] = True
                person["healthcare"]["medicaid"] = True
        if not policies:
            del primary["insurance"]

    # --- the upcoming event -------------------------------------------------------------------------

    def upcoming_event(self) -> None:
        event = self.f["event"]
        if event == "none":
            return
        # The earner the event happens to (the W-2 earner for a job change or loss when there is one).
        holder = 0
        if event in ("job_change", "job_loss") and not self.w2[0] and self.w2[1]:
            holder = 1
        person = self.people[holder]
        pid = person["id"]
        years_to_retire = person["retirement_age"] - person["age"]
        last = max(1, min(r.EVENT_YEARS[1], years_to_retire - 1)) if not self.retired else r.EVENT_YEARS[1]
        year = r.START_YEAR + self.i((1, last))
        job_id = self.job_ids[holder]
        if event == "job_change":
            if self.w2[holder]:
                self.events.append(
                    {
                        "id": "job_change",
                        "at": {"year": year},
                        "person": pid,
                        "name": "Change of pay",
                        "action": "change_job",
                        "job": job_id,
                        "salary_annual": _round(self.pay[holder] * self.u(r.JOB_CHANGE_PAY), 500),
                    }
                )
            else:
                leave = self.leave_job(pid, job_id, year, 0, "Close the business for a salaried job")
                self.events.append(leave)
                self.events.append(self.next_job(pid, holder, leave["at"], 1, self.u(r.JOB_CHANGE_PAY)))
        elif event == "job_loss":
            months = self.i(r.JOB_LOSS_SEVERANCE_MONTHS)
            severance = _round(self.pay[holder] * months / 12, 500) if self.w2[holder] else 0
            leave = self.leave_job(pid, job_id, year, severance, "Laid off")
            self.events.append(leave)
            gap = self.i(r.JOB_LOSS_GAP_MONTHS)
            self.events.append(self.next_job(pid, holder, leave["at"], gap, self.u(r.JOB_LOSS_NEW_PAY)))
        elif event == "home_purchase":
            price = self.home_price()
            # The down payment comes out of the old home's equity (its value less selling costs and the original
            # loan, a conservative estimate); any part beyond that they have been saving.
            old = self.people[0]["housing"][0]
            equity = old["current_value"] * (1 - r.SELLING_COST_SHARE) - old.get("mortgage", {}).get(
                "original_amount", 0
            )
            down = _round(min(price * self.u(r.MOVE_DOWN_SHARE), max(price * r.MOVE_DOWN_SHARE[0], equity)))
            if down > equity:
                self.extra_cash += _round((down - max(0.0, equity)) * self.u(r.SAVED_AHEAD_SHARE))
            self.events.append(
                {
                    "id": "move_home",
                    "at": {"year": year},
                    "person": "adult1",
                    "name": "Sell the home and buy another",
                    "action": "move",
                    "sell_home": "home1",
                    "buy_home": {
                        "kind": "home",
                        "id": "home2",
                        "name": "Next home",
                        "purchase_price": price,
                        "down_payment": down,
                        "mortgage": {
                            "original_amount": price - down,
                            "rate_pct": self.mortgage_rate(year),
                            "term_years": self.rng.choice((15, 30)),
                            "start_year": year,
                        },
                        "expenses": self.home_expenses(price),
                    },
                }
            )
        elif event == "new_child":
            primary = self.people[0]
            n = len(self.kids)
            child = self.child(n, year)
            primary.setdefault("children", []).append(child)
        elif event == "large_expense":
            amount = _round(self.gross_income() * self.u(r.LARGE_EXPENSE_SHARE), 500)
            # A planned cost: they have set part or all of it aside.
            self.extra_cash += _round(amount * self.u(r.SAVED_AHEAD_SHARE))
            if self.chance(0.6):
                self.events.append(
                    {
                        "id": "large_expense",
                        "at": {"year": year},
                        "person": "adult1",
                        "name": "A large one-time cost",
                        "action": "one_time_expense",
                        "amount": amount,
                    }
                )
            else:
                years = self.i((2, 4))
                self.events.append(
                    {
                        "id": "large_expense",
                        "at": {"year": year},
                        "person": "adult1",
                        "name": "A cost lasting a few years",
                        "action": "recurring_expense",
                        "amount_annual": _round(amount / years, 500),
                        "until": {"year": year + years - 1},
                    }
                )
        elif event == "early_retirement":
            planned = person["retirement_age"]
            # The planned age is at least three years away (retirement_ages), so this is always earlier.
            savings = self.f["savings_level"]
            early = max(person["age"] + 1, planned - self.i(r.EARLY_RETIREMENT_YEARS[savings]))
            early = min(planned - 1, max(early, r.EARLY_RETIREMENT_MIN_AGE[savings]))
            self.events.append(
                {
                    "id": "early_retirement",
                    "at": {"age": early},
                    "person": pid,
                    "name": "Retire early",
                    "action": "retire",
                }
            )
            self.stops_at[holder] = early
            if not self.two_earners and self.couple:
                self.stops_at[1] = self.people[1]["age"] + (early - person["age"])

    def leave_job(self, pid: str, job_id: str | None, year: int, severance: int, name: str) -> dict[str, Any]:
        event: dict[str, Any] = {
            "id": "leave_job",
            "at": {"year": year, "month": self.i((1, 10))},
            "person": pid,
            "name": name,
            "action": "change_job",
            "job": job_id,
            "stop": True,
        }
        if severance:
            event["severance"] = severance
        return event

    def next_job(self, pid: str, holder: int, left: dict[str, int], gap: int, pay_factor: float) -> dict[str, Any]:
        """A new job ``gap`` months after the month ``left`` (an event's ``at``) the old one ended."""
        index = left["year"] * 12 + left["month"] - 1 + gap
        return {
            "id": "next_job",
            "at": {"year": index // 12, "month": index % 12 + 1},
            "person": pid,
            "name": "Start a new job",
            "action": "change_job",
            "new_job": {
                "id": f"job{holder + 1}b",
                "company": f"Employer {_LETTERS[holder + 2]}",
                "salary_annual": _round(max(self.pay[holder], 20_000) * pay_factor, 500),
                "raise_pct": "economy",
                "payroll": {"withholding": "w4_default"},
            },
        }

    # --- the budget ---------------------------------------------------------------------------------

    @staticmethod
    def payment(principal: float, rate_pct: float, months: int) -> float:
        rate = rate_pct / 100 / 12
        if rate == 0:
            return principal / months
        return principal * rate / (1 - (1 + rate) ** -months)

    def fixed_costs(self) -> float:
        """The household's yearly fixed costs at the start (a budget estimate)."""
        primary = self.people[0]
        level = self.f["income_level"]
        # Housing: today's, or the home a planned purchase brings when that costs more (the household budgets for
        # it ahead, saving the difference until it moves).
        costs = max(
            [self.housing_cost(item) for item in primary.get("housing", [])]
            + [self.housing_cost(event["buy_home"]) for event in self.events if event.get("buy_home")]
        )
        for debt in primary.get("debts", []):
            costs += self.debt_payment(debt)
        for child in primary.get("children", []):
            if child["birth_year"] <= r.START_YEAR:
                costs += child["cost_override_annual"] + child.get("care_expenses_annual", 0)
            # College is budgeted ahead: its total spread over the years until it ends.
            ends = child["birth_year"] + r.COLLEGE_AGE + r.COLLEGE_YEARS
            costs += child["college_cost_annual"] * r.COLLEGE_YEARS / max(1, ends - r.START_YEAR)
        for person in self.people:
            costs += r.MEDICAL_ESTIMATE[person["age"] >= r.MEDICARE_AGE]
            for policy in person.get("insurance", []):
                if policy["kind"] == "life":
                    costs += policy["premium_monthly"] * 12
                elif policy["kind"] == "health":
                    if policy.get("coverage_start_age") is None:
                        costs += policy["premium_annual"] * r.MARKETPLACE_NET_SHARE[level]
                else:
                    costs += policy["premium_annual"]
            for job in person.get("jobs", []):
                costs += job["payroll"].get("health_premium_monthly", 0) * 12
        return costs

    def scale_saving(self, factor: float) -> None:
        """Scale every planned contribution by ``factor`` (deferral percentages and yearly amounts; a plan that
        maxes out an account is kept when at least half remains, else dropped)."""
        for person in self.people:
            business = person.get("self_employment")
            if business is not None and "sep_ira_contrib_pct" in business:
                pct = _round(business["sep_ira_contrib_pct"] * factor, 1)
                if pct > 0:
                    business["sep_ira_contrib_pct"] = pct
                else:
                    del business["sep_ira_contrib_pct"], business["sep_account"]
            for account in person["accounts"]:
                if account["kind"] == "401k":
                    for key in ("pretax_contrib_pct", "roth_contrib_pct"):
                        if key in account:
                            account[key] = int(account[key] * factor)
            plans = []
            for plan in person.get("contribution_plans", []):
                if plan.get("max_out"):
                    if factor >= 0.5:
                        plans.append(plan)
                    continue
                amount = _round(plan["amount_annual"] * factor, 50)
                if amount > 0:
                    plans.append({**plan, "amount_annual": amount})
            if plans:
                person["contribution_plans"] = plans
            else:
                person.pop("contribution_plans", None)

    def employer_match(self) -> float:
        """The employer's yearly 401(k) match on the planned deferrals (a budget estimate)."""
        match = 0.0
        for index, person in enumerate(self.people):
            for account in person["accounts"]:
                if account["kind"] != "401k":
                    continue
                deferral = account.get("pretax_contrib_pct", 0) + account.get("roth_contrib_pct", 0)
                for tier in account.get("match_tiers", []):
                    matched = min(deferral, tier["up_to_pay_pct"])
                    match += self.pay[index] * matched / 100 * tier["match_pct"] / 100
                    deferral -= matched
        return match

    def planned_saving(self) -> float:
        """What the household puts away each year by plan (deferrals and contribution plans), roughly."""
        saving = 0.0
        for index, person in enumerate(self.people):
            for account in person["accounts"]:
                if account["kind"] == "401k":
                    pct = account.get("pretax_contrib_pct", 0) + account.get("roth_contrib_pct", 0)
                    saving += self.pay[index] * pct / 100
            for plan in person.get("contribution_plans", []):
                saving += plan.get("amount_annual", 0) or (6_000 if plan.get("max_out") else 0)
            business = person.get("self_employment")
            if business is not None:
                saving += business["net_profit_annual"] * business.get("sep_ira_contrib_pct", 0) / 100
        return saving

    def income_estimate(self) -> float:
        """The household's yearly income after taxes at the start (a budget estimate)."""
        if not self.retired:
            return self.household_pay * (1 - r.TAX_SHARE[self.f["income_level"]])
        income = 0.0
        bridge = 0.0  # the benefits savings must stand in for until each claim starts
        benefits = self.benefit_estimates([self.retiree_pay(index) for index in range(len(self.people))])
        for person, own in zip(self.people, benefits, strict=True):
            income += own
            bridge += own * max(0, person["social_security"]["claim_age"] - person["age"])
        for account in self.people[0]["accounts"]:
            if account["kind"] == "pension":
                income += account.get("benefit_annual", 0)
        income += max(0.0, self.investable - bridge) * self.draw_rate(self.people[0]["age"])
        return income * (1 - r.RETIREE_TAX_SHARE)

    def real_return(self) -> float:
        """The real return a budget estimate expects on the household's savings: the design real returns of
        equity and of the rest, weighted by its allocation."""
        equity = self.allocation.get("equity", 0) / 100
        return equity * r.REAL_RETURN["equity"] + (1 - equity) * r.REAL_RETURN["other"]

    def draw_rate(self, age: float) -> float:
        """The yearly draw on savings, as a share of them, that lasts from ``age`` to the end of the run at the
        expected real return (a level real annuity payment; a budget estimate)."""
        years = max(5, r.RUN_TO_AGE - age)
        rate = self.real_return()
        return rate / (1 - (1 + rate) ** -years) if rate else 1 / years

    def social_security_estimate(self) -> float:
        """A worker household's yearly Social Security once retired, from today's pay (a budget estimate)."""
        return sum(self.benefit_estimates(self.pay))

    def benefit_estimates(self, pays: list[float]) -> list[float]:
        """Each person's yearly Social Security from their career pay and planned claim age (a budget estimate,
        :data:`~life_model_gym.households.ranges.SS_ESTIMATE`); a one-earner couple's second spouse takes the spousal
        share of the earner's benefit."""

        def at_full_age(pay: float) -> float:
            if pay <= 0:
                return 0.0
            benefit, lower = r.SS_ESTIMATE["base"], 0.0
            for upper, rate in r.SS_ESTIMATE["bands"]:
                benefit += rate * max(0.0, min(pay, upper) - lower)
                lower = upper
            return min(benefit, pay)

        def adjust(age: float) -> float:
            return 1 + r.SS_CLAIM_ADJUST * (min(max(age, r.EARLIEST_CLAIM_AGE), 70) - r.SS_FULL_AGE)

        claims = [person["social_security"]["claim_age"] for person in self.people]
        out = [at_full_age(pay) * adjust(claim) for pay, claim in zip(pays[: len(claims)], claims, strict=True)]
        if self.couple and not self.two_earners:
            out[1] = at_full_age(pays[0]) * r.SPOUSAL_SHARE * min(1.0, adjust(claims[1]))
        return out

    def housing_cost(self, item: dict[str, Any], mortgage_ends: int | None = None) -> float:
        """A rental's or a home's yearly cost (a budget estimate): rent, or a home's property tax, insurance,
        upkeep and dues plus the mortgage payment (left out when the loan ends before ``mortgage_ends``)."""
        if item["kind"] == "rental":
            return item["rent_monthly"] * 12.0
        value = item.get("current_value", item["purchase_price"])
        expenses = item["expenses"]
        cost = value * (expenses["property_tax_pct"] + expenses["insurance_pct"]) / 100
        cost += expenses["maintenance_annual"] + expenses.get("hoa_monthly", 0) * 12
        mortgage = item.get("mortgage")
        if mortgage is not None:
            start = int(mortgage.get("start_year") or mortgage["origination"][:4])
            if mortgage_ends is None or start + mortgage["term_years"] > mortgage_ends:
                cost += 12 * self.payment(
                    mortgage["original_amount"], mortgage["rate_pct"], mortgage["term_years"] * 12
                )
        return cost

    def retirement_costs(self) -> float:
        """A worker household's yearly fixed costs once retired (a budget estimate, today's money): its housing
        (the home it will own after a planned purchase, a mortgage only while it lasts past retirement),
        medical costs at Medicare age, and the premiums that last (long-term care, whole life)."""
        primary = self.people[0]
        years = self.stops_at.get(0, primary["retirement_age"]) - primary["age"]
        home = primary["housing"][0]
        for event in self.events:
            if event.get("buy_home"):
                home = event["buy_home"]
        costs = self.housing_cost(home, mortgage_ends=r.START_YEAR + years)
        costs += r.MEDICAL_ESTIMATE[1] * len(self.people)
        for person in self.people:
            for policy in person.get("insurance", []):
                if policy["kind"] == "ltc":
                    costs += policy["premium_annual"]
                elif policy["kind"] == "life" and policy["policy"] == "whole":
                    costs += policy["premium_monthly"] * 12
        return costs

    def sustainable_living(self, left: float, ratio: float, share: float) -> float:
        """The working-years living spending a worker household's expected retirement resources carry.

        Retired, the household spends ``ratio`` of its working-years living spending; it can afford that when its
        income after tax (Social Security, a pension, a draw on savings that lasts to the end of the run) covers
        it and its fixed costs. The savings at retirement are today's grown at the design real return, plus the
        planned saving and the part of ``left`` (the working budget after fixed costs and planned saving) not
        spent, each year until retirement; so the spending that balances is a closed form. ``share`` is the
        household's spending as a share of that balance (below 1, a margin; above 1, a plan that falls short)."""
        base, per_dollar = self.retirement_income()
        keep = 1 - r.RETIREE_TAX_SHARE
        return (
            share * ((base + per_dollar * left) * keep - self.retirement_costs()) / (ratio + share * per_dollar * keep)
        )

    def retirement_income(self) -> tuple[float, float]:
        """A worker household's expected yearly income once retired, before tax (a budget estimate, today's
        money): Social Security, a pension, and a draw that lasts to the end of the run on the savings it will
        have (today's and its planned saving, grown at the design real return, less what bridges the years from
        retirement to the claim); and the retirement income each dollar a year left unspent until then adds."""
        primary = self.people[0]
        stop = self.stops_at.get(0, primary["retirement_age"])
        years = max(0, stop - primary["age"])
        growth = 1 + self.real_return()
        annuity = years if growth == 1 else (growth**years - 1) / (growth - 1)
        draw = self.draw_rate(stop)
        pension = 0.0
        for account in primary["accounts"]:
            if account["kind"] == "pension" and "benefit_multiplier_pct" in account:
                service = account["years_of_service"] + years
                pension += account["benefit_multiplier_pct"] / 100 * service * account["final_salary_annual"]
        social_security = self.social_security_estimate()
        # Savings stand in for Social Security from retirement until the claim (the first earner's claim age).
        gap = max(0, primary["social_security"]["claim_age"] - stop)
        saving = self.planned_saving() + self.employer_match()
        savings = self.investable * growth**years + saving * annuity - social_security * gap
        return social_security + pension + draw * savings, draw * annuity

    def fit_retirement_housing(self) -> None:
        """Scale a worker household's housing down (today's and a planned home alike) when what it will still cost
        once retired (rent, or a home's upkeep and a mortgage that outlasts the work) is more than
        ``RETIREMENT_HOUSING_MAX_SHARE`` of its expected retirement income: a home the household can keep."""
        primary = self.people[0]
        years = self.stops_at.get(0, primary["retirement_age"]) - primary["age"]
        homes = list(primary.get("housing", [])) + [e["buy_home"] for e in self.events if e.get("buy_home")]
        cost = self.housing_cost(homes[-1], mortgage_ends=r.START_YEAR + years)
        cap = r.RETIREMENT_HOUSING_MAX_SHARE * max(0.0, self.retirement_income()[0])
        if cost <= cap:
            return
        k = max(r.FIT_MIN_SCALE, cap / cost)
        for item in homes:
            if item["kind"] == "rental":
                item["rent_monthly"] = max(r.RENT_FLOOR_MONTHLY // 2, _round(item["rent_monthly"] * k, 10))
            else:
                self.scale_home(item, k)

    def fit_fixed_costs(self) -> None:
        """Scale the household's fixed costs down, all alike, when together they take more of its take-home
        income than ``FIXED_COST_MAX_SHARE``: its housing (rent, or every home's price, loan and upkeep, a planned
        one's too), debts, children's costs, insurance and payroll premiums. Medical costs and marketplace
        premiums are left as they are. Each component is sized to the income on its own; this keeps a household
        that draws many of them at once coherent."""
        income = self.income_estimate()
        fixed = self.fixed_costs()
        limit = r.FIXED_COST_MAX_SHARE * income
        if fixed <= limit:
            return
        level = self.f["income_level"]
        kept = 0.0
        for person in self.people:
            kept += r.MEDICAL_ESTIMATE[person["age"] >= r.MEDICARE_AGE]
            for policy in person.get("insurance", []):
                if policy["kind"] == "health" and policy.get("coverage_start_age") is None:
                    kept += policy["premium_annual"] * r.MARKETPLACE_NET_SHARE[level]
        if fixed <= kept:
            return
        k = min(1.0, max(r.FIT_MIN_SCALE, (limit - kept) / (fixed - kept)))
        primary = self.people[0]
        for item in primary.get("housing", []):
            if item["kind"] == "rental":
                item["rent_monthly"] = max(r.RENT_FLOOR_MONTHLY // 2, _round(item["rent_monthly"] * k, 10))
            else:
                self.scale_home(item, k)
        for event in self.events:
            if event.get("buy_home"):
                self.scale_home(event["buy_home"], k)
        self.scale_debts(primary.get("debts", []), k)
        for child in primary.get("children", []):
            child["cost_override_annual"] = max(500, _round(child["cost_override_annual"] * k))
            if "care_expenses_annual" in child:
                child["care_expenses_annual"] = max(100, _round(child["care_expenses_annual"] * k))
            child["college_cost_annual"] = _round(child["college_cost_annual"] * k, 1000)
        for person in self.people:
            for policy in person.get("insurance", []):
                if policy["kind"] == "life":
                    policy["premium_monthly"] = max(5, _round(policy["premium_monthly"] * k, 1))
                    policy["death_benefit"] = max(10_000, _round(policy["death_benefit"] * k, 10_000))
                    if "cash_value" in policy:
                        policy["cash_value"] = _round(policy["cash_value"] * k)
                elif policy["kind"] in ("disability", "ltc"):
                    policy["premium_annual"] = max(50, _round(policy["premium_annual"] * k, 10))
                    policy["coverage_amount"] = max(1_000, _round(policy["coverage_amount"] * k, 100))
                    if "benefit_max_monthly" in policy:
                        policy["benefit_max_monthly"] = max(100, _round(policy["benefit_max_monthly"] * k, 100))
            for job in person.get("jobs", []):
                payroll = job["payroll"]
                if "health_premium_monthly" in payroll:
                    payroll["health_premium_monthly"] = _round(payroll["health_premium_monthly"] * k, 5)

    @staticmethod
    def scale_home(home: dict[str, Any], k: float) -> None:
        """Scale a home's price, value, down payment, loan and upkeep by ``k`` (a smaller home)."""
        home["purchase_price"] = max(1_000, _round(home["purchase_price"] * k, 1000))
        if "current_value" in home:
            home["current_value"] = max(1_000, _round(home["current_value"] * k, 1000))
        mortgage = home.get("mortgage")
        if "down_payment" in home:
            home["down_payment"] = _round(home["down_payment"] * k)
            if mortgage is not None and "start_year" in mortgage:
                mortgage["original_amount"] = home["purchase_price"] - home["down_payment"]
        if mortgage is not None and "start_year" not in mortgage:
            mortgage["original_amount"] = _round(mortgage["original_amount"] * k)
        expenses = home["expenses"]
        expenses["maintenance_annual"] = _round(expenses["maintenance_annual"] * k)
        if "hoa_monthly" in expenses:
            expenses["hoa_monthly"] = max(10, _round(expenses["hoa_monthly"] * k, 10))

    def budget(self) -> None:
        """Size living spending from the budget, then the cash held as months of it."""
        pressure = self.f["spending_pressure"]
        shares = r.RETIREE_BUDGET_SHARE if self.retired else r.BUDGET_SHARE
        if not self.retired:
            self.fit_retirement_housing()
        self.fit_fixed_costs()
        fixed = self.fixed_costs()
        income = self.income_estimate()
        saving = self.planned_saving()
        room = income - fixed - r.MIN_LIVING_SHARE * income
        if saving > max(0.0, room):
            # A household whose take-home does not cover its fixed costs, its saving plan and a modest living
            # budget saves less: its contributions are scaled down to fit.
            self.scale_saving(max(0.0, room) / saving)
            saving = self.planned_saving()
        left = income - fixed - saving
        floor = r.SPENDING_FLOOR_PER_ADULT * len(self.people)
        living = left * self.u(shares[pressure])
        if not self.retired:
            # A worker household sizes its spending to a share (by spending pressure) of what its expected
            # retirement resources carry, within a ceiling of its take-home budget; past the ceiling all but a
            # comfortable one fund the difference by saving less (up to ``SAVING_CUT_MAX`` of its planned saving).
            self.retirement_ratio = self.u(r.RETIREMENT_SPENDING_RATIO)
            share = self.u(r.SUSTAINABLE_SHARE[pressure])
            target = self.sustainable_living(left, self.retirement_ratio, share)
            cut = min(max(0.0, target - living), saving * r.SAVING_CUT_MAX[pressure])
            if cut > 0:
                self.scale_saving((saving - cut) / saving)
                cut = saving - self.planned_saving()
            living = min(target, living + cut)
        living = max(floor, _round(living, 500))
        spending: dict[str, Any] = {"amount_annual": living, "growth_pct": "economy"}
        if self.retired and self.chance(0.4):
            # A retirement spending smile: spending eases in the late seventies and again in the eighties.
            spending["schedule"] = [[75, _round(self.u((85, 95)), 1)], [85, _round(self.u((85, 95)), 1)]]
        if self.couple:
            # Each adult holds their share, and both pass the same percent of it to the survivor, so a survivor
            # keeps the drawn share of the couple's spending whichever spouse dies first.
            first = _round(living * r.SPOUSE_SPENDING_SHARE, 50)
            kept = self.u(r.SURVIVOR_SPENDING_SHARE)
            passed = round((kept - r.SPOUSE_SPENDING_SHARE) / (1 - r.SPOUSE_SPENDING_SHARE) * 100, 1)
            self.people[0]["spending"] = {**spending, "amount_annual": first, "survivor_pct": passed}
            self.people[1]["spending"] = {**spending, "amount_annual": living - first, "survivor_pct": passed}
        else:
            self.people[0]["spending"] = spending
        # Cash covers the drawn months of spending plus a month and a half of the fixed costs and the yearly
        # premiums billed at once, so the first months' bills do not land before the first paycheck has.
        lumps = sum(
            policy["premium_monthly"] * 12 if policy["kind"] == "life" else policy["premium_annual"]
            for person in self.people
            for policy in person.get("insurance", [])
            if policy["kind"] != "health"
        )
        # A marketplace policy in force at the start has no prior return to estimate its advance credit from, so
        # the first year's premiums are paid in full and the credit comes with the return: cash floats it.
        level = self.f["income_level"]
        lumps += sum(
            policy["premium_annual"] * (1 - r.MARKETPLACE_NET_SHARE[level])
            for person in self.people
            for policy in person.get("insurance", [])
            if policy["kind"] == "health" and policy.get("coverage_start_age") is None
        )
        cushion = fixed / 12 * 1.5 + lumps
        self.checking["balance"] = _round(living / 12 * self.cash_months + cushion) + self.extra_cash
        self.savings_policy["cash_floor"] = _round(living / 12 * max(1.0, self.cash_months) + cushion)

    def retirement_spending(self) -> None:
        """The planned step down of living spending at retirement, written as the household would plan it.

        A worker household draws a retired-to-working spending ratio and lowers its living spending by it in
        the month each earner retires: a ``change_spending`` event with a percent change (so a later change to
        the amount, such as spending less now, carries into retirement), dated to the earner's retirement age,
        or to the age of the early retirement when one moves it. Two earners split the ratio by their
        pay (each lowers spending by the ratio to the power of their pay share), so the steps multiply to the
        ratio. Every holder of a share of the household's spending (both adults of a couple) gets the earner's
        event, so the household's whole living spending falls by the earner's factor: id
        ``retirement_spending_<earner>`` with one holder, ``retirement_spending_<earner>__<holder>`` with two.
        A retired household's spending is already its retired level and gets no event."""
        if self.retired:
            return
        ratio = self.retirement_ratio
        earners = [index for index in range(len(self.people)) if self.pay[index] > 0]
        total = sum(self.pay[index] for index in earners)
        early = next((e for e in self.events if e["action"] == "retire"), None)
        holders = [person for person in self.people if "spending" in person]
        for index in earners:
            person = self.people[index]
            factor = ratio ** (self.pay[index] / total)
            # Dated by the earner's age, as the retirement itself is (an early retirement's age when one moves it),
            # not anchored to the retire event: a plan that changes when they retire may drop that event.
            stop = early["at"]["age"] if early is not None and early["person"] == person["id"] else None
            age = stop if stop is not None else person["retirement_age"]
            for holder in holders:
                suffix = "" if len(holders) == 1 else f"__{holder['id']}"
                self.events.append(
                    {
                        "id": f"retirement_spending_{person['id']}{suffix}",
                        "at": {"age": age, "person": person["id"]},
                        "person": holder["id"],
                        "name": f"{person['name']} retires: spend less",
                        "action": "change_spending",
                        "change_pct": round((factor - 1) * 100, 1),
                    }
                )

    # --- the spec -----------------------------------------------------------------------------------

    def economy(self) -> dict[str, Any] | None:
        overrides = r.ECONOMIES[self.f["economy"]]
        return economy_block(overrides) if overrides else None

    def spec(self) -> dict[str, Any]:
        youngest = min(p["age"] for p in self.people)
        meta: dict[str, Any] = {
            "name": "Generated household",
            "description": "Synthetic household from the scenario generator: "
            + ", ".join(f"{k}={v}" for k, v in self.f.items()),
            "as_of": f"{r.START_YEAR}-01",
            "start_year": r.START_YEAR,
            "end_year": r.START_YEAR + (r.RUN_TO_AGE - youngest),
            "seed": self.seed % (2**31),
            "default_state": self.f["state"],
        }
        spec: dict[str, Any] = {"spec_version": 1, "meta": meta}
        economy = self.economy()
        if economy is not None:
            spec["economy"] = economy
        spec["people"] = self.people
        if self.couple:
            spec["relationships"] = {"marriages": [{"spouses": ["adult1", "adult2"], "filing_status": "joint"}]}
        if self.events:
            spec["events"] = self.events
        return spec


def build_spec(facets: dict[str, str], rng: random.Random, seed: int) -> dict[str, Any]:
    """The household spec of one facet combination (plain JSON data), drawing every number from ``rng``."""
    return _Builder(dict(facets), rng, seed).build()
