# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Reference extractors: what the harness and the descriptions do with a perfect, an empty and a hand-written
reader of the text.

* :func:`oracle_extractor` returns each description's expected form (it looks the text up), so it must score
  perfectly; anything less is a bug in the harness or the bookkeeping.
* :func:`empty_extractor` returns an empty form: nothing filled, so nothing invented and nothing right.
* :func:`pattern_extractor` reads the text with regular expressions written against the common phrasings and
  number styles (sentence by sentence, the subject from "I"/"my wife"/"Adult 2", amounts with ``k``,
  ``thousand``, ``million``, a month or a year). It is a baseline, not a model: it shows how far fixed patterns
  get on the generated descriptions, so a learned extractor has something to beat.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from .form import form_to_dict
from .names import MONTHS, STATE_NAMES

_WORD_NUMBERS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_NUMBER_WORD = (
    r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:-(?:one|two|three|four|five|six|"
    r"seven|eight|nine))?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen)"
)
NUM = rf"(\d+(?:\.\d+)?|{_NUMBER_WORD})"
_MONEY = re.compile(
    r"(?:(?:about|around|roughly|approximately)\s+)?(\$)?(\d[\d,]*(?:\.\d+)?)(?:\s*(k|K|M\b|thousand|million))?"
    r"(?:\s+dollars|\s+bucks)?|\b(zero|nothing)\b"
)
_PERIOD = re.compile(r"^\s*(a month|per month|monthly|/month|/mo|a year|per year|annually|/year|/yr)")
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)")
_MONTH_YEAR = re.compile(
    r"\b(" + "|".join(m[:3] for m in MONTHS) + r")[a-z]*\.?\s+(?:of\s+)?(\d{4})\b|\b(\d{1,2})/(\d{4})\b"
)
_STATE_BY_NAME = {name.lower(): code for code, name in STATE_NAMES.items()}


def word_number(text: str) -> float | None:
    """A number written in digits or words (``45``, ``forty-five``)."""
    text = text.strip().lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        value = float(text)
        return int(value) if value.is_integer() else value
    if text in _WORD_NUMBERS:
        return _WORD_NUMBERS[text]
    parts = text.split("-")
    if parts[0] in _TENS:
        return _TENS[parts[0]] + (_WORD_NUMBERS.get(parts[1], 0) if len(parts) > 1 else 0)
    return None


def _clean(value: float) -> int | float:
    value = round(value, 6)
    return int(value) if float(value).is_integer() else value


def amounts(sentence: str) -> list[tuple[float, str | None, int]]:
    """Every money amount in a sentence: ``(value, period, position)``, the period ``month``/``year`` when one
    follows it. Bare numbers without ``$``, a suffix or a thousands comma are taken only when 1,000 or more."""
    out = []
    for m in _MONEY.finditer(sentence):
        if m.group(4):
            out.append((0, None, m.start()))
            continue
        dollar, digits, suffix = m.group(1), m.group(2), m.group(3)
        tail = sentence[m.end() : m.end() + 2]
        if tail.startswith("%") or sentence[m.end() : m.end() + 8].startswith(" percent"):
            continue
        if sentence[m.end() : m.end() + 1] == "-" or sentence[max(0, m.start() - 1) : m.start()] in ("/",):
            continue
        value = float(digits.replace(",", "")) if digits.replace(",", "").replace(".", "").isdigit() else None
        if value is None:
            continue
        if suffix in ("k", "K", "thousand"):
            value *= 1000
        elif suffix in ("M", "million"):
            value *= 1_000_000
        elif not dollar and "," not in digits and value < 1000 and not sentence[m.end() :].startswith(" dollars"):
            continue
        if not dollar and not suffix and "," not in digits and 1900 <= value <= 2100:
            continue
        period = None
        pm = _PERIOD.match(sentence[m.end() :])
        if pm:
            period = "month" if "mo" in pm.group(1) else "year"
        out.append((_clean(value), period, m.start()))
    return out


def _per(value: float, period: str | None, unit: str) -> float:
    if period is None or period == unit:
        return _clean(value)
    return _clean(value * 12) if unit == "year" else _clean(round(value / 12, 2))


def _pcts(sentence: str) -> list[float]:
    return [_clean(float(m.group(1))) for m in _PCT.finditer(sentence)]


def _month_year(sentence: str) -> str | None:
    m = _MONTH_YEAR.search(sentence)
    if not m:
        return None
    if m.group(1):
        month = [x[:3] for x in MONTHS].index(m.group(1)[:3]) + 1
        return f"{m.group(2)}-{month:02d}"
    return f"{m.group(4)}-{int(m.group(3)):02d}"


class _Reader:
    """One description being read into a form-shaped dict."""

    def __init__(self, text: str, start_year: int):
        self.text = text
        self.S = start_year
        self.form: dict[str, Any] = {}
        self.first_person = bool(re.search(r"\b(I|I'm|I've|my|My|me)\b", text)) and "Adult 1" not in text
        self.couple = bool(re.search(r"\b(my (wife|husband|spouse|partner)|Adult 2|married)\b", text))
        self.adults: list[dict[str, Any]] = [{} for _ in range(2 if self.couple else 1)]
        self.form["adults"] = self.adults

    # --- references ---------------------------------------------------------------------------------------

    def who(self, sentence: str) -> int | None:
        """The adult a sentence is about: the first one it names."""
        refs = []
        for m in re.finditer(r"\b(I|I'm|I've|me|my|My|Adult 1)\b", sentence):
            refs.append((m.start(), 0))
        for m in re.finditer(
            r"\b(my (wife|husband|spouse|partner)|My (wife|husband|spouse|partner)|Adult 2)", sentence
        ):
            refs.append((m.start(), 1))
        refs.sort()
        if not refs:
            return None
        index = refs[0][1]
        if index == 0 and sentence[refs[0][0] :].lower().startswith(
            ("my wife", "my husband", "my spouse", "my partner")
        ):
            index = 1
        return index if index < len(self.adults) else None

    def adult(self, sentence: str) -> dict[str, Any] | None:
        i = self.who(sentence)
        return self.adults[i] if i is not None else None

    def obj(self, holder: dict[str, Any], name: str) -> dict[str, Any]:
        return holder.setdefault(name, {})

    # --- reading ------------------------------------------------------------------------------------------

    def read(self) -> dict[str, Any]:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", self.text)
        for s in sentences:
            s = s.strip().lstrip("-* ").strip()
            if not s:
                continue
            for rule in (
                self.intro,
                self.state,
                self.work,
                self.retirement,
                self.social_security,
                self.cash,
                self.k401,
                self.ira,
                self.roth,
                self.hsa,
                self.pension,
                self.brokerage,
                self.bonds,
                self.allocation,
                self.housing,
                self.debts,
                self.children,
                self.spending,
                self.insurance,
                self.job_plans,
                self.plans,
                self.economy,
            ):
                try:
                    rule(s)
                except (ValueError, IndexError, KeyError):
                    continue
        return self.form

    def intro(self, s: str) -> None:
        if self.first_person:
            m = re.search(rf"\bMy \w+ and I are {NUM} and {NUM}", s)
            if m and self.couple:
                self.adults[0]["age"], self.adults[1]["age"] = word_number(m.group(1)), word_number(m.group(2))
            m = re.match(rf"I'm (?:a )?{NUM}(?:-year-old)?\b", s)
            if m and word_number(m.group(1)) is not None and word_number(m.group(1)) >= 18:
                self.adults[0]["age"] = word_number(m.group(1))
            m = re.search(r"\b(?:a|single|married) (woman|man)\b|year-old (woman|man)\b", s)
            if m and s.startswith("I"):
                self.adults[0]["sex"] = "female" if (m.group(1) or m.group(2)) == "woman" else "male"
            if self.couple:
                m = re.search(rf"my (wife|husband|spouse|partner) is {NUM}\b", s)
                if m:
                    self.adults[1]["age"] = word_number(m.group(2))
            if re.search(r"\bmy wife\b", s, re.IGNORECASE):
                self.adults[1 if self.couple else 0]["sex"] = "female"
            elif re.search(r"\bmy husband\b", s, re.IGNORECASE):
                self.adults[1 if self.couple else 0]["sex"] = "male"
        else:
            for m in re.finditer(rf"Adult (\d) \(({NUM})?(?:, )?(female|male)?\)", s):
                i = int(m.group(1)) - 1
                if i < len(self.adults):
                    if m.group(2):
                        self.adults[i]["age"] = word_number(m.group(2))
                    if m.group(4):
                        self.adults[i]["sex"] = m.group(4)

    def state(self, s: str) -> None:
        m = re.search(r"\b(?:live|lives) in ([A-Z][A-Za-z ]+?)\.?$|^(?:Home is|Location:) ([A-Z][A-Za-z ]+?)\.?$", s)
        if m:
            name = (m.group(1) or m.group(2)).strip()
            code = name if name in STATE_NAMES else _STATE_BY_NAME.get(name.lower())
            if code:
                self.form["state"] = code

    def work(self, s: str) -> None:
        a = self.adult(s)
        if a is None:
            return
        low = s.lower()
        money = amounts(s)
        if re.search(r"self-employed|own business|small business", low) and "profit into" not in low:
            a["work"] = "self_employed"
            if money:
                value, period, _ = money[0]
                a["pay_annual"] = _per(value, period, "year")
        elif re.search(r"works? full time|salary is|salaried job|at (my|their) job|regular salaried", low):
            a["work"] = "employee"
            if money:
                value, period, _ = money[0]
                a["pay_annual"] = _per(value, period, "year")
        elif re.search(r"n't work outside|not working|at home and not", low):
            a["work"] = "not_working"
        elif re.search(r"\b(is|am|i'm) retired\b|\bretired\.$|retired now", low):
            a["work"] = "retired"
        if "bonus" in low and _pcts(s):
            a["bonus_pct"] = _pcts(s)[0]
        if "stock grants of" in low and money:
            stock = self.obj(a, "stock")
            stock["refresher_annual"] = money[0][0]
            m = re.search(rf"vesting over {NUM} years", s)
            if m:
                stock["vesting_years"] = word_number(m.group(1))
        if "stock purchase plan" in low:
            stock = self.obj(a, "stock")
            pcts = _pcts(s)
            if "of pay into" in low and len(pcts) >= 2:
                stock["espp_contribution_pct"], stock["espp_discount_pct"] = pcts[0], pcts[1]
            elif pcts:
                stock["espp_discount_pct"] = pcts[-1]
        payroll = "health coverage through work" in low or ("health insurance through" in low and "job" in low)
        if payroll and money:
            value, period, _ = money[0]
            a["health_premium_monthly"] = _per(value, period, "month")

    def retirement(self, s: str) -> None:
        a = self.adult(s)
        if a is None:
            return
        low = s.lower()
        m = re.search(rf"(?:retire early, at|early retirement at) {NUM}", low)
        if m:
            a["early_retirement_age"] = word_number(m.group(1))
            return
        m = re.search(
            rf"(?:plans? to retire at|retirement age is|stop working at|retired at|stopped working at) {NUM}", low
        )
        if m:
            a["retirement_age"] = word_number(m.group(1))
            return
        m = re.search(rf"retire in {NUM} years", low)
        if m and a.get("age") is not None:
            a["retirement_age"] = a["age"] + word_number(m.group(1))
        m = re.search(rf"retired {NUM} years ago", low)
        if m and a.get("age") is not None:
            a["retirement_age"] = a["age"] - word_number(m.group(1))

    def social_security(self, s: str) -> None:
        a = self.adult(s)
        low = s.lower()
        if a is None:
            return
        ss = None
        m = re.search(rf"social security(?: for [a-z0-9 ]+)?(?::)? at {NUM}", low)
        if m:
            ss = self.obj(a, "social_security")
            ss["claim_age"] = word_number(m.group(1))
        if "spousal benefit" in low:
            ss = self.obj(a, "social_security")
            ss["spousal_benefit"] = True
        m = re.search(rf"working since age {NUM}", low)
        if m:
            self.obj(a, "social_security")["career_start_age"] = word_number(m.group(1))
        if "just started working" in low and a.get("age") is not None:
            self.obj(a, "social_security")["career_start_age"] = a["age"]
        m = re.search(r"worked(?: from (\d+) to (\d+))?, earning", low)
        if m:
            ss = self.obj(a, "social_security")
            money = amounts(s)
            if money:
                ss["final_pay_annual"] = money[0][0]
            if m.group(1):
                ss["career_start_age"], ss["career_end_age"] = int(m.group(1)), int(m.group(2))

    def cash(self, s: str) -> None:
        low = s.lower()
        cash = self.form.setdefault("cash", {})
        money = amounts(s)
        if "in checking and move" in low and money:
            cash["keep_in_checking"] = money[0][0]
        elif ("checking" in low) and money and "401" not in low:
            cash["checking_balance"] = money[0][0]
            if "pays" in low and _pcts(s):
                cash["checking_interest_pct"] = _pcts(s)[0]
        elif "savings account" in low and ("empty" in low or "nothing in it" in low):
            cash["savings_balance"] = 0
        elif (low.startswith("savings:") or "in a savings account" in low) and money:
            cash["savings_balance"] = money[0][0]
        elif "savings account earns" in low and _pcts(s):
            cash["savings_interest_pct"] = _pcts(s)[0]
        if not cash:
            del self.form["cash"]

    def k401(self, s: str) -> None:
        low = s.lower()
        if "401(k)" not in low and not re.search(
            r"pre-tax and|of pay\.|each paycheck|matches|employer match|"
            r"not contributing",
            low,
        ):
            return
        a = self.adult(s)
        if a is None:
            a = self.last_k401
        if a is None:
            return
        self.last_k401 = a
        k = self.obj(a, "k401")
        money = amounts(s)
        if "401(k)" in low and money:
            if "roth part" in low and len(money) >= 2:
                k["pretax_balance"] = _clean(money[0][0] - money[1][0])
                k["roth_balance"] = money[1][0]
            else:
                k["pretax_balance"] = money[0][0]
                if "all pre-tax" in low:
                    k["roth_balance"] = 0
        m = re.search(rf"{NUM}% pre-tax and {NUM}% roth", low)
        if m:
            k["pretax_contrib_pct"], k["roth_contrib_pct"] = word_number(m.group(1)), word_number(m.group(2))
        m = re.search(rf"contributes? {NUM}% of pay|puts? {NUM} percent of each paycheck", low)
        if m:
            k["pretax_contrib_pct"] = word_number(m.group(1) or m.group(2))
        if "not contributing" in low:
            k["pretax_contrib_pct"] = 0
        if "no employer match" in low:
            k["match"] = []
        elif "matches" in low:
            tiers = []
            for m in re.finditer(
                r"(dollar for dollar|100%|50 cents on the dollar|half|(\d+)%) (?:on|of) the "
                r"(?:first|next) (\d+)%",
                low,
            ):
                word = m.group(1)
                pct = (
                    100
                    if word in ("dollar for dollar", "100%")
                    else 50
                    if word in ("50 cents on the dollar", "half")
                    else int(m.group(2))
                )
                tiers.append({"match_pct": pct, "up_to_pay_pct": int(m.group(3))})
            if tiers:
                k["match"] = tiers

    last_k401: dict[str, Any] | None = None

    def ira(self, s: str) -> None:
        low = s.lower()
        if "roth ira" in low or not re.search(r"\bira\b|as a sep", low):
            return
        a = self.adult(s)
        if a is None:
            return
        ira = self.obj(a, "ira")
        money = amounts(s)
        if "as a sep" in low and _pcts(s):
            ira["sep_contrib_pct"] = _pcts(s)[0]
        elif money:
            ira["balance"] = money[0][0]

    def roth(self, s: str) -> None:
        low = s.lower()
        if "roth ira" not in low:
            return
        a = self.adult(s)
        if a is None:
            return
        roth = self.obj(a, "roth_ira")
        money = amounts(s)
        if money:
            roth["balance"] = money[0][0]
        if "maxed out" in low or "full contribution" in low:
            roth["max_out"] = True
        elif "going in" in low and len(money) >= 2:
            roth["contribution_annual"] = _per(money[1][0], money[1][1], "year")

    def hsa(self, s: str) -> None:
        low = s.lower()
        if "hsa" not in low and not re.search(r"adds? .* to it\.", low):
            return
        money = amounts(s)
        if "employer also puts" in low:
            target = self.last_person or (self.adults[0] if self.adults else None)
            if target is not None and money:
                target["employer_hsa_annual"] = _per(money[0][0], money[0][1], "year")
            return
        a = self.adult(s)
        if a is None:
            return
        if "hsa" in low:
            hsa = self.obj(a, "hsa")
            if money:
                hsa["balance"] = money[0][0]
            m = re.search(r"\((family|individual) coverage\)", low)
            if m:
                hsa["coverage"] = m.group(1)
            self.last_person = a
        elif "hsa" in a and money:
            a["hsa"]["contribution_annual"] = _per(money[0][0], money[0][1], "year")

    last_person: dict[str, Any] | None = None

    def pension(self, s: str) -> None:
        low = s.lower()
        a = self.adult(s)
        if "pension" in low and a is not None:
            p = self.obj(a, "pension")
            money = amounts(s)
            if ("pension of" in low or "pension pays" in low) and money:
                p["benefit_annual"] = _per(money[0][0], money[0][1], "year")
            m = re.search(r"worth (\d+(?:\.\d+)?)% of final salary", low)
            if m:
                p["multiplier_pct"] = _clean(float(m.group(1)))
            m = re.search(rf"{NUM} years in so far", low)
            if m:
                p["years_of_service"] = word_number(m.group(1))
            self.last_pension = p
            return
        p = self.last_pension
        if p is None:
            return
        m = re.match(r"it (?:starts|started) at (\d+)", low)
        if m:
            p["start_age"] = int(m.group(1))
        if "no cost-of-living" in low:
            p["cola_pct"] = 0
        m = re.match(r"it rises (\d+(?:\.\d+)?)%", low)
        if m:
            p["cola_pct"] = _clean(float(m.group(1)))
        m = re.match(r"(\d+(?:\.\d+)?)% of it would continue", low)
        if m:
            p["survivor_pct"] = _clean(float(m.group(1)))
        m = re.match(rf"it vests after {NUM} years", low)
        if m:
            p["vesting_years"] = word_number(m.group(1))

    last_pension: dict[str, Any] | None = None

    def brokerage(self, s: str) -> None:
        low = s.lower()
        money = amounts(s)
        if "brokerage account" in low and "move anything" not in low:
            b = self.form.setdefault("brokerage", {})
            if money:
                b["value"] = money[0][0]
        elif "money" in low and "put in" in low and "brokerage" in self.form and money:
            self.form["brokerage"]["cost_basis"] = money[0][0]
        elif "in dividends" in low and "brokerage" in self.form and _pcts(s):
            self.form["brokerage"]["dividend_yield_pct"] = _pcts(s)[0]

    def bonds(self, s: str) -> None:
        low = s.lower()
        found = [
            (k, w)
            for k, w in (("cd", "a cd"), ("treasury", "treasuries"), ("i_bond", "i bonds"), ("bond_fund", "bond fund"))
            if w in low
        ]
        if not found:
            return
        kind = found[0][0]
        b = {"instrument": kind}
        money = amounts(s)
        if money:
            b["face"] = money[0][0]
        pcts = _pcts(s)
        if pcts:
            b["rate_pct"] = pcts[0]
        date = _month_year(s)
        if date and kind in ("cd", "treasury"):
            b["maturity"] = date
        if date and kind == "i_bond":
            b["purchased"] = date
        m = re.search(rf"\({NUM} months' interest", low)
        if m:
            b["penalty_months"] = word_number(m.group(1))
        if "cost basis" in low and len(money) >= 2:
            b["cost_basis"] = money[1][0]
        bonds = self.form.setdefault("bonds", [])
        bonds[:] = [x for x in bonds if x["instrument"] != kind] + [b]

    def allocation(self, s: str) -> None:
        low = s.lower()
        if re.search(r"100% stocks|everything .* is in stocks|all the investments are in stock", low):
            self.form["allocation"] = {"equity_pct": 100}
            return
        m = re.search(r"(\d+)% stocks, (\d+)% bonds and (\d+)% cash", low)
        if m:
            self.form["allocation"] = {
                "equity_pct": int(m.group(1)),
                "bond_pct": int(m.group(2)),
                "cash_pct": int(m.group(3)),
            }
            return
        m = re.search(r"(\d+)% (?:stocks|in stocks) and (\d+)% (?:bonds|in bonds)|(\d+)/(\d+) stocks/bonds", low)
        if m:
            e, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
            self.form["allocation"] = {"equity_pct": int(e), "bond_pct": int(b)}

    def housing(self, s: str) -> None:
        low = s.lower()
        money = amounts(s)
        if re.search(r"rents? an apartment|^rent is|in rent\b", low):
            h = self.form.setdefault("housing", {})
            h["kind"] = "rent"
            if money:
                h["rent_monthly"] = _per(money[0][0], money[0][1], "month")
            return
        if re.search(r"own (our|my|their) home|owns (their|adult 1's) home|house is worth|home \(owned\)", low):
            h = self.form.setdefault("housing", {})
            h["kind"] = "own"
            if money:
                h["home_value"] = money[0][0]
            if "bought for" in low and len(money) >= 2:
                h["purchase_price"] = money[1][0]
            return
        h = self.form.get("housing")
        if h is None or h.get("kind") != "own":
            return
        if re.search(r"paid off|no mortgage", low):
            h["has_mortgage"] = False
        elif "mortgage" in low and "new place" not in low and "plan" not in low:
            h["has_mortgage"] = True
            h["mortgage"] = self.loan(s, h.get("mortgage", {}), months=False)
        elif "down when buying" in low and money:
            h["down_payment"] = money[0][0]
        if re.search(r"property tax|insurance at|upkeep|hoa dues", low) and not low.startswith("for the new place"):
            self.home_costs(s, h)

    def home_costs(self, s: str, h: dict[str, Any]) -> None:
        low = s.lower()
        for part in re.split(r",| and ", s):
            pl = part.lower()
            if "property tax" in pl and _pcts(part):
                h["property_tax_pct"] = _pcts(part)[0]
            elif "insurance at" in pl and _pcts(part):
                h["insurance_pct"] = _pcts(part)[0]
            elif "upkeep" in pl and amounts(part):
                value, period, _ = amounts(part)[0]
                h["maintenance_annual"] = _per(value, period, "year")
            elif "hoa" in pl and amounts(part):
                value, period, _ = amounts(part)[0]
                h["hoa_monthly"] = _per(value, period, "month")
        _ = low

    def loan(self, s: str, loan: dict[str, Any], *, months: bool) -> dict[str, Any]:
        low = s.lower()
        money = amounts(s)
        pcts = _pcts(s)
        m = re.search(rf"{NUM}-(year|month) (?:mortgage|student loan|car loan) of", low)
        if m:
            term = word_number(m.group(1))
            loan["term_months" if m.group(2) == "month" else "term_years"] = term
            if money:
                loan["original_amount"] = money[0][0]
            date = _month_year(s)
            if date:
                loan["origination"] = date
        else:
            if money:
                loan["balance"] = money[0][0]
            m = re.search(rf"{NUM} years to go|one year to go", low)
            if m:
                loan["months_left"] = 12 * (word_number(m.group(1)) if m.group(1) else 1)
            m = re.search(r"(\d+) payments left", low)
            if m:
                loan["months_left"] = int(m.group(1))
        if pcts:
            loan["rate_pct"] = pcts[0]
        return loan

    def debts(self, s: str) -> None:
        low = s.lower()
        if re.search(r"no other debt|no car loans, student loans", low):
            self.form["debts"] = []
            return
        kind = (
            "credit_card"
            if "credit card" in low
            else "student_loan"
            if "student loan" in low
            else "car_loan"
            if "car loan" in low
            else None
        )
        if kind is None:
            return
        debts = self.form.setdefault("debts", [])
        debt = next((d for d in debts if d["kind"] == kind), None)
        if debt is None:
            debt = {"kind": kind}
            debts.append(debt)
        if kind == "credit_card":
            money = amounts(s)
            if money and "on a credit card" in low:
                debt["balance"] = money[0][0]
            if _pcts(s):
                debt["rate_pct"] = _pcts(s)[0]
            m = re.search(r"limit is", low)
            if m:
                after = amounts(s[m.end() :])
                if after:
                    debt["credit_limit"] = after[0][0]
            m = re.search(r"paying", low)
            if m:
                after = amounts(s[m.end() :])
                if after:
                    debt["payment_monthly"] = after[0][0]
            return
        self.loan(s, debt, months=kind == "car_loan")
        m = re.search(r"\((federal unsubsidized|federal subsidized|private|a parent plus loan)\)", low)
        if m:
            debt["loan_type"] = {"a parent plus loan": "plus"}.get(m.group(1), m.group(1).replace(" ", "_"))

    def children(self, s: str) -> None:
        low = s.lower()
        if re.search(r"no kids|no children|n't have children", low):
            self.form["children"] = []
            return
        kids = self.form.get("children")
        m = re.search(rf"\b(?:{NUM} kids, ages|kids: \d+, aged) ([\w\s,-]+?)\.?$", low)
        if m:
            ages = [word_number(x) for x in re.split(r",\s*|\s+and\s+", m.group(2).strip()) if x.strip()]
            self.form["children"] = [{"age": a} for a in ages if a is not None]
            return
        m = re.search(rf"one (?:kid|child), age {NUM}|a {NUM}-year-old\.", low)
        if m and "has" in low or (m and "have" in low):
            self.form["children"] = [{"age": word_number(m.group(1) or m.group(2))}]
            return
        if re.search(r"expecting a baby|have a child (in|next)", low):
            year = None
            m = re.search(r"in (\d{4})", low)
            if m:
                year = int(m.group(1))
            elif "next year" in low:
                year = self.S + 1
            else:
                m = re.search(rf"in {NUM} years", low)
                if m:
                    year = self.S + word_number(m.group(1))
            child: dict[str, Any] = {}
            if year:
                child["due_year"] = year
            money = amounts(s)
            if "for the baby" in low and money:
                child["annual_cost"] = _per(money[0][0], money[0][1], "year")
            self.form.setdefault("children", []).append(child)
            return
        if not kids:
            return
        target = None
        m = re.match(r"the (\d+)-year-old", low)
        if m:
            target = next((k for k in kids if k.get("age") == int(m.group(1))), None)
        elif low.startswith("the oldest"):
            target = kids[0]
        elif low.startswith("the youngest"):
            target = kids[-1]
        elif low.startswith(("the child", "our kid", "my kid", "their kid")) and len(kids) == 1:
            target = kids[0]
        if target is None:
            return
        for part in re.split(r",| and (?=needs|will|has|costs)", s):
            pl = part.lower()
            money = amounts(part)
            if "beyond regular spending" in pl and money:
                target["annual_cost"] = _per(money[0][0], money[0][1], "year")
            elif "after-school care" in pl and money:
                target["care_annual"] = _per(money[0][0], money[0][1], "year")
            elif "no college costs" in pl:
                target["college_annual"] = 0
            elif "for college" in pl and money:
                target["college_annual"] = money[0][0]
            elif "529" in pl and money:
                target["plan_529_balance"] = money[0][0]
                if "gets" in pl and len(money) >= 2:
                    target["plan_529_contribution_annual"] = _per(money[1][0], money[1][1], "year")

    def spending(self, s: str) -> None:
        low = s.lower()
        sp = self.form.setdefault("spending", {})
        money = amounts(s)
        if re.search(r"everyday living|day-to-day spending|living expenses run", low) and money:
            sp["living_annual"] = _per(money[0][0], money[0][1], "year")
        m = re.search(r"spend about (\d+)% of that|drop to roughly (\d+)% of today|maybe (\d+)% less", low)
        if m:
            sp["retirement_ratio_pct"] = int(m.group(1) or m.group(2)) if not m.group(3) else 100 - int(m.group(3))
        m = re.search(r"need about (\d+)% of what|spend about (\d+)% of the couple", low)
        if m:
            sp["survivor_keeps_pct"] = int(m.group(1) or m.group(2))
        if "ease off later" in low:
            sp["later_steps"] = [
                {"age": int(a), "pct": _clean(100 - float(p))}
                for p, a in re.findall(r"(\d+(?:\.\d+)?)% less from (\d+)", low)
            ]
        if not sp:
            del self.form["spending"]

    def insurance(self, s: str) -> None:
        low = s.lower()
        a = self.adult(s)
        if a is None:
            return
        money = amounts(s)
        if "life policy" in low:
            life = self.obj(a, "life_insurance")
            life["policy"] = "whole" if "whole life" in low else "term"
            m = re.search(rf"{NUM}-year term", low)
            if m:
                life["term_years"] = word_number(m.group(1))
            m = re.search(r"\bfor ", s)
            if m:
                after = amounts(s[m.end() :])
                if after:
                    life["death_benefit"] = after[0][0]
            m = re.search(r"costing ", s)
            if m:
                after = amounts(s[m.end() :])
                if after:
                    life["premium_monthly"] = _per(after[0][0], after[0][1], "month")
            m = re.search(r"taken out in (\d{4})", low)
            if m:
                life["issue_year"] = int(m.group(1))
            self.last_life = life
        elif low.startswith("its cash value") and self.last_life is not None and money:
            self.last_life["cash_value"] = money[0][0]
        elif "disability insurance" in low:
            d = self.obj(a, "disability_insurance")
            if money and " for " in low:
                d["premium_annual"] = _per(money[0][0], money[0][1], "year")
            m = re.search(r"replacing (\d+)% of pay", low)
            if m:
                d["benefit_pct"] = int(m.group(1))
            m = re.search(r"up to", low)
            if m and amounts(s[m.end() :]):
                d["benefit_max_monthly"] = amounts(s[m.end() :])[0][0]
            m = re.search(rf"after a {NUM}-month wait", low)
            if m:
                d["elimination_months"] = word_number(m.group(1))
        elif "long-term-care insurance" in low:
            c = self.obj(a, "ltc_insurance")
            m = re.search(r" at ", s)
            if m and amounts(s[m.end() :]):
                value, period, _ = amounts(s[m.end() :])[0]
                c["premium_annual"] = _per(value, period, "year")
            m = re.search(r"pays ", s)
            if m and amounts(s[m.end() :]):
                c["benefit_annual"] = amounts(s[m.end() :])[0][0]
            if "no inflation rider" in low:
                c["benefit_growth_pct"] = 0
        elif "marketplace" in low or "aca" in low:
            mp = self.obj(a, "marketplace_plan")
            m = re.match(r"from (\d+),", low)
            if m:
                mp["start_age"] = int(m.group(1))
            else:
                mp["covered_now"] = True
            m = re.search(r"about ", s)
            if money:
                value, period, _ = money[0]
                mp["premium_annual"] = _per(value, period, "year")
            m = re.search(r"deductible of ", s)
            if m and amounts(s[m.end() :]):
                mp["deductible"] = amounts(s[m.end() :])[0][0]

    last_life: dict[str, Any] | None = None

    def job_plans(self, s: str) -> None:
        low = s.lower()
        a = self.adult(s)
        money = amounts(s)
        if "pay should go to" in low and a is not None:
            pc = self.obj(a, "pay_change")
            if money:
                pc["pay_annual"] = money[0][0]
            m = re.search(r"in (\d{4})", low)
            pc["year"] = int(m.group(1)) if m else self.S + 1 if "next year" in low else None
            if pc["year"] is None:
                m = re.search(rf"in {NUM} years", low)
                pc["year"] = self.S + word_number(m.group(1)) if m else pc.pop("year")
            return
        if ("laid off" in low or "layoff" in low or "close the business" in low) and a is not None:
            end = self.obj(a, "job_end")
            end["reason"] = "closes_business" if "close the business" in low else "laid_off"
            date = _month_year(s)
            if date:
                end["year"], end["month"] = int(date[:4]), int(date[5:])
            m = re.search(r"in severance", low)
            if m and money:
                end["severance"] = money[-1][0]
            self.last_job_end = a
            return
        if low.startswith("the next job") and self.last_job_end is not None:
            n = self.obj(self.last_job_end, "next_job")
            date = _month_year(s)
            if date:
                n["year"], n["month"] = int(date[:4]), int(date[5:])
            if money:
                n["pay_annual"] = money[0][0]

    last_job_end: dict[str, Any] | None = None

    def plans(self, s: str) -> None:
        low = s.lower()
        money = amounts(s)
        if re.search(r"plans? to (buy a home|sell and buy another home)", low):
            h = self.form.setdefault("plans", {}).setdefault("home_purchase", {})
            m = re.search(r"\bin (\d{4})", low)
            if m:
                h["year"] = int(m.group(1))
            elif "next year" in low:
                h["year"] = self.S + 1
            else:
                m = re.search(rf"in {NUM} years", low)
                if m:
                    h["year"] = self.S + word_number(m.group(1))
            if money:
                h["price"] = money[0][0]
            if "down" in low and len(money) >= 2:
                h["down_payment"] = money[1][0]
            m = re.search(r"mortgage rate of (\d+(?:\.\d+)?)", low)
            if m:
                h["rate_pct"] = _clean(float(m.group(1)))
            m = re.search(rf"over {NUM} years", low)
            if m:
                h["term_years"] = word_number(m.group(1))
            return
        if low.startswith("for the new place") and "plans" in self.form:
            self.home_costs(s, self.form["plans"].setdefault("home_purchase", {}))
            return
        if "one-time expense" in low or "one-off cost" in low:
            e = self.form.setdefault("plans", {}).setdefault("one_time_expense", {})
            if money:
                e["amount"] = money[0][0]
            m = re.search(r"in (\d{4})", low)
            if m:
                e["year"] = int(m.group(1))
            elif "next year" in low:
                e["year"] = self.S + 1
            return
        if "extra costs" in low:
            e = self.form.setdefault("plans", {}).setdefault("recurring_expense", {})
            if money:
                e["amount_annual"] = _per(money[0][0], money[0][1], "year")
            m = re.search(r"from (\d{4}) through (\d{4})", low)
            if m:
                e["first_year"], e["last_year"] = int(m.group(1)), int(m.group(2))

    def economy(self, s: str) -> None:
        low = s.lower()
        if "assume" not in low:
            return
        names = {
            "inflation": "inflation_pct",
            "wage growth": "wage_growth_pct",
            "stock returns": "equity_return_pct",
            "bond returns": "bond_return_pct",
            "cash yields": "cash_yield_pct",
            "home prices rising": "home_appreciation_pct",
        }
        e = {}
        for label, name in names.items():
            m = re.search(rf"{label} of (\d+(?:\.\d+)?)%", low)
            if m:
                e[name] = _clean(float(m.group(1)))
        if e:
            self.form["economy"] = e


def _tidy(form: dict[str, Any]) -> dict[str, Any]:
    """Drop empty objects the reader opened but filled nothing into, and an adult with nothing stated."""

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items() if v is not None}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value

    form = walk(form)
    for name in ("cash", "spending"):
        if name in form and not form[name]:
            del form[name]
    return form


def pattern_extractor(text: str, *, start_year: int | None = None) -> dict[str, Any]:
    """A form-shaped dict read from ``text`` by regular expressions (see the module docstring)."""
    from life_model_gym.actions.spec_tools import START_YEAR

    reader = _Reader(text, start_year if start_year is not None else START_YEAR)
    return _tidy(reader.read())


def empty_extractor(text: str) -> dict[str, Any]:
    """An empty form: nothing stated."""
    return {}


def oracle_extractor(cases: Sequence[Any]) -> Callable[[str], dict[str, Any]]:
    """An extractor that returns each case's expected form (looked up by its text)."""
    answers: Mapping[str, dict[str, Any]] = {case.text: form_to_dict(case.description.expected) for case in cases}

    def extract(text: str) -> dict[str, Any]:
        return answers[text]

    return extract


#: The reference extractors by name; ``oracle`` needs the cases it is scored on.
REFERENCE_EXTRACTORS = ("oracle", "empty", "pattern")


def resolve_extractor(name: str, cases: Sequence[Any]) -> Callable[[str], Any]:
    """A reference extractor by name, or ``module:function`` for any other importable extractor."""
    if name == "oracle":
        return oracle_extractor(cases)
    if name == "empty":
        return empty_extractor
    if name == "pattern":
        return pattern_extractor
    if ":" in name:
        import importlib

        module, _, attr = name.partition(":")
        return getattr(importlib.import_module(module), attr)
    raise ValueError(f"unknown extractor {name!r}: use one of {REFERENCE_EXTRACTORS} or module:function")
