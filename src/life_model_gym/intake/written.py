# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Values as a description writes them, read into the form's units.

A reader may answer a field with the words the description uses ("$2,917 /month", "184 grand", "22 years
left", "next year", "in four years") instead of a number in the form's unit. This module turns such an answer
into the form's value, in code, so no reader has to do the arithmetic:

* an **amount** is read with its scale (``k``, ``thousand``, ``grand``, ``million``, ``mil``, number words) and
  its period: a monthly figure for a yearly field is multiplied by 12, a yearly figure for a monthly field is
  divided by 12 (to the cent). A field's period is in its name (``..._annual``, ``..._monthly``);
* a **number of months** written in years ("22 years to go") is multiplied by 12, and a number of years written
  in months is divided by 12 when that is whole;
* a **calendar year** may be "this year", "next year", "last year", "in two years" or "five years ago";
* an **age** may be "in 20 years" or "6 years ago", from the person's own age;
* a **month** may be its name.

A plain number is taken as already in the form's unit. Anything that cannot be read is ``None`` (never a
guess). :func:`money_spans` lists the amounts a text writes, as the strings a reader would copy.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .names import MONTHS

_ONES = {
    w: n
    for n, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
}
_TENS = {
    w: 10 * n
    for n, w in enumerate(["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"])
    if n > 1
}
_SCALE_WORDS = {"thousand": 1_000, "grand": 1_000, "million": 1_000_000, "mil": 1_000_000}
_SUFFIX = {"k": 1_000, "K": 1_000, "M": 1_000_000, **_SCALE_WORDS}

_NUMBER_WORD = r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)"
_WORDS_RUN = rf"{_NUMBER_WORD}(?:[\s-]+(?:{_NUMBER_WORD}|and))*"
_DIGITS = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SCALE = r"(?:\s*(?:k|K|M)\b|\s+(?:thousand|grand|million|mil)\b)"
_PERIOD = r"(?:\s*(?:a|per|each|every)\s+(?:month|year)\b|\s*monthly\b|\s*annually\b|\s*yearly\b|\s*/\s*(?:month|mo|year|yr)\b)"
#: An amount as written: digits (``$85,000.00``, ``85k``, ``1.2 million``) or words (``eighty-five thousand``),
#: with an optional "dollars" and the period that follows it.
MONEY = re.compile(
    rf"(?<![\w.])(\$?\s?(?:{_DIGITS}){_SCALE}?|(?<![\w-])(?:{_WORDS_RUN})\s+(?:thousand|million|grand)\b)"
    rf"(?:\s+dollars\b)?(?:\s+a\s+year\s+before\s+tax\b|{_PERIOD})?",
    re.IGNORECASE,
)
_MONTH_WORDS = re.compile(r"\b(?:a|per|each|every)\s+month\b|\bmonthly\b|/\s*mo(?:nth)?\b", re.IGNORECASE)
_YEAR_WORDS = re.compile(r"\b(?:a|per|each|every)\s+year\b|\byearly\b|\bannual(?:ly)?\b|/\s*y(?:ea)?r\b", re.IGNORECASE)
_MONTH_NAMES = {m.lower(): n for n, m in enumerate(MONTHS, start=1)}
_MONTH_NAMES.update({m[:3].lower(): n for n, m in enumerate(MONTHS, start=1)})


def words_value(text: str) -> float | None:
    """The first number written in words in ``text`` (``eighty-five thousand``, ``two hundred thirty``,
    ``sixty-four``), or ``None``."""
    tokens = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    total = current = 0
    active = False
    for w in tokens:
        if w in _ONES or w in _TENS:
            current += _ONES.get(w, _TENS.get(w, 0))
            active = True
        elif w == "hundred" and active:
            current *= 100
        elif w in _SCALE_WORDS and active:
            total += current * _SCALE_WORDS[w]
            current = 0
        elif w == "and" and active:
            continue
        elif active:
            break
    return float(total + current) if active else None


_FIRST_DIGITS = re.compile(rf"(?<![\w.])({_DIGITS})(?:\s*(k|K|M)\b|\s+(thousand|grand|million|mil)\b)?")
_FIRST_WORD = re.compile(rf"\b(?:{_NUMBER_WORD})\b", re.IGNORECASE)


def number(text: Any) -> float | None:
    """The first number ``text`` holds, with its scale (``$85k`` is 85000, ``1.2 million`` is 1200000,
    ``eighty-five thousand`` is 85000), or ``None``. A number is returned as it is (booleans are not numbers)."""
    if isinstance(text, bool):
        return None
    if isinstance(text, (int, float)):
        return float(text) if math.isfinite(text) else None
    if not isinstance(text, str):
        return None
    digits = _FIRST_DIGITS.search(text.replace("$", " "))
    word = _FIRST_WORD.search(text)
    if word is not None and (digits is None or word.start() < digits.start()):
        return words_value(text[word.start() :])
    if digits is None:
        return None
    value = float(digits.group(1).replace(",", ""))
    suffix = digits.group(2) or digits.group(3)
    return value * _SUFFIX[suffix] if suffix else value


def period(text: Any) -> str | None:
    """``"month"`` or ``"year"`` when ``text`` (a string) names the period of an amount, else ``None``."""
    if not isinstance(text, str):
        return None
    month, year = _MONTH_WORDS.search(text), _YEAR_WORDS.search(text)
    if month and not year:
        return "month"
    if year and not month:
        return "year"
    if month and year:
        return "month" if month.start() < year.start() else "year"
    return None


def field_period(name: str) -> str | None:
    """The period of an amount field from its name: ``..._monthly`` a month, ``..._annual`` (or ``annual_...``)
    a year, anything else none (a balance, a price)."""
    if "monthly" in name:
        return "month"
    if "annual" in name:
        return "year"
    return None


def _clean(value: float) -> int | float:
    value = round(float(value), 6)
    return int(value) if value.is_integer() else value


def amount(raw: Any, name: str) -> int | float | None:
    """An amount field's value from ``raw`` (a number in the field's unit, or the amount as written)."""
    value = number(raw)
    if value is None or value < 0:
        return None
    unit, said = field_period(name), period(raw)
    if unit == "year" and said == "month":
        value *= 12
    elif unit == "month" and said == "year":
        value = round(value / 12, 2)
    return _clean(value)


def _whole(value: float | None) -> int | None:
    if value is None or value < 0 or not float(value).is_integer():
        return None
    return int(value)


def months(raw: Any) -> int | None:
    """A number of months from ``raw``: a number, or "22 years left" (264), "18 months", "one year to go"."""
    value = number(raw)
    if value is None and isinstance(raw, str) and re.search(r"\ba year\b", raw.lower()):
        value = 1.0
    if value is None:
        return None
    if isinstance(raw, str) and re.search(r"\byears?\b", raw.lower()) and not re.search(r"\bmonths?\b", raw.lower()):
        value *= 12
    return _whole(round(value, 6))


def years(raw: Any) -> int | None:
    """A number of years from ``raw``: a number, "30 years", or "360 months" (30)."""
    value = number(raw)
    if value is None:
        return None
    if isinstance(raw, str) and re.search(r"\bmonths?\b", raw.lower()) and not re.search(r"\byears?\b", raw.lower()):
        value = value / 12
    return _whole(round(value, 6))


def calendar_year(raw: Any, start_year: int) -> int | None:
    """A calendar year from ``raw``: a four-digit year, or "this year", "next year", "last year", "in two
    years", "five years ago" (from ``start_year``)."""
    if isinstance(raw, str):
        low = raw.lower()
        m = re.search(r"\b(1[89]\d\d|2[01]\d\d)\b", low)
        if m:
            return int(m.group(1))
        if re.search(r"\bthis year\b", low):
            return start_year
        if re.search(r"\bnext year\b", low):
            return start_year + 1
        if re.search(r"\blast year\b", low):
            return start_year - 1
        n = _whole(number(low))
        if n is not None and re.search(r"\byears?\b", low):
            return start_year - n if re.search(r"\bago\b", low) else start_year + n
        return None
    value = _whole(number(raw))
    return value if value is not None and 1800 <= value <= 2199 else None


def age(raw: Any, own_age: float | None) -> int | float | None:
    """An age from ``raw``: a number, or "in 20 years" / "6 years ago" from ``own_age`` (``None`` without it)."""
    if (
        isinstance(raw, str)
        and re.search(r"\byears?\b", raw.lower())
        and re.search(r"\b(in|ago|from now)\b", raw.lower())
    ):
        n = number(raw)
        if n is None or own_age is None:
            return None
        value = own_age - n if re.search(r"\bago\b", raw.lower()) else own_age + n
        return _clean(value) if value >= 0 else None
    value = number(raw)
    return _clean(value) if value is not None and value >= 0 else None


def month(raw: Any) -> int | None:
    """A month number (1-12) from ``raw``: a number, digits, or a month's name ("Feb", "February")."""
    if isinstance(raw, str):
        text = raw.strip().lower()
        if re.fullmatch(r"\d{1,2}", text):
            raw = int(text)
        else:
            words = re.findall(r"[a-z]+", text)
            for word in words:
                if word in _MONTH_NAMES and (len(word) > 3 or word == "may" or len(words) == 1):
                    return _MONTH_NAMES[word]
            return None
    value = _whole(number(raw))
    return value if value is not None and 1 <= value <= 12 else None


def money_spans(text: str) -> list[str]:
    """Every amount ``text`` writes, as written (with "dollars" and a period that follows it), in order. A
    percentage, a four-digit year and the "401" of "401(k)" are not amounts."""
    out = []
    for m in MONEY.finditer(text):
        span = m.group(0).strip()
        after = text[m.end() : m.end() + 9].lower()
        if re.fullmatch(r"\d{4}", span) or not re.search(r"\d|thousand|million|grand", span, re.IGNORECASE):
            continue
        if re.match(r"\s*(%|percent|\(k\)|k\b)", after) or re.fullmatch(r"401\s?k?", span, re.IGNORECASE):
            continue
        out.append(span)
    return out
