# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Plain-language descriptions of a household, generated from its form with known answers.

:func:`describe` renders an :class:`~life_model_gym.intake.form.IntakeForm` as text a person might write about their
household, from a seed alone (same form and seed, same bytes). It returns a :class:`Description`: the text, the
**expected form** (exactly what the text states: every value as written, omitted facts null) and the
**expected missing list** (the required fields the text leaves out, from
:func:`~life_model_gym.intake.form.form_to_spec` on the expected form).

Variety, all drawn from the seed:

* **voice**: first person ("I'm 45 and my wife is 43") or third person with the generator's placeholder names
  ("Adult 1 is 45 ..."); a spouse is "my wife"/"my husband" only when the text states their sex;
* **length and layout**: long prose with connectives and asides, a short telegraphic paragraph, or notes as a
  bulleted list; facts in a shuffled order (the household itself usually first);
* **phrasings**: several templates for every fact, and two ways to describe a loan (balance, rate and time left,
  or the original amount, term and start);
* **numbers**: ``85,000``, ``$85,000``, ``$85k``, ``85 thousand``, ``$1.2 million``, small ages and counts in
  words, rounded values with "about"; monthly or yearly amounts where a person might say either (spending, rent,
  premiums, contributions, pay); years as "2028", "next year" or "in two years";
* **irrelevant sentences** (pets, commutes, hobbies), some with numbers in them;
* **omissions**: a share of descriptions states everything rendered; the rest leave out facts at
  ``omit_rate`` (a whole fact, such as the mortgage) or parts of a fact (its rate). What is left out is null in the
  expected form, and any required field it was is in the expected missing list.

Statement detail (an earnings record by year, tax lots, a bonus's range, each earner's share of the retirement
spending change, a disability policy's covered amount) is never written: a person describing their household
does not recite it, so it is null in every expected form.

Names are the generator's placeholders ("Adult 1", "Adult 2"); no employer, institution or real person is named.
"""

from __future__ import annotations

import dataclasses
import hashlib
import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from life_model_gym.intake.form import ASKED, IntakeForm, flatten, form_to_spec, generic_path, unflatten
from life_model_gym.intake.names import DESCRIBE_VERSION, MONTHS, STATE_NAMES

from ..households import ranges as r

_ONES = (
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
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

#: How amounts are written: ``85,000``, ``$85,000``, ``$85k``, ``85 thousand``, ``85 grand``, ``eighty-five
#: thousand``.
MONEY_STYLES = ("comma", "dollar", "k", "thousand", "grand", "words")
#: The ``phrasing`` options of :func:`describe`: ``"common"`` never writes a held-out phrasing, ``"held_out"``
#: writes only held-out phrasings. A held-out phrasing is the last option of every choice of three or more
#: (templates, synonyms, hedges such as "approximately", period words such as "/month", number forms such as
#: "1.2 mil" or "$85K"), and the ``"words"`` money style ("eighty-five thousand").
PHRASINGS = ("common", "held_out")
_HELD_OUT_STYLE = "words"
#: Names a person uses for a workplace 401(k).
K401_NAMES = ("401(k)", "401(k)", "401k", "retirement plan at work", "workplace retirement plan")

#: Sentences that state nothing the form holds, some about other people's money (a test of whose facts are whose).
IRRELEVANT = (
    "My brother just paid off his mortgage.",
    "A friend of ours retired at 55 and loves it.",
    "Our neighbors' kids are 8 and 10, so ours have playmates.",
    "My dad started Social Security at 62 and says he regrets it.",
    "A coworker of mine makes about $120k, which seems like a lot.",
    "My parents' house is worth maybe 400k now.",
    "We have two dogs and a very old cat.",
    "My commute is about 40 minutes each way.",
    "I've been learning the piano for about three years.",
    "Our car is 11 years old but still runs fine.",
    "We try to take one trip a year, usually somewhere we can drive to.",
    "I read maybe 20 books a year, mostly on the train.",
    "The house next door just sold, which got us thinking about all this.",
    "I run about 15 miles a week when the weather is good.",
    "We host a big family dinner every November.",
    "Honestly I find spreadsheets stressful, so I'm writing this out instead.",
    "We've talked about getting chickens, but probably not.",
    "My sister keeps telling me to sort out our finances, so here goes.",
    "We volunteer at a food bank a couple of Saturdays a month.",
    "Our garden takes up most of the weekends from April to September.",
    "I coach a youth soccer team with 14 kids on it.",
    "We switched phone plans last year and saved a bit.",
    "I like to bake bread, about two loaves a week.",
    "We moved here from another state about 6 years ago.",
)
#: The same kind of sentences, in the third person.
IRRELEVANT_THIRD = (
    "A neighbor of theirs retired at 55.",
    "Adult 1's brother just paid off his mortgage.",
    "Adult 1's father started Social Security at 62.",
    "Adult 1 commutes about 40 minutes each way.",
    "Adult 1 has been learning the piano for about three years.",
    "The family car is 11 years old but still runs fine.",
    "Adult 1 reads maybe 20 books a year.",
    "Adult 1 coaches a youth soccer team with 14 kids on it.",
    "The household moved here from another state about 6 years ago.",
    "There are two dogs and a very old cat in the house.",
    "Weekends from April to September mostly go to the garden.",
)


@dataclass(frozen=True)
class Description:
    """A generated description and its answers.

    Attributes:
        text: The description.
        expected: The form the text states (values as written; facts left out are null).
        missing: The required fields the text leaves out (paths, as ``form_to_spec`` names them).
        omitted: The facts left out on purpose (names such as ``mortgage``, ``adults[0].pay``).
        style: How it was written (voice, length, layout, number style, whether anything was left out).
        seed: The seed it was drawn from.
    """

    text: str
    expected: IntakeForm
    missing: list[str]
    omitted: list[str]
    style: dict[str, Any]
    seed: int


def description_seed(household_seed: int, variant: int = 0) -> int:
    """The describe seed of a household's ``variant``-th description (a hash of both, independent of anything
    else drawn)."""
    digest = hashlib.sha256(f"life-model-intake:describe:{int(household_seed)}:{int(variant)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def _words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + ("" if ones == 0 else "-" + _ONES[ones])


def _words3(n: int) -> str:
    """A whole number under a thousand in words (``two hundred thirty``)."""
    hundreds, rest = divmod(int(n), 100)
    if not hundreds:
        return _words(rest)
    return f"{_ONES[hundreds]} hundred" + (f" {_words(rest)}" if rest else "")


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _clean(value: float) -> int | float:
    value = round(float(value), 6)
    return int(value) if value.is_integer() else value


def _g(value: float) -> str:
    """A number without a trailing ``.0``."""
    return f"{_clean(value):g}" if abs(value) < 1e6 else f"{_clean(value)}"


class _Voice:
    """First- or third-person references to the adults and the household.

    Within one fact an adult is named first and may be referred to by a pronoun after that, when the text has
    stated their sex and no other adult of the same sex could be meant (``begin`` starts a fact)."""

    def __init__(self, first: bool, couple: bool, spouse_word: str, sexes: list[str | None], rng: random.Random):
        self.first, self.couple, self.spouse_word = first, couple, spouse_word
        self.sexes = sexes
        self.rng = rng
        self.named: set[int] = set()

    def begin(self) -> None:
        self.named = set()

    def _pronoun(self, i: int) -> str | None:
        if (self.first and i == 0) or i not in self.named or self.sexes[i] is None:
            return None
        others = [j for j in range(len(self.sexes)) if j != i and not (self.first and j == 0)]
        if any(self.sexes[j] == self.sexes[i] for j in others):
            return None
        return self.sexes[i] if self.rng.random() < 0.7 else None

    def _name(self, i: int) -> str:
        self.named.add(i)
        if self.first:
            return "I" if i == 0 else f"my {self.spouse_word}"
        return f"Adult {i + 1}"

    def subj(self, i: int) -> str:
        pronoun = self._pronoun(i)
        if pronoun:
            return "she" if pronoun == "female" else "he"
        return self._name(i)

    def obj(self, i: int) -> str:
        pronoun = self._pronoun(i)
        if pronoun:
            return "her" if pronoun == "female" else "him"
        name = self._name(i)
        return "me" if name == "I" else name

    def poss(self, i: int) -> str:
        pronoun = self._pronoun(i)
        if pronoun:
            return "her" if pronoun == "female" else "his"
        name = self._name(i)
        return "my" if name == "I" else f"{name}'s"

    def v(self, i: int, base: str, third: str) -> str:
        """``subj(i)`` with its verb (``I earn``, ``my wife earns``, ``she earns``)."""
        return f"{self.subj(i)} {base if (self.first and i == 0) else third}"

    def be(self, i: int) -> str:
        if self.first and i == 0:
            self.named.add(0)
            return "I'm"
        return f"{self.subj(i)} is"

    @property
    def we(self) -> str:
        if self.first:
            return "we" if self.couple else "I"
        return "they" if self.couple else "Adult 1"

    @property
    def our(self) -> str:
        if self.first:
            return "our" if self.couple else "my"
        return "their" if self.couple else "Adult 1's"

    def wv(self, base: str, third: str) -> str:
        """``we`` with its verb (``we have``, ``Adult 1 has``)."""
        plural = self.couple or self.first
        return f"{self.we} {base if plural else third}"

    @property
    def we_are(self) -> str:
        if self.first:
            return "we're" if self.couple else "I'm"
        return "they're" if self.couple else "Adult 1 is"


class _Ctx:
    def __init__(
        self,
        form: IntakeForm,
        seed: int,
        omit_rate: float,
        start_year: int,
        everything: bool = False,
        phrasing: str | None = None,
        omit_weights: Mapping[str, float] | None = None,
    ):
        rng = random.Random(f"life-model-intake:v{DESCRIBE_VERSION}:{seed}")
        self.omit_weights = dict(omit_weights or {})
        if phrasing is not None and phrasing not in PHRASINGS:
            raise ValueError(f"phrasing must be one of {PHRASINGS} or None, not {phrasing!r}")
        self.phrasing = phrasing
        self.everything = everything
        self.rng = rng
        self.form = form
        self.S = start_year
        self.stated: dict[str, Any] = {}
        self.omitted: list[str] = []
        self.complete = rng.random() < 0.3
        self.omit_rate = 0.0 if self.complete else omit_rate
        self.length = rng.choices(("long", "short", "notes"), (0.55, 0.3, 0.15))[0]
        self.long = self.length == "long"
        self.money_style = rng.choice(self.money_styles())
        self.words_rate = 0.25 if self.long else 0.05
        self.relative_rate = 0.4 if self.long else 0.2
        adults = form.adults or []
        self.couple = len(adults) == 2
        self.first_person = rng.random() < 0.65
        self.sex_stated = [a.sex is not None and not self.omit(f"adults[{n}].sex", 0.5) for n, a in enumerate(adults)]
        spouse = "spouse"
        if self.couple and self.first_person:
            if self.sex_stated[1]:
                spouse = "wife" if adults[1].sex == "female" else "husband"
            else:
                spouse = rng.choice(("spouse", "spouse", "partner"))
        sexes = [a.sex if stated else None for a, stated in zip(adults, self.sex_stated, strict=True)]
        self.voice = _Voice(self.first_person, self.couple, spouse, sexes, rng)
        self.work_stated = [False] * len(adults)
        self.correction_rate = 0.06 if self.long else 0.02

    # --- bookkeeping -----------------------------------------------------------------------------------------

    def say(self, path: str, value: Any) -> None:
        self.stated[path] = value

    def omit(self, name: str, weight: float = 1.0) -> bool:
        """Whether to leave out ``name`` on purpose (recorded). ``omit_weights`` (by the name with list positions
        dropped, ``adults[].retirement_age``) multiplies the chance for the facts it names."""
        if self.omit_weights:
            weight *= self.omit_weights.get(re.sub(r"\[\d+\]", "[]", name), 1.0)
        if self.rng.random() < self.omit_rate * weight:
            self.omitted.append(name)
            return True
        return False

    def minor(self, long: float, short: float = 0.0, field: str | None = None) -> bool:
        """Whether to include a minor detail (not an omission when left out). A ``field`` (its path) that the form
        asks for (``form.ASKED``) is no minor detail: it is written unless left out on purpose."""
        if field is not None and generic_path(field) in ASKED:
            return not self.omit(field, 0.5)
        return self.rng.random() < (long if self.long else short) or self.everything

    def money_styles(self) -> tuple[str, ...]:
        """The money styles this description may use (all of them unless ``phrasing`` holds one out)."""
        if self.phrasing is None:
            return MONEY_STYLES
        if self.phrasing == "held_out":
            return (_HELD_OUT_STYLE,)
        return tuple(s for s in MONEY_STYLES if s != _HELD_OUT_STYLE)

    def pick(self, options: list[Any] | tuple[Any, ...]) -> Any:
        """One of ``options``; a callable option is called only when chosen, so a template that is not used
        changes nothing (which adults the fact has named so far). With ``phrasing`` set, a choice of three or
        more keeps its last option for the held-out phrasings (:data:`PHRASINGS`)."""
        if self.phrasing is not None and len(options) >= 3:
            options = options[-1:] if self.phrasing == "held_out" else options[:-1]
        choice = self.rng.choice(options)
        return choice() if callable(choice) else choice

    # --- numbers ---------------------------------------------------------------------------------------------

    def hedge(self, rounded: bool) -> str:
        if rounded and self.rng.random() < 0.6:
            return self.pick(("about ", "around ", "roughly ", "approximately "))
        return ""

    def money(self, value: float) -> tuple[str, int | float]:
        rng = self.rng
        style = self.money_style if rng.random() < 0.7 else rng.choice(self.money_styles())
        v = float(value)
        if abs(v) < 0.5:
            return self.pick(("$0", "zero", "nothing")), 0
        if v >= 1_000_000 and (style in ("k", "thousand", "grand", "words") or rng.random() < 0.5):
            m = round(v / 1e6, 2 if rng.random() < 0.5 else 1)
            text = self.pick((f"${_g(m)} million", f"{_g(m)} million", f"${_g(m)}M", f"{_g(m)} mil"))
            shown = m * 1_000_000
        elif v >= 10_000:
            if style == "k":
                k = round(v / 1000) if rng.random() < 0.6 else round(v / 1000, 1)
                text = self.pick((f"${_g(k)}k", f"{_g(k)}k", f"${_g(k)}K"))
                shown = k * 1000
            elif style == "thousand":
                k = round(v / 1000)
                text = self.pick((f"{k} thousand", f"{k} thousand dollars", f"${k} thousand"))
                shown = k * 1000
            elif style == "grand":
                k = round(v / 1000)
                text, shown = f"{k} grand", k * 1000
            elif style == "words" and v < 1_000_000:
                k = round(v / 1000)
                text = f"{_words3(k)} thousand" + self.pick(("", " dollars"))
                shown = k * 1000
            else:
                shown = round(v, -2) if rng.random() < 0.5 else round(v)
                if style == "comma":
                    text = f"{_clean(shown):,}"
                else:
                    text = f"${_clean(shown):,}" + (".00" if rng.random() < 0.1 else "")
        elif v >= 1000:
            if style == "k" and rng.random() < 0.6:
                k = round(v / 1000, 1)
                text, shown = self.pick((f"${_g(k)}k", f"{_g(k)}k")), k * 1000
            else:
                shown = round(v, -1) if rng.random() < 0.4 else round(v)
                text = self.pick((f"${_clean(shown):,}", f"{_clean(shown):,} dollars", f"${_clean(shown):,}"))
        else:
            shown = round(v, -1) if (v >= 100 and rng.random() < 0.3) else round(v)
            text = self.pick((f"${_clean(shown)}", f"{_clean(shown)} dollars", f"${_clean(shown)}"))
        shown = _clean(shown)
        return self.hedge(shown != _clean(v)) + text, shown

    def corrected(self, text: str, shown: float) -> str:
        """Now and then a figure said wrong first and corrected ("80k, well, 85k now"); the stated value is the
        corrected one."""
        if self.rng.random() >= self.correction_rate or not shown:
            return text
        wrong, wrong_shown = self.money(shown * self.pick((0.9, 0.92, 1.08, 1.1)))
        if wrong_shown == shown:
            return text
        return self.pick((f"{wrong}, well, {text} now", f"{wrong} (sorry, {text})", f"{wrong}, actually {text}"))

    def per(self, value: float, unit: str, *, weights: tuple[float, float] = (0.5, 0.5)) -> tuple[str, Any]:
        """``value`` (a ``unit`` amount: ``"month"`` or ``"year"``) said a month or a year; returns the text and
        the stated value back in ``unit``."""
        said = self.rng.choices(("month", "year"), weights)[0]
        if said == unit:
            amount = value
        else:
            amount = value * 12 if said == "year" else value / 12
        text, shown = self.money(amount)
        if said == unit:
            back = shown
        else:
            back = _clean(round(shown / 12, 2)) if said == "year" else _clean(shown * 12)
        word = self.pick(
            ("a month", "per month", "monthly", "/month")
            if said == "month"
            else ("a year", "per year", "annually", "/year")
        )
        return f"{text} {word}", back

    def pct(self, value: float) -> tuple[str, int | float]:
        v = float(value)
        if v >= 3 and v != round(v) and self.rng.random() < 0.2:
            shown, hedge = round(v), self.pick(("about ", "around ", "roughly "))
        else:
            shown, hedge = round(v, 2), ""
        shown = _clean(shown)
        return hedge + self.pick((f"{_g(shown)}%", f"{_g(shown)}%", f"{_g(shown)} percent")), shown

    def num(self, n: int) -> str:
        n = int(n)
        if 0 <= n < 100 and self.rng.random() < self.words_rate:
            return _words(n)
        return str(n)

    def when(self, year: int) -> str:
        """A year as it fits after a verb: ``in 2028``, ``next year``, ``in two years``."""
        delta = year - self.S
        if 1 <= delta <= 8 and self.rng.random() < self.relative_rate:
            if delta == 1:
                return "next year"
            return f"in {self.num(delta)} years"
        return f"in {year}"

    def month_year(self, value: str) -> str:
        year, month = int(value[:4]), int(value[5:7])
        if self.length == "notes" and self.rng.random() < 0.5:
            return f"{month}/{year}"
        return self.pick(
            (f"{MONTHS[month - 1]} {year}", f"{MONTHS[month - 1][:3]} {year}", f"{MONTHS[month - 1]} of {year}")
        )


# --------------------------------------------------------------------------------------------------
# Facts: each returns sentences (or None) and records what they state
# --------------------------------------------------------------------------------------------------


def _intro(c: _Ctx) -> list[str]:
    f, g = c.form, c.voice
    adults = f.adults or []
    ages: list[str | None] = []
    for i, a in enumerate(adults):
        if a.age is not None and not c.omit(f"adults[{i}].age", 0.5):
            ages.append(c.num(a.age))
            c.say(f"adults[{i}].age", a.age)
        else:
            ages.append(None)
        if c.sex_stated[i]:
            c.say(f"adults[{i}].sex", a.sex)
    c.say("adults.count", len(adults))
    sex_word = {"female": "woman", "male": "man"}
    a0 = adults[0]
    if not c.first_person:
        parts = []
        for i, a in enumerate(adults):
            details = [x for x in (ages[i], a.sex if c.sex_stated[i] else None) if x]
            parts.append(f"Adult {i + 1}" + (f" ({', '.join(details)})" if details else ""))
        if not c.couple:
            return [c.pick((f"{parts[0]} is single.", f"The household is one person, {parts[0]}."))]
        return [
            c.pick(
                (
                    f"{parts[0]} and {parts[1]} are married.",
                    f"The household is a married couple: {parts[0]} and {parts[1]}.",
                )
            )
        ]
    me = None
    if ages[0] and c.sex_stated[0]:
        me = f"I'm a {ages[0]}-year-old {sex_word[a0.sex]}"
    elif ages[0]:
        me = f"I'm {ages[0]}"
    elif c.sex_stated[0]:
        me = f"I'm a {sex_word[a0.sex]}"
    if not c.couple:
        if me is None:
            return ["I'm single."]
        return [c.pick((f"{me} and single.", f"{me}, single."))]
    spouse = g.spouse_word
    if ages[0] and ages[1] and not c.sex_stated[0] and c.rng.random() < 0.4:
        return [f"My {spouse} and I are {ages[0]} and {ages[1]}."]
    if me and ages[1]:
        return [f"{me} and my {spouse} is {ages[1]}."]
    if me:
        return [f"{me}, married to my {spouse}."]
    if ages[1]:
        return [f"I'm married; my {spouse} is {ages[1]}."]
    return [f"I'm married to my {spouse}."]


def _birth_months(c: _Ctx) -> list[str] | None:
    out = []
    for i, a in enumerate(c.form.adults or []):
        if a.birth_month is not None and c.minor(0.25, 0.05, f"adults[{i}].birth_month"):
            c.say(f"adults[{i}].birth_month", a.birth_month)
            out.append(f"{_cap(c.voice.poss(i))} birthday is in {MONTHS[a.birth_month - 1]}.")
    return out or None


def _state(c: _Ctx) -> list[str] | None:
    state = c.form.state
    if state is None or c.omit("state"):
        return None
    c.say("state", state)
    name = STATE_NAMES.get(state, state)
    shown = state if (c.length == "notes" or c.rng.random() < 0.2) else name
    g = c.voice
    return [
        c.pick(
            (
                (f"{_cap(g.wv('live', 'lives'))} in {shown}."),
                (f"{_cap(g.wv('live', 'lives'))} in {shown}."),
                f"Home is {shown}.",
                f"Location: {shown}.",
            )
        )
    ]


def _own(g: _Voice, i: int) -> str:
    """The possessive that follows a subject already named (``I ... my job``, ``she ... her job``)."""
    if g.first and i == 0:
        return "my"
    sex = g.sexes[i]
    return "her" if sex == "female" else "his" if sex == "male" else "their"


def _work(c: _Ctx, i: int) -> list[str] | None:
    a = c.form.adults[i]
    g = c.voice
    if a.work is None or c.omit(f"adults[{i}].work", 0.5):
        return None
    c.say(f"adults[{i}].work", a.work)
    c.work_stated[i] = True
    me = g.first and i == 0
    out = []
    pay = None
    if a.work in ("employee", "self_employed") and a.pay_annual is not None and not c.omit(f"adults[{i}].pay", 0.5):
        if a.work == "employee" and c.rng.random() < 0.25:
            pay, back = c.per(a.pay_annual, "year", weights=(1, 0))
        else:
            pay, back = c.money(a.pay_annual)
            pay = c.corrected(pay, back) + c.pick((" a year", " per year", "/yr", " annually", " a year before tax"))
        c.say(f"adults[{i}].pay_annual", back)
    if a.work == "employee":
        if pay:
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.v(i, 'work', 'works'))} full time and {'earn' if me else 'earns'} {pay}.",
                        lambda: f"{_cap(g.poss(i))} salary is {pay}.",
                        lambda: f"{_cap(g.v(i, 'have', 'has'))} a salaried job paying {pay}.",
                        lambda: f"{_cap(g.v(i, 'make', 'makes'))} {pay} at {_own(g, i)} job.",
                        lambda: f"{_cap(pay)} is what {g.v(i, 'make', 'makes')} at work.",
                        lambda: f"{_cap(g.poss(i))} job pays {pay}.",
                        lambda: f"{_cap(g.v(i, 'bring', 'brings'))} in {pay} from a regular job.",
                    )
                )
            )
        else:
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.v(i, 'work', 'works'))} full time for an employer.",
                        lambda: f"{_cap(g.v(i, 'have', 'has'))} a regular salaried job.",
                        lambda: f"{_cap(g.be(i))} employed full time.",
                    )
                )
            )
        if a.bonus_pct == 0 and not c.omit(f"adults[{i}].bonus"):
            c.say(f"adults[{i}].bonus_pct", 0)
            out.append(c.pick(("There's no bonus.", "The job pays no bonus.", "No bonus on top of that.")))
        elif a.bonus_pct is not None and not c.omit(f"adults[{i}].bonus"):
            text, shown = c.pct(a.bonus_pct)
            c.say(f"adults[{i}].bonus_pct", shown)
            out.append(
                c.pick(
                    (
                        lambda: f"There's also a bonus, usually {text} of salary.",
                        lambda: f"On top of that {g.v(i, 'get', 'gets')} a bonus of {text} of pay most years.",
                        lambda: f"The bonus target is {text}.",
                    )
                )
            )
        if a.stock is not None and not c.omit(f"adults[{i}].stock"):
            out += _stock(c, i)
    elif a.work == "self_employed":
        if pay:
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.be(i))} self-employed; the business nets {pay}.",
                        lambda: f"{_cap(g.v(i, 'run', 'runs'))} a small business that makes {pay} in profit.",
                        lambda: f"{_cap(g.be(i))} self-employed, net profit {pay}.",
                        lambda: (
                            f"{_cap(g.v(i, 'work', 'works'))} for {'myself' if me else 'themselves'} and "
                            f"{'clear' if me else 'clears'} {pay} after expenses."
                        ),
                        lambda: f"{_cap(g.poss(i))} business brings in {pay} after costs.",
                    )
                )
            )
        else:
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.v(i, 'run', 'runs'))} {_own(g, i)} own business.",
                        lambda: f"{_cap(g.be(i))} self-employed.",
                    )
                )
            )
    elif a.work == "not_working":
        out.append(
            c.pick(
                (
                    lambda: f"{_cap(g.subj(i))} {'do' if me else 'does'}n't work outside the home.",
                    lambda: f"{_cap(g.be(i))} not working right now.",
                    lambda: f"{_cap(g.be(i))} at home and not working.",
                    lambda: f"{_cap(g.subj(i))} {'am' if me else 'is'}n't employed at the moment.",
                    lambda: f"{_cap(g.v(i, 'stay', 'stays'))} home and {'don' if me else 'doesn'}'t have a paid job.",
                )
            )
        )
    else:
        out.append(
            c.pick(
                (
                    lambda: f"{_cap(g.be(i))} retired.",
                    lambda: f"{_cap(g.be(i))} retired now.",
                    lambda: f"{_cap(g.subj(i))} {'have' if me else 'has'} been retired for a while.",
                    lambda: f"{_cap(g.subj(i))} no longer {'work' if me else 'works'}; retired.",
                )
            )
        )
    return out


def _stock(c: _Ctx, i: int) -> list[str]:
    s = c.form.adults[i].stock
    g = c.voice
    out = []
    if s.refresher_annual is not None and not c.omit(f"adults[{i}].stock.refresher_annual", 0.5):
        text, shown = c.money(s.refresher_annual)
        c.say(f"adults[{i}].stock.refresher_annual", shown)
        sentence = f"{_cap(g.v(i, 'get', 'gets'))} stock grants of {text} a year"
        if s.vesting_years is not None and c.minor(0.8, 0.4):
            c.say(f"adults[{i}].stock.vesting_years", s.vesting_years)
            sentence += f", each vesting over {c.num(s.vesting_years)} years"
        out.append(sentence + ".")
    if s.grants and c.minor(0.6, 0.2):
        bits = []
        for n, grant in enumerate(sorted(s.grants, key=lambda x: x.year)):
            text, shown = c.money(grant.value)
            c.say(f"adults[{i}].stock.grants[{n}].year", grant.year)
            c.say(f"adults[{i}].stock.grants[{n}].value", shown)
            bits.append(f"{text} from {grant.year}")
        out.append("Earlier grants still vesting: " + ", ".join(bits) + ".")
    if s.espp_discount_pct is not None and c.minor(0.7, 0.3):
        d, ds = c.pct(s.espp_discount_pct)
        c.say(f"adults[{i}].stock.espp_discount_pct", ds)
        if s.espp_contribution_pct is not None and not c.omit(f"adults[{i}].stock.espp_contribution_pct", 0.5):
            p, ps = c.pct(s.espp_contribution_pct)
            c.say(f"adults[{i}].stock.espp_contribution_pct", ps)
            out.append(
                f"{_cap(g.v(i, 'put', 'puts'))} {p} of pay into the stock purchase plan, which has a {d} discount."
            )
        else:
            out.append(f"There's a stock purchase plan with a {d} discount.")
    return out


def _payroll(c: _Ctx, i: int) -> list[str] | None:
    a = c.form.adults[i]
    g = c.voice
    out = []
    if not c.work_stated[i]:
        return None  # a premium paid through payroll says the person is an employee
    if a.health_premium_monthly == 0 and not c.omit(f"adults[{i}].health_premium"):
        c.say(f"adults[{i}].health_premium_monthly", 0)
        out.append(
            c.pick(
                (
                    lambda: f"Nothing comes out of {g.poss(i)} pay for health insurance.",
                    lambda: f"{_cap(g.v(i, 'pay', 'pays'))} no health premium through work.",
                )
            )
        )
    elif a.health_premium_monthly is not None and not c.omit(f"adults[{i}].health_premium"):
        text, back = c.per(a.health_premium_monthly, "month", weights=(0.75, 0.25))
        c.say(f"adults[{i}].health_premium_monthly", back)
        out.append(
            c.pick(
                (
                    lambda: f"Health insurance through {g.poss(i)} job costs {text}.",
                    lambda: f"{_cap(g.v(i, 'pay', 'pays'))} {text} for health coverage through work.",
                )
            )
        )
    if a.employer_hsa_annual is not None and c.minor(0.8, 0.4):
        text, back = c.per(a.employer_hsa_annual, "year", weights=(0.2, 0.8))
        c.say(f"adults[{i}].employer_hsa_annual", back)
        out.append(f"{_cap(g.poss(i))} employer also puts {text} into the HSA.")
    return out or None


def _retirement(c: _Ctx, i: int) -> list[str] | None:
    a = c.form.adults[i]
    g = c.voice
    age_known = f"adults[{i}].age" in c.stated
    if a.work in ("employee", "self_employed"):
        out = []
        if a.retirement_age is not None and not c.omit(f"adults[{i}].retirement_age", 0.6):
            c.say(f"adults[{i}].retirement_age", a.retirement_age)
            years = int(a.retirement_age - a.age)
            if age_known and years > 0 and c.rng.random() < c.relative_rate:
                out.append(f"{_cap(g.v(i, 'plan', 'plans'))} to retire in {c.num(years)} years.")
            else:
                out.append(
                    c.pick(
                        (
                            lambda: f"{_cap(g.v(i, 'plan', 'plans'))} to retire at {c.num(a.retirement_age)}.",
                            lambda: f"{_cap(g.poss(i))} target retirement age is {a.retirement_age}.",
                            lambda: f"{_cap(g.subj(i))} would like to stop working at {c.num(a.retirement_age)}.",
                            lambda: f"{a.retirement_age} is when {g.v(i, 'want', 'wants')} to retire.",
                            lambda: (
                                f"{_cap(g.subj(i))} {'am' if g.first and i == 0 else 'is'} aiming to be "
                                f"done working by {c.num(a.retirement_age)}."
                            ),
                            lambda: f"Retirement for {g.obj(i)}: {a.retirement_age}.",
                        )
                    )
                )
        if a.early_retirement_age is not None and not c.omit(f"adults[{i}].early_retirement"):
            c.say(f"adults[{i}].early_retirement_age", a.early_retirement_age)
            out.append(
                c.pick(
                    (
                        lambda: (
                            f"Actually, {g.subj(i)} {'am' if g.first and i == 0 else 'is'} hoping to retire early, "
                            f"at {c.num(a.early_retirement_age)}."
                        ),
                        lambda: f"But the real plan is an early retirement at {a.early_retirement_age}.",
                    )
                )
            )
        return out or None
    if (
        a.work == "retired"
        and c.work_stated[i]
        and a.retirement_age is not None
        and not c.omit(f"adults[{i}].retired_at")
    ):
        c.say(f"adults[{i}].retirement_age", a.retirement_age)
        years = int(a.age - a.retirement_age)
        if age_known and years > 0 and c.rng.random() < c.relative_rate:
            return [f"{_cap(g.subj(i))} retired {c.num(years)} years ago."]
        return [
            c.pick(
                (
                    lambda: f"{_cap(g.subj(i))} retired at {c.num(a.retirement_age)}.",
                    lambda: f"{_cap(g.subj(i))} stopped working at {a.retirement_age}.",
                )
            )
        ]
    return None


def _social_security(c: _Ctx, i: int) -> list[str] | None:
    a = c.form.adults[i]
    s = a.social_security
    g = c.voice
    if s is None:
        return None
    out = []
    if s.claim_age is not None and not c.omit(f"adults[{i}].claim_age", 0.6):
        c.say(f"adults[{i}].social_security.claim_age", s.claim_age)
        if a.age is not None and s.claim_age <= a.age:
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.subj(i))} started Social Security at {c.num(s.claim_age)}.",
                        lambda: f"{_cap(g.subj(i))} claimed Social Security at {s.claim_age}.",
                    )
                )
            )
        else:
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.v(i, 'plan', 'plans'))} to claim Social Security at {c.num(s.claim_age)}.",
                        lambda: f"Social Security for {g.obj(i)}: at {s.claim_age}.",
                        lambda: f"{_cap(g.subj(i))} will take Social Security at {c.num(s.claim_age)}.",
                        lambda: f"{_cap(g.subj(i))}'ll file for Social Security at {s.claim_age}.",
                        lambda: f"The plan is for {g.obj(i)} to start Social Security at {c.num(s.claim_age)}.",
                    )
                )
            )
    if a.work == "employee" and s.career_start_age is not None and c.minor(0.5, 0.15):
        c.say(f"adults[{i}].social_security.career_start_age", s.career_start_age)
        if a.age is not None and s.career_start_age >= a.age:
            out.append(f"{_cap(g.subj(i))} just started working this year.")
        else:
            out.append(f"{_cap(g.v(i, 'have', 'has'))} been working since age {c.num(s.career_start_age)}.")
    if (
        a.work == "retired"
        and c.work_stated[i]
        and s.final_pay_annual is not None
        and not c.omit(f"adults[{i}].final_pay", 0.6)
    ):
        text, shown = c.money(s.final_pay_annual)
        c.say(f"adults[{i}].social_security.final_pay_annual", shown)
        sentence = f"{_cap(g.subj(i))} worked"
        if s.career_start_age is not None and s.career_end_age is not None and c.minor(0.9, 0.6):
            c.say(f"adults[{i}].social_security.career_start_age", s.career_start_age)
            c.say(f"adults[{i}].social_security.career_end_age", s.career_end_age)
            sentence += f" from {s.career_start_age} to {s.career_end_age}"
        out.append(sentence + f", earning {text} a year by the end.")
    no_record = (a.work in ("retired", "not_working") and s.final_pay_annual is None) or (
        a.work == "employee"
        and f"adults[{i}].social_security.career_start_age" in c.stated
        and a.age is not None
        and s.career_start_age >= a.age
    )
    if s.spousal_benefit is False and c.couple and no_record and not c.omit(f"adults[{i}].spousal"):
        c.say(f"adults[{i}].social_security.spousal_benefit", False)
        out.append(f"{_cap(g.subj(i))} won't take the Social Security spousal benefit.")
    if s.spousal_benefit and not c.omit(f"adults[{i}].spousal"):
        c.say(f"adults[{i}].social_security.spousal_benefit", True)
        out.append(
            c.pick(
                (
                    lambda: f"{_cap(g.v(i, 'take', 'takes'))} the spousal benefit.",
                    lambda: f"{_cap(g.subj(i))} will get the Social Security spousal benefit.",
                )
            )
        )
    return out or None


def _cash(c: _Ctx) -> list[str] | None:
    cash = c.form.cash
    g = c.voice
    if cash is None:
        return None
    out = []
    if cash.checking_balance is not None and not c.omit("checking"):
        text, shown = c.money(cash.checking_balance)
        c.say("cash.checking_balance", shown)
        text = c.corrected(text, shown)
        sentence = c.pick(
            (
                (f"{_cap(g.wv('have', 'has'))} {text} in checking"),
                f"Checking has {text}",
                (f"{_cap(g.wv('keep', 'keeps'))} {text} in the checking account"),
                f"{_cap(text)} sits in {g.our} checking account",
                f"Cash in checking: {text}",
            )
        )
        if cash.checking_interest_pct is not None and c.minor(0.2, 0.05):
            p, ps = c.pct(cash.checking_interest_pct)
            c.say("cash.checking_interest_pct", ps)
            sentence += f" (it pays {p})"
        out.append(sentence + ".")
    if cash.savings_balance is not None and not c.omit("savings"):
        c.say("cash.savings_balance", cash.savings_balance if cash.savings_balance == 0 else None)
        if cash.savings_balance == 0:
            out.append(
                c.pick(
                    ("The savings account is empty right now.", ("There's a savings account with nothing in it yet."))
                )
            )
        else:
            text, shown = c.money(cash.savings_balance)
            c.say("cash.savings_balance", shown)
            out.append(
                c.pick(
                    (
                        f"Savings: {text}.",
                        (f"{_cap(g.wv('have', 'has'))} {text} in a savings account."),
                        f"{_cap(text)} is set aside in a high-yield savings account.",
                        f"The emergency fund (a savings account) is at {text}.",
                    )
                )
            )
        if cash.savings_interest_pct is not None and c.minor(0.5, 0.2, "cash.savings_interest_pct"):
            p, ps = c.pct(cash.savings_interest_pct)
            c.say("cash.savings_interest_pct", ps)
            out.append(f"The savings account earns {p}.")
    if cash.keep_in_checking is not None and c.minor(0.45, 0.15):
        text, shown = c.money(cash.keep_in_checking)
        c.say("cash.keep_in_checking", shown)
        where = "the brokerage account" if c.form.brokerage is not None else "savings"
        out.append(
            f"{_cap(g.wv('like', 'likes'))} to keep {text} in checking and move anything above that to {where} "
            "once a year."
        )
    return out or None


def _k401(c: _Ctx, i: int) -> list[str] | None:
    k = c.form.adults[i].k401
    g = c.voice
    if k is None or c.omit(f"adults[{i}].k401"):
        return None
    out = []
    at = f"adults[{i}].k401"
    c.say(at, True)
    roth = k.roth_balance or 0
    if k.pretax_balance is not None and not c.omit(f"{at}.balance", 0.4):
        if roth > 0 and c.minor(0.9, 0.7):
            total, total_shown = c.money(k.pretax_balance + roth)
            rt, rs = c.money(roth)
            c.say(f"{at}.pretax_balance", _clean(total_shown - rs))
            c.say(f"{at}.roth_balance", rs)
            plan = c.pick(K401_NAMES)
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.poss(i))} {plan} is at {total}, {rt} of it in the Roth part.",
                        lambda: f"{_cap(g.v(i, 'have', 'has'))} {total} in a {plan}, including {rt} of Roth money.",
                    )
                )
            )
        else:
            text, shown = c.money(k.pretax_balance)
            c.say(f"{at}.pretax_balance", shown)
            if roth == 0 and c.minor(0.3, 0.1):
                c.say(f"{at}.roth_balance", 0)
                text += ", all pre-tax"
            text = c.corrected(text, shown)
            plan = c.pick(K401_NAMES)
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.poss(i))} {plan} has {text}.",
                        lambda: f"401(k) ({g.poss(i)}): {text}.",
                        lambda: f"{_cap(g.v(i, 'have', 'has'))} {text} in a {plan}.",
                        lambda: f"{_cap(text)} is in {g.poss(i)} {plan}.",
                        lambda: f"{_cap(g.poss(i))} {plan} balance is up to {text}.",
                    )
                )
            )
    else:
        out.append(f"{_cap(g.v(i, 'have', 'has'))} a {c.pick(K401_NAMES)} too.")
    if k.pretax_contrib_pct is not None and c.minor(0.85, 0.6, f"{at}.pretax_contrib_pct"):
        c.say(f"{at}.pretax_contrib_pct", k.pretax_contrib_pct)
        if k.roth_contrib_pct:
            c.say(f"{at}.roth_contrib_pct", k.roth_contrib_pct)
            out.append(
                f"{_cap(g.v(i, 'put', 'puts'))} in {c.num(k.pretax_contrib_pct)}% pre-tax and "
                f"{c.num(k.roth_contrib_pct)}% Roth."
            )
        elif k.pretax_contrib_pct == 0:
            out.append(f"{_cap(g.subj(i))} {'am' if g.first and i == 0 else 'is'} not contributing to it right now.")
        else:
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.v(i, 'contribute', 'contributes'))} {k.pretax_contrib_pct}% of pay.",
                        lambda: (
                            f"{_cap(g.v(i, 'put', 'puts'))} {c.num(k.pretax_contrib_pct)} percent of each paycheck in."
                        ),
                        lambda: f"The deferral is {k.pretax_contrib_pct}% of salary.",
                        lambda: f"{k.pretax_contrib_pct}% of {g.poss(i)} pay goes into it.",
                    )
                )
            )
    if k.match is not None and c.minor(0.8, 0.5):
        if not k.match:
            c.say(f"{at}.match.count", 0)
            out.append("There's no employer match.")
        else:
            c.say(f"{at}.match.count", len(k.match))
            bits = []
            for n, tier in enumerate(k.match):
                c.say(f"{at}.match[{n}].match_pct", tier.match_pct)
                c.say(f"{at}.match[{n}].up_to_pay_pct", tier.up_to_pay_pct)
                if tier.match_pct == 100:
                    bits.append(
                        c.pick(
                            (
                                (f"dollar for dollar on the {'first' if n == 0 else 'next'} {tier.up_to_pay_pct}%"),
                                (f"100% of the {'first' if n == 0 else 'next'} {tier.up_to_pay_pct}%"),
                            )
                        )
                    )
                elif tier.match_pct == 50:
                    bits.append(
                        c.pick(
                            (
                                (
                                    f"50 cents on the dollar on the {'first' if n == 0 else 'next'} {tier.up_to_pay_pct}%"
                                ),
                                (f"half of the {'first' if n == 0 else 'next'} {tier.up_to_pay_pct}%"),
                            )
                        )
                    )
                else:
                    bits.append(f"{tier.match_pct}% of the {'first' if n == 0 else 'next'} {tier.up_to_pay_pct}%")
            out.append("The employer matches " + " and ".join(bits) + " of pay.")
    return out


def _ira(c: _Ctx, i: int) -> list[str] | None:
    ira = c.form.adults[i].ira
    g = c.voice
    if ira is None or c.omit(f"adults[{i}].ira"):
        return None
    at = f"adults[{i}].ira"
    c.say(at, True)
    out = []
    if ira.balance is not None and not c.omit(f"{at}.balance", 0.4):
        text, shown = c.money(ira.balance)
        c.say(f"{at}.balance", shown)
        out.append(
            c.pick(
                (
                    lambda: f"{_cap(g.v(i, 'have', 'has'))} {text} in a traditional IRA.",
                    lambda: f"{_cap(g.poss(i))} rollover IRA is worth {text}.",
                    lambda: f"IRA ({g.poss(i)}): {text}.",
                    lambda: f"There's an old IRA of {g.poss(i)} from a previous job with {text} in it.",
                    lambda: f"{_cap(text)} sits in {g.poss(i)} traditional IRA.",
                )
            )
        )
    else:
        out.append(f"{_cap(g.v(i, 'have', 'has'))} an IRA too.")
    if ira.sep_contrib_pct is not None and c.minor(0.8, 0.5):
        p, ps = c.pct(ira.sep_contrib_pct)
        c.say(f"{at}.sep_contrib_pct", ps)
        out.append(f"{_cap(g.v(i, 'put', 'puts'))} {p} of the business profit into it as a SEP each year.")
    return out


def _roth(c: _Ctx, i: int) -> list[str] | None:
    roth = c.form.adults[i].roth_ira
    g = c.voice
    if roth is None or c.omit(f"adults[{i}].roth_ira"):
        return None
    at = f"adults[{i}].roth_ira"
    c.say(at, True)
    if roth.balance is not None and not c.omit(f"{at}.balance", 0.4):
        text, shown = c.money(roth.balance)
        c.say(f"{at}.balance", shown)
        sentence = c.pick(
            (lambda: f"There's {text} in {g.poss(i)} Roth IRA", lambda: f"{_cap(g.poss(i))} Roth IRA has {text}")
        )
    else:
        sentence = f"{_cap(g.v(i, 'have', 'has'))} a Roth IRA"
    if roth.max_out and c.minor(0.9, 0.6):
        c.say(f"{at}.max_out", True)
        sentence += c.pick((", maxed out every year", ", and it gets the full contribution each year"))
    elif roth.contribution_annual is not None and c.minor(0.9, 0.6):
        text, back = c.per(roth.contribution_annual, "year")
        c.say(f"{at}.contribution_annual", back)
        sentence += f", with {text} going in"
    return [sentence + "."]


def _hsa(c: _Ctx, i: int) -> list[str] | None:
    hsa = c.form.adults[i].hsa
    g = c.voice
    if hsa is None or c.omit(f"adults[{i}].hsa"):
        return None
    at = f"adults[{i}].hsa"
    c.say(at, True)
    if hsa.balance is not None and not c.omit(f"{at}.balance", 0.4):
        text, shown = c.money(hsa.balance)
        c.say(f"{at}.balance", shown)
        sentence = c.pick(
            (
                lambda: f"{_cap(g.v(i, 'have', 'has'))} an HSA with {text}",
                lambda: f"HSA ({g.poss(i)}): {text}",
                lambda: f"{_cap(g.poss(i))} health savings account has {text}",
            )
        )
    else:
        sentence = f"{_cap(g.v(i, 'have', 'has'))} an HSA"
    if hsa.coverage is not None and c.minor(0.6, 0.3):
        c.say(f"{at}.coverage", hsa.coverage)
        sentence += f" ({hsa.coverage} coverage)"
    out = [sentence + "."]
    if hsa.contribution_annual is not None and c.minor(0.85, 0.5):
        text, back = c.per(hsa.contribution_annual, "year")
        c.say(f"{at}.contribution_annual", back)
        out.append(f"{_cap(g.v(i, 'add', 'adds'))} {text} to it.")
    return out


def _pension(c: _Ctx, i: int) -> list[str] | None:
    p = c.form.adults[i].pension
    g = c.voice
    if p is None or c.omit(f"adults[{i}].pension"):
        return None
    at = f"adults[{i}].pension"
    c.say(at, True)
    out = []
    if p.benefit_annual is not None:
        if not c.omit(f"{at}.benefit", 0.4):
            text, back = c.per(p.benefit_annual, "year")
            c.say(f"{at}.benefit_annual", back)
            out.append(
                c.pick(
                    (
                        lambda: f"{_cap(g.v(i, 'get', 'gets'))} a pension of {text}.",
                        lambda: f"{_cap(g.poss(i))} pension pays {text}.",
                    )
                )
            )
        else:
            out.append(f"{_cap(g.v(i, 'get', 'gets'))} a pension from an old employer.")
    else:
        sentence = f"{_cap(g.poss(i))} job has a pension"
        if p.multiplier_pct is not None and not c.omit(f"{at}.multiplier", 0.4):
            text, shown = c.pct(p.multiplier_pct)
            c.say(f"{at}.multiplier_pct", shown)
            sentence += f" worth {text} of final salary per year of service"
        if p.years_of_service is not None and not c.omit(f"{at}.service", 0.4):
            c.say(f"{at}.years_of_service", p.years_of_service)
            years = p.years_of_service
            sentence += (
                ", with no years of service yet"
                if not years
                else ", with one year in so far"
                if years == 1
                else f", with {c.num(years)} years in so far"
            )
        out.append(sentence + ".")
    if p.start_age is not None and c.minor(0.7, 0.4):
        c.say(f"{at}.start_age", p.start_age)
        out.append(f"It {'started' if (p.benefit_annual is not None) else 'starts'} at {p.start_age}.")
    if p.cola_pct is not None and c.minor(0.6, 0.3, f"{at}.cola_pct"):
        if p.cola_pct == 0:
            c.say(f"{at}.cola_pct", 0)
            out.append("There's no cost-of-living increase.")
        else:
            text, shown = c.pct(p.cola_pct)
            c.say(f"{at}.cola_pct", shown)
            out.append(f"It rises {text} a year.")
    if p.survivor_pct is not None and c.minor(0.7, 0.4):
        c.say(f"{at}.survivor_pct", p.survivor_pct)
        out.append(f"{_g(p.survivor_pct)}% of it would continue to a surviving spouse.")
    if p.vesting_years is not None and c.minor(0.3, 0.1):
        c.say(f"{at}.vesting_years", p.vesting_years)
        out.append(f"It vests after {c.num(p.vesting_years)} years.")
    return out


def _brokerage(c: _Ctx) -> list[str] | None:
    b = c.form.brokerage
    g = c.voice
    if b is None or c.omit("brokerage"):
        return None
    c.say("brokerage", True)
    out = []
    if b.value is not None and not c.omit("brokerage.value", 0.4):
        text, shown = c.money(b.value)
        c.say("brokerage.value", shown)
        out.append(
            c.pick(
                (
                    (f"{_cap(g.wv('have', 'has'))} a taxable brokerage account worth {text}."),
                    f"Brokerage account (taxable): {text}.",
                    f"There's {text} in a regular brokerage account.",
                )
            )
        )
        if b.cost_basis is not None and c.minor(0.6, 0.3):
            text, shown = c.money(b.cost_basis)
            c.say("brokerage.cost_basis", shown)
            out.append(
                f"About {text} of that is money {g.we} put in; the rest is gains.".replace("About about", "About")
                .replace("About around", "About")
                .replace("About roughly", "About")
                .replace("About approximately", "About")
            )
    else:
        out.append(f"{_cap(g.wv('have', 'has'))} a taxable brokerage account too.")
    if b.dividend_yield_pct is not None and c.minor(0.4, 0.1, "brokerage.dividend_yield_pct"):
        if b.dividend_yield_pct == 0:
            c.say("brokerage.dividend_yield_pct", 0)
            out.append(c.pick(("It pays no dividends.", "The holdings pay no dividends.")))
        else:
            text, shown = c.pct(b.dividend_yield_pct)
            c.say("brokerage.dividend_yield_pct", shown)
            out.append(f"It yields {text} in dividends.")
    return out


def _bonds(c: _Ctx) -> list[str] | None:
    bonds = c.form.bonds
    if not bonds:
        return None
    out = []
    for b in bonds:
        key = b.instrument
        if c.omit(f"bonds[{key}]"):
            continue
        at = f"bonds[{key}]"
        c.say(f"{at}.instrument", key)
        face = rate = ""
        if b.face is not None and not c.omit(f"{at}.face", 0.4):
            face, shown = c.money(b.face)
            c.say(f"{at}.face", shown)
        if b.rate_pct is not None and not c.omit(f"{at}.rate", 0.4):
            rate, shown = c.pct(b.rate_pct)
            c.say(f"{at}.rate_pct", shown)
        if key == "cd":
            sentence = f"a CD{' of ' + face if face else ''}{' at ' + rate if rate else ''}"
            if b.maturity is not None and not c.omit(f"{at}.maturity", 0.4):
                c.say(f"{at}.maturity", b.maturity)
                sentence += f" that matures in {c.month_year(b.maturity)}"
            if b.penalty_months is not None and c.minor(0.4, 0.1):
                c.say(f"{at}.penalty_months", b.penalty_months)
                sentence += f" ({c.num(b.penalty_months)} months' interest to cash it early)"
        elif key == "treasury":
            sentence = f"{face + ' in ' if face else ''}Treasuries{' paying ' + rate if rate else ''}"
            if b.maturity is not None and not c.omit(f"{at}.maturity", 0.4):
                c.say(f"{at}.maturity", b.maturity)
                sentence += f", maturing {c.month_year(b.maturity)}"
        elif key == "i_bond":
            sentence = f"{face + ' in ' if face else ''}I bonds{' with a fixed rate of ' + rate if rate else ''}"
            if b.purchased is not None and c.minor(0.6, 0.3):
                c.say(f"{at}.purchased", b.purchased)
                sentence += f", bought in {c.month_year(b.purchased)}"
        else:
            sentence = f"{face + ' in ' if face else ''}a bond fund{' yielding ' + rate if rate else ''}"
            if b.cost_basis is not None and c.minor(0.4, 0.1):
                text, shown = c.money(b.cost_basis)
                c.say(f"{at}.cost_basis", shown)
                sentence += f" (cost basis {text})"
        out.append(
            c.pick(("There's also ", "Plus ", "We also hold " if c.couple and c.first_person else "Also: "))
            + sentence
            + "."
        )
    return out or None


def _allocation(c: _Ctx) -> list[str] | None:
    a = c.form.allocation
    if a is None or a.equity_pct is None or c.omit("allocation"):
        return None
    g = c.voice
    c.say("allocation.equity_pct", a.equity_pct)
    if a.equity_pct == 100:
        return [
            c.pick(
                (
                    (f"Everything {g.we} invest{'s' if not (g.couple or g.first) else ''} is in stocks."),
                    "The investments are 100% stocks.",
                    "All the investments are in stock index funds.",
                )
            )
        ]
    c.say("allocation.bond_pct", a.bond_pct)
    if a.cash_pct:
        c.say("allocation.cash_pct", a.cash_pct)
        return [
            f"The investment mix is {_g(a.equity_pct)}% stocks, {_g(a.bond_pct)}% bonds and {_g(a.cash_pct)}% cash."
        ]
    if a.cash_pct == 0 and c.minor(0.2, 0.0):
        c.say("allocation.cash_pct", 0)
    return [
        c.pick(
            (
                f"The investments are about {_g(a.equity_pct)}% stocks and {_g(a.bond_pct)}% bonds.",
                f"Allocation is {_g(a.equity_pct)}/{_g(a.bond_pct)} stocks/bonds.",
                f"{_cap(g.we)} keep {_g(a.equity_pct)}% in stocks and {_g(a.bond_pct)}% in bonds.",
            )
        )
    ]


def _loan_parts(c: _Ctx, at: str, loan: Any, months_field: str) -> dict[str, str]:
    """A loan's stated parts: by its original terms (``amount``, ``term``, ``date``) or by what is left
    (``balance``, ``left``), with ``rate``; each part is recorded as it is written, an empty string when left
    out."""
    parts = {"terms": "", "amount": "", "term": "", "date": "", "balance": "", "left": "", "rate": ""}
    if loan.rate_pct is not None and not c.omit(f"{at}.rate", 0.4):
        parts["rate"], shown = c.pct(loan.rate_pct)
        c.say(f"{at}.rate_pct", shown)
    if loan.original_amount is not None and c.rng.random() < 0.45:
        parts["terms"] = "yes"
        parts["amount"], shown = c.money(loan.original_amount)
        c.say(f"{at}.original_amount", shown)
        term = getattr(loan, months_field)
        if not (at.startswith("debts") and c.omit(f"{at}.{months_field}", 0.4)):
            c.say(f"{at}.{months_field}", term)
            parts["term"] = f"{c.num(term)}-{'month' if months_field == 'term_months' else 'year'}"
        if loan.origination is not None and not c.omit(f"{at}.origination", 0.4):
            c.say(f"{at}.origination", loan.origination)
            parts["date"] = c.month_year(loan.origination)
        return parts
    if loan.balance is not None and not c.omit(f"{at}.balance", 0.4):
        parts["balance"], shown = c.money(loan.balance)
        c.say(f"{at}.balance", shown)
    if loan.months_left is not None and not c.omit(f"{at}.months_left", 0.4):
        if loan.months_left >= 12 and (loan.months_left % 12 == 0 or c.rng.random() < 0.5):
            years = round(loan.months_left / 12)
            c.say(f"{at}.months_left", years * 12)
            parts["left"] = (
                c.pick((f"{c.num(years)} years to go", f"{c.num(years)} years left", f"{years} more years of payments"))
                if years != 1
                else "one year to go"
            )
        else:
            c.say(f"{at}.months_left", loan.months_left)
            parts["left"] = c.pick((f"{loan.months_left} payments left", f"{loan.months_left} monthly payments to go"))
    return parts


def _loan_sentence(c: _Ctx, what: str, parts: dict[str, str], *, owner: str) -> str:
    """One sentence about a loan from its parts (``owner`` the subject with its verb: "We have")."""
    rate = f" at {parts['rate']}" if parts["rate"] else ""
    if parts["terms"] and not parts["term"]:
        since = f" from {parts['date']}" if parts["date"] else ""
        return f"{owner} a {what} of {parts['amount']}{since}{rate}."
    if parts["terms"]:
        date = f" in {parts['date']}" if parts["date"] else ""
        return c.pick(
            (
                (
                    f"{owner} a {parts['term']} {what} of {parts['amount']}{' from ' + parts['date'] if parts['date'] else ''}"
                    f"{rate}."
                ),
                f"The {what} was {parts['amount']} over {parts['term'].replace('-', ' ')}s{rate}, taken out{date}."
                if date
                else f"The {what} was {parts['amount']} over {parts['term'].replace('-', ' ')}s{rate}.",
            )
        )
    left = f", {parts['left']}" if parts["left"] else ""
    if parts["balance"]:
        return c.pick(
            (
                (f"There's {parts['balance']} left on the {what}{rate}{left}."),
                (f"{owner} {parts['balance']} still owed on the {what}{rate}{left}."),
                (f"The {what} balance is {parts['balance']}{rate}{left}."),
                (
                    f"At {parts['rate']}, the {what} is down to {parts['balance']}{left}."
                    if parts["rate"]
                    else f"The {what} is down to {parts['balance']}{left}."
                ),
            )
        )
    if rate or left:
        return f"{owner} a {what}{rate}{left}."
    return f"{owner} a {what}."


def _housing(c: _Ctx) -> list[str] | None:
    h = c.form.housing
    g = c.voice
    if h is None or c.omit("housing", 0.5):
        return None
    c.say("housing.kind", h.kind)
    if h.kind == "rent":
        if h.rent_monthly is not None and not c.omit("housing.rent", 0.4):
            text, back = c.per(h.rent_monthly, "month", weights=(0.8, 0.2))
            c.say("housing.rent_monthly", back)
            return [
                c.pick(
                    (
                        (f"{_cap(g.wv('rent', 'rents'))} an apartment for {text}."),
                        f"Rent is {text}.",
                        (f"{_cap(g.wv('pay', 'pays'))} {text} in rent."),
                        f"{_cap(text)} goes to rent.",
                        f"{_cap(g.we_are)} renting, at {text}.",
                    )
                )
            ]
        return [(f"{_cap(g.wv('rent', 'rents'))}.")]
    out = []
    if h.home_value is not None and not c.omit("housing.value", 0.4):
        text, shown = c.money(h.home_value)
        c.say("housing.home_value", shown)
        text = c.corrected(text, shown)
        sentence = c.pick(
            (
                (f"{_cap(g.wv('own', 'owns'))} {g.our} home, worth about {text}"),
                f"{_cap(g.our)} house is worth {text}",
                f"Home (owned): {text}",
                f"{_cap(g.our)} place would sell for around {text}",
                (f"{_cap(g.wv('own', 'owns'))} a house that's worth {text} today"),
            )
        )
        for doubled in (
            "about about",
            "about around",
            "about roughly",
            "about approximately",
            "around about",
            "around around",
            "around roughly",
            "around approximately",
        ):
            sentence = sentence.replace(doubled, doubled.split(" ")[0])
    else:
        sentence = f"{_cap(g.wv('own', 'owns'))} {g.our} home"
    if h.purchase_price is not None and h.purchase_price != h.home_value and c.minor(0.6, 0.25):
        text, shown = c.money(h.purchase_price)
        c.say("housing.purchase_price", shown)
        sentence += f" (bought for {text})"
    out.append(sentence + ".")
    if h.has_mortgage is False:
        if not c.omit("mortgage"):
            c.say("housing.has_mortgage", False)
            out.append(c.pick(("It's paid off.", "There's no mortgage.", "The mortgage is paid off.")))
    elif h.mortgage is not None and not c.omit("mortgage"):
        c.say("housing.has_mortgage", True)
        parts = _loan_parts(c, "housing.mortgage", h.mortgage, "term_years")
        owner = c.pick(((f"{_cap(g.wv('have', 'has'))}"), "There's"))
        if parts["terms"] and c.rng.random() < 0.5:
            owner = f"{_cap(g.we)} took out"
        out.append(_loan_sentence(c, "mortgage", parts, owner=owner))
        if h.down_payment is not None and c.minor(0.4, 0.1):
            text, shown = c.money(h.down_payment)
            c.say("housing.down_payment", shown)
            out.append(f"{_cap(g.we)} put {text} down when buying.")
    out += _home_costs(c, "housing", h)
    return out


def _home_costs(c: _Ctx, at: str, h: Any) -> list[str]:
    bits = []
    if h.property_tax_pct is not None and c.minor(0.55, 0.2, f"{at}.property_tax_pct"):
        text, shown = c.pct(h.property_tax_pct)
        c.say(f"{at}.property_tax_pct", shown)
        bits.append(f"property tax of {text} of the value")
    if h.insurance_pct is not None and c.minor(0.45, 0.15):
        text, shown = c.pct(h.insurance_pct)
        c.say(f"{at}.insurance_pct", shown)
        bits.append(f"insurance at {text} of the value")
    if h.maintenance_annual is not None and c.minor(0.5, 0.15):
        text, back = c.per(h.maintenance_annual, "year", weights=(0.3, 0.7))
        c.say(f"{at}.maintenance_annual", back)
        bits.append(f"{text} for upkeep")
    if h.hoa_monthly is not None and c.minor(0.8, 0.5, f"{at}.hoa_monthly"):
        if h.hoa_monthly == 0:
            c.say(f"{at}.hoa_monthly", 0)
            bits.append("no HOA dues")
        else:
            text, back = c.per(h.hoa_monthly, "month", weights=(0.8, 0.2))
            c.say(f"{at}.hoa_monthly", back)
            bits.append(f"{text} in HOA dues")
    if not bits:
        return []
    return [_cap(" and ".join([", ".join(bits[:-1]), bits[-1]] if len(bits) > 1 else bits)) + "."]


def _debts(c: _Ctx) -> list[str] | None:
    debts = c.form.debts
    g = c.voice
    if debts is None:
        return None
    if not debts:
        if c.minor(0.6, 0.3, "debts"):
            c.say("debts.count", 0)
            return [
                c.pick(
                    (
                        (f"{_cap(g.wv('have', 'has'))} no other debt."),
                        "No car loans, student loans or card debt.",
                        "No other debts.",
                    )
                )
            ]
        return None
    out = []
    for d in debts:
        at = f"debts[{d.kind}]"
        if c.omit(at):
            continue
        c.say(f"{at}.kind", d.kind)
        if d.kind == "credit_card":
            sentence = "There's a credit card"
            if d.balance is not None and not c.omit(f"{at}.balance", 0.4):
                text, shown = c.money(d.balance)
                c.say(f"{at}.balance", shown)
                sentence = c.pick(
                    (f"There's {text} on a credit card", (f"{_cap(g.wv('carry', 'carries'))} {text} on a credit card"))
                )
            if d.rate_pct is not None and not c.omit(f"{at}.rate", 0.4):
                text, shown = c.pct(d.rate_pct)
                c.say(f"{at}.rate_pct", shown)
                sentence += f" at {text}"
            if d.credit_limit is not None and c.minor(0.5, 0.2):
                text, shown = c.money(d.credit_limit)
                c.say(f"{at}.credit_limit", shown)
                sentence += f" (the limit is {text})"
            if d.payment_monthly is not None and c.minor(0.8, 0.5, f"{at}.payment_monthly"):
                text, shown = c.money(d.payment_monthly)
                c.say(f"{at}.payment_monthly", shown)
                sentence += f", paying {text} a month"
            out.append(sentence + ".")
            continue
        what = "student loan" if d.kind == "student_loan" else c.pick(("car loan", "car loan", "auto loan"))
        parts = _loan_parts(c, at, d, "term_years" if d.kind == "student_loan" else "term_months")
        sentence = _loan_sentence(c, what, parts, owner=_cap(g.wv("have", "has")))
        if d.loan_type is not None and c.minor(0.5, 0.2):
            c.say(f"{at}.loan_type", d.loan_type)
            kind = {"plus": "a Parent PLUS loan"}.get(d.loan_type, d.loan_type.replace("_", " "))
            sentence = sentence[:-1] + f" ({kind})."
        out.append(sentence)
    return out or None


def _children(c: _Ctx) -> list[str] | None:
    kids = c.form.children
    g = c.voice
    if kids is None:
        return None
    if not kids:
        if c.minor(0.7, 0.4, "children"):
            c.say("children.count", 0)
            return [
                c.pick(
                    (
                        (f"{_cap(g.wv('have', 'has'))} no kids."),
                        "No children.",
                        (f"{_cap(g.wv('do', 'does'))}n't have children."),
                    )
                )
            ]
        return None
    born = [k for k in kids if k.age is not None]
    planned = [k for k in kids if k.due_year is not None]
    born_said = bool(born) and not c.omit("children", 0.5)
    planned_said = [k for n, k in enumerate(planned) if not c.omit(f"children[planned {n}]")]
    said = (born if born_said else []) + planned_said
    if not said:
        return None
    index = {id(k): n for n, k in enumerate(said)}  # positions in the stated list (born oldest first, then planned)
    c.say("children.count", len(said))
    out = []
    if born_said:
        ages = []
        for k in born:
            n = index[id(k)]
            if c.omit(f"children[{n}].age", 0.4):
                ages.append(None)
            else:
                c.say(f"children[{n}].age", k.age)
                ages.append(k.age)
        count = len(born)
        word = "kid" if c.rng.random() < 0.5 else "child"
        known = [a for a in ages if a is not None]
        if len(known) == count:
            listing = _join([c.num(a) for a in ages])
            if count == 1:
                text = c.pick(
                    (
                        (f"{_cap(g.wv('have', 'has'))} one {word}, age {listing}."),
                        (f"{_cap(g.wv('have', 'has'))} a {listing}-year-old."),
                    )
                )
            else:
                text = c.pick(
                    (
                        (f"{_cap(g.wv('have', 'has'))} {c.num(count)} kids, ages {listing}."),
                        f"Kids: {count}, aged {listing}.",
                    )
                )
        else:
            text = f"{_cap(g.wv('have', 'has'))} {c.num(count)} {'kids' if count > 1 else word}"
            if known:
                text += f" (one of them is {known[0]})"
            text += "."
        out.append(text)
        for pos, k in enumerate(born):
            n = index[id(k)]
            bits = _child_costs(c, n, k)
            if bits:
                out.append(f"{_cap(_child_ref(c, n, k, pos, count))} " + _join(bits) + ".")
    for k in planned_said:
        n = index[id(k)]
        c.say(f"children[{n}].due_year", k.due_year)
        sentence = c.pick(
            (
                f"{_cap(g.we_are)} expecting a baby {c.when(k.due_year)}",
                (f"{_cap(g.wv('plan', 'plans'))} to have a child {c.when(k.due_year)}"),
            )
        )
        if k.annual_cost is not None and c.minor(0.6, 0.3, f"children[{n}].annual_cost"):
            text, back = c.per(k.annual_cost, "year", weights=(0.4, 0.6))
            c.say(f"children[{n}].annual_cost", back)
            sentence += f", and budget {text} for the baby"
        if k.college_annual == 0 and c.minor(0.5, 0.2, f"children[{n}].college_annual"):
            c.say(f"children[{n}].college_annual", 0)
            sentence += ", with no college costs planned"
        elif (
            k.college_annual is not None and k.college_annual > 0 and c.minor(0.5, 0.2, f"children[{n}].college_annual")
        ):
            text, shown = c.money(k.college_annual)
            c.say(f"children[{n}].college_annual", shown)
            sentence += f", with {text} a year for college eventually"
        if k.care_annual is not None and c.minor(0.5, 0.2):
            text, back = c.per(k.care_annual, "year", weights=(0.6, 0.4))
            c.say(f"children[{n}].care_annual", back)
            sentence += f" and {text} of child care"
        out.append(sentence + ".")
    return out


def _child_costs(c: _Ctx, n: int, k: Any) -> list[str]:
    bits = []
    if k.annual_cost is not None and c.minor(0.75, 0.4, f"children[{n}].annual_cost"):
        text, back = c.per(k.annual_cost, "year", weights=(0.4, 0.6))
        c.say(f"children[{n}].annual_cost", back)
        bits.append(f"costs {text} beyond regular spending")
    if k.care_annual is not None and c.minor(0.8, 0.4):
        text, back = c.per(k.care_annual, "year", weights=(0.6, 0.4))
        c.say(f"children[{n}].care_annual", back)
        bits.append(f"needs {text} of after-school care")
    if k.college_annual is not None and c.minor(0.8, 0.5, f"children[{n}].college_annual"):
        if k.college_annual == 0:
            c.say(f"children[{n}].college_annual", 0)
            bits.append("has no college costs planned")
        else:
            text, shown = c.money(k.college_annual)
            c.say(f"children[{n}].college_annual", shown)
            bits.append(f"will need {text} a year for college")
    if k.plan_529_balance is not None and c.minor(0.8, 0.5):
        text, shown = c.money(k.plan_529_balance)
        c.say(f"children[{n}].plan_529_balance", shown)
        bit = f"has a 529 plan with {text}"
        if k.plan_529_contribution_annual is not None and c.minor(0.85, 0.5):
            ctext, back = c.per(k.plan_529_contribution_annual, "year")
            c.say(f"children[{n}].plan_529_contribution_annual", back)
            bit += f" that gets {ctext}"
        bits.append(bit)
    if k.birth_month is not None and c.minor(0.15, 0.0):
        c.say(f"children[{n}].birth_month", k.birth_month)
        bits.append(f"has a birthday in {MONTHS[k.birth_month - 1]}")
    return bits


def _child_ref(c: _Ctx, n: int, k: Any, position: int, count: int) -> str:
    if count == 1:
        return c.pick(("the child", f"{c.voice.our} kid"))
    if f"children[{n}].age" in c.stated and k.age not in [o.age for o in c.form.children if o is not k]:
        return f"the {k.age}-year-old"
    return "the oldest" if position == 0 else "the youngest" if position == count - 1 else f"child {position + 1}"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _spending(c: _Ctx) -> list[str] | None:
    s = c.form.spending
    g = c.voice
    if s is None:
        return None
    out = []
    if s.living_annual is not None and not c.omit("spending"):
        text, back = c.per(s.living_annual, "year")
        c.say("spending.living_annual", back)
        text = c.corrected(text, back) if "month" not in text else text
        out.append(
            c.pick(
                (
                    (
                        f"{_cap(g.wv('spend', 'spends'))} {text} on everyday living, not counting housing, debts "
                        "or the kids."
                    ),
                    f"Day-to-day spending (excluding housing, loans and kids) is {text}.",
                    f"Living expenses run {text}, apart from the house and any loans.",
                    (
                        f"{_cap(g.wv('go', 'goes'))} through {text} on day-to-day stuff (groceries, utilities, "
                        "fun), not counting the housing, loan payments or the kids."
                    ),
                    f"Everyday spending outside housing, debt payments and the kids comes to {text}.",
                )
            )
        )
    if s.retirement_ratio_pct == 100 and not c.omit("retirement_ratio"):
        c.say("spending.retirement_ratio_pct", 100)
        out.append("Spending should stay about the same in retirement.")
    elif s.retirement_ratio_pct is not None and not c.omit("retirement_ratio"):
        shown = round(s.retirement_ratio_pct)
        c.say("spending.retirement_ratio_pct", shown)
        out.append(
            c.pick(
                (
                    (f"In retirement {g.wv('expect', 'expects')} to spend about {shown}% of that."),
                    f"Once retired, spending should drop to roughly {shown}% of today's.",
                    (f"Retired, {g.wv('would', 'would')} need maybe {100 - shown}% less."),
                    f"The retirement budget would be about {shown}% of the current one.",
                )
            )
        )
    if s.survivor_keeps_pct is not None and c.couple and c.minor(0.6, 0.3):
        shown = round(s.survivor_keeps_pct)
        c.say("spending.survivor_keeps_pct", shown)
        out.append(
            c.pick(
                (
                    (
                        f"If one of {'us' if g.first else 'them'} died, the other would need about {shown}% of "
                        f"what {g.we} spend now."
                    ),
                    f"A surviving spouse would spend about {shown}% of the couple's budget.",
                )
            )
        )
    if s.later_steps == [] and c.minor(0.8, 0.5, "spending.later_steps"):
        c.say("spending.later_steps.count", 0)
        out.append(c.pick(("Spending should stay level from here on.", "No later cutbacks in spending are expected.")))
    elif s.later_steps and c.minor(0.8, 0.5, "spending.later_steps"):
        bits = []
        for n, step in enumerate(s.later_steps):
            c.say(f"spending.later_steps[{n}].age", step.age)
            c.say(f"spending.later_steps[{n}].pct", step.pct)
            bits.append(f"{_g(100 - step.pct)}% less from {step.age}")
        out.append(f"Spending should ease off later: {_join(bits)}.")
    return out or None


def _insurance(c: _Ctx, i: int) -> list[str] | None:
    a = c.form.adults[i]
    g = c.voice
    out = []
    life = a.life_insurance
    if life is not None and not c.omit(f"adults[{i}].life_insurance"):
        at = f"adults[{i}].life_insurance"
        c.say(f"{at}.policy", life.policy)
        sentence = f"{_cap(g.v(i, 'have', 'has'))} a {'term' if life.policy == 'term' else 'whole'} life policy"
        if life.policy == "term" and life.term_years is not None and c.minor(0.8, 0.5):
            c.say(f"{at}.term_years", life.term_years)
            sentence = f"{_cap(g.v(i, 'have', 'has'))} a {c.num(life.term_years)}-year term life policy"
        if life.death_benefit is not None and not c.omit(f"{at}.benefit", 0.4):
            text, shown = c.money(life.death_benefit)
            c.say(f"{at}.death_benefit", shown)
            sentence += f" for {text}"
        if life.premium_monthly is not None and not c.omit(f"{at}.premium", 0.4):
            text, back = c.per(life.premium_monthly, "month", weights=(0.7, 0.3))
            c.say(f"{at}.premium_monthly", back)
            sentence += f", costing {text}"
        if life.issue_year is not None and c.minor(0.6, 0.3):
            c.say(f"{at}.issue_year", life.issue_year)
            sentence += f", taken out in {life.issue_year}"
        out.append(sentence + ".")
        if life.policy == "whole" and life.cash_value is not None and c.minor(0.7, 0.3):
            text, shown = c.money(life.cash_value)
            c.say(f"{at}.cash_value", shown)
            extra = f"Its cash value is {text}"
            if life.cash_value_growth_pct is not None and c.minor(0.4, 0.1):
                p, ps = c.pct(life.cash_value_growth_pct)
                c.say(f"{at}.cash_value_growth_pct", ps)
                extra += f", growing {p} a year"
            if life.loan_interest_pct is not None and c.minor(0.3, 0.1):
                p, ps = c.pct(life.loan_interest_pct)
                c.say(f"{at}.loan_interest_pct", ps)
                extra += f", with policy loans at {p}"
            out.append(extra + ".")
    d = a.disability_insurance
    if d is not None and not c.omit(f"adults[{i}].disability"):
        at = f"adults[{i}].disability_insurance"
        c.say(at, True)
        sentence = f"{_cap(g.v(i, 'have', 'has'))} long-term disability insurance"
        if d.premium_annual is not None and not c.omit(f"{at}.premium", 0.4):
            text, back = c.per(d.premium_annual, "year", weights=(0.4, 0.6))
            c.say(f"{at}.premium_annual", back)
            sentence += f" for {text}"
        if d.benefit_pct is not None and c.minor(0.8, 0.4):
            c.say(f"{at}.benefit_pct", d.benefit_pct)
            sentence += f", replacing {_g(d.benefit_pct)}% of pay"
        if d.benefit_max_monthly is not None and c.minor(0.6, 0.2):
            text, shown = c.money(d.benefit_max_monthly)
            c.say(f"{at}.benefit_max_monthly", shown)
            sentence += f" up to {text} a month"
        if d.elimination_months is not None and c.minor(0.5, 0.2):
            c.say(f"{at}.elimination_months", d.elimination_months)
            sentence += f" after a {c.num(d.elimination_months)}-month wait"
        if d.coverage_end_age is not None and c.minor(0.3, 0.1):
            c.say(f"{at}.coverage_end_age", d.coverage_end_age)
            sentence += f", until {d.coverage_end_age}"
        out.append(sentence + ".")
    ltc = a.ltc_insurance
    if ltc is not None and not c.omit(f"adults[{i}].ltc"):
        at = f"adults[{i}].ltc_insurance"
        c.say(at, True)
        sentence = f"{_cap(g.v(i, 'have', 'has'))} long-term-care insurance"
        if ltc.premium_annual is not None and not c.omit(f"{at}.premium", 0.4):
            text, back = c.per(ltc.premium_annual, "year", weights=(0.3, 0.7))
            c.say(f"{at}.premium_annual", back)
            sentence += f" at {text}"
        if ltc.benefit_annual is not None and not c.omit(f"{at}.benefit", 0.4):
            text, shown = c.money(ltc.benefit_annual)
            c.say(f"{at}.benefit_annual", shown)
            sentence += f" that pays {text} a year of care"
        if ltc.elimination_months is not None and c.minor(0.5, 0.2):
            c.say(f"{at}.elimination_months", ltc.elimination_months)
            sentence += f" after {c.num(ltc.elimination_months)} months"
        if ltc.benefit_growth_pct is not None and c.minor(0.5, 0.2, f"{at}.benefit_growth_pct"):
            c.say(f"{at}.benefit_growth_pct", ltc.benefit_growth_pct)
            sentence += (
                ", with no inflation rider"
                if ltc.benefit_growth_pct == 0
                else f", growing {_g(ltc.benefit_growth_pct)}% a year"
            )
        out.append(sentence + ".")
    m = a.marketplace_plan
    if m is not None and not c.omit(f"adults[{i}].marketplace"):
        at = f"adults[{i}].marketplace_plan"
        c.say(at, True)
        if m.covered_now:
            c.say(f"{at}.covered_now", True)
            sentence = c.pick(
                (
                    lambda: f"{_cap(g.v(i, 'buy', 'buys'))} health insurance on the marketplace",
                    lambda: f"{_cap(g.be(i))} on an ACA marketplace plan now",
                )
            )
        else:
            if m.start_age is not None:
                c.say(f"{at}.start_age", m.start_age)
            sentence = f"From {m.start_age}, {g.subj(i)} will need marketplace coverage until Medicare"
        if m.premium_annual is not None and not c.omit(f"{at}.premium", 0.4):
            text, back = c.per(m.premium_annual, "year", weights=(0.4, 0.6))
            c.say(f"{at}.premium_annual", back)
            sentence += (
                f", about {text} before the subsidy".replace("about about", "about")
                .replace("about around", "about")
                .replace("about roughly", "about")
                .replace("about approximately", "about")
            )
        if m.deductible is not None and c.minor(0.6, 0.2):
            text, shown = c.money(m.deductible)
            c.say(f"{at}.deductible", shown)
            text = text.replace(" thousand dollars", " thousand").replace(" dollars", "")
            sentence += f" and a deductible of {text}"
        if m.oop_max_annual is not None and c.minor(0.4, 0.1):
            text, shown = c.money(m.oop_max_annual)
            c.say(f"{at}.oop_max_annual", shown)
            sentence += f" and {text} out-of-pocket max"
        if m.benchmark_monthly is not None and c.minor(0.35, 0.1):
            text, shown = c.money(m.benchmark_monthly)
            c.say(f"{at}.benchmark_monthly", shown)
            sentence += f"; the benchmark silver plan is {text} a month"
        out.append(sentence + ".")
    return out or None


def _job_plans(c: _Ctx, i: int) -> list[str] | None:
    a = c.form.adults[i]
    g = c.voice
    out = []
    if a.pay_change is not None and not c.omit(f"adults[{i}].pay_change"):
        at = f"adults[{i}].pay_change"
        c.say(at, True)
        sentence = f"{_cap(g.poss(i))} pay should change"
        if a.pay_change.pay_annual is not None and not c.omit(f"{at}.pay", 0.4):
            text, shown = c.money(a.pay_change.pay_annual)
            c.say(f"{at}.pay_annual", shown)
            sentence = f"{_cap(g.poss(i))} pay should go to {text} a year"
        if a.pay_change.year is not None:
            c.say(f"{at}.year", a.pay_change.year)
            sentence += f" {c.when(a.pay_change.year)}"
        out.append(sentence + ".")
    if a.job_end is not None and not c.omit(f"adults[{i}].job_end"):
        at = f"adults[{i}].job_end"
        e = a.job_end
        c.say(f"{at}.reason", e.reason)
        when = ""
        if e.year is not None and e.month is not None and not c.omit(f"{at}.date", 0.4):
            c.say(f"{at}.year", e.year)
            c.say(f"{at}.month", e.month)
            when = f" in {c.month_year(f'{e.year}-{e.month:02d}')}"
        if e.reason == "laid_off":
            sentence = c.pick(
                (
                    lambda: f"{_cap(g.subj(i))} expect{'s' if not (g.first and i == 0) else ''} to be laid off{when}",
                    lambda: f"There's a layoff coming for {'me' if g.first and i == 0 else g.subj(i)}{when}",
                )
            )
        elif e.reason == "closes_business":
            sentence = f"{_cap(g.v(i, 'plan', 'plans'))} to close the business{when} and take a salaried job"
        else:
            sentence = f"{_cap(g.v(i, 'plan', 'plans'))} to leave {'my' if g.first and i == 0 else 'the'} job{when}"
        if e.severance is not None and c.minor(0.8, 0.5, f"{at}.severance"):
            if e.severance == 0:
                c.say(f"{at}.severance", 0)
                sentence += ", with no severance"
            else:
                text, shown = c.money(e.severance)
                c.say(f"{at}.severance", shown)
                sentence += f", with {text} in severance"
        out.append(sentence + ".")
        n = a.next_job
        if n is not None and not c.omit(f"adults[{i}].next_job"):
            nat = f"adults[{i}].next_job"
            c.say(nat, True)
            sentence = "The next job"
            if n.year is not None and n.month is not None and not c.omit(f"{nat}.date", 0.4):
                c.say(f"{nat}.year", n.year)
                c.say(f"{nat}.month", n.month)
                sentence += f" should start in {c.month_year(f'{n.year}-{n.month:02d}')}"
            if n.pay_annual is not None and not c.omit(f"{nat}.pay", 0.4):
                text, shown = c.money(n.pay_annual)
                c.say(f"{nat}.pay_annual", shown)
                sentence += f"{',' if 'start' in sentence else ''} paying {text} a year"
            if sentence != "The next job":
                out.append(sentence + ".")
    return out or None


def _plans(c: _Ctx) -> list[str] | None:
    p = c.form.plans
    g = c.voice
    if p is None:
        return None
    out = []
    h = p.home_purchase
    if h is not None and not c.omit("home_purchase"):
        at = "plans.home_purchase"
        c.say(at, True)
        own = c.form.housing is not None and c.form.housing.kind == "own"
        sentence = (
            f"{_cap(g.wv('plan', 'plans'))} to sell and buy another home"
            if own
            else f"{_cap(g.wv('plan', 'plans'))} to buy a home"
        )
        if h.year is not None and not c.omit(f"{at}.year", 0.4):
            c.say(f"{at}.year", h.year)
            sentence += f" {c.when(h.year)}"
        if h.price is not None and not c.omit(f"{at}.price", 0.4):
            text, shown = c.money(h.price)
            c.say(f"{at}.price", shown)
            sentence += f" for {text}"
        if h.down_payment is not None and c.minor(0.85, 0.5):
            text, shown = c.money(h.down_payment)
            c.say(f"{at}.down_payment", shown)
            sentence += f", putting {text} down"
        if h.rate_pct is not None and not c.omit(f"{at}.rate", 0.4):
            text, shown = c.pct(h.rate_pct)
            c.say(f"{at}.rate_pct", shown)
            sentence += f", with a mortgage rate of {text}"
            if h.term_years is not None and c.minor(0.6, 0.3):
                c.say(f"{at}.term_years", h.term_years)
                sentence += f" over {c.num(h.term_years)} years"
        out.append(sentence + ".")
        costs = _home_costs(c, at, h)
        if costs:
            out.append("For the new place: " + costs[0][0].lower() + costs[0][1:])
    e = p.one_time_expense
    if e is not None and not c.omit("one_time_expense"):
        at = "plans.one_time_expense"
        c.say(at, True)
        text = ""
        if e.amount is not None and not c.omit(f"{at}.amount", 0.4):
            text, shown = c.money(e.amount)
            c.say(f"{at}.amount", shown)
        when = ""
        if e.year is not None and not c.omit(f"{at}.year", 0.4):
            c.say(f"{at}.year", e.year)
            when = f" {c.when(e.year)}"
        out.append(
            c.pick(
                (
                    (f"There's a one-time expense of {text or 'some size'} coming up{when}."),
                    (f"{_cap(g.wv('expect', 'expects'))} a big one-off cost{' of ' + text if text else ''}{when}."),
                )
            )
        )
    e = p.recurring_expense
    if e is not None and not c.omit("recurring_expense"):
        at = "plans.recurring_expense"
        c.say(at, True)
        sentence = f"{_cap(g.wv('expect', 'expects'))} extra costs"
        if e.amount_annual is not None and not c.omit(f"{at}.amount", 0.4):
            text, back = c.per(e.amount_annual, "year", weights=(0.3, 0.7))
            c.say(f"{at}.amount_annual", back)
            sentence += f" of {text}"
        if e.first_year is not None and e.last_year is not None and not c.omit(f"{at}.years", 0.4):
            c.say(f"{at}.first_year", e.first_year)
            c.say(f"{at}.last_year", e.last_year)
            sentence += f" from {e.first_year} through {e.last_year}"
        out.append(sentence + ".")
    return out or None


def _economy(c: _Ctx) -> list[str] | None:
    e = c.form.economy
    if e is None or c.omit("economy"):
        return None
    labels = {
        "inflation_pct": "inflation",
        "wage_growth_pct": "wage growth",
        "equity_return_pct": "stock returns",
        "bond_return_pct": "bond returns",
        "cash_yield_pct": "cash yields",
        "home_appreciation_pct": "home prices rising",
    }
    bits = []
    for f in dataclasses.fields(e):
        value = getattr(e, f.name)
        if value is not None:
            c.say(f"economy.{f.name}", value)
            bits.append(f"{labels[f.name]} of {_g(value)}%")
    if not bits:
        return None
    g = c.voice
    return [
        c.pick(
            (
                (f"For planning, {g.wv('want', 'wants')} to assume {_join(bits)} a year."),
                f"Please assume {_join(bits)} a year.",
            )
        )
    ]


def _irrelevant(c: _Ctx) -> list[list[str]]:
    count = c.rng.choice((0, 1, 1, 2, 3)) if c.long else c.rng.choice((0, 0, 1))
    pool = IRRELEVANT if c.first_person else IRRELEVANT_THIRD
    return [[line] for line in c.rng.sample(pool, count)]


# --------------------------------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------------------------------


def _blocks(c: _Ctx) -> tuple[list[str], list[list[str]]]:
    f = c.form
    adults = f.adults or []
    intro = _intro(c)
    renderers: list[Callable[[], list[str] | None]] = [lambda: _state(c), lambda: _birth_months(c)]
    for i in range(len(adults)):
        renderers += [
            (lambda i=i: _work(c, i)),
            (lambda i=i: _payroll(c, i)),
            (lambda i=i: _retirement(c, i)),
            (lambda i=i: _social_security(c, i)),
            (lambda i=i: _k401(c, i)),
            (lambda i=i: _ira(c, i)),
            (lambda i=i: _roth(c, i)),
            (lambda i=i: _hsa(c, i)),
            (lambda i=i: _pension(c, i)),
            (lambda i=i: _insurance(c, i)),
            (lambda i=i: _job_plans(c, i)),
        ]
    renderers += [
        lambda: _cash(c),
        lambda: _brokerage(c),
        lambda: _bonds(c),
        lambda: _allocation(c),
        lambda: _housing(c),
        lambda: _debts(c),
        lambda: _children(c),
        lambda: _spending(c),
        lambda: _plans(c),
        lambda: _economy(c),
    ]
    blocks = []
    for render in renderers:
        c.voice.begin()
        block = render()
        if block:
            blocks.append(block)
    blocks += _irrelevant(c)
    return intro, blocks


#: Words that keep their capital when a sentence is joined onto the one before it.
_KEEP_CAPITAL = ("I", "I'm", "I've", "I'd", "Adult", "Social", "HSA", "IRA", "Roth", "ACA", "Medicare")


def _fuse(c: _Ctx, blocks: list[list[str]]) -> list[list[str]]:
    """Join some neighbouring one-sentence facts into one sentence ("We live in Texas, and my 401(k) has ...")."""
    rate = 0.3 if c.long else 0.15
    out: list[list[str]] = []
    for block in blocks:
        prev = out[-1] if out else None
        if (
            prev is not None
            and len(prev) == 1
            and len(block) == 1
            and prev[0].endswith(".")
            and len(prev[0]) + len(block[0]) < 220
            and c.rng.random() < rate
        ):
            second = block[0]
            if second.split(" ")[0].rstrip(",:;") not in _KEEP_CAPITAL and second[1:2].islower():
                second = second[0].lower() + second[1:]
            out[-1] = [prev[0][:-1] + c.pick((", and ", "; ", ", plus ", " - ")) + second]
        else:
            out.append(block)
    return out


def _layout(c: _Ctx, intro: list[str], blocks: list[list[str]]) -> str:
    rng = c.rng
    rng.shuffle(blocks)
    if rng.random() < 0.85:
        blocks.insert(0, intro)
    else:
        blocks.insert(rng.randrange(1, len(blocks) + 1), intro)
    if c.length != "notes":
        blocks = _fuse(c, blocks)
    if c.length == "notes":
        lines = [" ".join(block) for block in blocks]
        bullet = rng.choice(("- ", "* ", ""))
        return "\n".join(bullet + line for line in lines) + "\n"
    if c.length == "short":
        return " ".join(" ".join(block) for block in blocks) + "\n"
    paragraphs, current = [], []
    for block in blocks:
        current.append(" ".join(block))
        if len(current) >= rng.choice((2, 3, 4)):
            paragraphs.append(" ".join(current))
            current = []
    if current:
        paragraphs.append(" ".join(current))
    opener = rng.choice(
        (
            "",
            "",
            "Here's our situation. " if c.couple else "Here's my situation. ",
            "Some background for the planning: ",
        )
    )
    if not c.first_person:
        opener = rng.choice(("", "Household summary. "))
    return opener + "\n\n".join(paragraphs) + "\n"


def describe(
    form: IntakeForm,
    seed: int,
    *,
    omit_rate: float = 0.12,
    start_year: int = r.START_YEAR,
    everything: bool = False,
    phrasing: str | None = None,
    omit_weights: Mapping[str, float] | None = None,
) -> Description:
    """A plain-language description of ``form`` drawn from ``seed``, with the form it states and the required
    fields it leaves out.

    Args:
        form: The household's full form (usually ``spec_to_form`` of a generated spec).
        seed: The description's seed (:func:`description_seed` gives one per household and variant).
        omit_rate: The chance that a fact (or a part of one) is left out, in a description that leaves anything
            out; about 30% of descriptions leave nothing out whatever the rate.
        start_year: The year the description is written in ("next year" is ``start_year + 1``).
        everything: Write every fact the renderer can (minor details too); with ``omit_rate=0`` the text states
            the whole form but its statement detail, as a person would say it.
        phrasing: ``None`` (every phrasing), ``"common"`` (never a held-out one) or ``"held_out"`` (only held-out
            ones: :data:`PHRASINGS`), so a reader fitted on one set can be scored on the other.
        omit_weights: Multipliers of the chance to leave out particular facts, by their names with list positions
            dropped (``{"adults[].retirement_age": 3}``); ``None`` leaves every chance as it is.
    """
    if not form.adults:
        raise ValueError("a description needs at least one adult in the form")
    c = _Ctx(form, seed, omit_rate, start_year, everything, phrasing, omit_weights)
    intro, blocks = _blocks(c)
    text = _layout(c, intro, blocks)
    stated = {path: value for path, value in c.stated.items() if value is not None}
    expected = unflatten(stated)
    missing = [m.field for m in form_to_spec(expected, start_year=start_year).missing]
    style = {
        "voice": "first" if c.first_person else "third",
        "length": c.length,
        "numbers": c.money_style,
        "complete": c.complete,
        "facts_stated": len(flatten(expected)),
    }
    return Description(text, expected, missing, list(c.omitted), style, seed)
