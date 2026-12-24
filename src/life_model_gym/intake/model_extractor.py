# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""An intake extractor backed by a local causal language model (``transformers``), loaded strictly offline.

The model is never asked for the whole form at once. The form schema (:mod:`life_model_gym.intake.form`) is cut into
small **sections**, one per object of the form: each adult's own facts, each adult's 401(k), IRA, pension,
Social Security, each insurance policy and job change; the housing and the mortgage; each kind of debt and
fixed-income holding; the children; cash, the brokerage account, spending, the allocation, the economy and each
planned purchase. Each section is one question answered with a small JSON object whose keys are the section's
fields, an unstated fact null. The sections, their fields and the descriptions in the prompts are read from the
schema's field metadata at run time, so the prompts follow the form. Statement detail (an earnings record, tax
lots, ...) is never asked for: a description never states it.

Every section but the household's and each adult's own facts is **gated**: the model is first asked whether the
description states anything about it, and its probability of "yes" against "no" is read from the next-token
distribution (no sampling). The JSON is asked for only when that probability is above 0.5 (the model's own
answer); a stricter threshold can be applied afterwards to the same raw answers.

Decoding is greedy, with a bound on new tokens per question. The description is encoded once per household and
every question continues from that cached prefix in one batch. An answer is parsed tolerantly (the first
balanced ``{...}``, code fences, trailing commas and Python literals allowed), and an answer that does not parse
contributes nothing.

Values are then checked, in this order:

* **types** (always): a value is coerced to its field's kind (``"$85,000"`` is 85000, ``"Self-employed"`` is
  ``self_employed``, a state name is its code) or dropped; a category must be one of the schema's allowed values;
  whatever still makes :func:`~life_model_gym.intake.form.form_from_dict` refuse the form (a 401(k) for someone without
  a job, a card's field on a loan) is dropped, so the output always validates;
* **grounding** (switchable, ``grounding=True`` by default): a number is kept only if it can be traced to a
  number written in the description: digits, ``85k``, ``1.2 million``, ``85 grand``, number words, month names,
  "next year" and "in two years", and 0 only from "zero", "nothing", "none", "empty" or a written 0. Within the
  sentence a number is written in, it may also be converted: times 12 when the sentence speaks of months (or of
  years left, for months left), divided by 12 when it speaks of years, 100 less it when the sentence says
  "less" ("12% less"), and the difference of two of the sentence's numbers (a balance less its Roth part). An
  age may also be the adult's own grounded age plus or less a written number ("retire in 20 years"). A list item
  with no grounded value is dropped unless the list's length is itself a written number, and an object left
  with nothing but booleans is dropped. Categories and booleans pass when they are allowed values. Anything
  else becomes null.

The filter checks that a number is written somewhere, not that it belongs to the field: a figure moved from one
fact to another (the first adult's 401(k) balance given to the second adult) passes it.

The extractor never fills a default and never calls :func:`~life_model_gym.intake.form.form_to_spec`: its output is
the stated facts only.

Named extractors for ``python -m life_model_gym.intake_lab score --extractor
life_model_gym.intake.model_extractor:NAME`` are :data:`qwen2_5_1_5b`, :data:`qwen2_5_0_5b` and :data:`smollm2_135m`
(grounded), each with an ``_ungrounded`` twin. ``torch`` and ``transformers`` are imported only when a model is first
used.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import os
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from . import written
from .form import FormError, IntakeForm, form_from_dict, form_problems
from .names import MONTHS, STATE_NAMES

#: The models this extractor knows by short name (Hugging Face repository ids, read from the local cache only).
MODELS: dict[str, str] = {
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M-Instruct",
}

#: The most adults a form holds (one adult, or a married couple: :func:`~life_model_gym.intake.form.form_problems`).
MAX_ADULTS = 2
#: The most children asked about one at a time (prompt version 2): the generator draws at most three born
#: children and one planned.
MAX_CHILDREN = 4

#: The prompt versions :func:`sections` and :class:`ModelExtractor` know. Version 1 asks for every value in the
#: form's unit and for the children as one list. Version 2 asks for amounts, numbers of months, years and ages
#: as written ("$2,917 /month", "22 years left", "next year", "in four years") and converts them in code
#: (:mod:`life_model_gym.intake.written`), and asks for the children one at a time after a count.
PROMPT_VERSIONS = (1, 2)
#: The prompt version used unless another is asked for.
PROMPT_VERSION = 2

_OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}


class ModelNotCached(RuntimeError):
    """The model is not in the local Hugging Face cache (nothing is ever downloaded)."""


# --------------------------------------------------------------------------------------------------
# Sections, from the schema
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    """One key of a section's JSON answer: a form field, the number of adults, or a "says there are none"."""

    name: str
    kind: str
    doc: str
    choices: tuple[str, ...] | None = None
    item: tuple[Question, ...] | None = None  # a list's item keys
    none_allowed: bool = False  # a list where [] means "none" (``[] for none`` in the schema)


@dataclass(frozen=True)
class Section:
    """One question to the model: the subject, the keys of the answer, and where the answer goes in the form.

    ``where`` is a path of steps from the form's root: a field name, an adult's index, or ``(list, key, value)``
    for an item of a keyed list (``("debts", "kind", "credit_card")``). A ``gated`` section (anything but the
    household's and each adult's own facts) is first asked a yes/no question, and its JSON only on a yes."""

    name: str
    subject: str
    where: tuple[Any, ...]
    questions: tuple[Question, ...]
    adult: int | None = None
    gated: bool = True
    version: int = 1

    @property
    def max_new_tokens(self) -> int:
        """The bound on new tokens for this question's answer (version 2 allows for values written out)."""
        n = 16
        for q in self.questions:
            n += 10 + len(q.name) // 3
            if q.kind == "list":
                n += 48 * (3 if q.name == "children" else 2)
                if self.version >= 2:
                    n += 6 * len(q.item)
            elif self.version >= 2 and q.kind in ("amount", "int", "age"):
                n += 6
        return min(n, 420)


_ADULT_REF = (
    (
        'the first adult: the person writing the description ("I", "me", "my"), called "Adult 1" when the '
        "description is written in the third person"
    ),
    (
        'the second adult: the spouse or partner of the person writing ("my wife", "my husband", "my spouse", '
        '"my partner"), called "Adult 2" when the description is written in the third person'
    ),
)


def _fields(cls: type) -> list[dataclasses.Field]:
    return [f for f in dataclasses.fields(cls) if not f.metadata.get("detail") and f.name != "lots"]


def _question(f: dataclasses.Field) -> Question:
    meta = f.metadata
    doc = meta["doc"].rstrip(".")
    if meta["kind"] == "list":
        item = tuple(_question(g) for g in _fields(meta["item"]) if g.metadata["kind"] not in ("object", "list"))
        return Question(
            f.name, "list", doc, item=item, none_allowed="[] for" in meta["doc"] or f.name in _asked_lists()
        )
    return Question(f.name, meta["kind"], doc, meta["choices"])


def section_base(section: Section) -> str:
    """The flattened path prefix of a section's fields (``adults[0].k401.``, ``debts[car_loan].``, ``""`` for
    the household)."""
    if section.name == "household":
        return ""
    where = section.where
    if len(where) == 3 and isinstance(where[1], str):
        return f"{where[0]}[{where[2]}]."
    parts: list[str] = []
    for step in where:
        if isinstance(step, int):
            parts[-1] += f"[{step}]"
        else:
            parts.append(step)
    return ".".join(parts) + "."


def _asked_lists() -> frozenset[str]:
    """Names of the list fields the form asks for (``form.ASKED``), where ``[]`` states "none"."""
    from . import form

    asked = getattr(form, "ASKED", ())
    return frozenset(p.split(".")[-1] for p in asked if form.field_kind(p.replace("[]", "[0]")) == "list")


def _scalar_and_inline(cls: type, skip: Iterable[str] = ()) -> tuple[Question, ...]:
    """A class's questions: its scalar fields and its lists of plain items (not its objects)."""
    out = []
    for f in _fields(cls):
        if f.name in skip:
            continue
        kind = f.metadata["kind"]
        if kind == "object":
            continue
        if kind == "list" and any(g.metadata["kind"] in ("object", "list") for g in _fields(f.metadata["item"])):
            continue
        out.append(_question(f))
    return tuple(out)


def _subject(adult: int | None, doc: str | None) -> str:
    if adult is None:
        return f"About this part of the household's finances: {doc}"
    if doc is None:
        return f"About {_ADULT_REF[adult]}. Only this person's own facts"
    return f"About {_ADULT_REF[adult]}. Only this part of this person's finances: {doc}"


def _object_sections(cls: type, where: tuple, doc: str | None, adult: int | None) -> list[Section]:
    out = []
    questions = _scalar_and_inline(cls)
    if questions:
        name = ".".join(str(w) if not isinstance(w, int) else f"[{w}]" for w in where).replace(".[", "[")
        out.append(Section(name, _subject(adult, doc), where, questions, adult, gated=doc is not None))
    for f in _fields(cls):
        meta = f.metadata
        if meta["kind"] == "object":
            out += _object_sections(meta["item"], (*where, f.name), meta["doc"].rstrip("."), adult)
    return out


def sections(version: int = PROMPT_VERSION) -> list[Section]:
    """Every question asked of a description in prompt ``version``, derived from
    :class:`~life_model_gym.intake.form.IntakeForm`'s fields.

    * the household: the top-level scalar fields, the number of adults, and for each keyed list whose schema
      allows ``[]`` (no debts) whether the description says there are none;
    * for each of the (at most two) adults: their own scalar fields, then one section per object field of
      :class:`~life_model_gym.intake.form.Adult` (a list of plain items, such as 401(k) match tiers, is asked inline);
    * each other top-level object (and each object inside it, such as the mortgage) as its own section;
    * each item kind of a keyed list (``debts`` by ``kind``, ``bonds`` by ``instrument``) as its own section;
    * an unkeyed list of plain items (``children``) as one section answering a list (version 1), or as a count in
      the household's section and one gated section per item, up to :data:`MAX_CHILDREN` (version 2).
    """
    if version not in PROMPT_VERSIONS:
        raise ValueError(f"unknown prompt version {version!r}: one of {PROMPT_VERSIONS}")
    return list(_sections(version))


_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth")


@functools.cache
def _sections(version: int) -> tuple[Section, ...]:
    base = _sections_v1()
    if version == 1:
        return tuple(base)
    out = []
    for section in base:
        if section.name == "household":
            count = Question(
                "children_count",
                "int",
                "how many children (kids), born and planned (0 if the description says there are none)",
            )
            section = dataclasses.replace(section, questions=(*section.questions, count))
        if section.name == "children":
            item = section.questions[0].item
            for n in range(MAX_CHILDREN):
                subject = _subject(
                    None,
                    f"Children, born and planned: only the {_ORDINALS[n]} child, counting born children from the "
                    "oldest, then planned children by the year they are due",
                )
                out.append(Section(f"children[{n}]", subject, ("children", n), item, version=version))
            continue
        out.append(dataclasses.replace(section, version=version))
    return tuple(out)


def _sections_v1() -> list[Section]:
    out: list[Section] = []
    household: list[Question] = []
    tail: list[Section] = []
    for f in _fields(IntakeForm):
        meta = f.metadata
        kind = meta["kind"]
        doc = meta["doc"].rstrip(".")
        if kind not in ("object", "list"):
            household.append(_question(f))
        elif kind == "list" and meta["item"] is _adult_class():
            household.append(Question(f.name, "adults", "number of adults in the household: 1, or 2 for a couple"))
            for i in range(MAX_ADULTS):
                out += _object_sections(meta["item"], (f.name, i), None, i)
        elif kind == "list" and meta["key"]:
            key = meta["key"]
            key_meta = next(g for g in dataclasses.fields(meta["item"]) if g.name == key).metadata
            if "[] for" in meta["doc"]:
                household.append(
                    Question(f"no_{f.name}", "bool", f"true if the description says there are no {doc.lower()}")
                )
            item = _scalar_and_inline(meta["item"], skip=(key,))
            for choice in key_meta["choices"]:
                tail.append(
                    Section(
                        f"{f.name}[{choice}]",
                        _subject(None, f"{doc}: only the {choice.replace('_', ' ')}"),
                        (f.name, key, choice),
                        item,
                    )
                )
        elif kind == "list":
            tail.append(Section(f.name, _subject(None, doc), (), (_question(f),)))
        else:
            tail += _object_sections(meta["item"], (f.name,), doc, None)
    return [Section("household", "About the household as a whole", (), tuple(household), gated=False), *out, *tail]


def _adult_class() -> type:
    from .form import Adult

    return Adult


# --------------------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You read a description of a household's finances, written in {year}, and answer one question about it with "
    "one JSON object. "
    "Copy only what the description states about this household. Use null for anything it does not state. Never "
    "guess, estimate or fill in a typical value. Ignore facts about other people (friends, parents, neighbours, "
    "coworkers)."
)


#: The system prompt of version 2: version 1's, and values copied as written.
SYSTEM_PROMPT_V2 = SYSTEM_PROMPT + (
    " Copy each amount, time span, year and age as the description writes it, as a string with its words "
    '(such as "$2,500 a month", "85k", "22 years left", "next year" or "in four years"); do not convert it.'
)


def system_prompt(version: int) -> str:
    """The system prompt of a prompt version (``{year}`` is filled in when it is used)."""
    return SYSTEM_PROMPT if version == 1 else SYSTEM_PROMPT_V2


def _is_year(name: str) -> bool:
    return name == "year" or name.endswith("_year")


def _is_month(name: str) -> bool:
    return name == "month" or name.endswith("_month")


def _format_hint_written(q: Question) -> str:
    """A field's format in version 2, where amounts, spans of time, years and ages are copied as written."""
    name, kind = q.name, q.kind
    if kind == "amount":
        return 'the amount as written, such as "$2,500 a month"'
    if kind == "int" and not _is_year(name) and not _is_month(name) and "months" in name:
        return 'a number of months, or the time as written, such as "22 years left"'
    if kind == "int" and _is_year(name):
        return 'a four-digit year, or as written, such as "next year" or "in 3 years"'
    if kind == "int" and _is_month(name):
        return "a month, 1 to 12, or its name"
    if kind == "age" and name != "age":
        return 'an age, or as written, such as "at 65" or "in 20 years"'
    return _format_hint(q)


def _format_hint(q: Question) -> str:
    name, kind = q.name, q.kind
    if kind == "amount":
        hint = "dollars, digits only"
        if name.endswith("_annual"):
            hint += "; a year (12 times a monthly figure)"
        elif name.endswith("_monthly"):
            hint += "; a month (a yearly figure divided by 12)"
        return hint
    if kind == "pct":
        return "a percentage, digits only, without the % sign"
    if kind == "age":
        return "an age in years"
    if kind == "int":
        if name == "year" or name.endswith("_year"):
            return "a four-digit calendar year"
        if name == "month" or name.endswith("_month"):
            return "a month number, 1 to 12"
        if "months" in name:
            return "a number of months"
        if "years" in name:
            return "a number of years"
        return "a whole number"
    if kind == "yearmonth":
        return 'year and month as "YYYY-MM"'
    if kind == "bool":
        return "true or false"
    if kind == "category":
        if q.choices:
            return "one of " + ", ".join(f'"{c}"' for c in q.choices)
        return "the two-letter postal code of the state"
    if kind == "adults":
        return "1 or 2"
    raise AssertionError(kind)


def _describe_question(q: Question, version: int = 1) -> str:
    hint = _format_hint if version == 1 else _format_hint_written
    if q.kind == "list":
        keys = ", ".join(f'"{i.name}" ({i.doc.lower()}; {hint(i)})' for i in q.item)
        none = "[] if the description says there are none, " if q.none_allowed else ""
        return f'- "{q.name}": {q.doc}: a list of objects with keys {keys}; {none}null if it does not say'
    return f'- "{q.name}": {q.doc} ({hint(q)})'


def question_text(section: Section) -> str:
    """The question for one section (the part of the prompt after the description), in the section's prompt
    version."""
    lines = [
        f"Question. {section.subject}.",
        "Answer with one JSON object with exactly these keys:",
        *(_describe_question(q, section.version) for q in section.questions),
        "Use null for anything the description does not state. Answer with the JSON object only.",
    ]
    return "\n".join(lines)


def gate_text(section: Section) -> str:
    """The yes/no question asked before a gated section's JSON."""
    return (
        f"Question. {section.subject}.\nDoes the description state anything about this? Answer with one word: yes "
        "or no."
    )


#: The suffix marking a gate's answer among a description's raw answers (``adults[0].k401?``): the model's
#: probability of "yes" against "no".
GATE = "?"

#: The suffix marking a section's token probabilities among its raw answers (``adults[0].k401#p``): each
#: generated token's end offset in the answer and its probability.
CONFIDENCE = "#p"

#: A gated section's JSON is asked for when its gate's probability of "yes" is above this (the model's own
#: answer); :class:`ModelExtractor` can use a stricter threshold on the same raw answers.
ASKED_ABOVE = 0.5


def answer_start(section: Section) -> str:
    """The text the answer is started with (the model continues it): the object's opening and first key, and
    the opening of the list when that key is a list (else small models answer ``null`` for the whole list)."""
    first = section.questions[0]
    return '{"' + first.name + '":' + (" [" if first.kind == "list" else "")


# --------------------------------------------------------------------------------------------------
# Parsing an answer
# --------------------------------------------------------------------------------------------------


def json_end(text: str) -> int | None:
    """The index just past the first balanced ``{...}`` in ``text`` (strings respected), or ``None``."""
    depth = 0
    in_string = escaped = False
    started = False
    for n, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
            started = True
        elif ch == "}" and started:
            depth -= 1
            if depth == 0:
                return n + 1
    return None


_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_PY_LITERALS = re.compile(r"(?<![\"\w])(None|True|False)(?![\"\w])")


def parse_answer(text: str) -> dict[str, Any] | None:
    """The JSON object an answer holds, or ``None``: the first balanced ``{...}`` (after any code fence), with
    trailing commas and Python's ``None``/``True``/``False`` tolerated. Nothing is completed or guessed: a
    truncated or malformed object is ``None``."""
    start = text.find("{")
    if start < 0:
        return None
    end = json_end(text[start:])
    if end is None:
        return None
    body = text[start : start + end]
    for candidate in (body, _TRAILING_COMMA.sub(r"\1", body)):
        try:
            value = json.loads(candidate)
            break
        except ValueError:
            continue
    else:
        fixed = _PY_LITERALS.sub(lambda m: {"None": "null", "True": "true", "False": "false"}[m.group(1)], body)
        try:
            value = json.loads(_TRAILING_COMMA.sub(r"\1", fixed))
        except ValueError:
            return None
    return value if isinstance(value, dict) else None


def value_spans(answer: str) -> dict[str, tuple[int, int]]:
    """Where each top-level key's value is in an answer: ``{key: (start, end)}`` character offsets (strings
    respected; a list or object is one value)."""
    spans: dict[str, tuple[int, int]] = {}
    end = json_end(answer)
    if end is None:
        return spans
    depth, i, n = 0, answer.find("{"), end
    key = None
    while i < n:
        ch = answer[i]
        if ch == '"':
            j = i + 1
            while j < n and answer[j] != '"':
                j += 2 if answer[j] == "\\" else 1
            if depth == 1 and key is None:
                after = answer[j + 1 : j + 3].lstrip()
                if after.startswith(":"):
                    key = answer[i + 1 : j]
                    i = answer.index(":", j) + 1
                    start = i
                    while start < n and answer[start] == " ":
                        start += 1
                    k, d, in_str = start, 0, False
                    while k < n:
                        c = answer[k]
                        if in_str:
                            if c == "\\":
                                k += 1
                            elif c == '"':
                                in_str = False
                        elif c == '"':
                            in_str = True
                        elif c in "[{":
                            d += 1
                        elif c in "]}":
                            if d == 0:
                                break
                            d -= 1
                        elif c == "," and d == 0:
                            break
                        k += 1
                    spans[key] = (start, k)
                    key = None
                    i = k
                    continue
            i = j + 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    return spans


def drop_unsure(parsed: dict[str, Any], answer: str, probs: Sequence[Sequence[float]], threshold: float) -> dict:
    """``parsed`` with each value null whose generated tokens (by ``probs``: end offset, probability) include
    one less likely than ``threshold``. The first token of a value decides between a value and null, so it is
    counted with the value; the answer's given opening is never judged."""
    out = dict(parsed)
    for key, (start, end) in value_spans(answer).items():
        if key not in out or out[key] is None:
            continue
        inside = [p for offset, p in probs if start < offset and offset - 1 < end + 1]
        if inside and min(inside) < threshold:
            out[key] = None
    return out


# --------------------------------------------------------------------------------------------------
# Numbers written in a description
# --------------------------------------------------------------------------------------------------

_ONE_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen"
)
_ONES = {w: n for n, w in enumerate(_ONE_WORDS.split(" "))}
_TENS = {
    w: 10 * n
    for n, w in enumerate(("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"))
    if n > 1
}
_SCALES = {"thousand": 1_000, "grand": 1_000, "million": 1_000_000, "mil": 1_000_000}
_SUFFIX = {"k": 1_000, "K": 1_000, "M": 1_000_000, "thousand": 1_000, "grand": 1_000, "million": 1_000_000}
_SUFFIX["mil"] = 1_000_000
_DIGITS = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:\s*(k|K|M|thousand|grand|million|mil)\b)?")
_ZERO = re.compile(r"\b(?:no|not|zero|nothing|none|empty|without)\b|n't\b|(?<![\d.,])0(?!\d|[.,]\d)")
_STOP = frozenset(
    [
        "about",
        "also",
        "annual",
        "annually",
        "each",
        "from",
        "have",
        "into",
        "just",
        "month",
        "monthly",
        "months",
        "much",
        "only",
        "over",
        "paid",
        "pays",
        "percent",
        "right",
        "some",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "what",
        "when",
        "will",
        "with",
        "would",
        "year",
        "yearly",
        "years",
        "your",
    ]
)
_RELATIVE = re.compile(r"\bin (\w+(?:-\w+)?) years?\b|\b(\w+(?:-\w+)?) years? ago\b")
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
_MONTH_NAMES = {m.lower(): n for n, m in enumerate(MONTHS, start=1)}
_MONTH_NAMES.update({m[:3].lower(): n for n, m in enumerate(MONTHS, start=1)})


def _clean(value: float) -> float:
    return round(float(value), 6)


def _word_numbers(text: str) -> list[float]:
    """Numbers written in words (``eighty-five thousand``, ``two hundred thirty``, ``sixty-five``)."""
    words = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    out: list[float] = []
    total = current = 0
    active = False
    for w in [*words, ""]:
        if w in _ONES or w in _TENS:
            current += _ONES.get(w, _TENS.get(w, 0))
            active = True
            out.append(current + total)
        elif w == "hundred" and active:
            current *= 100
            out.append(current + total)
        elif w in _SCALES and active:
            total += current * _SCALES[w]
            current = 0
            out.append(total)
        else:
            if active:
                out.append(total + current)
            total = current = 0
            active = False
    return out


def written_numbers(text: str, start_year: int) -> tuple[set[float], list[list[float]]]:
    """The numbers written in ``text``: the set of every one, and the amounts of each sentence (for differences).

    Digits with any ``k``/``thousand``/``million`` suffix (the bare figure too), number words, ``half``, month
    names (as 1-12), zero words, and the years "this year", "next year", "in two years" and "five years ago"
    name (from ``start_year``)."""
    found: set[float] = set()
    by_sentence: list[list[float]] = []
    for sentence in _SENTENCE.split(text):
        here: list[float] = []
        for m in _DIGITS.finditer(sentence):
            value = float(m.group(1).replace(",", "") + (m.group(2) or ""))
            found.add(_clean(value))
            suffix = m.group(3)
            if suffix:
                value *= _SUFFIX[suffix]
                found.add(_clean(value))
            here.append(_clean(value))
        words = _word_numbers(sentence)
        found.update(_clean(v) for v in words)
        here += words
        by_sentence.append(here)
    low = text.lower()
    if re.search(r"\bhalf\b", low):
        found.update({50.0, 0.5})
    if "dollar for dollar" in low:
        found.add(100.0)
    for word in re.findall(r"[a-z]+", low):
        if word in _MONTH_NAMES and (len(word) > 3 or word == "may"):
            found.add(float(_MONTH_NAMES[word]))
    for m in re.finditer(r"\b(jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)\b\.?\s+(?:of\s+)?\d{4}", low):
        found.add(float(_MONTH_NAMES[m.group(1)]))
    if re.search(r"\bthis year\b", low):
        found.add(float(start_year))
    if re.search(r"\bnext year\b", low):
        found.add(float(start_year + 1))
    for m in _RELATIVE.finditer(low):
        word = m.group(1) or m.group(2)
        n = _number_word(word)
        if n is not None:
            found.add(float(start_year + n if m.group(1) else start_year - n))
    return found, by_sentence


def _number_word(word: str) -> int | None:
    if word.isdigit():
        return int(word)
    values = _word_numbers(word)
    return int(values[-1]) if values else None


@dataclass
class Grounding:
    """What a description's numbers allow: every written number, and what follows from them by the
    conversions the form expects (times 12, divided by 12, 100 less, a difference within a sentence); and, for a
    zero, the words of each sentence that states one. ``sentences`` holds each sentence's own numbers (written
    and converted) and the adults it names, for :meth:`attributed`."""

    numbers: set[float]
    derived: set[float]
    small: set[float]
    zero_words: list[frozenset[str]] = field(default_factory=list)
    sentences: list[tuple[set[float], frozenset[int] | None]] = field(default_factory=list)
    differences: set[float] = field(default_factory=set)

    @classmethod
    def of(cls, text: str, start_year: int) -> Grounding:
        numbers, by_sentence = written_numbers(text, start_year)
        derived = set(numbers)
        first_person = not re.search(r"\bAdult [12]\b", text)
        sentences = []
        differences: set[float] = set()
        for sentence, here in zip(_SENTENCE.split(text), by_sentence, strict=True):
            low = sentence.lower()
            monthly = re.search(r"\bmonths?\b|\bmonthly\b|/mo|\byears\b", low)
            yearly = re.search(r"\byears?\b|\byearly\b|\bannual(ly)?\b|/yr", low)
            own = set(written_numbers(sentence, start_year)[0])
            for x in here:
                if monthly:
                    own.add(_clean(x * 12))
                if yearly:
                    own.add(_clean(round(x / 12, 2)))
                if 0 < x < 100 and re.search(r"\bless\b", low):
                    own.add(_clean(100 - x))
            for a in here:
                for b in here:
                    if a > b > 0:
                        own.add(_clean(a - b))
                        differences.add(_clean(a - b))
            derived |= own
            sentences.append((own, sentence_subjects(sentence, first_person)))
        small = {x for x in numbers if 0 < x <= 60 and float(x).is_integer()}
        zeros = [stems(sentence) for sentence in _SENTENCE.split(text) if _ZERO.search(sentence.lower())]
        return cls(numbers, derived, small, zeros, sentences, differences)

    def number(
        self, value: float, *, own_age: float | None = None, kind: str = "int", words: frozenset[str] = frozenset()
    ) -> bool:
        """Whether ``value`` is traced to the description: an amount or a percentage within 0.2% (the rounding of
        a converted figure), anything else exactly; an age also from ``own_age`` plus or less a written
        number. A zero only when a sentence that states one ("no bonus", "$0", "empty") shares one of ``words``
        (the field's own: :func:`field_words`)."""
        if value == 0:
            return any(words & z for z in self.zero_words)
        if _close_to_any(value, self.derived, approximate=kind in ("amount", "pct")):
            return True
        age = kind == "age"
        if age and own_age is not None:
            return any(abs(value - (own_age + s)) < 1e-9 or abs(value - (own_age - s)) < 1e-9 for s in self.small)
        return False

    def attributed(self, values: Iterable[float], adult: int, *, kind: str = "int") -> bool:
        """Whether a value of ``adult``'s may be theirs: false only when every sentence that writes it (any of
        ``values``: the number as written and as converted) names the other adult alone. A value no sentence
        writes (an age from the person's own age), and a zero, are not judged here."""
        values = [v for v in values if v]
        traced = [
            who
            for own, who in self.sentences
            if any(_close_to_any(v, own, approximate=kind in ("amount", "pct")) for v in values)
        ]
        return not traced or any(who != frozenset({1 - adult}) for who in traced)


_SPOUSE = r"(?:wife|husband|spouse|partner)"
_SHARED = re.compile(
    r"\b(?:we|we're|we've|we'd|we'll|our|ours|us|both|each|they|they're|their|them|household|couple|family)\b",
    re.IGNORECASE,
)
_PRONOUN = re.compile(r"\b(?:she|he|her|his|him|she's|he's|she'll|he'll)\b", re.IGNORECASE)


def sentence_subjects(sentence: str, first_person: bool) -> frozenset[int] | None:
    """The adults a sentence names (``{0}``, ``{1}`` or both), or ``None`` when it speaks of the household or
    cannot tell. In the first person, "I"/"my" is the first adult and "my wife"/"my husband"/"my spouse"/"my
    partner" (or a pronoun) the second; in the third person, "Adult 1" and "Adult 2" (a pronoun cannot tell)."""
    if _SHARED.search(sentence):
        return None
    who: set[int] = set()
    if first_person:
        if re.search(rf"\bmy {_SPOUSE}\b|\b{_SPOUSE}'s\b", sentence, re.IGNORECASE) or _PRONOUN.search(sentence):
            who.add(1)
        rest = re.sub(rf"\bmy {_SPOUSE}(?:'s)?\b", " ", sentence, flags=re.IGNORECASE)
        if re.search(r"\b(?:I|I'm|I've|I'll|I'd)\b", rest) or re.search(
            r"\b(?:me|my|mine|myself)\b", rest, re.IGNORECASE
        ):
            who.add(0)
    else:
        if _PRONOUN.search(sentence):
            return None
        if re.search(r"\bAdult 1\b", sentence):
            who.add(0)
        if re.search(r"\bAdult 2\b", sentence):
            who.add(1)
    return frozenset(who) if who else None


def _close_to_any(value: float, candidates: set[float], *, approximate: bool = False) -> bool:
    if _clean(value) in candidates:
        return True
    if not approximate:
        return False
    tolerance = max(0.01, 0.002 * abs(value))
    return any(abs(value - c) <= tolerance for c in candidates)


# --------------------------------------------------------------------------------------------------
# From answers to a form
# --------------------------------------------------------------------------------------------------

_NULL_STRINGS = {"", "null", "none", "n/a", "na", "unknown", "not stated", "not mentioned", "not given", "-"}
_STATE_BY_NAME = {name.lower().removeprefix("the "): code for code, name in STATE_NAMES.items()}


def _number_in(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        m = _DIGITS.search(value.replace("$", " "))
        if not m:
            return None
        number = float(m.group(1).replace(",", "") + (m.group(2) or ""))
        suffix = m.group(3)
        return number * _SUFFIX[suffix] if suffix else number
    return None


def coerce(q: Question, value: Any) -> Any:
    """``value`` as the kind ``q`` asks for, or ``None`` when it cannot be read as one (never a guess)."""
    if value is None or (isinstance(value, str) and value.strip().lower() in _NULL_STRINGS):
        return None
    kind = q.kind
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "yes"):
            return True
        if isinstance(value, str) and value.strip().lower() in ("false", "no"):
            return False
        return None
    if kind == "category":
        if not isinstance(value, str):
            return None
        text = value.strip()
        if q.choices:
            norm = re.sub(r"[\s\-]+", "_", text.lower())
            return norm if norm in q.choices else None
        code = text.upper() if len(text) == 2 else _STATE_BY_NAME.get(text.lower().removeprefix("the "))
        return code if code and not form_problems(IntakeForm(state=code)) else None
    if kind in ("amount", "pct", "age", "int", "adults"):
        number = _number_in(value)
        if number is None or number < 0:
            return None
        if kind in ("int", "adults"):
            if not float(number).is_integer():
                return None
            number = int(number)
            if kind == "adults" and number not in (1, 2):
                return None
            return number
        return int(number) if float(number).is_integer() else number
    if kind == "yearmonth":
        if not isinstance(value, str):
            return None
        m = re.fullmatch(r"\s*(\d{4})-(\d{1,2})(?:-\d{1,2})?\s*", value)
        if m and 1 <= int(m.group(2)) <= 12:
            return f"{m.group(1)}-{int(m.group(2)):02d}"
        m = re.fullmatch(r"\s*([A-Za-z]+)\.?\s+(?:of\s+)?(\d{4})\s*", value)
        if m and m.group(1).lower() in _MONTH_NAMES:
            return f"{m.group(2)}-{_MONTH_NAMES[m.group(1).lower()]:02d}"
        return None
    return None


def coerce_written(q: Question, value: Any, *, start_year: int, own_age: float | None = None) -> Any:
    """``value`` as the kind ``q`` asks for when it may be written as in the description (prompt version 2): an
    amount with its scale and period, a number of months or years in other units, a year or an age relative to
    now, a month by name (:mod:`life_model_gym.intake.written`). Other kinds as :func:`coerce`. ``None`` when it
    cannot be read."""
    if value is None or (isinstance(value, str) and value.strip().lower() in _NULL_STRINGS):
        return None
    name, kind = q.name, q.kind
    if kind == "amount":
        return written.amount(value, name)
    if kind == "age":
        return written.age(value, own_age)
    if kind == "int":
        if _is_year(name):
            return written.calendar_year(value, start_year)
        if _is_month(name):
            return written.month(value)
        if "months" in name:
            return written.months(value)
        if "years" in name:
            return written.years(value)
    return coerce(q, value)


def _raw_number(value: Any) -> float | None:
    """The number an answer writes before any conversion (``"$2,917 /month"`` is 2917)."""
    return written.number(value) if isinstance(value, str) else None


def stems(text: str) -> frozenset[str]:
    """The content words of ``text`` cut to five letters (``401(k)`` read as ``401k``), short and common words
    left out."""
    words = re.findall(r"[a-z0-9]+", re.sub(r"\((\w)\)", r"\1", text.lower()).replace("-", " "))
    return frozenset(w[:5] for w in words if len(w) >= 4 and w not in _STOP)


def field_words(q: Question) -> frozenset[str]:
    """The words of a field's name and its schema description (:func:`stems`)."""
    return stems(q.name.replace("_", " ") + " " + q.doc)


def _grounded(q: Question, value: Any, g: Grounding, own_age: float | None) -> bool:
    if q.kind in ("bool", "category", "adults"):
        return True
    if q.kind == "yearmonth":
        return g.number(float(value[:4])) and g.number(float(value[5:7]))
    return g.number(float(value), own_age=own_age, kind=q.kind, words=field_words(q))


@dataclass(frozen=True)
class _Reading:
    """How answers are read: the prompt version (how values are written), the grounding (``None``: off), the
    start year (for years written relative to now) and whether an adult's value written only in sentences about
    the other adult is dropped. Version 2 also keeps the text (normalised), the words of each sentence stating a
    zero and whether the text says "all" (see :func:`_value`); ``trust_gate`` keeps a gated section's object when
    it is answered, even with no value."""

    version: int
    g: Grounding | None
    start_year: int
    attribution: bool = False
    trust_gate: bool = False
    text: str = ""
    zero_words: tuple[frozenset[str], ...] = ()
    all_words: bool = False


#: Short words a zero's sentence may share with a field (version 2): acronyms ("an HSA with zero"), and
#: "kids" for "children".
_SHORT_WORDS = {
    "ira": "ira",
    "hsa": "hsa",
    "cd": "cd",
    "cds": "cd",
    "hoa": "hoa",
    "aca": "aca",
    "kid": "child",
    "kids": "child",
}


def stems_written(text: str) -> frozenset[str]:
    """:func:`stems`, with the short words of :data:`_SHORT_WORDS` (used by version 2's zero check)."""
    words = re.findall(r"[a-z0-9]+", re.sub(r"\((\w)\)", r"\1", text.lower()).replace("-", " "))
    return stems(text) | frozenset(_SHORT_WORDS[w] for w in words if w in _SHORT_WORDS)


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("$", "").replace(",", "")).strip()


def _value(
    q: Question,
    raw: Any,
    reading: _Reading | None,
    own_age: float | None,
    adult: int | None,
    section: Section | None = None,
) -> Any:
    """One answer's value, coerced, grounded and (for an adult's value) attributed; ``None`` to drop it.

    In version 2 an answer copied from the text (the same words, ignoring case, ``$`` and thousands commas) is
    traced to it; any other string must write a number the text writes, and a plain number must itself be written
    (:func:`_written_plain`). A zero
    may share a word with the section's subject as well as the field's, and 100 (percent) may come from "all",
    "everything" or "the same". An empty list ("none") needs a sentence stating none that shares a word with the
    list's field, as a zero does (:func:`_read_list`)."""
    if reading is None or reading.version == 1:
        value = coerce(q, raw)
    else:
        value = coerce_written(q, raw, start_year=reading.start_year, own_age=own_age)
    if value is None:
        return None
    g = reading.g if reading is not None else None
    if g is None:
        return value
    numeric = q.kind in ("amount", "pct", "int", "age")
    if reading.version >= 2 and numeric:
        copied = isinstance(raw, str) and len(_normal(raw)) > 1 and _normal(raw) in reading.text
        if not copied:
            written_as = _raw_number(raw)
            if written_as:
                if not _close_to_any(written_as, g.numbers, approximate=True):
                    return None
            elif value == 0:
                words = stems_written(q.name.replace("_", " ") + " " + q.doc)
                if section is not None:
                    words |= stems_written(section.subject.split(": ", 1)[-1])
                if not any(words & z for z in reading.zero_words):
                    return None
            elif not (value == 100 and q.kind == "pct" and reading.all_words) and not _written_plain(q, value, g):
                return None
    elif not _grounded(q, value, g, own_age):
        return None
    if (
        reading.attribution
        and adult is not None
        and numeric
        and not g.attributed([float(value), *([_raw_number(raw)] if isinstance(raw, str) else [])], adult, kind=q.kind)
    ):
        return None
    return value


def _written_plain(q: Question, value: float, g: Grounding) -> bool:
    """Version 2's check of a value given as a number (the code does every conversion, so the number itself must
    be written): an amount may also be a difference of two numbers of one sentence (a balance less its Roth
    part), a percentage also 100 less a written one ("20% less"); an age, a count or a year must be written."""
    value = float(value)
    if q.kind == "amount":
        return _close_to_any(value, g.numbers | g.differences, approximate=True)
    if q.kind == "pct":
        return _close_to_any(value, g.derived, approximate=True)
    return _close_to_any(value, g.numbers)


def read_section(
    section: Section,
    answer: Mapping[str, Any] | None,
    g: Grounding | None,
    own_age: float | None = None,
    *,
    reading: _Reading | None = None,
) -> dict[str, Any] | None:
    """One section's answer as form-shaped data (``None`` for nothing): known keys only, each value coerced to
    its kind, and with ``g`` given only values traced to the description. With ``g``, an object whose only kept
    values are booleans gives nothing (nothing in it can be traced), unless the reading trusts the gate (then a
    gated section answered gives its object, empty or not). ``reading`` (from :func:`assemble`) gives the prompt
    version and the attribution check; without it, version 1 with ``g``."""
    if answer is None or (not answer and not (reading is not None and reading.trust_gate)):
        return None
    if reading is None:
        reading = _Reading(1, g, 0)
    g = reading.g
    if own_age is None and reading.version >= 2 and section.adult is not None and section.where[-1] == section.adult:
        age_q = next((q for q in section.questions if q.name == "age"), None)
        if age_q is not None:
            own_age = _value(age_q, answer.get("age"), reading, None, section.adult, section)
    out: dict[str, Any] = {}
    for q in section.questions:
        raw = answer.get(q.name)
        if q.kind == "list":
            items = _read_list(q, raw, g, reading=reading, adult=section.adult)
            if items is not None:
                out[q.name] = items
            continue
        value = _value(q, raw, reading, own_age, section.adult, section)
        if value is None:
            continue
        out[q.name] = value
    if reading.trust_gate and section.gated:
        return out
    if g is not None and section.where and not any(not isinstance(v, bool) for v in out.values()):
        return None
    return out or None


def _read_list(
    q: Question, raw: Any, g: Grounding | None, *, reading: _Reading | None = None, adult: int | None = None
) -> list[dict[str, Any]] | None:
    if not isinstance(raw, list):
        return None
    if not raw:
        if not q.none_allowed:
            return None
        if g is not None and reading is not None and reading.version >= 2:
            words = stems_written(q.name.replace("_", " ") + " " + q.doc)
            if not any(words & z for z in reading.zero_words):
                return None
        return []
    if reading is None:
        reading = _Reading(1, g, 0)
    items = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        item = {}
        for sub in q.item:
            value = _value(sub, entry.get(sub.name), reading, None, adult)
            if value is None:
                continue
            item[sub.name] = value
        items.append(item)
    if g is not None and not _close_to_any(float(len(items)), g.numbers):
        items = [item for item in items if item]
    return items or None


def assemble(
    answers: Mapping[str, Mapping[str, Any] | None],
    text: str,
    *,
    grounding: bool,
    start_year: int,
    version: int = 1,
    attribution: bool = False,
    trust_gate: bool = False,
) -> dict[str, Any]:
    """The form-shaped dict for a description from its sections' answers (by section name) in prompt
    ``version``. With ``attribution`` (and grounding, in a couple's description), a number given to one adult
    that only sentences about the other adult write is dropped. With ``trust_gate``, a gated section that was
    answered gives its object even when nothing in it is kept ("I have an IRA too"); ``answers`` should then hold
    only the sections whose gate said yes."""
    g = Grounding.of(text, start_year) if grounding else None
    zero_words: tuple[frozenset[str], ...] = ()
    if version >= 2:
        zero_words = tuple(stems_written(x) for x in _SENTENCE.split(text) if _ZERO.search(x.lower()))
    reading = _Reading(
        version,
        g,
        start_year,
        attribution and g is not None,
        trust_gate,
        _normal(text),
        zero_words,
        bool(re.search(r"\b(?:all|everything|entirely|the same)\b", text.lower())),
    )
    form: dict[str, Any] = {}
    adults: list[dict[str, Any]] = [{} for _ in range(MAX_ADULTS)]
    said = [False] * MAX_ADULTS
    count = None
    children_count = None
    child_items: dict[int, dict[str, Any]] = {}
    keyed: dict[str, list[dict[str, Any]]] = {}
    none_lists: set[str] = set()
    secs = sections(version)
    for section in secs:
        if section.adult is not None and section.where[-1] == section.adult:
            own = read_section(section, answers.get(section.name), g, reading=reading)
            if own:
                adults[section.adult].update(own)
                said[section.adult] = True
    if reading.attribution and not (said[0] and said[1]):
        reading = dataclasses.replace(reading, attribution=False)
    for section in secs:
        answer = answers.get(section.name)
        if section.name == "household":
            data = read_section(section, answer, g, reading=reading) or {}
            for q in section.questions:
                if q.kind == "adults":
                    count = data.get(q.name)
                elif q.name == "children_count":
                    children_count = data.get(q.name)
                elif q.name.startswith("no_") and data.get(q.name) is True:
                    none_lists.add(q.name[3:])
                elif q.name in data:
                    form[q.name] = data[q.name]
            continue
        if section.adult is not None:
            if section.where[-1] == section.adult:
                continue
            own_age = adults[section.adult].get("age")
            data = read_section(section, answer, g, own_age, reading=reading)
            if data is not None:
                _put(adults[section.adult], section.where[2:], data)
                said[section.adult] = True
            continue
        data = read_section(section, answer, g, reading=reading)
        if data is None:
            continue
        if len(section.where) == 2 and isinstance(section.where[1], int):
            child_items[section.where[1]] = data
        elif len(section.where) == 3 and isinstance(section.where[1], str):
            name, key, value = section.where
            keyed.setdefault(name, []).append({key: value, **data})
        elif not section.where:
            form.update(data)
        else:
            _put(form, section.where, data)
    for name, items in keyed.items():
        form[name] = items
    for name in none_lists:
        form.setdefault(name, [])
    if version >= 2:
        children = _children(children_count, [child_items[n] for n in sorted(child_items)])
        if children is not None:
            form["children"] = children
    if count is None:
        count = 2 if said[1] else 1 if said[0] else 0
    if count:
        form["adults"] = adults[:count]
    return repair(form)


def _children(count: Any, items: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """The children list from the stated count (already grounded) and the items answered one at a time
    (version 2): the items, padded with empty ones up to the count; ``[]`` for a count of 0 and no item."""
    if not items:
        return None if count is None else [{} for _ in range(count)]
    return items + [{} for _ in range(max(0, (count or 0) - len(items)))]


def _put(target: dict[str, Any], where: Sequence[Any], data: dict[str, Any]) -> None:
    for step in where[:-1]:
        target = target.setdefault(step, {})
    target[where[-1]] = data


_PROBLEM_PATH = re.compile(r"^([A-Za-z0-9_\[\].]+?)(?::|$)")
_STEP = re.compile(r"([a-z_0-9]+)(?:\[([^\]]+)\])?")


def repair(form: dict[str, Any], *, rounds: int = 20) -> dict[str, Any]:
    """``form`` with whatever :func:`~life_model_gym.intake.form.form_from_dict` refuses removed, part by part (the
    field, or the object, a problem names), until it validates. Nothing is added or changed."""
    for _ in range(rounds):
        try:
            form_from_dict(form)
            return form
        except FormError as error:
            removed = False
            for problem in error.problems:
                m = _PROBLEM_PATH.match(problem)
                if m and _remove(form, m.group(1)):
                    removed = True
            if not removed:
                return {}
    return form if _valid(form) else {}


def _valid(form: dict[str, Any]) -> bool:
    try:
        form_from_dict(form)
    except FormError:
        return False
    return True


def _remove(form: dict[str, Any], path: str) -> bool:
    steps = _STEP.findall(path)
    if not steps:
        return False
    holder: Any = form
    for n, (name, sub) in enumerate(steps):
        last = n == len(steps) - 1
        if not isinstance(holder, dict) or name not in holder:
            return False
        if not sub:
            if last:
                del holder[name]
                return True
            holder = holder[name]
            continue
        items = holder[name]
        if not isinstance(items, list):
            return False
        if sub.isdigit():
            index = int(sub)
            if index >= len(items):
                return False
            if last:
                if name == "adults":
                    items[index] = {}
                else:
                    del items[index]
                return True
            holder = items[index]
        else:
            match = [i for i, item in enumerate(items) if isinstance(item, dict) and sub in item.values()]
            if not match:
                return False
            if last:
                del items[match[0]]
                return True
            holder = items[match[0]]
    return False


# --------------------------------------------------------------------------------------------------
# The local model
# --------------------------------------------------------------------------------------------------


def set_offline() -> None:
    """Point the Hugging Face libraries at the local cache only (no downloads, no telemetry)."""
    os.environ.update(_OFFLINE_ENV)


def is_cached(model: str) -> bool:
    """Whether ``model`` (a short name or a repository id) is in the local Hugging Face cache."""
    set_offline()
    from huggingface_hub import try_to_load_from_cache

    repo = MODELS.get(model, model)
    return all(isinstance(try_to_load_from_cache(repo, name), str) for name in ("config.json", "model.safetensors"))


def default_device() -> str:
    """``mps`` when available (measured faster than the CPU for these models), else ``cpu``."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class LocalModel:
    """A causal language model and its tokenizer, loaded from the local cache on first use.

    :meth:`generate` encodes a shared prefix once, then continues every suffix from it in one batch with greedy
    decoding (positions are given explicitly, so padding between the prefix and a suffix changes nothing)."""

    def __init__(self, model: str, *, device: str | None = None, dtype: str | None = None):
        self.name = model
        self.repo = MODELS.get(model, model)
        self.device_name = device
        self.dtype_name = dtype
        self.model = None
        self.tokenizer = None

    def load(self) -> LocalModel:
        if self.model is not None:
            return self
        set_offline()
        if not is_cached(self.repo):
            raise ModelNotCached(f"{self.repo} is not in the local Hugging Face cache; nothing is downloaded")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self.device_name or default_device()
        dtype = getattr(torch, self.dtype_name) if self.dtype_name else torch.float16 if device != "cpu" else None
        self.tokenizer = AutoTokenizer.from_pretrained(self.repo, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(self.repo, local_files_only=True, dtype=dtype or torch.float32)
        self.model = model.to(device).eval()
        self.device_name = device
        return self

    @property
    def eos_ids(self) -> set[int]:
        ids = {self.tokenizer.eos_token_id}
        for token in ("<|im_end|>", "<|endoftext|>"):
            tid = self.tokenizer.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid != self.tokenizer.unk_token_id:
                ids.add(tid)
        return {i for i in ids if i is not None}

    def prompt_parts(self, system: str, user_prefix: str, marker: str = "\u0000QUESTION\u0000") -> tuple[str, str]:
        """The chat-formatted prompt split where the question goes: the text before it (system prompt and the
        description) and the text after it (the end of the user turn and the start of the answer turn)."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_prefix + marker}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        before, after = rendered.split(marker)
        return before, after

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def _prefill(self, prefix: list[int], suffixes: Sequence[list[int]]):
        """Encode ``prefix`` once and every suffix after it in one batch (left-padded between the two, with
        explicit positions): the cache, the attention mask and the last logits of each row."""
        import torch

        model, device = self.model, self.device_name
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else next(iter(self.eos_ids))
        B, P = len(suffixes), len(prefix)
        first = model(input_ids=torch.tensor([prefix], device=device), use_cache=True)
        cache = first.past_key_values
        if B > 1:
            cache.batch_repeat_interleave(B)
        L = max(len(s) for s in suffixes)
        ids = torch.full((B, L), pad, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for b, s in enumerate(suffixes):
            ids[b, L - len(s) :] = torch.tensor(s)
            mask[b, L - len(s) :] = 1
        positions = (P + mask.cumsum(1) - 1).clamp(min=P)
        attention = torch.cat([torch.ones((B, P), dtype=torch.long), mask], 1).to(device)
        step = model(
            input_ids=ids.to(device),
            attention_mask=attention,
            position_ids=positions.to(device),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        return cache, attention, step.logits[:, -1].float()

    def yes_probability(self, prefix: list[int], suffixes: Sequence[list[int]]) -> list[float]:
        """For each suffix, the probability of "yes" against "no" as the next word (either capitalisation)."""
        import torch

        def first_ids(words: Iterable[str]) -> list[int]:
            return sorted({self.encode(w)[0] for w in words})

        yes, no = first_ids(("yes", "Yes", " yes", " Yes")), first_ids(("no", "No", " no", " No"))
        with torch.inference_mode():
            _, _, logits = self._prefill(prefix, suffixes)
            probs = logits.softmax(-1)
            p_yes = probs[:, yes].sum(-1)
            p_no = probs[:, no].sum(-1)
            return (p_yes / (p_yes + p_no).clamp(min=1e-12)).tolist()

    def generate(
        self, prefix: list[int], suffixes: Sequence[list[int]], max_new: Sequence[int], starts: Sequence[str]
    ) -> list[tuple[str, int, bool]]:
        """Greedy continuations of ``prefix + suffix`` for each suffix: ``(text, new tokens, finished)``, the
        text starting with ``starts[n]`` and ending at the first balanced JSON object or an end token. Each
        generated token's probability is kept in :attr:`last_token_probs` (per suffix, ``(end offset in the
        text, probability)``)."""
        import torch

        model, device = self.model, self.device_name
        eos = self.eos_ids
        B = len(suffixes)
        P = len(prefix)
        out_ids: list[list[int]] = [[] for _ in range(B)]
        token_probs: list[list[tuple[int, float]]] = [[] for _ in range(B)]
        finished = [False] * B
        done = [False] * B
        with torch.inference_mode():
            cache, attention, last = self._prefill(prefix, suffixes)
            next_pos = torch.tensor([P + len(s) for s in suffixes], device=device)
            active = list(range(B))
            texts = list(starts)
            while True:
                top = last.float().softmax(-1).max(-1)
                tokens = top.indices.tolist()
                chosen = top.values.tolist()
                keep = []
                for row, b in enumerate(active):
                    t = tokens[row]
                    if t in eos:
                        done[b] = True
                        continue
                    out_ids[b].append(t)
                    texts[b] = starts[b] + self.tokenizer.decode(out_ids[b])
                    token_probs[b].append((len(texts[b]), chosen[row]))
                    if json_end(texts[b]) is not None:
                        finished[b] = done[b] = True
                        continue
                    if len(out_ids[b]) >= max_new[b]:
                        done[b] = True
                        continue
                    keep.append(row)
                if not keep:
                    break
                if len(keep) < len(active):
                    index = torch.tensor(keep, device=device)
                    cache.batch_select_indices(index)
                    attention = attention[index]
                    next_pos = next_pos[index]
                    tokens = [tokens[r] for r in keep]
                    active = [active[r] for r in keep]
                attention = torch.cat([attention, torch.ones((len(active), 1), dtype=torch.long, device=device)], 1)
                last = model(
                    input_ids=torch.tensor(tokens, device=device).unsqueeze(1),
                    attention_mask=attention,
                    position_ids=next_pos.unsqueeze(1),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                ).logits[:, -1]
                next_pos = next_pos + 1
        self.last_token_probs = token_probs
        return [(texts[b], len(out_ids[b]), finished[b]) for b in range(B)]


# --------------------------------------------------------------------------------------------------
# The extractor
# --------------------------------------------------------------------------------------------------


@dataclass
class Run:
    """What one description cost: wall time, prompt and generated tokens, and answers that did not parse."""

    seconds: float
    prefix_tokens: int
    question_tokens: int
    new_tokens: int
    unparsed: int
    truncated: int
    raw: dict[str, str] = field(repr=False, default_factory=dict)


class ModelExtractor:
    """An extractor (text to form-shaped dict) backed by a :class:`LocalModel`.

    Raw answers are memoised by text (``memo_size`` descriptions), and :meth:`variant` gives an extractor with
    other reading settings (grounding, attribution, a stricter gate) that shares the model and the memo, so
    every setting scores from one generation. ``prompt_version`` chooses the questions and how values are
    written (:data:`PROMPT_VERSIONS`); ``attribution`` (with grounding; on by default from version 2) drops an
    adult's number that only sentences about the other adult write; ``trust_gate`` keeps the object of a gated
    section answered after a yes even when it holds no value (for a model whose gate was trained);
    ``min_confidence`` drops a value whose least likely generated token is below it. :attr:`runs`
    records each generation (:class:`Run`)."""

    def __init__(
        self,
        model: str | LocalModel,
        *,
        grounding: bool = True,
        gate_threshold: float = ASKED_ABOVE,
        start_year: int | None = None,
        batch_size: int = 64,
        memo_size: int = 512,
        prompt_version: int = PROMPT_VERSION,
        attribution: bool | None = None,
        trust_gate: bool = False,
        min_confidence: float | None = None,
        _memo: OrderedDict | None = None,
        _runs: list | None = None,
    ):
        if gate_threshold < ASKED_ABOVE:
            raise ValueError(f"gate_threshold must be at least {ASKED_ABOVE}: lower ones were never asked")
        if prompt_version not in PROMPT_VERSIONS:
            raise ValueError(f"unknown prompt version {prompt_version!r}: one of {PROMPT_VERSIONS}")
        self.local = model if isinstance(model, LocalModel) else LocalModel(model)
        self.grounding = grounding
        self.gate_threshold = gate_threshold
        self.prompt_version = prompt_version
        self.attribution = prompt_version >= 2 if attribution is None else attribution
        self.trust_gate = trust_gate
        self.min_confidence = min_confidence
        if start_year is None:
            from life_model_gym.actions.spec_tools import START_YEAR

            start_year = START_YEAR
        self.start_year = start_year
        self.batch_size = batch_size
        self.memo_size = memo_size
        self.memo: OrderedDict[str, dict[str, str]] = _memo if _memo is not None else OrderedDict()
        self.runs: list[tuple[str, Run]] = _runs if _runs is not None else []

    def variant(
        self,
        *,
        grounding: bool,
        gate_threshold: float | None = None,
        attribution: bool | None = None,
        min_confidence: float | None = None,
    ) -> ModelExtractor:
        """The same model, prompts and memo with ``grounding`` (and ``gate_threshold``, ``attribution``) set."""
        return ModelExtractor(
            self.local,
            grounding=grounding,
            gate_threshold=self.gate_threshold if gate_threshold is None else gate_threshold,
            start_year=self.start_year,
            batch_size=self.batch_size,
            memo_size=self.memo_size,
            prompt_version=self.prompt_version,
            attribution=self.attribution if attribution is None else attribution,
            trust_gate=self.trust_gate,
            min_confidence=self.min_confidence if min_confidence is None else min_confidence,
            _memo=self.memo,
            _runs=self.runs,
        )

    def prompt_prefix(self, text: str) -> str:
        """The user turn's text before the question: the description and the year it is written in."""
        when = f"written in {self.start_year}; next year is {self.start_year + 1}"
        return f'Description ({when}):\n"""\n{text.strip()}\n"""\n\n'

    def system(self) -> str:
        return system_prompt(self.prompt_version).replace("{year}", str(self.start_year))

    def raw_answers(self, text: str) -> dict[str, str]:
        """Each section's raw answer text for ``text`` (generated once, then memoised)."""
        if text in self.memo:
            self.memo.move_to_end(text)
            return self.memo[text]
        local = self.local.load()
        began = time.perf_counter()
        before, after = local.prompt_parts(self.system(), self.prompt_prefix(text))
        prefix = local.encode(before)
        secs = sections(self.prompt_version)

        def fill(section: Section) -> tuple[list[int], int, str]:
            start = answer_start(section)
            return local.encode(question_text(section) + after) + local.encode(start), section.max_new_tokens, start

        raw: dict[str, str] = {}
        counts = {"question_tokens": 0, "new_tokens": 0, "truncated": 0}
        gated = [s for s in secs if s.gated]
        gates = [local.encode(gate_text(s) + after) for s in gated]
        counts["question_tokens"] += sum(len(x) for x in gates)
        probabilities: list[float] = []
        for at in range(0, len(gates), self.batch_size):
            probabilities += local.yes_probability(prefix, gates[at : at + self.batch_size])
        for s, p in zip(gated, probabilities, strict=True):
            raw[s.name + GATE] = f"{p:.6f}"
        asks = [(s.name, fill(s)) for s in secs if not s.gated or float(raw[s.name + GATE]) > ASKED_ABOVE]
        for name, text_ in self._generate(local, prefix, asks, counts):
            raw[name] = text_
        fills = [name for name in raw if not name.endswith((GATE, CONFIDENCE))]
        run = Run(
            seconds=time.perf_counter() - began,
            prefix_tokens=len(prefix),
            question_tokens=counts["question_tokens"],
            new_tokens=counts["new_tokens"],
            unparsed=sum(parse_answer(raw[name]) is None for name in fills),
            truncated=counts["truncated"],
            raw=raw,
        )
        self.runs.append((text, run))
        self.memo[text] = raw
        while len(self.memo) > self.memo_size:
            self.memo.popitem(last=False)
        return raw

    def _generate(
        self, local: LocalModel, prefix: list[int], asks: list[tuple[str, tuple[list[int], int, str]]], counts: dict
    ) -> list[tuple[str, str]]:
        out = []
        for at in range(0, len(asks), self.batch_size):
            chunk = asks[at : at + self.batch_size]
            suffixes, bounds, starts = zip(*(a[1] for a in chunk), strict=True)
            results = local.generate(prefix, list(suffixes), list(bounds), list(starts))
            probs = getattr(local, "last_token_probs", None)
            counts["question_tokens"] += sum(len(x) for x in suffixes)
            for n, ((name, (_, bound, start)), (text, new, finished)) in enumerate(zip(chunk, results, strict=True)):
                counts["new_tokens"] += new
                counts["truncated"] += bool(start) and not finished
                out.append((name, text))
                if probs is not None and n < len(probs):
                    out.append((name + CONFIDENCE, json.dumps([[a, round(b, 4)] for a, b in probs[n]])))
        return out

    def answers(self, text: str) -> dict[str, dict[str, Any] | None]:
        """Each section's parsed answer (``None`` where it did not parse); a section whose gate is not above
        :attr:`gate_threshold` is absent. With :attr:`min_confidence`, a value whose least likely token was
        less likely than that is taken as not given (null)."""
        raw = self.raw_answers(text)
        out = {}
        for name, answer in raw.items():
            if name.endswith((GATE, CONFIDENCE)) or float(raw.get(name + GATE, 1.0)) <= self.gate_threshold:
                continue
            parsed = parse_answer(answer)
            if parsed is not None and self.min_confidence and name + CONFIDENCE in raw:
                parsed = drop_unsure(parsed, answer, json.loads(raw[name + CONFIDENCE]), self.min_confidence)
            out[name] = parsed
        return out

    def __call__(self, text: str) -> dict[str, Any]:
        return assemble(
            self.answers(text),
            text,
            grounding=self.grounding,
            start_year=self.start_year,
            version=self.prompt_version,
            attribution=self.attribution,
            trust_gate=self.trust_gate,
        )


class _Named:
    """A named extractor that builds its :class:`ModelExtractor` on first call; the extractors of one model and
    prompt version share the loaded model and the memo of raw answers."""

    _shared: ClassVar[dict[tuple[str, int], ModelExtractor]] = {}

    def __init__(self, model: str, grounding: bool, prompt_version: int = 1):
        self.model = model
        self.grounding = grounding
        self.prompt_version = prompt_version
        self.__name__ = (
            model.replace(".", "_").replace("-", "_")
            + ("" if prompt_version == 1 else f"_v{prompt_version}")
            + ("" if grounding else "_ungrounded")
        )

    def extractor(self) -> ModelExtractor:
        key = (self.model, self.prompt_version)
        base = self._shared.get(key)
        if base is None:
            base = self._shared[key] = ModelExtractor(self.model, prompt_version=self.prompt_version)
        return base.variant(grounding=self.grounding)

    def __call__(self, text: str) -> dict[str, Any]:
        return self.extractor()(text)


def model_extractor(
    model: str, *, grounding: bool = True, device: str | None = None, prompt_version: int = PROMPT_VERSION
) -> Callable[[str], Any]:
    """An extractor for ``model`` (a short name of :data:`MODELS` or a cached repository id)."""
    return ModelExtractor(LocalModel(model, device=device), grounding=grounding, prompt_version=prompt_version)


# Prompt version 1 (the scores first published for these models).
qwen2_5_1_5b = _Named("qwen2.5-1.5b", True)
qwen2_5_1_5b_ungrounded = _Named("qwen2.5-1.5b", False)
qwen2_5_0_5b = _Named("qwen2.5-0.5b", True)
qwen2_5_0_5b_ungrounded = _Named("qwen2.5-0.5b", False)
smollm2_135m = _Named("smollm2-135m", True)
smollm2_135m_ungrounded = _Named("smollm2-135m", False)
# Prompt version 2: values as written, children one at a time, the attribution check.
qwen2_5_1_5b_v2 = _Named("qwen2.5-1.5b", True, 2)
qwen2_5_1_5b_v2_ungrounded = _Named("qwen2.5-1.5b", False, 2)
