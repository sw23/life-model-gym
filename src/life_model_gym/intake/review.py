# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""A review stage between extraction and the form builder: the draft's values read back for confirmation.

:func:`draft_items` turns an extractor's draft into **items**, one per filled leaf of the form (a value, an
object's presence, a list's count). Each item carries:

* the **quote**: the sentence of the description that supports it (the words the model copied, or the sentence
  writing its number, its category or its subject), or ``None`` when no sentence does, itself a warning sign;
* the signals known at run time: the model's probability for the value's tokens and for its section's gate;
  whether it is the other adult's twin of a value (the same field with the same value for both adults), a
  child's field, a split balance (a 401(k)'s pre-tax and Roth parts), a field of the kinds the model fills by
  analogy when the text leaves them out (a spouse's retirement age, marketplace cover, a retiree's final pay,
  a sex, a work status, a planned home's property tax), whether the quote names what its section is about
  (a mortgage's payments left quoted from the car loan's sentence is off topic), and the field's impact (a
  default the ablation found to move the advice: :data:`~life_model_gym.intake.form.ASKED`);
* a **priority** from those signals (:func:`priority`; fixed weights, not fitted to any scored households).

:func:`review` shows the items in priority order to a **confirmer**, a callable from an item to a
:class:`Decision`: keep the value, correct it, or reject it as not stated (the leaf, and anything under it, is
removed, so a required field rejected is asked for by :func:`~life_model_gym.intake.form.form_to_spec`). With a budget
only the first ``budget`` items are shown and the rest are kept as drafted. Confirmers:
:func:`oracle_confirmer` (answers from a description's expected form; for measurement and tests) and
:func:`terminal_confirmer` (a read-back for a person at a terminal, offline; input and output are injectable).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import model_extractor as mx
from . import written
from .form import (
    ASKED,
    IntakeForm,
    field_kind,
    flatten,
    form_from_dict,
    form_to_dict,
    form_to_spec,
    generic_path,
    unflatten,
    values_match,
)

#: Fields the fine-tuned model was measured to fill by analogy when the text leaves them out (generic paths).
ANALOGY_FIELDS = frozenset(
    {
        "adults[].retirement_age",
        "adults[].early_retirement_age",
        "adults[].sex",
        "adults[].work",
        "adults[].marketplace_plan",
        "adults[].marketplace_plan.start_age",
        "adults[].marketplace_plan.covered_now",
        "adults[].social_security.final_pay_annual",
        "plans.home_purchase.property_tax_pct",
        "housing.down_payment",
    }
)
#: Balances the text often gives as a total and a part.
SPLIT_FIELDS = frozenset({"adults[].k401.pretax_balance", "adults[].k401.roth_balance"})

#: The weight of each signal in :func:`priority`.
WEIGHTS = {
    "unsure": 2.0,  # times one less the value's least likely token's probability
    "gate": 1.0,  # times one less the section gate's probability
    "no_quote": 1.0,
    "twin": 0.8,
    "child": 0.5,
    "split": 0.5,
    "analogy": 0.5,
    "impact": 0.3,
    "presence": 0.2,
    "off_topic": 0.8,
}


@dataclass
class Item:
    """One filled leaf of a draft, to be confirmed."""

    path: str
    value: Any
    quote: str | None
    section: str | None = None
    confidence: float | None = None
    gate: float | None = None
    signals: tuple[str, ...] = ()
    priority: float = 0.0

    @property
    def label(self) -> str:
        """The field in words (``adults[1].retirement_age``: "second adult: retirement age")."""
        return field_label(self.path)


@dataclass(frozen=True)
class Decision:
    """A confirmer's answer: ``keep``, ``correct`` (with ``value``) or ``reject`` (not stated)."""

    kind: str
    value: Any = None


KEEP = Decision("keep")
REJECT = Decision("reject")


@dataclass
class Review:
    """What a review did: the reviewed form, and each item shown with the decision taken."""

    form: dict[str, Any]
    shown: list[tuple[Item, Decision]] = field(default_factory=list)

    @property
    def corrections(self) -> int:
        return sum(1 for _, d in self.shown if d.kind != "keep")


# --------------------------------------------------------------------------------------------------
# Labels and the section a leaf came from
# --------------------------------------------------------------------------------------------------

_ORDINAL = ("first", "second", "third", "fourth", "fifth")


def field_label(path: str) -> str:
    """A leaf path in words: ``adults[1].k401.pretax_balance`` is "second adult: 401(k) pre-tax balance"."""
    parts = []
    for step in path.split("."):
        m = re.fullmatch(r"([a-z_0-9]+)(?:\[([^\]]+)\])?", step)
        if m is None:
            parts.append(step)
            continue
        name, sub = m.groups()
        words = {"k401": "401(k)", "ira": "IRA", "hsa": "HSA", "pct": "%", "annual": "a year", "monthly": "a month"}
        text = " ".join(words.get(w, w) for w in name.split("_"))
        if name == "adults" and sub is not None:
            text = f"{_ORDINAL[int(sub)]} adult"
        elif name == "children" and sub is not None:
            text = f"{_ORDINAL[int(sub)] if int(sub) < len(_ORDINAL) else sub} child"
        elif sub is not None:
            text += f" ({sub.replace('_', ' ')})"
        parts.append(text)
    return parts[0] + (": " + " ".join(parts[1:]) if len(parts) > 1 else "")


def _section_of(path: str, version: int) -> tuple[mx.Section | None, str | None]:
    """The section a leaf is answered in, and the key of its answer."""
    from .model_extractor import section_base

    if path in ("adults.count", "children.count", "debts.count", "state"):
        household = next(s for s in mx.sections(version) if s.name == "household")
        key = {"adults.count": "adults", "children.count": "children_count", "debts.count": "no_debts"}.get(path, path)
        return household, key
    best, best_base = None, ""
    for s in mx.sections(version):
        base = section_base(s)
        if base and (path.startswith(base) or path == base[:-1]) and len(base) > len(best_base):
            best, best_base = s, base
    if best is None:
        return None, None
    rest = path[len(best_base) :] if path.startswith(best_base) else ""
    key = re.split(r"[.\[]", rest)[0] if rest else None
    return best, key


# --------------------------------------------------------------------------------------------------
# Support: the sentence a value comes from
# --------------------------------------------------------------------------------------------------


#: Words a description uses for a category's value.
CATEGORY_WORDS = {
    "male": ("man", "husband", "male", "he", "his", "him", "dad", "father", "guy"),
    "female": ("woman", "wife", "female", "she", "her", "mom", "mother"),
    "employee": ("job", "salary", "employer", "employed", "works", "work", "earn", "earns", "paycheck"),
    "self_employed": ("self-employed", "business", "myself", "themselves", "profit", "nets", "clears"),
    "not_working": ("not working", "doesn't work", "isn't employed", "stays home", "at home", "not employed"),
    "retired": ("retired", "retire"),
    "own": ("own", "owns", "owned", "worth", "paid off", "mortgage", "sell"),
    "rent": ("rent", "rents", "renting"),
    "laid_off": ("laid off", "layoff"),
    "closes_business": ("close the business",),
    "leaves": ("leave",),
    "cd": ("cd",),
    "treasury": ("treasuries", "treasury"),
    "i_bond": ("i bonds", "i bond"),
    "bond_fund": ("bond fund",),
    "credit_card": ("card",),
    "car_loan": ("car loan", "auto loan"),
    "student_loan": ("student loan",),
    "term": ("term",),
    "whole": ("whole life",),
}


def _prefixes(words: frozenset[str]) -> frozenset[str]:
    return frozenset(w[:4] for w in words)


def _mentions(sentence: str, value: str) -> bool:
    low = sentence.lower()
    words = CATEGORY_WORDS.get(value, ()) + (value.replace("_", " "), value)
    return any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low) for w in words)


def support(
    path: str, value: Any, raw: Any, text: str, g: mx.Grounding, section: mx.Section | None, *, start_year: int = 2026
) -> str | None:
    """The sentence of ``text`` that supports a filled leaf, or ``None``: the sentence holding the answer's
    words when they were copied; else, among the sentences that write its number (an amount or percentage also
    converted within the sentence), name its category (:data:`CATEGORY_WORDS`) or state a zero, the one sharing
    most words with the field and its section. A sentence sharing no word with them is no support."""
    pieces = [(s.strip(), own) for s, (own, _) in zip(mx._SENTENCE.split(text), g.sentences, strict=True)]
    pieces = [(s, own) for s, own in pieces if s]
    sentences = [s for s, _ in pieces]
    kind = field_kind(path)
    name = re.split(r"[.\[]", path.split(".")[-1])[0]
    words = mx.stems_written(name.replace("_", " "))
    if section is not None:
        words |= mx.stems_written(section.subject.split(": ", 1)[-1])
        for q in section.questions:
            if q.name == name:
                words |= mx.stems_written(q.doc)
            for sub in q.item or ():
                if sub.name == name:
                    words |= mx.stems_written(q.doc + " " + sub.doc)
    words = _prefixes(words)
    first_person = not re.search(r"\bAdult [12]\b", text)
    adult = section.adult if section is not None else None
    if isinstance(raw, str) and len(raw) > 1:
        needle = mx._normal(raw)
        for s in sentences:
            if needle in mx._normal(s):
                return s
    numeric = kind in ("amount", "pct", "int", "age", "count") and isinstance(value, (int, float))
    candidates: list[str] = []
    if numeric and not isinstance(value, bool):
        targets = [float(value)] + ([float(n)] if (n := written.number(raw)) is not None else [])
        if value == 0:
            candidates = [s for s in sentences if mx._ZERO.search(s.lower())]
        elif value == 100 and kind == "pct":
            candidates = [s for s in sentences if re.search(r"\b(all|everything|entirely|same|100)\b", s.lower())]
        else:
            for s, own in pieces:
                pool = own if kind in ("amount", "pct") else mx.written_numbers(s, start_year)[0]
                if any(mx._close_to_any(t, pool, approximate=kind in ("amount", "pct")) for t in targets):
                    candidates.append(s)
    elif kind == "category" and isinstance(value, str):
        if path == "state":
            from .names import STATE_NAMES

            full = STATE_NAMES.get(value, "").lower().removeprefix("the ")
            return next((s for s in sentences if (full and full in s.lower()) or re.search(rf"\b{value}\b", s)), None)
        candidates = [s for s in sentences if _mentions(s, value)]
    else:
        candidates = sentences

    def overlap(sentence: str) -> int:
        n = len(words & _prefixes(mx.stems_written(sentence)))
        if adult is not None:
            who = mx.sentence_subjects(sentence, first_person)
            n += 1 if who is not None and adult in who else 0
        return n

    scored = [(overlap(s), -n, s) for n, s in enumerate(candidates)]
    scored = [x for x in scored if x[0] > 0]
    return max(scored)[2] if scored else None


# --------------------------------------------------------------------------------------------------
# Items and priority
# --------------------------------------------------------------------------------------------------


def priority(item: Item) -> float:
    """An item's priority from the signals it carries (:data:`WEIGHTS`): higher is shown first."""
    score = 0.0
    if item.confidence is not None:
        score += WEIGHTS["unsure"] * (1.0 - item.confidence)
    if item.gate is not None:
        score += WEIGHTS["gate"] * (1.0 - item.gate)
    for signal in item.signals:
        score += WEIGHTS.get(signal, 0.0)
    return score


def topic_words(section: mx.Section | None) -> frozenset[str]:
    """The words naming what a gated section is about ("mortgage", "pension", "car loan", "child"), as 4-letter
    stems; empty for the household's and each adult's own facts (whose subject is a person)."""
    if section is None or not section.gated:
        return frozenset()
    subject = section.subject.split(": ", 1)[-1]
    if "only the " in subject:
        subject = subject.split("only the ", 1)[1].split(",")[0]
    return _prefixes(mx.stems_written(subject))


def _signals(
    path: str, value: Any, flat: Mapping[str, Any], quote: str | None, section: mx.Section | None = None
) -> tuple[str, ...]:
    out = []
    g = generic_path(path)
    if quote is None:
        out.append("no_quote")
    else:
        topic = topic_words(section)
        if topic and not topic & _prefixes(mx.stems_written(quote)):
            out.append("off_topic")
    m = re.match(r"adults\[(\d)\]\.(.+)$", path)
    if m:
        twin = f"adults[{1 - int(m.group(1))}].{m.group(2)}"
        if twin in flat and flat[twin] == value and field_kind(path) not in ("structure", "count"):
            out.append("twin")
    if g.startswith("children"):
        out.append("child")
    if g in SPLIT_FIELDS:
        out.append("split")
    if g in ANALOGY_FIELDS:
        out.append("analogy")
    if g in ASKED or g.replace("[]", "") in ASKED:
        out.append("impact")
    if field_kind(path) == "structure":
        out.append("presence")
    return tuple(out)


def draft_items(extractor: Any, text: str) -> tuple[dict[str, Any], list[Item]]:
    """The extractor's draft of ``text`` and its items, highest priority first. A
    :class:`~life_model_gym.intake.model_extractor.ModelExtractor` adds its token and gate probabilities to the
    signals; any other extractor (the pattern matcher) gives items with quotes and field signals only."""
    draft = extractor(text)
    if isinstance(extractor, mx.ModelExtractor):
        raw = extractor.raw_answers(text)
        return draft, items_for(draft, text, raw=raw, version=extractor.prompt_version, start_year=extractor.start_year)
    from life_model_gym.actions.spec_tools import START_YEAR

    return draft, items_for(draft, text, raw=None, version=mx.PROMPT_VERSION, start_year=START_YEAR)


def items_for(
    draft: Mapping[str, Any], text: str, *, raw: Mapping[str, str] | None, version: int, start_year: int
) -> list[Item]:
    """The items of a draft (see :func:`draft_items`); ``raw`` is a model's raw answers, or ``None``."""
    raw = raw or {}
    g = mx.Grounding.of(text, start_year)
    flat = flatten(form_from_dict(draft)) if draft else {}
    parsed: dict[str, Any] = {}
    items = []
    for path, value in flat.items():
        section, key = _section_of(path, version)
        answer_raw = confidence = gate = None
        if section is not None:
            if section.name not in parsed:
                parsed[section.name] = mx.parse_answer(raw.get(section.name, "")) if section.name in raw else None
            answer = parsed[section.name] or {}
            answer_raw = answer.get(key) if key else None
            if isinstance(answer_raw, list):
                answer_raw = None
            gate = float(raw[section.name + mx.GATE]) if section.name + mx.GATE in raw else None
            probs = raw.get(section.name + mx.CONFIDENCE)
            if probs and key and section.name in raw:
                span = mx.value_spans(raw[section.name]).get(key)
                if span is not None:
                    start, end = span
                    inside = [p for offset, p in json.loads(probs) if start < offset <= end + 1]
                    confidence = min(inside) if inside else None
        quote = support(path, value, answer_raw, text, g, section, start_year=start_year)
        items.append(Item(path, value, quote, section.name if section else None, confidence, gate))
    by_path = {i.path: i for i in items}
    for item in items:
        if field_kind(item.path) in ("structure", "count"):
            under = [
                i.quote for p, i in by_path.items() if p.startswith((item.path + ".", item.path + "[")) and i.quote
            ]
            if under:
                item.quote = under[0]
            elif item.path.endswith(".count") and item.quote is None:
                base = item.path[: -len(".count")]
                under = [i.quote for p, i in by_path.items() if p.startswith(base + "[") and i.quote]
                item.quote = under[0] if under else None
    sections = {s.name: s for s in mx.sections(version)}
    for item in items:
        item.signals = _signals(item.path, item.value, flat, item.quote, sections.get(item.section or ""))
        item.priority = priority(item)
    items.sort(key=lambda i: (-i.priority, i.path))
    return items


# --------------------------------------------------------------------------------------------------
# The review
# --------------------------------------------------------------------------------------------------


def _remove(leaves: dict[str, Any], path: str) -> None:
    for p in [p for p in leaves if p == path or p.startswith((path + ".", path + "["))]:
        del leaves[p]
    if path.endswith(".count"):
        base = path[: -len(".count")]
        for p in [p for p in leaves if p.startswith(base + "[")]:
            del leaves[p]


def review(
    draft: Mapping[str, Any], items: Sequence[Item], confirmer: Callable[[Item], Decision], *, budget: int | None = None
) -> Review:
    """Show ``items`` (in their order) to ``confirmer``, at most ``budget`` of them, and apply its decisions to
    the draft: a correction sets the value, a rejection removes the leaf and everything under it. Items under a
    leaf already removed are not shown. The result validates (whatever it refuses is removed)."""
    leaves = dict(flatten(form_from_dict(draft))) if draft else {}
    shown: list[tuple[Item, Decision]] = []
    for item in items:
        if budget is not None and len(shown) >= budget:
            break
        if item.path not in leaves:
            continue
        decision = confirmer(item)
        shown.append((item, decision))
        if decision.kind == "reject":
            _remove(leaves, item.path)
        elif decision.kind == "correct":
            leaves[item.path] = decision.value
    try:
        form = form_to_dict(unflatten(leaves))
    except (KeyError, TypeError, ValueError):
        form = dict(draft)
    return Review(mx.repair(form), shown)


def confirm_draft(
    extractor: mx.ModelExtractor, text: str, confirmer: Callable[[Item], Decision], *, budget: int | None = None
):
    """Extraction, review and the form builder: the reviewed form's :class:`~life_model_gym.intake.form.IntakeResult`
    (whose missing list asks for every required field rejected or never stated) and the :class:`Review`."""
    draft, items = draft_items(extractor, text)
    done = review(draft, items, confirmer, budget=budget)
    return form_to_spec(form_from_dict(done.form)), done


# --------------------------------------------------------------------------------------------------
# Confirmers
# --------------------------------------------------------------------------------------------------


def oracle_confirmer(expected: IntakeForm) -> Callable[[Item], Decision]:
    """A confirmer answering from a description's expected form: keep a value it states (within the harness's
    tolerances), correct one it states otherwise, reject one it does not state."""
    want = flatten(expected)

    def confirm(item: Item) -> Decision:
        if item.path not in want:
            return REJECT
        if values_match(field_kind(item.path), item.value, want[item.path]):
            return KEEP
        return Decision("correct", want[item.path])

    return confirm


def parse_reply(path: str, reply: str, *, start_year: int = 2026) -> Any:
    """A typed correction as the field's value, read like an answer written as in a description ("$2,500 a
    month", "in 20 years", "yes"); ``None`` when it cannot be read."""
    kind = field_kind(path)
    text = reply.strip()
    if kind == "bool" or kind == "structure":
        low = text.lower()
        return True if low in ("yes", "true", "y") else False if low in ("no", "false") else None
    if kind == "category":
        q = _question_for(path)
        return mx.coerce(q, text) if q is not None else None
    if kind == "count":
        n = written.number(text)
        return int(n) if n is not None and float(n).is_integer() and n >= 0 else None
    q = _question_for(path)
    if q is None:
        return None
    return mx.coerce_written(q, text, start_year=start_year)


def _question_for(path: str) -> mx.Question | None:
    name = re.split(r"[.\[]", path.split(".")[-1])[0]
    for version in mx.PROMPT_VERSIONS[::-1]:
        section, _ = _section_of(path, version)
        if section is None:
            continue
        for q in section.questions:
            if q.name == name:
                return q
            if q.kind == "list" and q.item:
                for sub in q.item:
                    if sub.name == name:
                        return sub
    return None


def terminal_confirmer(
    read: Callable[[str], str] = input, write: Callable[[str], None] = print, *, start_year: int = 2026
) -> Callable[[Item], Decision]:
    """A read-back for a person at a terminal: each item as "second adult: retirement age = 65, from: '...'";
    Enter (or "y") keeps it, "n" says it was not stated, anything else is the right value (asked again until it
    can be read)."""

    def confirm(item: Item) -> Decision:
        source = f"from: '{item.quote}'" if item.quote else "no sentence in the description says this"
        write(f"{item.label} = {item.value!r}, {source}")
        while True:
            reply = read("Enter to keep, n if not stated, or the right value: ").strip()
            if reply.lower() in ("", "y", "yes"):
                return KEEP
            if reply.lower() in ("n", "no"):
                return REJECT
            value = parse_reply(item.path, reply, start_year=start_year)
            if value is not None:
                return Decision("correct", value)
            write(f"could not read {reply!r} as a value for {item.label}")

    return confirm


__all__ = [
    "ANALOGY_FIELDS",
    "KEEP",
    "REJECT",
    "SPLIT_FIELDS",
    "WEIGHTS",
    "Decision",
    "Item",
    "Review",
    "confirm_draft",
    "draft_items",
    "field_label",
    "oracle_confirmer",
    "parse_reply",
    "priority",
    "review",
    "support",
    "terminal_confirmer",
]


# --------------------------------------------------------------------------------------------------
# A read-back at a terminal
# --------------------------------------------------------------------------------------------------


def read_back(
    extractor: mx.ModelExtractor,
    text: str,
    *,
    budget: int | None = 25,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
):
    """The review at a terminal: the draft's items read back in priority order (at most ``budget``), then the
    questions the form builder still asks; the :class:`~life_model_gym.intake.form.IntakeResult` and the
    :class:`Review`."""
    confirmer = terminal_confirmer(read, write, start_year=extractor.start_year)
    result, done = confirm_draft(extractor, text, confirmer, budget=budget)
    write(f"{len(done.shown)} values checked, {done.corrections} changed.")
    if result.missing:
        write("Still to answer:")
        for m in result.missing:
            write(f"- {m.question}")
    return result, done


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m life_model_gym.intake.review DESCRIPTION.txt [--budget N]``: draft the form of a description with
    the selected adapter (local and offline) and read it back for confirmation at the terminal. The description is
    an inference-time input, so it may lie in a private directory; nothing is written."""
    import argparse

    from life_model_gym.guards import network_disabled

    parser = argparse.ArgumentParser(prog="python -m life_model_gym.intake.review")
    parser.add_argument("description", help="a text file holding the description")
    parser.add_argument("--budget", type=int, default=25, help="the most values to read back (0 for all)")
    args = parser.parse_args(argv)
    try:
        text = Path(args.description).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        print(f"error: {error}")
        return 2
    from .adapter import finetuned_extractor

    with network_disabled():
        read_back(finetuned_extractor(), text, budget=args.budget or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
