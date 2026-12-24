# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""From a plain-language description to advice, on this machine: ``python -m life_model_gym.intake FILE``.

The stages, each handing over to the next through that stage's public function:

1. **Read** the description. It is the household being advised, an inference-time input, so it may lie in a private
   directory (as may ``--resume``); it is read, never written, and nothing of it is kept unless ``--save`` or
   ``--out`` asks. The synthetic-only rule (:func:`~life_model_gym.guards.require_synthetic_source`) is for training,
   evaluation and data generation, which this command never does.
2. **Draft** the form with the selected adapter (:func:`~life_model_gym.intake.adapter.finetuned_extractor`), or with
   ``--extractor pattern`` the pattern matcher (no model is loaded).
3. **Review** the draft (:mod:`life_model_gym.intake.review`): the top 25 items in priority order by default
   (``--review N``, ``--review all``), each read back with the sentence it came from. Skipping the review needs
   ``--unattended``, which prints a warning that the values were not confirmed.
4. **Questions**: every field the form builder (:func:`~life_model_gym.intake.form.form_to_spec`) still requires is
   asked, one at a time, with its listed default shown where one applies (Enter accepts it). The defaults the
   builder lists for everything else not stated are then shown; Enter accepts them all, or a number answers one.
5. **Build** the household spec.
6. **Advise** (:func:`life_model_gym.baselines.adviser.advise.advise`) and print the report, after a summary of where
   every value came from: confirmed or corrected by the person, answered by them, a listed default they accepted, or
   (only when the review did not reach it) drafted from the description and not confirmed.

Nothing leaves the machine: the session runs under :func:`~life_model_gym.guards.network_disabled`, and a report
(``--out``) or a saved session (``--save``) is written only where the adviser writes reports
(:func:`life_model_gym.baselines.adviser.advise.check_output_path`: outside the repository, or under a git-ignored
directory). A saved session (after the review, and after the questions) is resumed with ``--resume FILE`` so nothing is
asked twice; it is refused for another description.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from life_model_gym.oracle.limits import add_limit_arguments, limits_from_arguments

from . import review as rv
from . import written
from .form import (
    CONVENTIONS,
    FormError,
    IntakeResult,
    asked_defaults,
    field_kind,
    flatten,
    form_from_dict,
    form_to_dict,
    form_to_spec,
    generic_path,
    unflatten,
)

#: Where each value of the final form came from, as the summary says it.
CONFIRMED = "confirmed by you"
CORRECTED = "corrected by you"
ANSWERED = "answered by you"
DEFAULT = "listed default you accepted"
UNREVIEWED = "drafted from your description, not confirmed"
SOURCES = (CONFIRMED, CORRECTED, ANSWERED, DEFAULT, UNREVIEWED)

SESSION_VERSION = 1
#: The review budget unless asked otherwise.
DEFAULT_REVIEW = 25


class SessionError(RuntimeError):
    """A session that cannot go on (a missing or mismatched adapter, a saved session for another description);
    the message says what to do."""


# --------------------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------------------


@dataclass
class State:
    """Everything a session has settled, so a saved one resumes without asking again."""

    text_sha256: str
    extractor: str
    stage: str = "start"  # start, reviewed, answered
    form: dict[str, Any] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    accepted: list[str] = field(default_factory=list)
    listed_defaults: list[dict[str, Any]] = field(default_factory=list)
    reviewed: int = 0
    corrections: int = 0
    unattended: bool = False
    seconds: dict[str, float] = field(default_factory=dict)
    version: int = SESSION_VERSION

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> State:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise SessionError(f"not a saved session (invalid JSON: {error})") from None
        if not isinstance(data, dict):
            raise SessionError("not a saved session")
        if data.get("version") != SESSION_VERSION:
            raise SessionError(f"a saved session of version {data.get('version')!r}; this code reads {SESSION_VERSION}")
        try:
            return cls(**data)
        except TypeError as error:
            raise SessionError(f"not a saved session ({error})") from None


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------------
# Extractors
# --------------------------------------------------------------------------------------------------


def make_extractor(name: str) -> Callable[[str], Any]:
    """The draft's extractor: ``model`` (the selected adapter) or ``pattern`` (the pattern matcher). A missing or
    mismatched adapter raises :class:`SessionError` naming ``--extractor pattern``."""
    if name == "pattern":
        from .extractors import pattern_extractor

        return pattern_extractor
    if name != "model":
        raise SessionError(f"unknown extractor {name!r}: use model or pattern")
    from .adapter import SELECTED, AdapterMismatch, finetuned_extractor

    try:
        return finetuned_extractor(SELECTED)
    except AdapterMismatch as error:
        raise SessionError(
            f"{error}. Run with --extractor pattern to draft with the pattern matcher instead."
        ) from None


def draft(extractor: Callable[[str], Any], text: str) -> tuple[dict[str, Any], list[rv.Item]]:
    """The draft and its review items; a model that cannot be loaded raises :class:`SessionError`."""
    from .model_extractor import ModelNotCached

    try:
        return rv.draft_items(extractor, text)
    except (ModelNotCached, ImportError, OSError) as error:
        raise SessionError(
            f"the model could not be loaded ({error}). Run with --extractor pattern to draft with the pattern "
            "matcher instead."
        ) from None


# --------------------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------------------


def review_stage(
    state: State, draft_form: Mapping[str, Any], items: Sequence[rv.Item], confirmer, budget: int | None
) -> None:
    """Show the first ``budget`` items (all with ``None``; none with 0, unattended) and record each value's
    source."""
    if budget == 0:
        done = rv.Review(dict(draft_form), [])
    else:
        done = rv.review(draft_form, items, confirmer, budget=budget)
    decided = {item.path: d for item, d in done.shown}
    sources = {}
    for path in flatten(form_from_dict(done.form)) if done.form else {}:
        d = decided.get(path)
        sources[path] = UNREVIEWED if d is None else CORRECTED if d.kind == "correct" else CONFIRMED
    state.form, state.sources = done.form, sources
    state.reviewed, state.corrections = len(done.shown), done.corrections
    state.unattended = budget == 0
    state.stage = "reviewed"


@dataclass(frozen=True)
class Answer:
    """An answer to a question: leaves to set, or ``default`` (accept the listed default)."""

    leaves: Mapping[str, Any] = field(default_factory=dict)
    default: bool = False


_DEBT_WORDS = {"car_loan": ("car", "auto"), "credit_card": ("card", "credit"), "student_loan": ("student",)}
_NONE = re.compile(r"^\s*(none|no|nothing|0|zero|n/a)\s*\.?\s*$", re.IGNORECASE)


def read_answer(path: str, reply: str, *, start_year: int = 2026) -> Answer | None:
    """A typed answer to the question for ``path`` as the leaves it sets, or ``None`` when it cannot be read: a
    value read like one written in a description ("$2,500 a month", "in 20 years"); for a list, how many
    ("2", "none"), for debts their kinds ("a car loan and a credit card"), or for an employer's match its percent and
    the share of pay it applies to ("50% up to 6%"); for the stock and bond mix
    ("60/40", "70% stocks"); for marketplace cover its premium a year; for the housing, "rent" or "own"."""
    text = reply.strip()
    g = generic_path(path)
    kind = field_kind(path)
    if g == "debts":
        if _NONE.match(text):
            return Answer({"debts.count": 0})
        kinds = [k for k, words in _DEBT_WORDS.items() if any(w in text.lower() for w in words)]
        return Answer({f"debts[{k}].kind": k for k in kinds}) if kinds else None
    if kind == "list":
        if _NONE.match(text):
            return Answer({f"{path}.count": 0})
        n = written.number(text)
        if g == "adults[].k401.match":
            # "50% up to 6% of pay", "100 on 4": the rate, then the share of pay it applies to.
            rates = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
            if len(rates) == 2 and 0 < rates[1] <= 100:
                return Answer({f"{path}[0].match_pct": rates[0], f"{path}[0].up_to_pay_pct": rates[1]})
            return None
        if g == "children" and n is not None and float(n).is_integer() and 0 <= n <= 10:
            return Answer({"children.count": int(n)})
        return None
    if g == "allocation":
        numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
        if not numbers or not 0 <= numbers[0] <= 100:
            return None
        bonds = numbers[1] if len(numbers) > 1 else 100 - numbers[0]
        return Answer({"allocation.equity_pct": numbers[0], "allocation.bond_pct": bonds})
    if g == "adults[].marketplace_plan":
        value = written.amount(text, "premium_annual")
        return Answer({f"{path}.premium_annual": value}) if value is not None else None
    if g == "housing":
        low = text.lower()
        choice = "rent" if "rent" in low else "own" if "own" in low else None
        return Answer({"housing.kind": choice}) if choice else None
    value = rv.parse_reply(path, text, start_year=start_year)
    if value is None:
        if _NONE.match(text) and kind in ("amount", "pct"):
            return Answer({path: 0})
        return None
    return Answer({path: value})


def terminal_answerer(
    read: Callable[[str], str] = input, write: Callable[[str], None] = print, *, start_year: int = 2026
) -> Callable[[str, str, Any], Answer]:
    """Ask one question at a time: the question, then its listed default when one applies (Enter accepts it);
    asked again until the answer can be read."""

    def answer(path: str, question: str, default: Any) -> Answer:
        write(question)
        if default is not None:
            write(f"  (Enter for the listed default: {_default_words(default)})")
        while True:
            reply = read("> ")
            if not reply.strip():
                if default is not None:
                    return Answer(default=True)
                write("  An answer is needed here.")
                continue
            got = read_answer(path, reply, start_year=start_year)
            if got is not None:
                return got
            write(f"  Could not read {reply.strip()!r}; please answer again.")

    return answer


def oracle_answerer(truth: Any) -> Callable[[str, str, Any], Answer]:
    """Answers from a household's complete form (``spec_to_form`` of its spec): the field's value and everything
    under it; for something the household does not have, its listed default when one applies, else "none" (an
    empty list, or 0). For measurement and tests."""
    leaves = flatten(truth)

    def answer(path: str, question: str, default: Any) -> Answer:
        given = {p: v for p, v in leaves.items() if p == path or p.startswith((path + ".", path + "["))}
        if given:
            return Answer(given)
        if default is not None:
            return Answer(default=True)
        if field_kind(path) == "list":
            return Answer({f"{path}.count": 0})
        return Answer({path: 0})

    return answer


def _default_words(assumption: Any) -> str:
    if getattr(assumption, "kind", "value") == "absent":
        return f"none ({assumption.note})"
    if assumption.value is None:
        return assumption.note
    return f"{assumption.value!r} ({assumption.note})"


def _set(leaves: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(leaves)
    for path, value in updates.items():
        out[path] = value
        parts = path.split(".")
        for n in range(1, len(parts)):
            parent = ".".join(parts[:n])
            if field_kind(parent) == "structure":
                out.setdefault(parent, True)
    return out


def question_stage(state: State, answerer: Callable[[str, str, Any], Answer], *, rounds: int = 60) -> IntakeResult:
    """Ask every required field the form builder still lacks, one at a time (new questions an answer raises
    are asked too), and record each answer's source; the builder's result once nothing is missing."""
    for _ in range(rounds):
        form = form_from_dict(state.form)
        result = form_to_spec(form, accept_defaults=state.accepted)
        if not result.missing:
            state.stage = "answered"
            return result
        defaults = asked_defaults(form)
        m = result.missing[0]
        got = answerer(m.field, m.question, defaults.get(m.field))
        if got.default and m.field in defaults:
            state.accepted.append(m.field)
            continue
        leaves = _set(flatten(form), got.leaves)
        try:
            candidate = form_to_dict(unflatten(leaves))
            form_from_dict(candidate)
        except (FormError, KeyError, TypeError, ValueError):
            continue
        state.form = candidate
        for path in got.leaves:
            state.sources[path] = ANSWERED
    raise SessionError("the questions did not settle the form; the saved session can be resumed")


def listed_defaults_stage(
    state: State, read: Callable[[str], str], write: Callable[[str], None], *, start_year: int = 2026
) -> IntakeResult:
    """Show the defaults the builder lists for what was not stated; Enter accepts them all, a number answers
    that one instead (when it is a value of the form)."""
    while True:
        result = form_to_spec(form_from_dict(state.form), accept_defaults=state.accepted)
        listed = [a for a in result.assumptions if a.field not in state.accepted]
        if not listed:
            break
        write(f"{len(listed)} values were not stated and will use these listed defaults:")
        for n, a in enumerate(listed, start=1):
            write(f"  {n}. {rv.field_label(a.field)}: {_default_words(a)}")
        reply = read("Enter to accept them all, or the number of one to answer yourself: ").strip()
        if not reply:
            break
        if not reply.isdigit() or not 1 <= int(reply) <= len(listed):
            write("  Please give one of the numbers, or Enter.")
            continue
        chosen = listed[int(reply) - 1]
        if field_kind(chosen.field) in (None, "structure", "list", "record", "pair"):
            write("  That one is not a single value; describe it in the description and run again to change it.")
            continue
        value = None
        while value is None:
            value = rv.parse_reply(chosen.field, read(f"{rv.field_label(chosen.field)}: "), start_year=start_year)
            if value is None:
                write("  Could not read that; please answer again.")
        state.form = form_to_dict(unflatten(_set(flatten(form_from_dict(state.form)), {chosen.field: value})))
        state.sources[chosen.field] = ANSWERED
    state.listed_defaults = [
        {"field": a.field, "value": a.value, "note": a.note, "kind": a.kind}
        for a in result.assumptions
        if a.field not in state.accepted
    ] + [{"field": f, "value": None, "note": "asked, default accepted", "kind": "asked"} for f in state.accepted]
    return result


# --------------------------------------------------------------------------------------------------
# The provenance summary
# --------------------------------------------------------------------------------------------------


def provenance(state: State, result: IntakeResult) -> str:
    """Where every value of the household comes from, grouped by source; the fixed modelling rules are counted,
    not listed (they are not facts about the household)."""
    flat = flatten(form_from_dict(state.form))
    groups: dict[str, list[str]] = {s: [] for s in SOURCES}
    for path, value in flat.items():
        if field_kind(path) in ("structure",):
            continue
        groups[state.sources.get(path, UNREVIEWED)].append(f"{rv.field_label(path)} = {value!r}")
    defaults = {a.field: a for a in result.assumptions}
    for path in sorted(defaults):
        groups[DEFAULT].append(f"{rv.field_label(path)} = {_default_words(defaults[path])}")
    lines = ["Where each value of the household comes from:"]
    for source in SOURCES:
        if groups[source]:
            lines.append(f"  {source.capitalize()} ({len(groups[source])}):")
            lines += [f"    - {line}" for line in groups[source]]
    lines.append(f"  Modelling rules applied to every household, not facts about this one: {len(CONVENTIONS)}.")
    if state.unattended:
        lines.insert(0, unattended_warning(len(groups[UNREVIEWED])))
    return "\n".join(lines) + "\n"


def unattended_warning(n: int) -> str:
    return (
        f"WARNING: these values were not confirmed. {n} values were drafted from the description and used as they "
        "are; a drafted value can be wrong or not stated at all."
    )


# --------------------------------------------------------------------------------------------------
# The whole session
# --------------------------------------------------------------------------------------------------


def run_session(
    text: str,
    *,
    extractor: Callable[[str], Any] | None = None,
    extractor_name: str = "model",
    confirmer: Callable[[rv.Item], rv.Decision] | None = None,
    answerer: Callable[[str, str, Any], Answer] | None = None,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
    budget: int | None = DEFAULT_REVIEW,
    unattended: bool = False,
    adviser: Callable[[dict], Any] | None = None,
    state: State | None = None,
    save: Callable[[State], None] | None = None,
) -> tuple[State, IntakeResult, Any, str]:
    """One session on ``text``: draft, review, questions, listed defaults, build, advise. Returns the state, the
    builder's result, the advice (``None`` with no ``adviser``) and the report (provenance summary and advice).
    ``state`` resumes a saved session; ``save`` is called after the review and after the questions."""
    if budget == 0 and not unattended:
        raise SessionError("a review of 0 items needs --unattended (values would not be confirmed)")
    if unattended:
        budget = 0
    digest = text_digest(text)
    if state is None:
        state = State(digest, extractor_name)
    elif state.text_sha256 != digest:
        raise SessionError("the saved session is for another description; it is not resumed")
    from life_model_gym.actions.spec_tools import START_YEAR

    start_year = START_YEAR
    if state.stage == "start":
        began = time.perf_counter()
        extract = extractor if extractor is not None else make_extractor(extractor_name)
        draft_form, items = draft(extract, text)
        state.seconds["draft"] = time.perf_counter() - began
        began = time.perf_counter()
        if budget != 0:
            write(f"Checking {'every value' if budget is None else f'up to {budget} values'} of the draft:")
        review_stage(state, draft_form, items, confirmer or rv.terminal_confirmer(read, write), budget)
        state.seconds["review"] = time.perf_counter() - began
        if save is not None:
            save(state)
    if state.stage == "reviewed":
        began = time.perf_counter()
        question_stage(state, answerer or terminal_answerer(read, write, start_year=start_year))
        listed_defaults_stage(state, read, write, start_year=start_year)
        state.seconds["questions"] = time.perf_counter() - began
        if save is not None:
            save(state)
    result = form_to_spec(
        form_from_dict(state.form), accept_defaults=state.accepted, meta={"name": "Household from intake"}
    )
    if result.spec is None:
        raise SessionError("the household is still missing " + ", ".join(m.field for m in result.missing))
    report = provenance(state, result)
    advice = None
    if adviser is not None:
        began = time.perf_counter()
        advice = adviser(result.spec)
        state.seconds["advice"] = time.perf_counter() - began
        report += "\n" + advice.to_text()
    if unattended:
        write(unattended_warning(sum(1 for s in state.sources.values() if s == UNREVIEWED)))
    return state, result, advice, report


def _review_budget(value: str) -> int | None:
    if value == "all":
        return None
    if not value.isdigit():
        raise argparse.ArgumentTypeError("--review takes a number of values or 'all'")
    return int(value)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The command's arguments."""
    parser.add_argument("description", help="a text file holding the description (read, never written)")
    parser.add_argument("--extractor", choices=("model", "pattern"), default="model", help="who drafts the form")
    parser.add_argument(
        "--review", type=_review_budget, default=DEFAULT_REVIEW, help="values to confirm: a number, or 'all'"
    )
    parser.add_argument("--unattended", action="store_true", help="skip the review (values are not confirmed)")
    parser.add_argument("--profile", default=None, help="the adviser's preference profile")
    parser.add_argument("--budget", default="default", help="the adviser's search budget (default or quick)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--tradeoffs",
        action="store_true",
        help="also try the trade-off remedies (as python -m life_model_gym.baselines.adviser)",
    )
    add_limit_arguments(parser)
    parser.add_argument("--out", help="also write the report here (refused inside the repo unless git-ignored)")
    parser.add_argument("--save", help="save the session after each stage (same rule as --out)")
    parser.add_argument("--resume", help="resume a saved session")


def run_command(args: argparse.Namespace, *, read=input, write=print, adviser=None) -> int:
    """Run the command; exit status 2 for a refused path, an unusable adapter or a bad request."""
    from life_model_gym.baselines.adviser.advise import OutputPathError, check_output_path
    from life_model_gym.guards import network_disabled

    try:
        limits = limits_from_arguments(args)
        source = Path(args.description)
        out = check_output_path(args.out, source=source) if args.out else None
        save_to = check_output_path(args.save, source=source) if args.save else None
        for session_file in (args.resume, args.save):
            if out is not None and session_file and os.path.realpath(session_file) == os.path.realpath(out):
                raise OutputPathError(f"{out} is the saved session; write the report to another file")
        state = None
        if args.resume:
            state = State.from_json(Path(args.resume).read_text(encoding="utf-8"))
        text = source.read_text(encoding="utf-8")
    except (OutputPathError, SessionError, OSError, ValueError) as error:
        write(f"error: {error}")
        return 2
    if adviser is None:
        from life_model_gym.baselines.adviser.advise import advise

        def adviser(spec):
            kwargs = {"budget": args.budget, "workers": args.workers, "tradeoffs": args.tradeoffs, "limits": limits}
            return advise(spec, args.profile, **kwargs) if args.profile else advise(spec, **kwargs)

    def save(state: State) -> None:
        if save_to is not None:
            save_to.write_text(state.to_json(), encoding="utf-8")

    try:
        with network_disabled():
            _, _, _, report = run_session(
                text,
                extractor_name=args.extractor,
                read=read,
                write=write,
                budget=args.review,
                unattended=args.unattended,
                adviser=adviser,
                state=state,
                save=save,
            )
    except SessionError as error:
        write(f"error: {error}")
        return 2
    write(report)
    if out is not None:
        out.write_text(report, encoding="utf-8")
        write(f"Wrote the report to {out}.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m life_model_gym.intake", description=__doc__.split("\n\n")[0])
    add_arguments(parser)
    return run_command(parser.parse_args(argv))


__all__ = [
    "ANSWERED",
    "CONFIRMED",
    "CORRECTED",
    "DEFAULT",
    "UNREVIEWED",
    "Answer",
    "SessionError",
    "State",
    "make_extractor",
    "oracle_answerer",
    "provenance",
    "read_answer",
    "run_command",
    "run_session",
    "terminal_answerer",
]
