# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Per-question training examples for the local model extractor, in exactly the format it is asked at inference.

Each generated ``train`` household is described (:func:`~life_model_gym.intake_lab.describe.describe`), and the
questions of :func:`~life_model_gym.intake.model_extractor.sections` (prompt version 2) are answered from the
description's expected form:

* a **gate** example per gated section asked: "yes" when the expected form states anything in the section,
  else "no". Every "yes" gate is kept, and every "no" gate of the other adult's twin of a stated section (the
  second adult's 401(k) when only the first has one: where a figure is most easily given to the wrong person);
  the other "no" gates are kept at ``absent_gate_share``;
* a **JSON** example per section the reader would answer: the household, both adults' own facts (all null for an
  adult who does not exist), every stated gated section, and ``absent_json`` gated sections that are not stated
  (all null), so an answer to a wrong gate is still empty.

An answer holds every key of its section, null for what the text does not state. A value is written the way the
extractor is asked for it in version 2 (:mod:`life_model_gym.intake.written`): an amount copied from the text with its
scale and period ("$167 per month" for a child's yearly cost), a span of months in years as written ("22 years"),
a year or an age relative to now as written ("next year", "in four years"); anything else in the form's unit. A
written label is used only when it reads back to the expected value; otherwise the value itself is the label.

Households come from the ``train`` split's seeds only (:func:`~life_model_gym.households.splits.split_household_seeds`),
the first ones not depending on how many are drawn. The dataset is a function of the root seed, the counts, the
options and the code (:func:`dataset_bytes`); the default location, ``data/intake/``, is git-ignored.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from life_model_gym.guards import network_disabled, require_synthetic_source
from life_model_gym.intake import model_extractor as mx
from life_model_gym.intake import written
from life_model_gym.intake.form import FORM_VERSION, flatten, spec_to_form, values_match
from life_model_gym.intake.model_extractor import section_base
from life_model_gym.intake.names import DESCRIBE_VERSION
from life_model_gym.paths import DATA

from .describe import describe, description_seed
from .harness import Case

#: The version of the examples' layout and selection rules.
DATA_VERSION = 1
#: The prompt version the examples are written in.
PROMPT_VERSION = 2
#: Where datasets go by default (``data/*`` is git-ignored).
DEFAULT_DATA_DIR = DATA / "intake"
#: The split training households come from.
TRAIN_SPLIT = "train"


def default_path(root_seed: int, households: int, phrasing: str | None = "common", omit_rate: float = 0.12) -> Path:
    """The default file of a dataset."""
    omit = "" if omit_rate == 0.12 else f"_omit{omit_rate:g}"
    return DEFAULT_DATA_DIR / f"finetune_v{DATA_VERSION}_seed{root_seed}_{households}_{phrasing or 'all'}{omit}.jsonl"


# --------------------------------------------------------------------------------------------------
# Answers from the expected form
# --------------------------------------------------------------------------------------------------


def section_present(section: mx.Section, flat: Mapping[str, Any]) -> bool:
    """Whether the expected form (flattened) states anything in a gated section."""
    base = section_base(section)
    if section.where and section.where[0] == "children" and isinstance(section.where[-1], int):
        return (flat.get("children.count") or 0) > section.where[-1]
    own = base[:-1]
    return any(path == own or path.startswith(base) for path in flat)


_RELATIVE_IN = re.compile(r"\bin (\w+(?:-\w+)?) years?\b", re.IGNORECASE)
_RELATIVE_AGO = re.compile(r"\b(\w+(?:-\w+)?) years? ago\b", re.IGNORECASE)
_YEARS_SPAN = re.compile(r"\b(\w+(?:-\w+)?) (?:more )?years?\b", re.IGNORECASE)


def _written_as_number(value: float, text: str) -> bool:
    """Whether ``value`` is written in ``text`` as digits or words."""
    numbers, _ = mx.written_numbers(text, 0)
    return mx._clean(float(value)) in numbers


def label(q: mx.Question, value: Any, text: str, *, start_year: int, own_age: float | None = None) -> Any:
    """The answer for one field whose expected value is ``value``: written as the text writes it where the
    extractor converts it (an amount with its period, a span in years, a relative year or age), else the value.
    A written label that does not read back to ``value`` is not used."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    out: Any = value
    name, kind = q.name, q.kind
    if kind == "amount" and value != 0:
        out = next(
            (s for s in written.money_spans(text) if values_match("amount", written.amount(s, name), value)), value
        )
    elif kind == "int" and mx._is_year(name) and not re.search(rf"\b{int(value)}\b", text):
        if value == start_year + 1 and re.search(r"\bnext year\b", text, re.IGNORECASE):
            out = "next year"
        elif value == start_year and re.search(r"\bthis year\b", text, re.IGNORECASE):
            out = "this year"
        else:
            out = next(
                (
                    m.group(0)
                    for m in _RELATIVE_IN.finditer(text)
                    if written.calendar_year(m.group(0), start_year) == value
                ),
                value,
            )
    elif kind == "int" and "months" in name and not mx._is_month(name) and not _written_as_number(value, text):
        spans = [m.group(0) for m in _YEARS_SPAN.finditer(text) if written.number(m.group(1)) is not None]
        out = next((span for span in spans if written.months(span) == value), value)
    elif kind == "age" and name != "age" and own_age is not None and not _written_as_number(value, text):
        candidates = [m.group(0) for m in _RELATIVE_IN.finditer(text)] + [
            m.group(0) for m in _RELATIVE_AGO.finditer(text)
        ]
        out = next((c for c in candidates if written.age(c, own_age) == value), value)
    if out is not value:
        back = mx.coerce_written(q, out, start_year=start_year, own_age=own_age)
        if back is None or not values_match(kind, back, value):
            out = value
    return out


def section_answer(section: mx.Section, flat: Mapping[str, Any], text: str, *, start_year: int) -> dict[str, Any]:
    """A section's answer from the expected form (flattened): every key, null for what is not stated."""
    base = section_base(section)
    own_age = flat.get(f"adults[{section.adult}].age") if section.adult is not None else None
    answer: dict[str, Any] = {}
    for q in section.questions:
        if section.name == "household" and q.kind == "adults":
            answer[q.name] = flat.get("adults.count")
        elif section.name == "household" and q.name == "children_count":
            answer[q.name] = flat.get("children.count")
        elif section.name == "household" and q.name.startswith("no_"):
            answer[q.name] = True if flat.get(f"{q.name[3:]}.count") == 0 else None
        elif q.kind == "list":
            count = flat.get(f"{base}{q.name}.count")
            if count is None:
                answer[q.name] = None
            else:
                answer[q.name] = [
                    {
                        sub.name: label(
                            sub,
                            flat.get(f"{base}{q.name}[{n}].{sub.name}"),
                            text,
                            start_year=start_year,
                            own_age=own_age,
                        )
                        for sub in q.item
                    }
                    for n in range(count)
                ]
        else:
            answer[q.name] = label(q, flat.get(base + q.name), text, start_year=start_year, own_age=own_age)
    return answer


def answer_text(section: mx.Section, answer: Mapping[str, Any]) -> str:
    """The answer as the model writes it: one JSON object, keys in the section's order, starting with
    :func:`~life_model_gym.intake.model_extractor.answer_start`."""
    out = json.dumps({q.name: answer.get(q.name) for q in section.questions}, ensure_ascii=False)
    start = mx.answer_start(section)
    if not out.startswith(start):
        raise AssertionError(f"answer of {section.name} does not start with {start!r}: {out[:40]!r}")
    return out


def _twin(section: mx.Section) -> str | None:
    if section.adult is None or section.where[-1] == section.adult:
        return None
    return section.name.replace(f"adults[{section.adult}]", f"adults[{1 - section.adult}]", 1)


def household_examples(
    text: str,
    flat: Mapping[str, Any],
    rng: random.Random,
    *,
    start_year: int,
    absent_gate_share: float,
    absent_json: int,
    negatives: bool = False,
) -> list[list[str]]:
    """The examples of one description: ``[section name, "gate" | "json", answer]``, in section order. With
    ``negatives``, the other adult's twin of every stated section and the first child past the stated count are
    also answered (all null)."""
    secs = mx.sections(PROMPT_VERSION)
    present = {s.name for s in secs if s.gated and section_present(s, flat)}
    twins = {t for s in secs if s.name in present and (t := _twin(s)) is not None and t not in present}
    absent = [s for s in secs if s.gated and s.name not in present]
    absent_asked = set(rng.sample([s.name for s in absent], min(absent_json, len(absent))))
    if negatives:
        absent_asked |= twins
        count = flat.get("children.count") or 0
        if count < mx.MAX_CHILDREN:
            absent_asked.add(f"children[{count}]")
    out: list[list[str]] = []
    for s in secs:
        if s.gated:
            if s.name in present:
                out.append([s.name, "gate", "yes"])
            elif s.name in twins or rng.random() < absent_gate_share:
                out.append([s.name, "gate", "no"])
        if not s.gated or s.name in present or s.name in absent_asked:
            answer = section_answer(s, flat, text, start_year=start_year)
            out.append([s.name, "json", answer_text(s, answer)])
    return out


def _case(
    seed: int, variant: int, omit_rate: float, phrasing: str | None, omit_weights: Mapping[str, float] | None = None
) -> Case:
    from ..households.splits import draw_household

    form = spec_to_form(draw_household(TRAIN_SPLIT, seed).spec)
    text = describe(
        form, description_seed(seed, variant), omit_rate=omit_rate, phrasing=phrasing, omit_weights=omit_weights
    )
    return Case(TRAIN_SPLIT, int(seed), variant, text)


def dataset_lines(
    root_seed: int,
    households: int,
    *,
    variants: int = 1,
    omit_rate: float = 0.12,
    phrasing: str | None = "common",
    absent_gate_share: float = 0.4,
    absent_json: int = 2,
    omit_weights: Mapping[str, float] | None = None,
    negatives: bool = False,
) -> list[str]:
    """The JSONL lines of the training examples of ``households`` train households drawn from ``root_seed``."""
    from ..households import ranges
    from ..households.splits import split_household_seeds

    start_year = ranges.START_YEAR
    lines = []
    for seed in split_household_seeds(TRAIN_SPLIT, root_seed, households):
        for variant in range(variants):
            case = _case(seed, variant, omit_rate, phrasing, omit_weights)
            d = case.description
            flat = flatten(d.expected)
            rng = random.Random(f"life-model-intake:finetune:v{DATA_VERSION}:{seed}:{variant}")
            examples = household_examples(
                d.text,
                flat,
                rng,
                start_year=start_year,
                absent_gate_share=absent_gate_share,
                absent_json=absent_json,
                negatives=negatives,
            )
            record = {
                "data_version": DATA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "form_version": FORM_VERSION,
                "describe_version": DESCRIBE_VERSION,
                "split": TRAIN_SPLIT,
                "household_seed": int(seed),
                "variant": variant,
                "describe_seed": d.seed,
                "phrasing": phrasing,
                "text": d.text,
                "examples": examples,
            }
            lines.append(json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    return lines


def dataset_bytes(root_seed: int, households: int, **options: Any) -> bytes:
    """The file :func:`write_dataset` writes, as bytes."""
    lines = dataset_lines(root_seed, households, **options)
    return ("\n".join(lines) + "\n").encode("utf-8") if lines else b""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_dataset(
    out: str | os.PathLike | None = None, *, root_seed: int = 0, households: int = 300, **options: Any
) -> tuple[Path, str]:
    """Write the dataset (refused inside a private directory) and return its path and SHA-256. Runs with the
    network refused; written to a temporary name and renamed."""
    path = require_synthetic_source(
        out
        if out is not None
        else default_path(root_seed, households, options.get("phrasing", "common"), options.get("omit_rate", 0.12))
    )
    with network_disabled():
        data = dataset_bytes(root_seed, households, **options)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path, sha256(data)


def read_dataset(path: str | os.PathLike) -> list[dict[str, Any]]:
    """The records of a dataset file (refused inside a private directory)."""
    target = require_synthetic_source(path)
    return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line]


def label_report(records: list[dict[str, Any]]) -> dict[str, int]:
    """How the labels of a dataset are written: values copied as written, and values given in the form's unit."""
    counts = {"gate_yes": 0, "gate_no": 0, "json": 0, "written": 0, "plain_numbers": 0}
    for record in records:
        for _, kind, answer in record["examples"]:
            if kind == "gate":
                counts["gate_yes" if answer == "yes" else "gate_no"] += 1
                continue
            counts["json"] += 1
            for value in _leaves(json.loads(answer)):
                if isinstance(value, str) and re.search(r"\d|year|month|thousand|grand|million", value):
                    counts["written"] += 1
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    counts["plain_numbers"] += 1
    return counts


def _leaves(obj: Any):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v)
    else:
        yield obj


__all__ = [
    "DATA_VERSION",
    "DEFAULT_DATA_DIR",
    "PROMPT_VERSION",
    "answer_text",
    "dataset_bytes",
    "dataset_lines",
    "default_path",
    "household_examples",
    "label",
    "label_report",
    "read_dataset",
    "section_answer",
    "section_present",
    "sha256",
    "write_dataset",
]
