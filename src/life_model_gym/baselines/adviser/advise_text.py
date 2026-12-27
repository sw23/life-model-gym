# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The adviser's words: each step token in plain language, and the plain-language report of an :class:`Advice`.

:func:`describe_step` turns a step token into a sentence a non-expert can act on (``k401:alex_401k:15,pre@now``
becomes "Put 15% of pay into the 401(k) alex_401k of Alex as pre-tax (traditional) contributions, and stop any Roth
contributions there, starting now"). It reads the household's spec only to name people and accounts; it never
changes it. :func:`render_text` writes the report :meth:`life_model_gym.baselines.adviser.advise_result.Advice.to_text` returns. Neither
simulates anything or reads a file.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from life_model_gym.actions.steps import HOUSEHOLD, RETIRE_DELAY_CAP_YEARS, TOKEN_FAMILIES, Step, StepError, find_item

if TYPE_CHECKING:  # pragma: no cover - imports for annotations only
    from life_model_gym.oracle.search import Evidence, Status

    from .advise_result import Advice, Evaluation, HeadroomLadder, RemedyChoice, ShortfallTiming, StepAdvice
    from .reactive import (
        ReactiveResult,
        RetireMeasure,
        RetireRules,
        RuleMeasure,
        TradeoffMeasure,
        Tradeoffs,
    )

__all__ = ["condition_words", "describe_step", "render_text", "retire_rule_words", "rule_words"]

_KIND_WORDS = {
    "401k": "401(k)",
    "hsa": "HSA",
    "bank": "bank account",
    "brokerage": "brokerage account",
    "traditional_ira": "traditional IRA",
    "roth_ira": "Roth IRA",
    "home": "home",
    "car": "car loan",
    "student": "student loan",
    "mortgage": "mortgage",
    "card": "credit card",
    "credit_card": "credit card",
}

#: The withdrawal orders of :data:`life_model_gym.actions.steps.WITHDRAWAL_ORDERS` in words.
_ORDER_WORDS = {
    "dflt": (
        "in the default order (cash, then fixed income, then taxable investments, then Roth contributions, then "
        "pre-tax accounts, then Roth earnings)"
    ),
    "roth": "Roth money first after cash and fixed income, then taxable investments, keeping pre-tax accounts for last",
    "pretax": (
        "pre-tax accounts (traditional 401(k) and IRA) first after cash and fixed income, then taxable investments, "
        "then Roth money"
    ),
    "taxable": "taxable investments first after cash, then fixed income, then pre-tax accounts, then Roth money last",
}

_YEARS_WORDS = {"5": "for 5 years", "10": "for 10 years", "rmd": "until required minimum distributions begin"}


# --------------------------------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------------------------------


def _people(data: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if not data:
        return []
    return [p for p in data.get("people") or [] if isinstance(p, Mapping)]


def _person_name(data: Mapping[str, Any] | None, person_id: str) -> str:
    """The person's ``name`` from the spec, else their id."""
    for person in _people(data):
        if str(person.get("id")) == person_id:
            name = person.get("name")
            return str(name) if name else person_id
    return person_id


def _head_name(data: Mapping[str, Any] | None) -> str:
    people = _people(data)
    if not people:
        return "the household head"
    return _person_name(data, str(people[0].get("id")))


def _find(data: Mapping[str, Any] | None, target: str) -> tuple[Mapping[str, Any], str, str] | None:
    """``(item, collection, owner's name)`` of an account, home or loan target, or None when not found."""
    if not data:
        return None
    plain = dict(data)
    try:
        ref = find_item(plain, target)
        if ref is None:
            return None
        return ref.get(plain), ref.collection, _person_name(data, str(ref.person(plain).get("id")))
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def _item_words(data: Mapping[str, Any] | None, target: str, default_kind: str) -> str:
    """An account, home or loan target in words: ``Adult 1's 401(k)`` or ``the 401(k) k401_1 of Adult 1``."""
    parts = target.split(".")
    if len(parts) >= 2:  # a positional reference: <person>.<kind>[.<n>]
        owner = _person_name(data, parts[0])
        kind = _KIND_WORDS.get(parts[1], parts[1])
        nth = f" (number {int(parts[2]) + 1})" if len(parts) > 2 and parts[2].isdigit() else ""
        return f"{owner}'s {kind}{nth}"
    found = _find(data, target)
    if found is None:
        return f"the {_KIND_WORDS.get(default_kind, default_kind)} {target}"
    item, _, owner = found
    return f"the {_KIND_WORDS.get(str(item.get('kind')), default_kind)} {target} of {owner}"


def _owner(step: Step, data: Mapping[str, Any] | None) -> str:
    """The person whose age times a step: the target person, the owner of a target item, or the household head."""
    if step.target == HOUSEHOLD:
        return _head_name(data)
    if TOKEN_FAMILIES[step.family].target_kind == "person" or "." in step.target:
        return _person_name(data, step.target.split(".")[0])
    found = _find(data, step.target)
    return found[2] if found is not None else step.target


def _when(step: Step, data: Mapping[str, Any] | None, *, ongoing: bool = True) -> str:
    """When a step takes effect, in words (``starting now``, ``starting when Alex turns 67``, ``from 2030``)."""
    timing = step.timing
    if timing.kind == "now":
        return "starting now" if ongoing else "now"
    if timing.kind == "age":
        who = _owner(step, data)
        return f"starting when {who} turns {timing.value}" if ongoing else f"at age {timing.value}"
    if timing.kind == "year":
        return f"from {timing.value}" if ongoing else f"in {timing.value}"
    return f"in any year that starts with {condition_words(str(timing.value))}"


def condition_words(condition: str) -> str:
    """A condition token in words, as the state a January finds (``fundlt15``: "savings covering fewer than 15
    years of living spending")."""
    band = re.fullmatch(r"fund(\d+)to(\d+)", condition)
    if band is not None:
        return f"savings covering at least {band[1]} and fewer than {band[2]} years of living spending"
    for prefix, words in (
        ("fundlt", "savings covering fewer than {} years of living spending"),
        ("fundge", "savings covering at least {} years of living spending"),
        ("bearge", "the stock market at least {}% below its peak (after inflation)"),
        ("ddge", "savings at least {}% below their peak (after inflation)"),
        ("ddlt", "savings less than {}% below their peak (after inflation)"),
    ):
        value = condition[len(prefix) :]
        if condition.startswith(prefix) and value.isdigit():
            return words.format(int(value))
    return f"'{condition}' holding"


def retire_rule_words(
    rule: str,
    names: Mapping[str, str] | None = None,
    planned_ages: Mapping[str, float] | None = None,
    cap_years: int = RETIRE_DELAY_CAP_YEARS,
) -> str:
    """A retirement delay (one conditional ``retire`` step, or several ``+``-joined, one per person) in words ("Alex
    keeps working a year past the planned retirement (at 65) when that year starts with savings covering fewer than
    15 years of living spending, and another year each January that still does, at most 3 years; otherwise Alex
    retires as planned"). ``names`` and ``planned_ages`` (by person id) name the people and their planned ages."""
    try:
        steps = [Step.parse(token) for token in str(rule).split("+")]
    except StepError:
        return f"Unrecognized step {rule!s}"
    if not steps or any(s.family != "retire" or s.timing.kind != "condition" for s in steps):
        return " and ".join(describe_step(s) for s in steps)
    names, planned_ages = names or {}, planned_ages or {}
    who = [names.get(s.target, s.target) for s in steps]
    ages = [planned_ages.get(s.target) for s in steps]
    condition = condition_words(str(steps[0].timing.value))
    cap = _n(int(cap_years), "year")
    if len(steps) == 1:
        at = f" (at {ages[0]:g})" if ages[0] is not None else ""
        return (
            f"{who[0]} keeps working a year past the planned retirement{at} when that year starts with {condition}, "
            f"and another year each January that still does, at most {cap}; otherwise {who[0]} retires as planned"
        )
    people_words = ", ".join(who[:-1]) + f" and {who[-1]}"
    at = ", ".join(f"{w} at {a:g}" for w, a in zip(who, ages) if a is not None)
    at = f" ({at})" if at else ""
    return (
        f"{people_words} each keep working a year past their planned retirement{at} when that year starts with "
        f"{condition}, and another year each January that still does, at most {cap} each; otherwise each retires as "
        "planned"
    )


def rule_words(step: Step | str) -> str:
    """A conditional ``spend`` step in words ("Spend 10% less in any year that starts with savings covering fewer than
    15 years of living spending; spend normally otherwise"); a conditional ``retire`` step as
    :func:`retire_rule_words` words it; any other step as :func:`describe_step` words it."""
    if not isinstance(step, Step):
        try:
            step = Step.parse(str(step))
        except StepError:
            return f"Unrecognized step {step!s}"
    if step.family == "retire" and step.timing.kind == "condition":
        return retire_rule_words(step.token())
    if step.family != "spend" or step.timing.kind != "condition":
        return describe_step(step)
    pct = int(step.params[0])
    return (
        f"Spend {abs(pct)}% {'more' if pct > 0 else 'less'} in any year that starts with "
        f"{condition_words(str(step.timing.value))}; spend normally otherwise"
    )


def _is_home(data: Mapping[str, Any] | None, target: str) -> bool:
    parts = target.split(".")
    if len(parts) >= 2:
        return parts[1] == "home"
    found = _find(data, target)
    return found is not None and found[1] == "housing"


def describe_step(step: Step | str, data: Mapping[str, Any] | None = None) -> str:
    """A step in plain words, naming people and accounts from the household's spec ``data`` when given.

    A token that does not parse is returned as it is, prefixed with "Unrecognized step".
    """
    if not isinstance(step, Step):
        try:
            step = Step.parse(str(step))
        except StepError:
            return f"Unrecognized step {step!s}"
    family, target, params = step.family, step.target, step.params
    who = _person_name(data, target.split(".")[0])
    when = _when(step, data)
    if family == "k401":
        pct, route = params
        account = _item_words(data, target, "401k")
        if pct == "0":
            return f"Stop contributing to {account}, {when}"
        bucket = "pre-tax (traditional)" if route == "pre" else "Roth (after-tax)"
        other = "Roth" if route == "pre" else "pre-tax"
        amount = "the yearly maximum the law allows" if pct == "max" else f"{pct}% of pay"
        return (
            f"Put {amount} into {account} as {bucket} contributions, and stop any {other} contributions there, {when}"
        )
    if family == "ira":
        kind = "a traditional IRA" if params[0] == "trad" else "a Roth IRA"
        return (
            f"Contribute the yearly IRA limit for {who} to {kind} (opened if needed), paid from the bank account and "
            f"replacing {who}'s other IRA contributions, {when}"
        )
    if family == "hsa":
        return f"Contribute the yearly limit to {_item_words(data, target, 'hsa')}, {when}"
    if family == "sweep":
        if params[0] == "off":
            return f"Stop the yearly move of {who}'s spare cash into investments, {when}"
        return (
            f"Once a year, move {who}'s cash above {params[0]} months of the household's living spending into their "
            f"brokerage account (opened if needed), {when}"
        )
    if family == "alloc":
        equity = int(params[0])
        mix = "entirely in stocks" if equity == 100 else f"at {equity}% stocks and {100 - equity}% bonds"
        return f"Invest {who}'s market accounts {mix}, rebalanced every year, {when}"
    if family == "extra":
        loan = _item_words(data, target, "loan")
        if _is_home(data, target):
            loan = f"the mortgage on {loan}"
        if params[0] == "all":
            return f"Pay off {loan}, {_when(step, data, ongoing=False)}"
        return f"Pay ${int(params[0]):,} of extra principal every month on {loan}, {when}"
    if family == "card":
        how = {
            "min": "Pay only the minimum",
            "fixed": "Pay the fixed monthly payment",
            "full": "Pay the whole balance",
        }[params[0]]
        return f"{how} on {_item_words(data, target, 'card')} every month, {when}"
    if family == "save":
        return (
            f"Every month, move {params[0]}% of {who}'s pay from the bank into their brokerage account (opened if "
            f"needed), {when}"
        )
    if family == "prepay":
        home = _item_words(data, target, "home")
        return (
            f"Once ({_when(step, data, ongoing=False)}), pay {params[0]}% of the bank cash above a six-month spending "
            f"reserve (and money held back for taxes) onto the mortgage on {home}"
        )
    if family == "claim":
        return f"{who} claims Social Security {_when(step, data, ongoing=False)}"
    if family == "roth":
        bracket, years = params
        return (
            f"Each December, convert {who}'s pre-tax savings to Roth up to the top of the {bracket}% federal tax "
            f"bracket, {_YEARS_WORDS.get(years, years)}, {when}"
        )
    if family == "order":
        order = _ORDER_WORDS.get(params[0], params[0])
        return f"When savings are needed for bills and taxes, draw {order}, {when}"
    if family == "spend":
        if step.timing.kind == "condition":
            return rule_words(step)
        pct = int(params[0])
        return f"Spend {abs(pct)}% {'more' if pct > 0 else 'less'} on living costs, {when}"
    if family == "retire":
        if step.timing.kind == "condition":
            return retire_rule_words(step.token(), {target: who})
        return f"{who} retires {_when(step, data, ongoing=False)}"
    return step.token()


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith(".") else text + "."


# --------------------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------------------


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def _pct(share: float) -> str:
    value = share * 100
    if value == 0 or value >= 10 or value == round(value):
        return f"{value:.0f}%"
    return f"{value:.1f}%"


def _health(status: str) -> str:
    return {"on_track": "On track", "at_risk": "At risk", "failing": "Failing"}.get(status, status)


def _n(count: int, one: str, many: str | None = None) -> str:
    """``count`` with the right form of a noun (``1 future``, ``3 futures``)."""
    return f"{count} {one if count == 1 else (many or one + 's')}"


def _share_line(status: Status) -> str:
    k = round(status.shortfall_share * status.trials)
    verb = "runs" if k == 1 else "run"
    return (
        f"{k} of {status.trials} simulated futures ({_pct(status.shortfall_share)}) {verb} short at least once; "
        f"with {status.trials} futures the true share is likely between {_pct(status.low)} and {_pct(status.high)} "
        f"({status.level:.0%} interval)"
    )


def _gain_line(evidence: Evidence, reference: float) -> str:
    kind = "paired" if evidence.paired else "unpaired"
    return (
        f"{evidence.mean:+.3f} years of living spending (valued like {_money(evidence.mean * reference)} of spending; "
        "interval "
        f"{evidence.low:+.3f} to {evidence.high:+.3f} at {evidence.level:.1%}, {evidence.trials} {kind} futures each)"
    )


def _whole(value: float) -> str:
    return f"{value:.0f}"


def _spread(low: float, median: float, high: float, fmt=_whole) -> str:
    if low == high:
        return fmt(low)
    return f"{fmt(low)} to {fmt(high)} (median {fmt(median)})"


# --------------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------------


def _evaluation_lines(e: Evaluation, profile_words: str) -> list[str]:
    s = e.status
    lines = [f"  {_health(s.status)}. {_sentence(_share_line(s))}"]
    lines.append(
        "  Running short means a year with bills the household cannot pay from its money, carried as new debt. "
        f"The {profile_words} profile accepts up to {_pct(s.tolerance)} of futures running short and calls "
        f"{_pct(s.failing_share)} or more failing; the status counts only what the trials show."
    )
    if s.tolerance < s.resolution:
        lines.append(
            f"  {s.trials} futures cannot show a share below {_pct(s.resolution)}, which is above this profile's "
            "tolerance, so this household cannot be shown on track with them."
        )
    lines.append(
        "  Wealth left at the end (after an heir's income tax on pre-tax accounts, in start-year money): median "
        f"{_money(e.terminal_p50)}; 1 future in 10 leaves less than {_money(e.terminal_p10)} and 1 in 10 more than "
        f"{_money(e.terminal_p90)}."
    )
    t = e.timing
    if t is None:
        if s.shortfall_share > 0:
            lines.append("  When the shortfalls happen was not measured.")
        return lines
    lines += _timing_lines(t)
    return lines


def _timing_lines(t: ShortfallTiming) -> list[str]:
    first = _spread(t.first_year.low, t.first_year.median, t.first_year.high)
    which = "the future that runs short" if t.trials_short == 1 else f"the {t.trials_short} futures that run short"
    line = f"  When it happens: in {which}, the first short year is {first}"
    ages = [f"{a.name} is {_spread(a.low, a.median, a.high)}" for a in t.first_age]
    if ages:
        line += ", when " + " and ".join(ages)
    lines = [line + "."]
    per = _spread(t.years_short.low, t.years_short.median, t.years_short.high)
    lines.append(f"  {'That future has' if t.trials_short == 1 else 'Each has'} {per} short year(s) in all.")
    if t.busiest is not None and t.short_years > 1:
        start, end, count = t.busiest
        lines.append(
            f"  Of all {_n(t.short_years, 'short year')}, {count} fall in {start}-{end}, the busiest five years."
        )
    if t.short_years:
        lines.append(
            f"  {t.years_while_working} of the {_n(t.short_years, 'short year')} come while someone in the household "
            f"is still working and {t.short_years - t.years_while_working} after everyone has stopped working."
        )
    if t.after_a_death is not None:
        where = "that future" if t.trials_short == 1 else f"{t.after_a_death} of those {t.trials_short} futures"
        verb = "had" if t.trials_short > 1 or t.after_a_death else "had not"
        lines.append(f"  In {where}, someone in the household {verb} died before the first short year.")
    return lines


def _step_lines(step: StepAdvice, reference: float, *, dated: bool) -> list[str]:
    when = f"{step.year}-{step.month:02d}: " if dated else ""
    return [
        f"  - {when}{_sentence(step.description)}",
        f"      Evidence: adding it raised the profile's score by {_gain_line(step.evidence, reference)}.",
        f"      Step token: {step.step}",
    ]


def _status_brief(status: Status | None) -> str:
    if status is None:
        return "not measured"
    k = round(status.shortfall_share * status.trials)
    return (
        f"{_health(status.status).lower()}, {k} of {status.trials} futures short ({_pct(status.shortfall_share)}, "
        f"{status.level:.0%} interval {_pct(status.low)} to {_pct(status.high)})"
    )


def _choice_lines(choice: RemedyChoice, reference: float, label: str = "") -> list[str]:
    lines = [f"  - {label}{_sentence(choice.description)}", f"      With it: {_status_brief(choice.status)}."]
    if choice.gain is not None:
        lines.append(
            "      How this profile values the change overall (less spending or more work, against less risk of "
            f"running short): {_gain_line(choice.gain, reference)}."
        )
    return lines


def _ladder_lines(ladder: HeadroomLadder) -> list[str]:
    who = "The household" if ladder.lever == "spending" else ladder.name
    what = "spending" if ladder.lever == "spending" else f"{ladder.name} retiring earlier"
    if ladder.value is None:
        return [f"  - {what}: not measured (the trial budget ran out before any level was settled)."]
    if ladder.value == 0:
        line = (
            f"  - {what}: no room shown; even the smallest change tried ({ladder.next_words}) is outside the tolerance"
        )
        if ladder.next_status is not None:
            line += f" ({_status_brief(ladder.next_status)})"
        return [line + "."]
    line = f"  - {who} could {ladder.words} and stay within the tolerance ({_status_brief(ladder.status)})"
    if ladder.next_status is not None:
        line += f"; to {ladder.next_words}: {_status_brief(ladder.next_status)}"
    elif ladder.top_of_grid:
        line += "; every level tried stays within it, so the room is at least this"
    out = [line + "."]
    if not ladder.complete:
        out.append("      (the trial budget stopped this measurement; the value is a lower bound)")
    return out


def _plan_check_lines(advice: Advice) -> list[str]:
    """The search's check of the whole plan, in one sentence, and the steps it dropped."""
    check = advice.plan_check
    if check is None or not (advice.proven_steps or check.dropped):
        return []
    n = advice.evaluation.trials
    lines = []
    if advice.proven_steps:
        lines.append(
            f"  Checked as a whole against the household as written on the same {n} simulated futures, the steps "
            f"remove a shortfall from {_n(check.removes_shortfall, 'future')} and add one to "
            f"{_n(check.adds_shortfall, 'future')}."
        )
    for token, words in zip(check.dropped, check.dropped_words or check.dropped):
        lines.append(
            f"  Dropped by that check (the plan did not come out ahead with it, so it is not recommended): "
            f"{_sentence(words)} Step token: {token}"
        )
    return lines


def _considered_lines(advice: Advice) -> list[str]:
    p = advice.considered
    lines = []
    if p.every_step:
        lines.append(f"  Every step that applies to this household was considered ({p.candidates} in all).")
    else:
        lines.append(f"  Only the {len(p.asked)} step(s) asked for were considered; no other step was simulated.")
    for r in p.rejected:
        reason = {
            "not_a_step": "not a step the adviser knows",
            "not_applicable": "does not apply to this household",
            "preference": "changes spending or working years, which is a preference and is never offered as a step",
            "no_effect": "changes nothing: the household already does this",
        }.get(r.reason, r.reason)
        detail = f" ({r.detail})" if r.detail and r.reason in ("not_a_step", "not_applicable") else ""
        lines.append(f"  Not used: {r.step}: {reason}{detail}.")
    if p.not_scored:
        lines.append(f"  The trial budget ran out before {p.not_scored} step(s) could be simulated.")
    return lines


def render_text(advice: Advice) -> str:
    """The plain-language report of ``advice`` (see :meth:`life_model_gym.baselines.adviser.advise_result.Advice.to_text`)."""
    reference = advice.reference_consumption
    name = advice.household_name or "(unnamed household)"
    lines = [f"Household: {name}    Profile: {advice.profile}"]
    if advice.profile_description:
        lines.append(f"  {advice.profile_description}")
    if advice.limits:
        lines.append(f"  Limits you set (nothing outside them was tried): {'; '.join(advice.limits.words())}.")
    lines += [
        "",
        (
            "This report describes what the life-model simulator projects under stated assumptions. It is "
            "educational decision support, not financial advice."
        ),
        "",
        "WHERE THE HOUSEHOLD STANDS (as written)",
    ]
    lines += _evaluation_lines(advice.evaluation, advice.profile)
    lines.append("")
    lines.append(
        "Scores below are in years of living spending: 1.0 is about one year of this household's usual living spending "
        f"({_money(advice.reference_consumption)} a year in start-year money)."
    )
    lines.append("")

    lines.append("NEXT STEP")
    basis = advice.basis
    if basis == "supported" and advice.next_step is not None:
        lines += _step_lines(advice.next_step, reference, dated=False)
    elif basis == "supported":
        lines.append("  Nothing needs doing now: the supported steps all take effect later (see below).")
    elif basis == "no_evidence":
        lines.append(
            "  No step has evidence. Some steps might help, but the simulations could not show that any of them "
            "does, so the adviser does not recommend one. Keep the household as written."
        )
    elif basis == "nothing_helps":
        lines.append(
            "  No step is recommended: every step tried was shown to do no better than the household as written."
        )
    elif basis == "nothing_verified":
        lines.append("  No step was simulated, so there is no evidence for any step and none is recommended.")
    elif basis == "no_viable":
        lines.append(
            "  No step is offered: the household is failing even with the largest change tried (see below), so "
            "a financing step cannot fix it."
        )
    lines.append("")
    lines.append("FUTURE STEPS")
    if advice.future_steps:
        for step in advice.future_steps:
            lines += _step_lines(step, reference, dated=True)
    elif basis == "supported":
        lines.append("  None beyond the next step.")
    else:
        lines.append("  None.")
    if basis == "supported" and advice.status_with_plan is not None:
        lines.append(f"  With these steps: {_status_brief(advice.status_with_plan)}.")
    lines += _plan_check_lines(advice)
    if basis == "no_viable" and advice.proven_steps:
        lines.append(
            f"  ({len(advice.proven_steps)} financing step(s) had evidence but are not offered while the household "
            "is failing.)"
        )
    lines.append("")

    if advice.remedies is not None:
        r = advice.remedies
        lines.append("WHAT IT WOULD TAKE TO BE ON TRACK")
        if r.basis == "sufficient" and r.chosen is not None:
            lines.append("  The smallest change that brings the household within its tolerance:")
            lines += _choice_lines(r.chosen, reference)
            if r.not_worth_it:
                lines.append(
                    "  Not worth it for this profile: the change costs more (in spending or time not working) than "
                    "the reduced risk of running short is worth to it. The household may prefer to accept the risk."
                )
            for alt in r.alternatives:
                lines += _choice_lines(alt, reference, "Alternative: ")
        elif r.basis == "none_sufficient":
            lines.append("  Nothing on the grid of changes tried brings the household within its tolerance.")
            if r.best is not None:
                lines += _choice_lines(r.best, reference, "Closest: ")
        else:
            lines.append("  No spending or retirement change applies to this household.")
        if not r.complete:
            lines.append("  (The trial budget stopped part of this search; the answer may be incomplete.)")
        lines.append("")
    if advice.headroom is not None:
        h = advice.headroom
        lines.append("ROOM TO SPARE " + ("(with the steps above)" if advice.proven_steps else "(as written)"))
        for ladder in h.ladders:
            lines += _ladder_lines(ladder)
        for left in h.not_evaluated:
            person = left.split(":", 1)[-1]
            what = "Spending more" if left == "spending" else f"{h.names.get(person, person)} retiring earlier"
            lines.append(f"  - {what}: not measured under this budget.")
        if not h.ladders and not h.not_evaluated:
            lines.append("  Nothing to measure.")
        lines.append("")

    lines += _reactive_lines(advice)
    lines += _final_lines(advice)

    lines.append("STEPS CONSIDERED")
    lines += _considered_lines(advice)
    lines.append("")
    stopped = " The trial budget ran out before every part of the search finished." if advice.budget_exhausted else ""
    rules = advice.reactive
    what = "reactive rules" if rules is not None and rules.retirement is not None else "spending rules"
    parts = [f"{rules.trials} for the {what}"] if rules is not None and rules.trials else []
    if advice.final is not None and advice.final.simulated:
        parts.append(f"{advice.final.simulated} for the last check")
    extra = "".join(f" and {part}" for part in parts)
    lines.append(
        f"Simulated futures: {advice.trials} for the search{extra}"
        + f" (budget '{advice.budget_name}', trial seed {advice.trial_seed}).{stopped}"
    )
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------------------
# The reactive rules
# --------------------------------------------------------------------------------------------------


def _years_line(m: RuleMeasure, verb: str) -> str:
    span = str(m.years_low) if m.years_low == m.years_high else f"{m.years_low} to {m.years_high}"
    return (
        f"      How often it applies: it {verb} spending in {m.years_mean:g} of the {m.years_simulated:g} simulated "
        f"years of a future on average ({span} years per future, over {m.trials} futures)."
    )


def _remedy_words(advice: Advice) -> str:
    """The search's always-on change in words, from the remedies the report shows above."""
    rules, remedies = advice.reactive, advice.remedies
    if rules is None or rules.remedy is None:
        return ""
    for choice in (remedies.chosen, remedies.best) if remedies is not None else ():
        if choice is not None and tuple(choice.steps) == tuple(rules.remedy.steps):
            return choice.description
    return " and ".join(describe_step(t) for t in rules.remedy.steps)


def _verdict(evidence: Evidence, mine: str = "the rule", theirs: str = "the always-on change") -> str:
    if evidence.low > 0:
        return f"This profile prefers {mine}."
    if evidence.high < 0:
        return f"This profile prefers {theirs}."
    return "The trials cannot tell the two apart for this profile."


def _choice_words(advice: Advice, steps: Sequence[str], names: Mapping[str, str]) -> str:
    """An always-on change in words: as the remedies above word it when they show it, else from its tokens."""
    remedies = advice.remedies
    if remedies is not None:
        for choice in (remedies.chosen, *remedies.alternatives, remedies.best):
            if choice is not None and tuple(choice.steps) == tuple(steps):
                return choice.description
    data = {"people": [{"id": pid, "name": name} for pid, name in names.items()]}
    return " and ".join(describe_step(t, data) for t in steps)


def _alone(r: ReactiveResult) -> tuple[str, str]:
    """How the report names the household without the rule: ``(with ..., against ...)``."""
    if r.plan == "base":
        return "as written", "the household as written"
    return "with the steps alone", "the steps alone"


def _guardrail_lines(advice: Advice, r: ReactiveResult, reference: float) -> list[str]:
    lines = ["A SPENDING RULE INSTEAD OF AN ALWAYS-ON CHANGE"]
    alone, against = _alone(r)
    if r.stopped == "no_candidates":
        return [*lines, "  No spending rule applies to this household (nobody in it has living spending).", ""]
    m = r.chosen if r.chosen is not None else r.best
    if m is None:
        why = " (the trial budget for this part ran out first)" if r.stopped == "budget" else ""
        return [*lines, f"  No spending rule was measured{why}.", ""]
    if r.chosen is not None:
        lines.append("  A rule that cuts spending only in some years brings the household within its tolerance:")
    else:
        lines.append(
            "  No spending rule tried brings the household within its tolerance. The one that removes the most "
            "shortfalls:"
        )
    lines.append(f"  - {_sentence(rule_words(m.step))}")
    lines.append(_years_line(m, "cuts"))
    lines.append(f"      With it: {_status_brief(m.status)}; {alone}: {_status_brief(r.plan_status)}.")
    lines.append(
        f"      It removes a shortfall from {_n(m.removes_shortfall, 'future')} and adds one to "
        f"{_n(m.adds_shortfall, 'future')}."
    )
    lines.append(f"      Against {against}, this profile values the rule at {_gain_line(m.gain, reference)}.")
    if m.versus_remedy is not None and r.remedy is not None:
        what = "the always-on change above" if r.remedy.sufficient else "the closest always-on change above"
        lines.append(
            f"      Against {what} ({_remedy_words(advice)}): {_gain_line(m.versus_remedy, reference)}. "
            f"{_verdict(m.versus_remedy)}"
        )
    lines.append(f"      Rule token: {m.step}")
    lines.append(
        f"  The rule was chosen among {_n(len(r.candidates), 'rule')} on {r.screening_trials} screening futures and "
        f"measured on {r.evaluation_trials} other futures, the ones the status above counts. Savings are the "
        "household's bank, investment and retirement accounts, checked each January."
    )
    if r.stopped == "budget":
        lines.append("  (The trial budget for this part ran out before it finished; this is what was measured.)")
    return [*lines, ""]


def _prosperity_lines(r: ReactiveResult, reference: float, withdrawn: Sequence[str] = ()) -> list[str]:
    lines = ["SPENDING MORE WHEN SAVINGS ARE AMPLE"]
    alone, against = _alone(r)
    if r.stopped == "no_candidates":
        return [*lines, "  No spending rule applies to this household (nobody in it has living spending).", ""]
    m = r.chosen
    if m is not None and "prosperity" in withdrawn:
        lines.append(f"  Withdrawn, it did not hold in the last check below: {_sentence(rule_words(m.step))}")
        return [*lines, ""]
    if m is not None:
        lines.append(
            "  A rule that raises spending only in years that start with ample savings stays within the tolerance:"
        )
        lines.append(f"  - {_sentence(rule_words(m.step))}")
        lines.append(_years_line(m, "raises"))
        lines.append(
            f"      With it: {_status_brief(m.status)}; {alone}: {_status_brief(r.plan_status)}. No future that "
            f"stayed clear of shortfalls {alone} runs short with the rule."
        )
        lines.append(f"      Against {against}, this profile values the rule at {_gain_line(m.gain, reference)}.")
        lines.append(
            f"      {m.trials} futures cannot rule out a rare harm: a future that runs short only with the rule may "
            "not be among them."
        )
        lines.append(f"      Rule token: {m.step}")
    elif r.measured:
        lines.append("  No rule to spend more qualifies. Measured and not offered:")
        for x in r.measured:
            lines.append(
                f"  - {_sentence(rule_words(x.step))} With it: {_status_brief(x.status)}; it adds a shortfall to "
                f"{_n(x.adds_shortfall, 'future')}; this profile values it at {_gain_line(x.gain, reference)}."
            )
    elif r.stopped == "budget":
        lines.append("  No rule to spend more was measured: the trial budget for this part ran out first.")
    else:
        lines.append(
            f"  No rule to spend more qualifies: none of the {_n(len(r.candidates), 'rule')} tried showed a gain "
            f"without adding a shortfall on {r.screening_trials} screening futures."
        )
    if m is not None or r.measured:
        lines.append(
            f"  The rule was chosen among {_n(len(r.candidates), 'rule')} on {r.screening_trials} screening futures "
            f"and measured on {r.evaluation_trials} other futures. Savings are the household's bank, investment and "
            "retirement accounts, checked each January."
        )
    if r.stopped == "budget" and (m is not None or r.measured):
        lines.append("  (The trial budget for this part ran out before it finished; this is what was measured.)")
    return [*lines, ""]


def _years(value: float) -> str:
    return f"{value:g} year" if value == 1 else f"{value:g} years"


def _delay_line(m: RetireMeasure) -> str:
    if not m.fired:
        return f"      How often it applies: it delayed no retirement in any of the {m.trials} futures."
    return (
        f"      How often it applies: it delayed a retirement in {m.fired} of {m.trials} futures, by "
        f"{_years(m.years_fired_mean)} on average when it did (at most {m.years_high}); that is "
        f"{_years(m.years_mean)} of extra work per future over all {m.trials}."
    )


def _retire_lines(advice: Advice, rules: ReactiveResult, r: RetireRules, reference: float) -> list[str]:
    lines = ["WORKING LONGER ONLY IF SAVINGS ARE LOW AT RETIREMENT"]
    alone, against = _alone(rules)
    if r.stopped == "no_candidates":
        return [*lines, "  No retirement delay applies to this household (no planned retirement falls in the run).", ""]
    m = r.chosen if r.chosen is not None else r.best
    if m is None and r.stopped == "never_fired":
        why = (
            f"  None of the {_n(len(r.candidates), 'delay')} tried moved a retirement in any of the "
            f"{rules.screening_trials} screening futures (savings were never that low when a retirement came), so "
            "none was measured."
        )
        return [*lines, why, ""]
    if m is None:
        why = " (the trial budget for this part ran out first)" if r.stopped == "budget" else ""
        return [*lines, f"  No retirement delay was measured{why}.", ""]
    if r.chosen is not None:
        lines.append(
            "  A rule that delays retirement only when savings are low as it comes brings the household within its "
            "tolerance:"
        )
    else:
        lines.append(
            "  No retirement delay tried brings the household within its tolerance. The one that removes the most "
            "shortfalls:"
        )
    lines.append(f"  - {_sentence(retire_rule_words(m.step, r.names, r.planned_ages, r.cap_years))}")
    lines.append(_delay_line(m))
    lines.append(f"      With it: {_status_brief(m.status)}; {alone}: {_status_brief(rules.plan_status)}.")
    lines.append(
        f"      It removes a shortfall from {_n(m.removes_shortfall, 'future')} and adds one to "
        f"{_n(m.adds_shortfall, 'future')}."
    )
    lines.append(
        f"      Against {against}, this profile values the rule at {_gain_line(m.gain, reference)}; the years of "
        "retirement it gives up count against it."
    )
    if m.versus_remedy is not None and r.remedy is not None:
        what = "the always-on later retirement" if r.remedy.sufficient else "the closest always-on later retirement"
        lines.append(
            f"      Against {what} ({_choice_words(advice, r.remedy.steps, r.names)}): "
            f"{_gain_line(m.versus_remedy, reference)}. {_verdict(m.versus_remedy, 'the rule', 'working longer always')}"
        )
    if m.versus_guardrail is not None and r.guardrail is not None:
        lines.append(
            f"      Against the spending rule above ({rule_words(r.guardrail)}): {_gain_line(m.versus_guardrail, reference)}."
            f" {_verdict(m.versus_guardrail, 'the retirement delay', 'the spending rule')}"
        )
    lines.append(f"      Rule token: {m.step}")
    lines.append(
        f"  The rule was chosen among {_n(len(r.candidates), 'rule')} on {rules.screening_trials} screening futures "
        f"and measured on {rules.evaluation_trials} other futures, the ones the status above counts. Savings are the "
        "household's bank, investment and retirement accounts, checked each January."
    )
    if r.stopped == "budget":
        lines.append("  (The trial budget for this part ran out before it finished; this is what was measured.)")
    return [*lines, ""]


def _tradeoff_words(kind: str, t: Tradeoffs) -> str:
    """A trade-off remedy in words."""
    delay = (
        f"each working adult keeps working a year past the planned retirement when that year starts with savings "
        f"covering fewer than {t.delay_years:.0f} years of living spending, and another year each January that still "
        f"does, at most {_years(t.delay_cap)}"
    )
    bands = (
        f"spend {abs(t.band_cut)}% less in any year that starts with savings covering fewer than {t.band_years:.1f} "
        f"years of living spending, and {t.band_raise}% more in "
        + (
            f"any year that starts with at least {t.raise_years:.0f} years of it"
            if t.raise_years > t.band_years
            else "every other year"
        )
    )
    base, _, with_rule = kind.partition("+")
    text = {"delay": delay, "bands": bands, "both": f"{bands}; and {delay}"}[base]
    if with_rule and t.guardrail:
        rule = rule_words(t.guardrail).rstrip(".")
        text = f"{text}; and keep the spending rule above ({rule[0].lower() + rule[1:]}), which comes first while it applies"
    return _sentence(text[0].upper() + text[1:])


def _tradeoff_cost(m: TradeoffMeasure, against: str) -> str:
    parts = []
    if m.delayed:
        parts.append(
            f"{_years(m.work_years_mean)} more work per future on average (a retirement moved in {m.delayed} of "
            f"{m.trials} futures, at most {_years(m.work_years_high)})"
        )
    if m.cut_years_mean or m.raised_years_mean:
        parts.append(
            f"spending cut in {m.cut_years_mean:g} and raised in {m.raised_years_mean:g} years of a future on average"
        )
    parts.append(f"lifetime living spending {m.living_pct:+.1f}% against {against}")
    return "; ".join(parts)


def _terms_words(m: TradeoffMeasure) -> str:
    names = (("consumption", "spending"), ("shortfall", "shortfalls"), ("bequest", "wealth left"),
             ("leisure", "time not working"))  # fmt: skip
    return ", ".join(f"{words} {m.terms.get(term, 0.0):+.2f}" for term, words in names)


def _tradeoff_lines(r: ReactiveResult, t: Tradeoffs, reference: float, withdrawn: Sequence[str] = ()) -> list[str]:
    lines = ["TRADE-OFFS YOU MAY CHOOSE"]
    alone, against = _alone(r)
    if t.stopped == "no_candidates":
        reason = next((c.error for c in t.candidates if c.error), None)
        return [*lines, f"  No trade-off applies to this household{f' ({reason})' if reason else ''}.", ""]
    lines.append(
        "  Each of these changes how long someone works or how much the household spends, so it is not an "
        "efficiency step: whether to take one is your choice. Each comes from a decision rule tuned on generated "
        "households (nothing tuned for this one) and is listed only when it was confirmed for this household: its "
        f"value to this profile is above zero at the {t.level:.1%} level and it makes no future run short that did "
        f"not run short {alone}"
        + (
            f"; and it also does better than {against} with the spending rule above, by the same two tests."
            if t.guardrail
            else "."
        )
    )
    offered = [m for kind in t.offered if kind not in withdrawn and (m := t.measure(kind)) is not None]
    for kind in t.offered:
        if kind in withdrawn:
            lines.append(f"  - Withdrawn, it did not hold in the last check below: {_tradeoff_words(kind, t)}")
    for m in offered:
        lines.append(f"  - {_tradeoff_words(m.kind, t)}")
        lines.append(f"      What it asks: {_tradeoff_cost(m, against)}.")
        lines.append(f"      With it: {_status_brief(m.status)}; {alone}: {_status_brief(r.plan_status)}.")
        lines.append(
            f"      It removes a shortfall from {_n(m.removes_shortfall, 'future')} and adds one to "
            f"{_n(m.adds_shortfall, 'future')}."
        )
        lines.append(
            f"      Against {against}, this profile values it at {_gain_line(m.gain, reference)}; by term: "
            f"{_terms_words(m)}."
        )
        if m.versus_offer is not None and r.chosen is not None:
            lines.append(
                f"      Against {against} with the spending rule above: {_gain_line(m.versus_offer, reference)}; it "
                f"removes a shortfall from {_n(m.removes_vs_offer, 'future')} and adds one to "
                f"{_n(m.adds_vs_offer, 'future')} there."
            )
        lines.append(
            f"      {m.trials} futures cannot rule out a rare harm: a future that runs short only with it may not be "
            "among them."
        )
    rest = [m for m in t.measured if not m.confirmed]
    if not offered and not t.offered:
        if rest:
            lines.append("  None was confirmed. Measured and not offered:")
        elif t.stopped == "budget":
            lines.append("  None was measured: the trial budget for this part ran out first.")
        else:
            lines.append(
                f"  None was measured: none of the {_n(len(t.candidates), 'trade-off')} tried showed a gain without "
                f"adding a shortfall on {r.screening_trials} screening futures."
            )
    elif rest:
        lines.append("  Measured and not offered:")
    for m in rest:
        lines.append(
            f"  - {_tradeoff_words(m.kind, t)} It adds a shortfall to {_n(m.adds_shortfall, 'future')}; this profile "
            f"values it at {_gain_line(m.gain, reference)}."
            + (
                f" Against {against} with the spending rule above: {_gain_line(m.versus_offer, reference)}, adding a "
                f"shortfall to {_n(m.adds_vs_offer, 'future')} there."
                if m.versus_offer is not None
                else ""
            )
        )
    if t.measured:
        lines.append(
            f"  Each was screened on {r.screening_trials} futures and measured on {r.evaluation_trials} other futures, "
            "the ones the status above counts. Savings are the household's bank, investment and retirement accounts, "
            "checked each January."
        )
    if t.stopped == "budget" and t.measured:
        lines.append("  (The trial budget for this part ran out before it finished; this is what was measured.)")
    return [*lines, ""]


def _reactive_lines(advice: Advice) -> list[str]:
    """The reactive-rules section (nothing when the stage was skipped or did not run)."""
    r = advice.reactive
    if r is None or r.kind is None:
        return []
    withdrawn = () if advice.final is None else advice.final.withdrawn
    if r.kind == "guardrail":
        lines = _guardrail_lines(advice, r, advice.reference_consumption)
        if r.retirement is not None:
            lines += _retire_lines(advice, r, r.retirement, advice.reference_consumption)
        if r.tradeoffs is not None and r.tradeoffs.stopped != "not_applicable":
            lines += _tradeoff_lines(r, r.tradeoffs, advice.reference_consumption, withdrawn)
        return lines
    return _prosperity_lines(r, advice.reference_consumption, withdrawn)


_VERSUS_WORDS = {
    "written": "the household as written",
    "plan": "the household without it",
    "guardrail": "the spending rule above",
}


def _offer_words(advice: Advice, name: str) -> str:
    """What the last check calls an offer."""
    rules = advice.reactive
    if name == "plan":
        return "The steps together"
    if rules is not None and name in ("guardrail", "prosperity") and rules.chosen is not None:
        return f"The spending rule ({rules.chosen.step})"
    if name == "retirement":
        return "The retirement delay"
    base, _, with_rule = name.partition("+")
    words = {"delay": "working longer", "bands": "spending by savings bands", "both": "both together"}.get(base, base)
    return f"The trade-off of {words}{' with the spending rule' if with_rule else ''}"


def _final_lines(advice: Advice) -> list[str]:
    """The last check: every offer once on the reserved futures."""
    final = advice.final
    if final is None or not final.rows:
        return []
    lines = [
        "THE LAST CHECK",
        (
            f"  Everything above was measured once more on {final.trials} futures kept aside, which nothing was chosen "
            "on. These are the numbers to rely on where they differ."
        ),
    ]
    for name in dict.fromkeys(r.name for r in final.rows):
        rows = final.of(name)
        verdict = (
            "held up"
            if all(r.holds for r in rows)
            else "withdrawn"
            if name in final.withdrawn
            else "did not bring the household within its tolerance here"
            if rows[0].family in ("guardrail", "retirement")
            else "did not come out ahead here"
        )
        lines.append(f"  - {_offer_words(advice, name)}: {verdict}. With it: {_status_brief(rows[0].status)}.")
        for r in rows:
            lines.append(
                f"      Against {_VERSUS_WORDS.get(r.versus, r.versus)}: "
                f"{_gain_line(r.gain, advice.reference_consumption)}. It removes a shortfall from "
                f"{_n(r.removes_shortfall, 'future')} and adds one to {_n(r.adds_shortfall, 'future')}; the chance of "
                f"adding one could still be as high as {_pct(r.adds_high)}."
            )
    return [*lines, ""]


def step_words(tokens: Sequence[str], data: Mapping[str, Any] | None) -> str:
    """Several steps in words, joined with "and"."""
    return " and ".join(describe_step(t, data) for t in tokens)
