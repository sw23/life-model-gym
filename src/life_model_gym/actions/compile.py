# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Compile a plan into a changed household spec.

:func:`compile_plan` applies a plan's steps, in order, as JSON merge patches
(:func:`life_model.api.merge_patch`) to the household's spec data and returns the new spec as plain data. It
never mutates its input. Each family maps onto what the spec offers:

========  ==========================================================================================
Family    Spec change
========  ==========================================================================================
k401      ``now``: the 401(k)'s ``pretax_contrib_pct`` / ``roth_contrib_pct`` (``max``: a payroll
          ``contribution_plans`` entry with ``max_out`` for the bucket); the account's other contribution
          plans are dropped. ``age`` / ``year``: a ``change_contribution`` event for the bucket and a
          ``stop_contribution`` event for the other (``0``: one ``stop_contribution`` for both).
ira       A ``contribution_plans`` entry with ``max_out`` from the bank into the person's first IRA of the
          kind (a new empty one when there is none); a later timing sets the entry's ``start`` and ends the
          person's other IRA plans the month before (``now`` drops them). ``off`` (extended vocabulary): the
          person's IRA plans are dropped (``now``) or end the month before the timing.
hsa       The same for the HSA, through payroll when the person has a W-2 job; ``0`` (extended) drops or ends
          the HSA's plans as ``ira:off`` does.
save      (extended) ``now``: a ``contribution_plans`` entry ``{account, pay_pct, source: bank}`` into the
          person's first brokerage account (a new empty one when there is none), replacing the person's plans
          into it, or, when they are one plain ``pay_pct`` plan (every month, no window), changing its
          ``pay_pct`` in place (as the engine's ``change_contribution`` does); ``0`` drops them. ``age`` /
          ``year``: a ``change_contribution`` event with ``pay_pct`` (after a ``stop_contribution`` when the
          plans into it are not one plain ``pay_pct`` plan); ``0``: a ``stop_contribution`` event.
sweep     ``savings_policy`` (``cash_floor``: months of the household's starting living spending, rounded
          to 100; ``sweep_to``: the person's first brokerage account, a new empty one when there is none)
          with ``start_year`` for a later timing; ``off`` removes the policy or sets its ``end_year``.
alloc     ``allocation_pct`` ``{equity, bond}`` on every account of the person that follows the economy
          (100 removes it: the account then follows the equity return).
extra     The loan's ``extra_principal_monthly`` (a mortgage's is on its home's ``mortgage``); ``all``
          (extended) sets it to :func:`~life_model_gym.actions.steps.payoff_amount`, at least the principal owed, so the first
          month's payment pays the loan off.
card      (extended) The credit card's ``payment_strategy`` (``minimum``, ``fixed``, ``full_balance``);
          ``fixed`` needs the card's ``payment_monthly``.
prepay    A ``prepay_mortgage`` event at the end of the timing's first month (the run's first month for
          ``now``, January for a year), ``cash_floor`` six months of household spending.
retire    ``age``: ``retirement_age``. ``now``: a ``retire`` event in the first month. The person's own
          ``retire`` events are dropped, and an unset ``claim_age`` is pinned to the claim the spec implied
          (the old retirement age), so retiring does not move the claim. A planned change of living spending
          tied to the person stopping work (an event whose id is ``retirement_spending_<person id>`` or starts
          with ``retirement_spending_<person id>__``) moves with the retirement: it is re-dated to the new age
          (of the person), or to the first month for ``now``, keeping its change and its owner. No other event
          moves, and a spec without such events compiles as before.
claim     ``age``: ``social_security.claim_age``. ``now`` / ``year``: a ``claim_social_security`` event (the
          first month, or January of the year). The person's other claim events are dropped.
roth      One ``convert_to_roth`` event with ``fill_bracket_pct`` per year of the window (from the
          traditional IRAs, else in plan from the 401(k) with pre-tax money); the person's standing
          ``roth_conversion`` is dropped. Pre-tax money counts when the household as changed by the plan's
          earlier steps holds it or saves into it (a ``k401`` pre-tax step before the conversion).
order     ``withdrawal_order`` (``dflt`` removes it).
spend     ``now``: each person's ``spending.amount_annual``. ``age`` (the head's) / ``year``: a
          ``change_spending`` event with ``change_pct`` for each person with spending.
========  ==========================================================================================

Every family of every vocabulary compiles (:data:`~life_model_gym.actions.steps.TOKEN_FAMILIES`); ``vocabulary=`` restricts a
plan to one vocabulary's steps. Each step is checked against the household as the plan's earlier steps left it, so a step may rely on an earlier
one (a conversion of the pre-tax money a deferral step starts).

Items a change must name (an account in a contribution plan, a home in an event) get a generated ``id`` when
they have none (``<person>_<kind>``, made unique). Two steps that set the same thing at the same time raise
:class:`~life_model_gym.actions.steps.ConflictingSteps`; a conditional step raises
:class:`~life_model_gym.actions.steps.ConditionalStepUnsupported`; a step whose target is missing or that the spec cannot
carry out raises :class:`~life_model_gym.actions.steps.StepNotApplicable`.
"""

import calendar
from collections.abc import Callable
from typing import Any

from life_model.api import merge_patch

from .steps import (
    CARD_STRATEGIES,
    CLAIM_MAX_AGE,
    CLAIM_MIN_AGE,
    TOKEN_FAMILIES,
    WITHDRAWAL_ORDERS,
    ConditionalStepUnsupported,
    ConflictingSteps,
    ItemRef,
    Plan,
    Step,
    StepNotApplicable,
    allocation_accounts,
    birth_year_month,
    brokerage_plan_state,
    check_vocabulary,
    effective_claim_age,
    end_year,
    find_item,
    first_year_of,
    has_earned_income,
    has_own_bank,
    head_id,
    items,
    months_of_spending,
    payoff_amount,
    people,
    person_by_id,
    person_index,
    plain_pay_plan,
    pretax_sources,
    roth_window,
    social_security_claim_events,
    spec_data,
    start_month,
    start_year,
    us_block,
)

__all__ = [
    "PREPAY_FLOOR_MONTHS",
    "RETIREMENT_SPENDING_ID",
    "compile_plan",
    "retirement_spending_events",
    "step_time",
]

#: Months of household spending a ``prepay`` step leaves in the bank.
PREPAY_FLOOR_MONTHS = 6


def compile_plan(spec: Any, plan: "Plan | str", *, vocabulary: str | None = None) -> dict:
    """The household spec with ``plan`` applied, as plain JSON-serializable data.

    ``spec`` is anything ``life_model.api.load_spec`` accepts (it is not mutated); ``plan`` a :class:`Plan`
    or a plan token. ``Plan.EMPTY`` returns the household as written (normalized spec data). ``vocabulary`` (a key
    of :data:`~life_model_gym.actions.steps.VOCABULARIES`) refuses a step outside that vocabulary; None compiles a step of any.

    Raises:
        ConditionalStepUnsupported: A step has a condition timing (:func:`life_model_gym.actions.rules.compile_with_rules`
            splits such a plan into a compiled spec and the rules the trials carry out).
        ConflictingSteps: Two steps set the same thing at the same time.
        StepNotApplicable: A step's target is not in the household, the spec cannot express the step, or the
            step is not in ``vocabulary``.
    """
    if isinstance(plan, str):
        plan = Plan.parse(plan)
    if vocabulary is not None:
        check_vocabulary(plan, vocabulary)
    data = spec_data(spec)
    for step in plan.steps:
        if step.timing.kind == "condition":
            raise ConditionalStepUnsupported(
                f"{step.token()}: a condition timing needs conditional rules, which a household spec does not have"
            )
    _check_conflicts(data, plan)
    for step in plan.steps:
        data = _COMPILERS[step.family](data, step)
    return data


# --------------------------------------------------------------------------------------------------
# Conflicts
# --------------------------------------------------------------------------------------------------


def step_time(data: dict, step: Step) -> tuple[int, int]:
    """The ``(year, month)`` a step takes effect in this household."""
    timing = step.timing
    if timing.kind == "now":
        return start_year(data), start_month(data)
    person = _timing_person(data, step)
    year = first_year_of(data, person, timing)
    if timing.kind == "age":
        return year, birth_year_month(data, person)[1]
    return year, 1


def _check_conflicts(data: dict, plan: Plan) -> None:
    seen: dict[tuple, Step] = {}
    for step in plan.steps:
        family = TOKEN_FAMILIES[step.family]
        key: tuple = (step.family, step.target)
        if not family.once:
            key += (step_time(data, step),)
        if key in seen:
            raise ConflictingSteps(f"{seen[key].token()} and {step.token()} both set {step.family} for {step.target}")
        seen[key] = step
    roth: dict[str, list[tuple[Step, set[int]]]] = {}
    for step in plan.steps:
        if step.family != "roth":
            continue
        person = _person(data, step.target)
        years = set(roth_window(data, person, step))
        for other, other_years in roth.get(step.target, []):
            if years & other_years:
                raise ConflictingSteps(
                    f"{other.token()} and {step.token()} convert for {step.target} in the same years"
                )
        roth.setdefault(step.target, []).append((step, years))


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _person(data: dict, person_id: str) -> dict:
    person = person_by_id(data, person_id)
    if person is None:
        raise StepNotApplicable(f"no person {person_id!r} in the household")
    return person


def _item(data: dict, ref: str, collection: str, kinds: tuple[str, ...], family: str) -> ItemRef:
    where = find_item(data, ref, collection)
    if where is None or where.get(data).get("kind") not in kinds:
        raise StepNotApplicable(f"{family}: no {'/'.join(kinds)} {ref!r} in the household")
    return where


def _timing_person(data: dict, step: Step) -> dict:
    """The person whose age an ``age`` timing counts: the target person, the target item's owner, or the head."""
    family = TOKEN_FAMILIES[step.family]
    if family.target_kind == "household":
        return _person(data, head_id(data))
    if family.target_kind == "person":
        return _person(data, step.target)
    collection = {"home": "housing", "card": "debts"}.get(family.target_kind)
    where = find_item(data, step.target, collection)
    if where is None:
        raise StepNotApplicable(f"{step.family}: no item {step.target!r} in the household")
    return where.person(data)


def _check_time(data: dict, step: Step, person: dict) -> tuple[int, int]:
    """The step's ``(year, month)``, checked to fall inside the run and not before the person's current age."""
    year, month = step_time(data, step)
    if step.timing.kind == "age" and step.timing.value < int(person["age"]):
        raise StepNotApplicable(f"{step.token()}: {person['id']} is already {person['age']}")
    if not (start_year(data), start_month(data)) <= (year, month) or year > end_year(data):
        raise StepNotApplicable(f"{step.token()}: {year}-{month:02d} is outside the run")
    return year, month


def _at(step: Step, person_id: str | None = None) -> dict:
    """The ``at`` of an event for the step's timing (an ``age`` of ``person_id`` when given)."""
    timing = step.timing
    if timing.kind == "age":
        at: dict[str, Any] = {"age": int(timing.value)}
        if person_id is not None:
            at["person"] = person_id
        return at
    if timing.kind == "year":
        return {"year": int(timing.value)}
    raise ValueError(f"no event date for a {timing.kind!r} timing")


def _first_month_at(data: dict) -> dict:
    return {"year": start_year(data), "month": start_month(data)}


def _all_ids(node: Any, out: set[str]) -> set[str]:
    if isinstance(node, dict):
        if isinstance(node.get("id"), str):
            out.add(node["id"])
        for value in node.values():
            _all_ids(value, out)
    elif isinstance(node, list):
        for value in node:
            _all_ids(value, out)
    return out


def _new_id(data: dict, base: str) -> str:
    taken = _all_ids(data, set())
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}_{n}", n + 1
    return candidate


def _ensure_id(data: dict, where: ItemRef) -> tuple[dict, str]:
    """``(data, id)``: the item's id, generating ``<person>_<kind>`` when it has none."""
    item = where.get(data)
    if item.get("id") is not None:
        return data, str(item["id"])
    person = where.person(data)
    new = _new_id(data, f"{person['id']}_{item['kind']}")
    patch = {"people": {where.person_index: {where.collection: {where.index: {"id": new}}}}}
    return merge_patch(data, patch), new


def _patch_person(data: dict, person_id: str, patch: dict) -> dict:
    return merge_patch(data, {"people": {person_index(data, person_id): patch}})


def _patch_item(data: dict, where: ItemRef, patch: dict) -> dict:
    return merge_patch(data, {"people": {where.person_index: {where.collection: {where.index: patch}}}})


def _add_events(data: dict, events: list[dict]) -> dict:
    return merge_patch(data, {"events+": events}) if events else data


def _drop_events(data: dict, indexes: list[int]) -> dict:
    return merge_patch(data, {"events": {index: None for index in indexes}}) if indexes else data


def _add_account(data: dict, person_id: str, account: dict) -> tuple[dict, str]:
    """Open an empty account for the person at the start: ``(data, id)``."""
    new = _new_id(data, f"{person_id}_{account['kind']}")
    data = _patch_person(data, person_id, {"accounts+": [{**account, "id": new}]})
    return data, new


def _month_string(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def _month_before(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def _parse_month(value: Any, end: bool) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, int):
        return (value, 12 if end else 1)
    year, month = str(value).split("-")[:2]
    return int(year), int(month)


def _replace_plans(
    data: dict, person_id: str, matches: Callable[[dict], bool], new: dict | None, when: tuple[int, int] | None
) -> dict:
    """Replace the person's contribution plans that ``matches`` selects with ``new`` (None: with nothing): from the
    start (``when`` None: they are dropped), or from ``when`` (each ends the month before; one starting then or
    later is dropped)."""
    person = _person(data, person_id)
    plans = []
    for plan in person.get("contribution_plans") or []:
        if not matches(plan):
            plans.append(plan)
            continue
        if when is None:
            continue
        start = _parse_month(plan.get("start"), end=False)
        if start is not None and start >= when:
            continue
        last = _month_before(*when)
        current_end = _parse_month(plan.get("end"), end=True)
        if plan.get("until_age") is None and (current_end is None or current_end > last):
            plan = {**plan, "end": _month_string(*last)}
        plans.append(plan)
    if new is None:
        return _patch_person(data, person_id, {"contribution_plans": plans or None})
    if when is not None:
        new = {**new, "start": _month_string(*when)}
    return _patch_person(data, person_id, {"contribution_plans": [*plans, new]})


# --------------------------------------------------------------------------------------------------
# Families
# --------------------------------------------------------------------------------------------------


def _compile_k401(data: dict, step: Step) -> dict:
    where = _item(data, step.target, "accounts", ("401k",), "k401")
    person = where.person(data)
    account = where.get(data)
    if account.get("job") not in {j.get("id") for j in person.get("jobs") or []}:
        raise StepNotApplicable(f"k401: {step.target} is not offered by one of {person['id']}'s jobs")
    pct, route = step.params
    bucket = "pretax" if route == "pre" else "roth"
    other = "roth" if bucket == "pretax" else "pretax"
    data, account_id = _ensure_id(data, where)
    if step.timing.kind == "now":
        fields: dict[str, Any] = {"pretax_contrib_pct": 0.0, "roth_contrib_pct": 0.0}
        if pct not in ("0", "max"):
            fields[f"{bucket}_contrib_pct"] = float(pct)
        data = _patch_item(data, where, fields)
        person = where.person(data)
        plans = [p for p in person.get("contribution_plans") or [] if p.get("account") != account_id]
        if pct == "max":
            plans.append({"account": account_id, "max_out": True, "source": "payroll", "bucket": bucket})
        return _patch_person(data, person["id"], {"contribution_plans": plans or None})
    _check_time(data, step, person)
    base = {"person": person["id"], "at": _at(step), "account": account_id}
    if pct == "0":
        return _add_events(data, [{**base, "action": "stop_contribution"}])
    change: dict[str, Any] = {**base, "action": "change_contribution", "bucket": bucket}
    if pct == "max":
        change["max_out"] = True
    else:
        change["pay_pct"] = float(pct)
    return _add_events(data, [change, {**base, "action": "stop_contribution", "bucket": other}])


def _compile_funding(data: dict, step: Step, kinds: tuple[str, ...], account_kind: str, where: ItemRef | None) -> dict:
    """``ira`` / ``hsa``: fund ``account_kind`` to the limit, replacing the person's plans into ``kinds``."""
    person = _person(data, step.target) if where is None else where.person(data)
    if not has_earned_income(person):
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no job or business (contributions need pay)")
    if where is None:
        existing = items(person, "accounts", (account_kind,))
        if existing:
            where = ItemRef(person_index(data, person["id"]), "accounts", existing[0][0])
    if where is None:
        data, account_id = _add_account(data, person["id"], {"kind": account_kind, "balance": 0.0})
    else:
        data, account_id = _ensure_id(data, where)
    person = _person(data, person["id"])
    when = None if step.timing.kind == "now" else _check_time(data, step, person)
    ids_of_kind = {a.get("id") for a in person.get("accounts") or [] if a.get("kind") in kinds}
    source = "payroll" if account_kind == "hsa" and person.get("jobs") else "bank"
    new = {"account": account_id, "max_out": True, "source": source}
    return _replace_plans(data, person["id"], lambda plan: plan.get("account") in ids_of_kind, new, when)


def _stop_funding(data: dict, step: Step, person: dict, account_ids: set) -> dict:
    """``ira:off`` / ``hsa:0``: the person's contribution plans into ``account_ids`` are dropped (``now``) or end the
    month before the timing."""
    if not any(plan.get("account") in account_ids for plan in person.get("contribution_plans") or []):
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no contribution plan to stop")
    when = None if step.timing.kind == "now" else _check_time(data, step, person)
    return _replace_plans(data, person["id"], lambda plan: plan.get("account") in account_ids, None, when)


def _compile_ira(data: dict, step: Step) -> dict:
    if step.params[0] == "off":
        person = _person(data, step.target)
        ids = {a.get("id") for _, a in items(person, "accounts", ("traditional_ira", "roth_ira")) if a.get("id")}
        return _stop_funding(data, step, person, ids)
    kind = "traditional_ira" if step.params[0] == "trad" else "roth_ira"
    return _compile_funding(data, step, ("traditional_ira", "roth_ira"), kind, None)


def _compile_hsa(data: dict, step: Step) -> dict:
    where = _item(data, step.target, "accounts", ("hsa",), "hsa")
    if step.params[0] == "0":
        account_id = where.get(data).get("id")
        return _stop_funding(data, step, where.person(data), {account_id} if account_id is not None else set())
    return _compile_funding(data, step, ("hsa",), "hsa", where)


def _first_brokerage(data: dict, person: dict) -> tuple[dict, str]:
    """``(data, id)`` of the person's first brokerage account, opening an empty one when there is none."""
    brokerages = items(person, "accounts", ("brokerage",))
    if brokerages:
        return _ensure_id(data, ItemRef(person_index(data, person["id"]), "accounts", brokerages[0][0]))
    return _add_account(data, person["id"], {"kind": "brokerage", "balance": 0.0})


def _compile_save(data: dict, step: Step) -> dict:
    person = _person(data, step.target)
    if not person.get("jobs"):
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no W-2 job (saving is a percent of its pay)")
    if not has_own_bank(person):
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no bank account to save from")
    (pct,) = step.params
    if pct == "0" and brokerage_plan_state(person) == "0":
        raise StepNotApplicable(f"{step.token()}: {person['id']} saves nothing into a brokerage account to stop")
    data, account_id = _first_brokerage(data, person)
    person = _person(data, person["id"])
    plans = list(person.get("contribution_plans") or [])
    into = [i for i, plan in enumerate(plans) if plan.get("account") == account_id]
    plain = all(plain_pay_plan(plans[i]) for i in into)
    if step.timing.kind == "now":
        if pct == "0":
            kept = [plan for i, plan in enumerate(plans) if i not in into]
        elif into and plain:
            kept = list(plans)
            kept[into[0]] = {**plans[into[0]], "pay_pct": float(pct)}
        else:
            kept = [plan for i, plan in enumerate(plans) if i not in into]
            kept.append({"account": account_id, "pay_pct": float(pct), "source": "bank"})
        return _patch_person(data, person["id"], {"contribution_plans": kept or None})
    _check_time(data, step, person)
    base = {"person": person["id"], "at": _at(step), "account": account_id}
    stop = {**base, "action": "stop_contribution"}
    if pct == "0":
        return _add_events(data, [stop])
    change = {**base, "action": "change_contribution", "pay_pct": float(pct)}
    return _add_events(data, [change] if plain else [stop, change])


def _compile_sweep(data: dict, step: Step) -> dict:
    person = _person(data, step.target)
    (floor,) = step.params
    policy = person.get("savings_policy")
    if step.timing.kind == "now":
        if floor == "off":
            if policy is None:
                raise StepNotApplicable(f"{step.token()}: {person['id']} has no savings policy to end")
            return _patch_person(data, person["id"], {"savings_policy": None})
        start = None
    else:
        start, _ = _check_time(data, step, person)
        if floor == "off":
            if policy is None:
                raise StepNotApplicable(f"{step.token()}: {person['id']} has no savings policy to end")
            if start <= start_year(data):
                return _patch_person(data, person["id"], {"savings_policy": None})
            return _patch_person(data, person["id"], {"savings_policy": {"end_year": start - 1}})
        if policy is not None:
            raise StepNotApplicable(
                f"{step.token()}: a person holds one savings policy, so a later one cannot follow "
                f"{person['id']}'s current one"
            )
    if not any(not a.get("reserve") for _, a in items(person, "accounts", ("bank",))):
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no bank account to sweep")
    brokerages = items(person, "accounts", ("brokerage",))
    if brokerages:
        data, target = _ensure_id(data, ItemRef(person_index(data, person["id"]), "accounts", brokerages[0][0]))
    else:
        data, target = _add_account(data, person["id"], {"kind": "brokerage", "balance": 0.0})
    new: dict[str, Any] = {"cash_floor": months_of_spending(data, int(floor)), "sweep_to": target}
    if start is not None:
        new["start_year"] = start
    data = _patch_person(data, person["id"], {"savings_policy": None})
    return _patch_person(data, person["id"], {"savings_policy": new})


def _compile_alloc(data: dict, step: Step) -> dict:
    person = _person(data, step.target)
    accounts = allocation_accounts(person)
    if not accounts:
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no account that follows the economy")
    equity = int(step.params[0])
    allocation = None if equity == 100 else {"equity": float(equity), "bond": float(100 - equity)}
    pi = person_index(data, person["id"])
    patch = {"accounts": {index: {"allocation_pct": None} for index, _ in accounts}}
    data = merge_patch(data, {"people": {pi: patch}})
    if allocation is None:
        return data
    return merge_patch(data, {"people": {pi: {"accounts": {i: {"allocation_pct": allocation} for i, _ in accounts}}}})


def _loan_where(data: dict, step: Step) -> ItemRef:
    where = find_item(data, step.target)
    if where is None:
        raise StepNotApplicable(f"{step.family}: no loan {step.target!r} in the household")
    item = where.get(data)
    if where.collection == "housing":
        if item.get("kind") != "home" or not item.get("mortgage"):
            raise StepNotApplicable(f"{step.family}: {step.target} has no mortgage")
    elif where.collection != "debts" or item.get("kind") not in ("car", "student"):
        raise StepNotApplicable(f"{step.family}: {step.target} is not a mortgage, car or student loan")
    return where


def _compile_extra(data: dict, step: Step) -> dict:
    where = _loan_where(data, step)
    if step.params[0] == "all":
        amount = payoff_amount(data, where)
        if amount is None:
            raise StepNotApplicable(f"{step.token()}: no balance to pay off (or a student loan in deferment)")
    else:
        amount = float(step.params[0])
    patch = {"extra_principal_monthly": float(amount)}
    if where.collection == "housing":
        patch = {"mortgage": patch}
    return _patch_item(data, where, patch)


def _compile_card(data: dict, step: Step) -> dict:
    where = _item(data, step.target, "debts", ("credit_card",), "card")
    card = where.get(data)
    strategy = CARD_STRATEGIES[step.params[0]]
    if strategy == "fixed" and float(card.get("payment_monthly") or 0) <= 0:
        raise StepNotApplicable(f"{step.token()}: the card has no fixed payment (payment_monthly)")
    return _patch_item(data, where, {"payment_strategy": strategy})


def _compile_prepay(data: dict, step: Step) -> dict:
    where = _loan_where(data, step)
    if where.collection != "housing":
        raise StepNotApplicable(f"prepay: {step.target} is not a mortgaged home")
    person = where.person(data)
    if step.timing.kind == "now":
        year, month = start_year(data), start_month(data)
    else:
        year, _ = _check_time(data, step, person)
        month = start_month(data) if year == start_year(data) else 1
    data, home_id = _ensure_id(data, where)
    event = {
        "action": "prepay_mortgage",
        "person": person["id"],
        "home": home_id,
        "at": {"year": year, "month": month, "day": calendar.monthrange(year, month)[1]},
        "cash_fraction": int(step.params[0]) / 100.0,
        "cash_floor": months_of_spending(data, PREPAY_FLOOR_MONTHS),
    }
    return _add_events(data, [event])


def _pin_claim(data: dict, person: dict) -> dict:
    """Keep the person's Social Security claim where the spec put it when the retirement age moves: an unset
    ``claim_age`` (which follows the retirement age) is set to the claim the spec implied."""
    block, path = us_block(person, "social_security")
    if block is None or block.get("claim_age") is not None or social_security_claim_events(data, person["id"]):
        return data
    patch: dict = {"claim_age": float(person["retirement_age"])}
    for key in reversed(path):
        patch = {key: patch}
    return _patch_person(data, person["id"], patch)


def _compile_retire(data: dict, step: Step) -> dict:
    person = _person(data, step.target)
    if not has_earned_income(person):
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no job or business to retire from")
    if step.timing.kind == "age":
        _check_time(data, step, person)
    data = _pin_claim(data, person)
    retire_events = [
        i
        for i, e in enumerate(data.get("events") or [])
        if e.get("person") == person["id"] and e.get("action") == "retire"
    ]
    data = _drop_events(data, retire_events)
    if step.timing.kind == "now":
        at: dict[str, Any] = _first_month_at(data)
        data = _add_events(data, [{"action": "retire", "person": person["id"], "at": at}])
    else:
        at = {"age": int(step.timing.value), "person": person["id"]}
        data = _patch_person(data, person["id"], {"retirement_age": float(step.timing.value)})
    return _redate_retirement_spending(data, person["id"], at)


#: Id prefix of the events that change living spending when an earner stops working (see :func:`_compile_retire`).
RETIREMENT_SPENDING_ID = "retirement_spending_"


def retirement_spending_events(data: dict, person_id: str) -> list[int]:
    """Indexes of the events tied to ``person_id`` stopping work: an id exactly ``retirement_spending_<id>`` or
    starting with ``retirement_spending_<id>__`` (so ``adult1`` never matches ``adult10``'s)."""
    own = f"{RETIREMENT_SPENDING_ID}{person_id}"
    return [
        index
        for index, event in enumerate(data.get("events") or [])
        if isinstance(event.get("id"), str) and (event["id"] == own or event["id"].startswith(own + "__"))
    ]


def _redate_retirement_spending(data: dict, person_id: str, at: dict) -> dict:
    """Move the person's retirement spending events to ``at`` (their ``change_pct`` and owner unchanged)."""
    for index in retirement_spending_events(data, person_id):
        data = merge_patch(data, {"events": {index: {"at": None}}})
        data = merge_patch(data, {"events": {index: {"at": dict(at)}}})
    return data


def _compile_claim(data: dict, step: Step) -> dict:
    person = _person(data, step.target)
    block, path = us_block(person, "social_security")
    if block is None:
        raise StepNotApplicable(f"{step.token()}: {person['id']} has no Social Security record")
    claimed = effective_claim_age(data, person)
    if claimed is not None and claimed <= float(person["age"]):
        raise StepNotApplicable(f"{step.token()}: {person['id']} already claims (from {claimed:g})")
    if step.timing.kind == "now":
        year, age = start_year(data), float(person["age"])
    else:
        year, _ = _check_time(data, step, person)
        age = float(step.timing.value) if step.timing.kind == "age" else float(year - birth_year_month(data, person)[0])
    if not CLAIM_MIN_AGE <= age <= CLAIM_MAX_AGE:
        raise StepNotApplicable(f"{step.token()}: a claim must be at {CLAIM_MIN_AGE}-{CLAIM_MAX_AGE}, not {age:g}")
    data = _drop_events(data, social_security_claim_events(data, person["id"]))
    if step.timing.kind == "age":
        patch: dict = {"claim_age": float(step.timing.value)}
        for key in reversed(path):
            patch = {key: patch}
        return _patch_person(data, person["id"], patch)
    at = _first_month_at(data) if step.timing.kind == "now" else {"year": year}
    return _add_events(data, [{"action": "claim_social_security", "person": person["id"], "at": at}])


def _compile_roth(data: dict, step: Step) -> dict:
    person = _person(data, step.target)
    sources = pretax_sources(person, data)
    if not sources:
        raise StepNotApplicable(f"{step.token()}: {person['id']} holds no pre-tax money to convert")
    if step.timing.kind != "now":
        _check_time(data, step, person)
    years = roth_window(data, person, step)
    if not years:
        raise StepNotApplicable(f"{step.token()}: the conversion window holds no simulated year")
    _, path = us_block(person, "roth_conversion")
    patch: dict = {path[-1]: None}
    for key in reversed(path[:-1]):
        patch = {key: patch}
    data = _patch_person(data, person["id"], patch)
    base: dict[str, Any] = {"action": "convert_to_roth", "person": person["id"]}
    index, account = sources[0]
    if account.get("kind") == "401k":
        data, source_id = _ensure_id(data, ItemRef(person_index(data, person["id"]), "accounts", index))
        base["source"] = source_id
    bracket = float(step.params[0])
    return _add_events(data, [{**base, "at": {"year": y}, "fill_bracket_pct": bracket} for y in years])


def _compile_order(data: dict, step: Step) -> dict:
    (name,) = step.params
    return merge_patch(data, {"withdrawal_order": None if name == "dflt" else list(WITHDRAWAL_ORDERS[name])})


def _compile_spend(data: dict, step: Step) -> dict:
    pct = float(step.params[0])
    spenders = [p for p in people(data) if float((p.get("spending") or {}).get("amount_annual") or 0) > 0]
    if not spenders:
        raise StepNotApplicable(f"{step.token()}: nobody in the household has living spending")
    if step.timing.kind == "now":
        for p in spenders:
            amount = round(float(p["spending"]["amount_annual"]) * (1 + pct / 100.0), 2)
            data = _patch_person(data, p["id"], {"spending": {"amount_annual": amount}})
        return data
    head = _person(data, head_id(data))
    _check_time(data, step, head)
    at = _at(step, head["id"])
    return _add_events(
        data, [{"action": "change_spending", "person": p["id"], "at": at, "change_pct": pct} for p in spenders]
    )


_COMPILERS: dict[str, Callable[[dict, Step], dict]] = {
    "k401": _compile_k401,
    "ira": _compile_ira,
    "hsa": _compile_hsa,
    "save": _compile_save,
    "sweep": _compile_sweep,
    "alloc": _compile_alloc,
    "extra": _compile_extra,
    "card": _compile_card,
    "prepay": _compile_prepay,
    "retire": _compile_retire,
    "claim": _compile_claim,
    "roth": _compile_roth,
    "order": _compile_order,
    "spend": _compile_spend,
}
