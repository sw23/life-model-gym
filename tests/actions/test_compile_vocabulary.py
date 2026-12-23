# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Compiling the extended vocabulary's steps (``save``, ``card``, ``ira:off``, ``hsa:0``, ``extra:0``, ``extra:all``).

* **The spec change.** Each step compiles to a spec that validates and carries the change the family's doc names.
* **What it does.** On generated households, a short trial of the compiled spec shows the change acting: money saved
  into the brokerage account, a card paid off each month, a loan paid off in the first month, contributions stopped.
* **The live lever.** A trial of ``compile_plan(spec, "<edit>@now")`` gives exactly the record of a live trial with
  the edit applied before the first month (:func:`life_model_gym.envs.levers.run_schedule`), for every added step that applies
  to the households tested, on the household as generated and on one whose spec already saves, funds an IRA and an
  HSA, pays extra principal and pays its card at the minimum (so every stop value applies).
"""

import functools
import unittest
import warnings

import pytest
from life_model.api import load_spec

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.steps import (
    FAMILIES,
    ConflictingSteps,
    Plan,
    StepNotApplicable,
    applicable_steps,
    spec_data,
)
from life_model_gym.envs.levers import LiveTrial, lever_ready_spec, run_schedule
from life_model_gym.eval.lever_checks import ledger_rows, record_diff, shorter
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.trials import prepare_trial_spec, simulate_trial
from tests.actions.test_steps import working_household

SEED = 11
YEARS = 4
#: Training-split households of root 0 (indexes into the first twelve) that between them have every added family and
#: value: a retired couple with a student loan (0), a working couple with a car loan and a card (3), a single earner
#: with an HSA, a card and a student loan (5), a working couple with an HSA and a car loan (6), a retired couple who
#: move to a mortgaged home (7).
HOUSEHOLDS = (0, 3, 5, 6, 7)
#: Every added (family, values) the equivalence tests must cover.
ADDED = {
    ("ira", ("off",)),
    ("hsa", ("0",)),
    ("save", ("0",)),
    ("save", ("5",)),
    ("save", ("10",)),
    ("save", ("15",)),
    ("extra", ("0",)),
    ("extra", ("all",)),
    ("card", ("min",)),
    ("card", ("fixed",)),
    ("card", ("full",)),
}


@functools.cache
def _seeds(n: int = 12) -> tuple[int, ...]:
    return tuple(split_household_seeds("train", 0, n))


@functools.cache
def ready(index: int, years: int | None = YEARS, n: int = 12) -> dict:
    spec = draw_household("train", _seeds(n)[index]).spec
    return lever_ready_spec(spec if years is None else shorter(spec, years))


def record(data: dict, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return simulate_trial(prepare_trial_spec(data), seed)[0]


def live(data: dict, schedule, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_schedule(data, seed, schedule, lever_ready=False)


def model_after(data: dict, months: int | None = None, seed: int = SEED):
    """The model of a trial of ``data`` after ``months`` simulated months (None: the whole run)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = LiveTrial(prepare_trial_spec(data), seed)
        while not run.finished and (months is None or run.month_index < months):
            run.step_month()
        return run.model


def added(step) -> bool:
    """A step the extended vocabulary adds to the base."""
    return step.family not in FAMILIES or not FAMILIES[step.family].valid_params(step.params)


def doing_more(data: dict) -> dict:
    """``data`` with the spec already saving 10% of pay, funding a Roth IRA and an HSA to the limit, paying 250 a month
    extra on each loan and paying each card at the minimum, where the household can (so the stop values apply)."""
    steps = applicable_steps(data, vocabulary="extended")
    chosen, seen = [], set()
    for step in steps:
        wanted = {"save": ("10",), "ira": ("roth",), "hsa": ("max",), "extra": ("250",), "card": ("min",)}
        if wanted.get(step.family) == step.params and (step.family, step.target) not in seen:
            seen.add((step.family, step.target))
            chosen.append(step)
    return compile_plan(data, Plan(tuple(chosen))) if chosen else data


def valid(data: dict) -> dict:
    load_spec(data)  # raises on a spec that does not validate
    return data


def person(data: dict, pid: str) -> dict:
    return next(p for p in data["people"] if p["id"] == pid)


def plans(data: dict, pid: str) -> list[tuple]:
    """The person's contribution plans as ``(account, pay_pct, source)`` (the source defaults to the bank)."""
    return [
        (p["account"], p.get("pay_pct"), p.get("source", "bank"))
        for p in person(data, pid).get("contribution_plans") or []
    ]


CARD = {
    "kind": "credit_card",
    "id": "alex_card",
    "credit_limit": 10000,
    "balance": 3000,
    "rate_pct": 22,
    "payment_strategy": "fixed",
    "payment_monthly": 300,
}
CAR = {
    "kind": "car",
    "id": "alex_car",
    "original_amount": 20000,
    "rate_pct": 6,
    "term_years": 5,
    "origination": "2024-01",
}


class TestSpecChange(unittest.TestCase):
    def test_save(self):
        spec = working_household()
        saving = valid(compile_plan(spec, "save:alex:10@now", vocabulary="extended"))
        alex = person(saving, "alex")
        brokerage = [a for a in alex["accounts"] if a["kind"] == "brokerage"]
        self.assertEqual([a["id"] for a in brokerage], ["alex_brokerage"])  # opened, empty
        self.assertEqual(brokerage[0]["balance"], 0.0)
        self.assertEqual(plans(saving, "alex"), [("alex_brokerage", 10.0, "bank")])
        # A plain plan is changed in place; 0 stops it.
        more = valid(compile_plan(saving, "save:alex:15@now"))
        self.assertEqual(plans(more, "alex"), [("alex_brokerage", 15.0, "bank")])
        stopped = valid(compile_plan(saving, "save:alex:0@now"))
        self.assertFalse(person(stopped, "alex").get("contribution_plans"))
        # A later timing is the engine's change_contribution event; 0 its stop_contribution.
        later = valid(compile_plan(spec, "save:alex:5@y2030"))
        self.assertEqual(
            later["events"],
            [
                {
                    "action": "change_contribution",
                    "person": "alex",
                    "at": {"year": 2030},
                    "account": "alex_brokerage",
                    "pay_pct": 5.0,
                },
            ],
        )
        stop = valid(compile_plan(saving, "save:alex:0@age50"))
        self.assertEqual([e["action"] for e in stop["events"]], ["stop_contribution"])
        self.assertEqual(stop["events"][0]["at"], {"age": 50})

    def test_save_replaces_a_plan_it_cannot_change_in_place(self):
        spec = working_household(
            accounts=[
                {"kind": "bank", "balance": 20000},
                {"kind": "brokerage", "id": "alex_taxable", "balance": 5000},
            ],
            contribution_plans=[{"account": "alex_taxable", "amount_annual": 2400}],
        )
        now = valid(compile_plan(spec, "save:alex:10@now"))
        self.assertEqual(plans(now, "alex"), [("alex_taxable", 10.0, "bank")])
        later = valid(compile_plan(spec, "save:alex:10@y2030"))
        self.assertEqual([e["action"] for e in later["events"]], ["stop_contribution", "change_contribution"])

    def test_stop_values(self):
        spec = working_household(
            accounts=[
                {"kind": "bank", "balance": 20000},
                {"kind": "hsa", "id": "alex_hsa", "balance": 1000},
            ]
        )
        funded = compile_plan(spec, "ira:alex:roth@now+hsa:alex_hsa:max@now")
        self.assertEqual(len(person(funded, "alex")["contribution_plans"]), 2)
        no_ira = valid(compile_plan(funded, "ira:alex:off@now"))
        self.assertEqual([p["account"] for p in person(no_ira, "alex")["contribution_plans"]], ["alex_hsa"])
        no_hsa = valid(compile_plan(funded, "hsa:alex_hsa:0@now"))
        self.assertEqual([p["account"] for p in person(no_hsa, "alex")["contribution_plans"]], ["alex_roth_ira"])
        # A later timing ends the plans the month before (alex was born in June).
        later = valid(compile_plan(funded, "ira:alex:off@y2030+hsa:alex_hsa:0@age50"))
        ends = {p["account"]: p.get("end") for p in person(later, "alex")["contribution_plans"]}
        self.assertEqual(ends, {"alex_roth_ira": "2029-12", "alex_hsa": "2035-05"})

    def test_extra_and_card(self):
        spec = working_household(debts=[CAR, CARD])
        paid = valid(compile_plan(spec, "extra:alex_car:all@now+card:alex_card:full@now", vocabulary="extended"))
        debts = {d["id"]: d for d in person(paid, "alex")["debts"]}
        self.assertEqual(debts["alex_car"]["extra_principal_monthly"], 20000.0)  # at least the principal owed
        self.assertEqual(debts["alex_card"]["payment_strategy"], "full_balance")
        stopped = valid(compile_plan(compile_plan(spec, "extra:alex_car:250@now"), "extra:alex_car:0@now"))
        self.assertEqual(person(stopped, "alex")["debts"][0]["extra_principal_monthly"], 0.0)
        for value, strategy in (("min", "minimum"), ("fixed", "fixed"), ("full", "full_balance")):
            changed = valid(compile_plan(spec, f"card:alex_card:{value}@now"))
            self.assertEqual(person(changed, "alex")["debts"][1]["payment_strategy"], strategy)

    def test_steps_that_cannot_apply(self):
        spec = working_household(debts=[{**CARD, "payment_monthly": 0, "payment_strategy": "minimum"}])
        deferred = {"kind": "student", "id": "alex_student", "original_amount": 30000, "rate_pct": 5}
        deferred |= {"term_years": 10, "in_deferment": True}
        cases = [
            (spec, "card:alex_card:fixed@now"),  # no fixed payment
            (spec, "ira:alex:off@now"),  # no IRA plan to stop
            (spec, "save:alex:0@now"),  # nothing saved to stop
            (spec, "card:nobody_card:full@now"),  # no such card
            (working_household(debts=[deferred]), "extra:alex_student:all@now"),  # no payment in deferment
            (working_household(age=70, birth="1955-06", retirement_age=65, jobs=[]), "save:alex:10@now"),  # no job
            (spec, "save:alex:10@age30"),  # an age already passed
        ]
        for data, token in cases:
            with self.subTest(token=token), self.assertRaises(StepNotApplicable):
                compile_plan(data, token)

    def test_vocabulary_and_conflicts(self):
        spec = working_household(debts=[CARD])
        with self.assertRaises(StepNotApplicable):
            compile_plan(spec, "save:alex:10@now", vocabulary="base")
        with self.assertRaises(StepNotApplicable):
            compile_plan(spec, "k401:alex.401k:10,pre@now+card:alex_card:full@now", vocabulary="base")
        self.assertEqual(
            compile_plan(spec, "k401:alex.401k:10,pre@now", vocabulary="base"),
            compile_plan(spec, "k401:alex.401k:10,pre@now"),
        )
        with self.assertRaises(ConflictingSteps):
            compile_plan(spec, "save:alex:5@now+save:alex:10@now")
        with self.assertRaises(ConflictingSteps):
            compile_plan(spec, "card:alex_card:min@now+card:alex_card:full@now")
        valid(compile_plan(spec, "save:alex:5@now+save:alex:10@y2030+save:alex:0@y2035"))
        with self.assertRaises(ValueError):
            compile_plan(spec, "save:alex:10@now", vocabulary="nope")

    def test_does_not_mutate_its_input(self):
        spec = spec_data(working_household(debts=[CAR, CARD]))
        before = spec_data(spec)
        compile_plan(spec, "save:alex:10@now+extra:alex_car:all@now+card:alex_card:full@now")
        self.assertEqual(spec, before)


class TestWhatItDoes(unittest.TestCase):
    def test_saving_fills_the_brokerage_account(self):
        data = ready(3)
        pid = next(s.target for s in applicable_steps(data, ["save"], vocabulary="extended"))
        self.assertEqual(_saved(model_after(data, 24)), {})
        by_year = _saved(model_after(compile_plan(data, f"save:{pid}:10@now"), 24))
        self.assertEqual(set(by_year), {2026, 2027})
        self.assertGreater(by_year[2026], 1000.0)  # monthly, a tenth of the pay the bank can spare
        later = _saved(model_after(compile_plan(data, f"save:{pid}:10@y2027"), 24))
        self.assertEqual(set(later), {2027})  # nothing in 2026

    def test_a_card_paid_in_full_carries_no_balance(self):
        data = ready(3)
        (card_ref,) = {s.target for s in applicable_steps(data, ["card"], vocabulary="extended")}
        pid = next(p["id"] for p in data["people"] if any(d.get("kind") == "credit_card" for d in p.get("debts") or []))
        index = next(i for i, d in enumerate(person(data, pid)["debts"]) if d["kind"] == "credit_card")
        key = f"{pid}.debts[{index}]"

        def card_of(model):
            items = model.household.items
            return items.get(card_ref) or items[key]

        full = card_of(model_after(compile_plan(data, f"card:{card_ref}:full@now"), 3))
        minimum = card_of(model_after(compile_plan(data, f"card:{card_ref}:min@now"), 3))
        self.assertLess(full.balance, 1.0)
        self.assertGreater(minimum.balance, 100.0)

    def test_a_payoff_clears_the_loan_in_the_first_month(self):
        data = ready(3)
        step = next(s for s in applicable_steps(data, ["extra"], vocabulary="extended") if s.params == ("all",))
        self.assertEqual(_loans(model_after(compile_plan(data, step.token()), 1), data)[step.target].principal, 0.0)
        self.assertGreater(_loans(model_after(data, 1), data)[step.target].principal, 0.0)

    def test_stopping_contributions(self):
        data = doing_more(ready(6))
        for step in applicable_steps(data, ["ira", "hsa", "save"], vocabulary="extended"):
            if step.params not in (("off",), ("0",)):
                continue
            with self.subTest(step=step.token()):
                kinds = {"ira": ("traditional_ira", "roth_ira"), "hsa": ("hsa",), "save": ("brokerage",)}[step.family]
                written = model_after(data, 1).household.people[_owner(data, step)]
                self.assertTrue([p for p in written.contribution_plans if _kind(p.account) in kinds])
                stopped = model_after(compile_plan(data, step.token()), 1).household.people[_owner(data, step)]
                self.assertFalse([p for p in stopped.contribution_plans if _kind(p.account) in kinds])


def _saved(model) -> dict[int, float]:
    """Money moved by contribution plans into brokerage accounts, by year."""
    out: dict[int, float] = {}
    for row in ledger_rows(model):
        year, _, _, kind, amount, _, to_account, _, _, cause = row
        if kind == "contribution" and cause == "contribution plan" and str(to_account).startswith("BrokerageAccount"):
            out[int(year)] = out.get(int(year), 0.0) + amount
    return out


def _kind(account) -> str:
    return {
        "TraditionalIRA": "traditional_ira",
        "RothIRA": "roth_ira",
        "HealthSavingsAccount": "hsa",
        "BrokerageAccount": "brokerage",
    }.get(type(account).__name__, type(account).__name__)


def _owner(data: dict, step) -> str:
    if step.family in ("ira", "save"):
        return step.target
    return next(p["id"] for p in data["people"] for a in p.get("accounts") or [] if a.get("id") == step.target)


def _loans(model, data) -> dict:
    """Every loan of the model by its target reference."""
    from life_model_gym.envs.levers.context import LiveContext

    return {ref: loan for ref, _, _, loan in LiveContext(model, data).loans()}


class TestNowEquivalence(unittest.TestCase):
    def assert_equivalent(self, households) -> set:
        covered = set()
        for data in households:
            for step in applicable_steps(data, vocabulary="extended"):
                if not added(step):
                    continue
                edit = step.token().split("@")[0]
                with self.subTest(step=step.token()):
                    compiled = record(compile_plan(data, step.token(), vocabulary="extended"))
                    played = live(data, {0: [edit]})[0]
                    self.assertEqual(played, compiled, record_diff(played, compiled))
                covered.add((step.family, step.params))
        return covered

    def test_every_added_step(self):
        covered = self.assert_equivalent([ready(i) for i in HOUSEHOLDS])
        covered |= self.assert_equivalent([doing_more(ready(i)) for i in HOUSEHOLDS])
        self.assertEqual(covered, ADDED)  # the households cover every added family and value

    def test_a_later_saving_step_is_the_live_edit_in_that_month(self):
        data = ready(3)
        pid = next(s.target for s in applicable_steps(data, ["save"], vocabulary="extended"))
        compiled = record(compile_plan(data, f"save:{pid}:10@y2027"))
        played = live(data, {12: [f"save:{pid}:10"]})[0]
        self.assertEqual(played, compiled, record_diff(played, compiled))


@pytest.mark.slow
class TestNowEquivalenceFullRuns(TestNowEquivalence):
    """The same on twenty training households over their full runs."""

    def test_every_added_step(self):
        households = [ready(i, None, 20) for i in range(20)]
        covered = self.assert_equivalent(households)
        covered |= self.assert_equivalent([doing_more(h) for h in households])
        self.assertEqual(covered, ADDED)

    def test_a_later_saving_step_is_the_live_edit_in_that_month(self):
        pass


if __name__ == "__main__":
    unittest.main()
