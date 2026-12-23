# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the step vocabularies: the base vocabulary as it was, and the extended vocabulary on top of it.

The base vocabulary is what stored datasets and every default caller use, so its families, grids and candidate lists
are pinned here (the step lists of generated households by digest). The extended vocabulary must hold every base
family and value unchanged, add only the values and families it documents, and use the live levers' tokens.
"""

import hashlib
import unittest
import warnings

from hypothesis import given, settings
from hypothesis import strategies as st
from life_model.api import example_spec
from life_model.spec import EXAMPLES

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.steps import (
    BASE_VOCABULARY,
    EFFICIENCY_FAMILIES,
    EXTENDED_EFFICIENCY_FAMILIES,
    EXTENDED_FAMILIES,
    FAMILIES,
    HOUSEHOLD,
    LIVE_COUNTERPARTS,
    LIVE_ONLY_FAMILIES,
    RULE_COUNTERPARTS,
    TOKEN_FAMILIES,
    VOCABULARIES,
    Plan,
    Step,
    StepNotApplicable,
    Timing,
    TokenError,
    applicable_steps,
    candidate_bound,
    check_vocabulary,
    efficiency_families,
    family_doc,
    in_vocabulary,
    is_efficiency,
    vocabulary_families,
)
from life_model_gym.envs.levers import REGISTRY, Edit
from life_model_gym.households.splits import draw_household, split_household_seeds
from tests.actions.test_steps import working_household

#: The base families and grids (stored datasets depend on them).
BASE_GRIDS = {
    "k401": [
        ("0", "pre"),
        ("6", "pre"),
        ("6", "roth"),
        ("10", "pre"),
        ("10", "roth"),
        ("15", "pre"),
        ("15", "roth"),
        ("max", "pre"),
        ("max", "roth"),
    ],
    "ira": [("trad",), ("roth",)],
    "hsa": [("max",)],
    "sweep": [("3",), ("6",), ("12",), ("off",)],
    "alloc": [("40",), ("60",), ("80",), ("100",)],
    "extra": [("100",), ("250",), ("500",), ("1000",)],
    "prepay": [("50",), ("100",)],
    "retire": [()],
    "claim": [()],
    "roth": [(b, y) for b in ("12", "22", "24") for y in ("5", "10", "rmd")],
    "order": [("dflt",), ("roth",), ("pretax",), ("taxable",)],
    "spend": [
        (p,) for p in ("-25", "-20", "-15", "-10", "-5", "5", "10", "15", "20", "25", "30", "40", "50", "75", "100")
    ],
}

#: Digest (first 16 hex digits of the SHA-256 of the newline-joined tokens) and length of the base candidate lists,
#: every family and the efficiency families, of generated households (root 0) and the shipped examples.
BASE_LISTS = {
    "train:0": ("346ebc6c7569c1e5", 29, "eaa05af8a7d772c5", 25),
    "train:3": ("aec609f13f1b1243", 63, "7eb1a39d84052810", 49),
    "train:5": ("067ad9b87d60cfe9", 40, "edf22f1db69de0d8", 30),
    "train:6": ("78c424bb654affd8", 76, "2edd2bc2124573ba", 62),
    "train:10": ("2b156505955df153", 59, "4842d571249f1e20", 49),
    "validation:0": ("dea99f7d0940f713", 73, "7b0cc57cb4389668", 59),
    "validation:4": ("5f252f863ad1743c", 56, "c9c9ec665e61dfea", 47),
    "validation:7": ("67368c5afcaac224", 79, "155bc6fd2a1c1ab7", 64),
}
EXAMPLE_LISTS = {
    "married_homeowners": ("a7b1cf412795a50b", 75),
    "retiree_couple": ("85d79f9173ab1401", 33),
    "self_employed": ("63fb9273b756af0a", 30),
    "single_renter": ("2403b80a0a898c8a", 42),
}

#: What the extended vocabulary adds to the base: (family, values).
ADDED = {
    "ira": {("off",)},
    "hsa": {("0",)},
    "save": {("0",), ("5",), ("10",), ("15",)},
    "extra": {("0",), ("all",)},
    "card": {("min",), ("fixed",), ("full",)},
}


def _digest(steps) -> str:
    return hashlib.sha256("\n".join(s.token() for s in steps).encode()).hexdigest()[:16]


def _household(name: str) -> dict:
    split, index = name.split(":")
    return draw_household(split, split_household_seeds(split, 0, 12)[int(index)]).spec


class TestBaseUnchanged(unittest.TestCase):
    def test_base_families_and_grids(self):
        self.assertEqual(list(FAMILIES), list(BASE_GRIDS))
        self.assertEqual({n: f.grid() for n, f in FAMILIES.items()}, BASE_GRIDS)
        self.assertEqual(
            EFFICIENCY_FAMILIES, ("k401", "ira", "hsa", "sweep", "alloc", "extra", "prepay", "claim", "roth", "order")
        )
        self.assertEqual(efficiency_families(), EFFICIENCY_FAMILIES)
        self.assertIs(vocabulary_families(), FAMILIES)
        self.assertEqual(BASE_VOCABULARY, "base")

    def test_base_candidate_lists_of_generated_households(self):
        for name, (every, n_every, efficient, n_efficient) in BASE_LISTS.items():
            spec = _household(name)
            with self.subTest(household=name):
                steps = applicable_steps(spec)
                self.assertEqual((_digest(steps), len(steps)), (every, n_every))
                steps = applicable_steps(spec, EFFICIENCY_FAMILIES)
                self.assertEqual((_digest(steps), len(steps)), (efficient, n_efficient))
                self.assertEqual(applicable_steps(spec, vocabulary="base"), applicable_steps(spec))

    def test_base_candidate_lists_of_the_examples(self):
        for name, (digest, n) in EXAMPLE_LISTS.items():
            steps = applicable_steps(example_spec(name))
            self.assertEqual((_digest(steps), len(steps)), (digest, n), name)
        self.assertEqual(set(EXAMPLE_LISTS), set(EXAMPLES))

    def test_base_steps_stay_in_the_base_vocabulary(self):
        for name in BASE_LISTS:
            for step in applicable_steps(_household(name)):
                self.assertTrue(in_vocabulary(step, "base"), step.token())
                self.assertTrue(in_vocabulary(step, "extended"), step.token())


class TestExtendedVocabulary(unittest.TestCase):
    def test_extended_holds_every_base_family_and_value(self):
        self.assertEqual([n for n in EXTENDED_FAMILIES if n in FAMILIES], list(FAMILIES))
        for name, base in FAMILIES.items():
            wide = EXTENDED_FAMILIES[name]
            with self.subTest(family=name):
                self.assertEqual(
                    (wide.target_kind, wide.timings, wide.kind, wide.once, wide.excluded),
                    (base.target_kind, base.timings, base.kind, base.once, base.excluded),
                )
                self.assertEqual([p for p in wide.grid() if p in set(base.grid())], base.grid())
                added = set(wide.grid()) - set(base.grid())
                self.assertEqual(added, ADDED.get(name, set()))
        self.assertEqual(set(EXTENDED_FAMILIES) - set(FAMILIES), {"save", "card"})
        self.assertEqual(
            {n: set(EXTENDED_FAMILIES[n].grid()) for n in ("save", "card")},
            {
                "save": ADDED["save"],
                "card": ADDED["card"],
            },
        )
        self.assertEqual(EXTENDED_EFFICIENCY_FAMILIES, efficiency_families("extended"))
        self.assertEqual(set(EXTENDED_EFFICIENCY_FAMILIES), set(EFFICIENCY_FAMILIES) | {"save", "card"})
        self.assertTrue(is_efficiency("save:alex:10@now") and is_efficiency("card:alex.credit_card:full@now"))

    def test_tokens_name_every_vocabulary(self):
        # Every family and value of every vocabulary is a token; a token means the same in each.
        for vocabulary, registry in VOCABULARIES.items():
            for name, family in registry.items():
                self.assertIn(name, TOKEN_FAMILIES)
                self.assertTrue(set(family.grid()) <= set(TOKEN_FAMILIES[name].grid()), (vocabulary, name))
                self.assertTrue(family.timings <= TOKEN_FAMILIES[name].timings, (vocabulary, name))

    def test_timings_follow_what_the_spec_can_express(self):
        self.assertEqual(EXTENDED_FAMILIES["card"].timings, frozenset({"now", "condition"}))
        self.assertEqual(EXTENDED_FAMILIES["extra"].timings, frozenset({"now", "condition"}))
        self.assertTrue({"now", "age", "year"} <= EXTENDED_FAMILIES["save"].timings)
        with self.assertRaises(TokenError):
            Step.parse("card:a.credit_card:full@y2030")
        self.assertIn("lump", LIVE_ONLY_FAMILIES)
        self.assertNotIn("lump", TOKEN_FAMILIES)  # live only: its amount is the cash at the moment it acts
        with self.assertRaises(TokenError):
            Step.parse("lump:a_roth_ira:100@now")

    def test_membership(self):
        for token in ("save:alex:10@now", "hsa:alex.hsa:0@now", "ira:alex:off@age50", "extra:alex.car:all@now"):
            self.assertFalse(in_vocabulary(token, "base"), token)
            self.assertTrue(in_vocabulary(token, "extended"), token)
        with self.assertRaises(StepNotApplicable):
            check_vocabulary(Plan.of("k401:alex.401k:10,pre@now", "save:alex:10@now"), "base")
        check_vocabulary(Plan.of("k401:alex.401k:10,pre@now", "save:alex:10@now"), "extended")
        with self.assertRaises(ValueError):
            vocabulary_families("nope")
        with self.assertRaises(ValueError):
            applicable_steps(working_household(), vocabulary="nope")
        with self.assertRaises(KeyError):
            applicable_steps(working_household(), ["save"])  # not a base family
        self.assertIn("off stops", family_doc("ira", "extended"))
        self.assertNotIn("off", family_doc("ira"))
        self.assertTrue(family_doc("save").startswith("save (pct in {0,5,10,15}"))

    def test_live_edits_are_the_static_tokens_without_their_timing(self):
        # Each family that claims a live counterpart with the same tokens has one, taking exactly its extended grid.
        for family in LIVE_COUNTERPARTS:
            with self.subTest(family=family):
                self.assertIn(family, EXTENDED_FAMILIES)
                self.assertIn(
                    family, REGISTRY, f"{family} claims a live lever, and life_model_gym.envs.levers has none"
                )
                grid = {",".join(params) for params in EXTENDED_FAMILIES[family].grid()}
                self.assertEqual(set(REGISTRY[family].values), grid)
                target = HOUSEHOLD if EXTENDED_FAMILIES[family].target_kind == "household" else "x"
                for value in REGISTRY[family].values:
                    step = Step.parse(Edit(family, target, value).step_token())
                    self.assertTrue(in_vocabulary(step, "extended"), step.token())
                if family in FAMILIES:  # a base step's edit is a live token too
                    self.assertTrue({",".join(p) for p in FAMILIES[family].grid()} <= set(REGISTRY[family].values))
        self.assertFalse(set(LIVE_COUNTERPARTS) & set(RULE_COUNTERPARTS))
        self.assertFalse(set(LIVE_ONLY_FAMILIES) & set(TOKEN_FAMILIES))  # live only: no token of any vocabulary

    def test_every_live_family_is_known(self):
        # A live family without a static counterpart must be listed as live only; a new one is named, not fatal.
        known = set(LIVE_COUNTERPARTS) | set(RULE_COUNTERPARTS) | set(LIVE_ONLY_FAMILIES)
        unknown = sorted(set(REGISTRY) - known)
        if unknown:
            warnings.warn(
                f"live lever families with no static step and not in life_model_gym.actions.steps.LIVE_ONLY_FAMILIES: "
                f"{', '.join(unknown)} (add each to LIVE_ONLY_FAMILIES, or give it a static family)",
                stacklevel=1,
            )
        for family in set(REGISTRY) & set(TOKEN_FAMILIES) - set(LIVE_COUNTERPARTS):
            self.assertIn(family, RULE_COUNTERPARTS, f"{family} has a static family but is not a listed counterpart")

    @settings(max_examples=200, deadline=None)
    @given(st.sampled_from(sorted(ADDED)), st.data())
    def test_added_steps_round_trip(self, name, data):
        family = EXTENDED_FAMILIES[name]
        params = data.draw(st.sampled_from(sorted(ADDED[name])))
        kind = data.draw(st.sampled_from(sorted(family.timings)))
        timing = {
            "now": Timing.now(),
            "age": Timing.at_age(data.draw(st.integers(0, 120))),
            "year": Timing.in_year(data.draw(st.integers(1000, 9999))),
            "condition": Timing.when("ddge25"),
        }[kind]
        step = Step(name, "alex", params, timing)
        self.assertEqual(Step.parse(step.token()), step)
        self.assertEqual(Step.parse(step.token()).token(), step.token())


class TestExtendedCandidates(unittest.TestCase):
    def test_extended_lists_hold_the_base_lists_in_order(self):
        for name in BASE_LISTS:
            spec = _household(name)
            with self.subTest(household=name):
                base = applicable_steps(spec, EFFICIENCY_FAMILIES)
                wide = applicable_steps(spec, EXTENDED_EFFICIENCY_FAMILIES, vocabulary="extended")
                self.assertEqual([s for s in wide if s in set(base)], base)
                for step in set(wide) - set(base):
                    self.assertIn(step.params, ADDED[step.family], step.token())
                self.assertLessEqual(
                    len(applicable_steps(spec, vocabulary="extended")), candidate_bound(spec, "extended")
                )
                self.assertEqual(len(set(wide)), len(wide))

    def test_save_candidates(self):
        spec = working_household()  # no brokerage account: saving opens one
        self.assertEqual(
            [s.token() for s in applicable_steps(spec, ["save"], vocabulary="extended")],
            ["save:alex:5@now", "save:alex:10@now", "save:alex:15@now"],
        )
        saving = compile_plan(spec, "save:alex:10@now")
        self.assertEqual(
            [s.token() for s in applicable_steps(saving, ["save"], vocabulary="extended")],
            ["save:alex:0@now", "save:alex:5@now", "save:alex:15@now"],
        )
        retired = working_household(age=70, birth="1955-06", retirement_age=65)
        self.assertEqual(applicable_steps(retired, ["save"], vocabulary="extended"), [])

    def test_stop_values_only_where_something_runs(self):
        spec = working_household()
        self.assertNotIn("ira:alex:off@now", {s.token() for s in applicable_steps(spec, vocabulary="extended")})
        funded = compile_plan(spec, "ira:alex:roth@now")
        ira = [s.token() for s in applicable_steps(funded, ["ira"], vocabulary="extended")]
        self.assertEqual(ira, ["ira:alex:trad@now", "ira:alex:off@now"])
        with_hsa = working_household(
            accounts=[
                {"kind": "bank", "balance": 20000},
                {"kind": "hsa", "id": "alex_hsa", "balance": 1000},
            ]
        )
        self.assertEqual(
            [s.token() for s in applicable_steps(with_hsa, ["hsa"], vocabulary="extended")], ["hsa:alex_hsa:max@now"]
        )
        funded = compile_plan(with_hsa, "hsa:alex_hsa:max@now")
        self.assertEqual(
            [s.token() for s in applicable_steps(funded, ["hsa"], vocabulary="extended")], ["hsa:alex_hsa:0@now"]
        )
        self.assertEqual(applicable_steps(funded, ["hsa"]), [])  # the base vocabulary leaves a funded HSA alone

    def test_loan_and_card_candidates(self):
        car = {"kind": "car", "id": "alex_car", "original_amount": 20000, "rate_pct": 6, "term_years": 5}
        card = {
            "kind": "credit_card",
            "id": "alex_card",
            "credit_limit": 10000,
            "balance": 3000,
            "rate_pct": 22,
            "payment_strategy": "fixed",
            "payment_monthly": 300,
        }
        spec = working_household(debts=[car, card])
        tokens = [s.token() for s in applicable_steps(spec, ["extra", "card"], vocabulary="extended")]
        self.assertEqual(
            tokens,
            [
                "extra:alex_car:100@now",
                "extra:alex_car:250@now",
                "extra:alex_car:500@now",
                "extra:alex_car:1000@now",
                "extra:alex_car:all@now",
                "card:alex_card:min@now",
                "card:alex_card:full@now",
            ],
        )
        paying = compile_plan(spec, "extra:alex_car:250@now+card:alex_card:min@now")
        tokens = {s.token() for s in applicable_steps(paying, ["extra", "card"], vocabulary="extended")}
        self.assertTrue({"extra:alex_car:0@now", "card:alex_card:fixed@now", "card:alex_card:full@now"} <= tokens)
        self.assertNotIn("extra:alex_car:250@now", tokens)
        no_fixed = working_household(debts=[{**card, "payment_strategy": "minimum", "payment_monthly": 0}])
        self.assertEqual(
            [s.token() for s in applicable_steps(no_fixed, ["card"], vocabulary="extended")],
            ["card:alex_card:full@now"],
        )
        paid_off = working_household(debts=[{**card, "balance": 0}])
        self.assertEqual(applicable_steps(paid_off, ["card"], vocabulary="extended"), [])
        deferred = {"kind": "student", "id": "alex_student", "original_amount": 30000, "rate_pct": 5}
        deferred |= {"term_years": 10, "in_deferment": True}
        tokens = {s.token() for s in applicable_steps(working_household(debts=[deferred]), vocabulary="extended")}
        self.assertIn("extra:alex_student:100@now", tokens)
        self.assertNotIn("extra:alex_student:all@now", tokens)  # no payment to pay it off with


if __name__ == "__main__":
    unittest.main()
