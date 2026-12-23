# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The live-lever interface: edit tokens, the registry, legality and the setting in force.

Households are generated (the training split of root 0), cut to a few simulated years so each trial is quick.
"""

import functools
import unittest
import warnings

from life_model_gym.actions.steps import FAMILIES, Step, spec_data
from life_model_gym.envs.levers import REGISTRY, WRITTEN, Edit, IllegalEdit, LiveTrial, bind, lever_ready_spec
from life_model_gym.eval.lever_checks import shorter
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.trials import prepare_trial_spec

#: Training-split households of root 0 used here (index into the first twelve): a retired couple with a student
#: loan (0), a working couple with two 401(k)s and a mortgage (3), a single early-career earner with an HSA (5).
RETIRED_COUPLE, WORKING_COUPLE, SINGLE_HSA = 0, 3, 5
SEED = 7


@functools.cache
def _seeds() -> tuple[int, ...]:
    return tuple(split_household_seeds("train", 0, 12))


@functools.cache
def ready(index: int, years: int = 4) -> dict:
    return lever_ready_spec(shorter(draw_household("train", _seeds()[index]).spec, years))


@functools.cache
def _prepared(index: int, years: int = 4):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prepare_trial_spec(ready(index, years))


def trial(index: int, years: int = 4) -> LiveTrial:
    return LiveTrial(_prepared(index, years), SEED)


class EditTokens(unittest.TestCase):
    def test_round_trip(self):
        for token in ("k401:k401_1:10,pre", "ira:adult1:roth", "order:hh:dflt", "extra:home1:all"):
            edit = Edit.parse(token)
            self.assertEqual(edit.token(), token)
            self.assertEqual(Edit.parse(edit), edit)

    def test_malformed_tokens_raise(self):
        for token in ("k401", "k401:k401_1", "a:b:c:d", "::"):
            with self.assertRaises(IllegalEdit):
                Edit.parse(token)

    def test_static_values_parse_as_now_steps(self):
        # An edit on a static family's grid is that step's token without its timing.
        for family, lever in REGISTRY.items():
            if family not in FAMILIES:
                continue
            static = {",".join(params) for params in FAMILIES[family].grid()}
            for value in lever.values:
                if value in static:
                    target = "hh" if FAMILIES[family].target_kind == "household" else "x"
                    step = Step.parse(Edit(family, target, value).step_token())
                    self.assertEqual(",".join(step.params), value)

    def test_registry_and_bind(self):
        self.assertEqual(
            tuple(REGISTRY),
            ("k401", "ira", "hsa", "sweep", "extra", "prepay", "order", "save", "lump", "card")
            + ("college", "aftertax", "line", "purchase", "floor", "sep", "pension")
            + ("spend", "alloc", "location", "claim", "retire", "roth")
            + ("parttime", "bridge", "rework", "sell", "downsize", "state", "buy", "heloc", "refi"),
        )
        run = trial(WORKING_COUPLE)
        self.assertEqual(run.levers.families, tuple(REGISTRY))
        only = bind(run.model, spec_data(_prepared(WORKING_COUPLE)), ["k401", "order"])
        self.assertEqual(only.families, ("k401", "order"))
        with self.assertRaises(KeyError):
            bind(run.model, spec_data(_prepared(WORKING_COUPLE)), ["nope"])
        with self.assertRaises(IllegalEdit):
            only.apply("ira:adult1:roth")


class Settings(unittest.TestCase):
    def test_as_written_settings(self):
        data = ready(WORKING_COUPLE)
        settings = trial(WORKING_COUPLE).levers.settings()
        k401 = {
            a["id"]: (a.get("pretax_contrib_pct", 0), a.get("roth_contrib_pct", 0))
            for p in data["people"]
            for a in p.get("accounts", [])
            if a["kind"] == "401k"
        }
        for account_id, (pre, roth) in k401.items():
            # A deferral off the grid (7% pre-tax, 4% + 3%) is reported as None; none of these is on it.
            expected = "0,pre" if pre == roth == 0 else None
            self.assertEqual(settings[("k401", account_id)], expected, account_id)
        self.assertEqual(settings[("order", "hh")], "dflt")
        for person in data["people"]:
            if ("ira", person["id"]) in settings:
                self.assertEqual(settings[("ira", person["id"])], "off")
        self.assertEqual(settings[("extra", "home1")], "0")
        self.assertNotIn(("prepay", "home1"), settings)  # a one-time family holds no setting

    def test_settings_follow_edits(self):
        run = trial(WORKING_COUPLE)
        levers = run.levers
        edits = ["k401:k401_1:max,roth", "ira:adult1:trad", "extra:home1:250", "order:hh:pretax", "save:adult1:10"]
        for token in edits:
            self.assertTrue(levers.apply(token))
            edit = Edit.parse(token)
            self.assertEqual(levers.settings()[(edit.family, edit.target)], edit.value)
            self.assertNotIn(edit, levers.edits(edit.family))  # the value in force is not offered again
            self.assertFalse(levers.apply(token))  # restating it changes nothing
        self.assertEqual([e.token() for *_, e in levers.history], edits)
        run.step_month()
        self.assertEqual(levers.settings()[("k401", "k401_1")], "max,roth")  # persists into the next month
        self.assertTrue(levers.apply("k401:k401_1:0,pre"))
        self.assertEqual(levers.settings()[("k401", "k401_1")], "0,pre")
        self.assertEqual(run.model.household.items["k401_1"].pretax_contrib_percent, 0.0)
        self.assertEqual(run.model.household.items["k401_1"].roth_contrib_percent, 0.0)

    def test_card_setting(self):
        run = trial(WORKING_COUPLE)
        card = run.model.household.items["credit_card"]
        self.assertEqual(run.levers.settings()[("card", "credit_card")], "fixed")  # the statement's fixed payment
        run.levers.apply("card:credit_card:full")
        self.assertEqual(card.payment_strategy.value, "full_balance")
        self.assertEqual(run.levers.settings()[("card", "credit_card")], "full")
        run.step_month()
        self.assertEqual(card.balance, 0.0)  # paid off with the first month's bills

    def test_sweep_setting(self):
        run = trial(WORKING_COUPLE)
        levers = run.levers
        # The household's own sweep (to a bank, from a named source bank) is not on the grid.
        self.assertIsNone(levers.settings()[("sweep", "adult1")])
        floor = levers.lever("sweep").floor("6")
        levers.apply("sweep:adult1:6")
        policy = run.model.household.people["adult1"].savings_policy
        self.assertEqual(policy.cash_floor, floor)
        self.assertEqual(levers.settings()[("sweep", "adult1")], "6")
        levers.apply("sweep:adult1:off")
        self.assertIsNone(run.model.household.people["adult1"].savings_policy)
        self.assertEqual(levers.settings()[("sweep", "adult1")], "off")


class Legality(unittest.TestCase):
    def test_illegal_values_and_targets_raise(self):
        levers = trial(WORKING_COUPLE).levers
        for token in ("k401:k401_1:7,pre", "k401:nope:10,pre", "ira:adult1:sep", "order:hh:fifo", "hsa:hsa1:max"):
            self.assertFalse(levers.legal(token), token)
            with self.assertRaises(IllegalEdit):
                levers.apply(token)

    def test_contributions_need_work(self):
        run = trial(WORKING_COUPLE)
        person = run.model.household.people["adult1"]
        self.assertTrue(run.levers.edits("k401") and run.levers.edits("ira"))
        for job in person.jobs:
            job.retire()
        illegal = {e.target for e in run.levers.edits("k401")} | {e.target for e in run.levers.edits("ira")}
        self.assertNotIn("adult1", illegal)
        self.assertNotIn("k401_1", illegal)
        self.assertFalse(run.levers.legal("save:adult1:10"))

    def test_retirees_have_no_contribution_edits(self):
        levers = trial(RETIRED_COUPLE).levers
        for family in ("k401", "ira", "hsa", "save"):
            self.assertEqual(levers.edits(family), [], family)
        self.assertTrue(levers.edits("order"))
        self.assertTrue(levers.edits("extra"))

    def test_hsa_stops_at_medicare_age(self):
        run = trial(SINGLE_HSA)
        self.assertTrue(run.levers.legal("hsa:hsa1:max"))
        person = run.model.household.people["adult1"]
        person.age = 65
        self.assertFalse(run.levers.legal("hsa:hsa1:max"))

    def test_prepay_once_a_month(self):
        run = trial(WORKING_COUPLE)
        levers = run.levers
        self.assertTrue(levers.legal("prepay:home1:100"))
        levers.apply("prepay:home1:50")
        self.assertFalse(levers.legal("prepay:home1:100"))
        self.assertEqual(levers.edits("prepay"), [])
        run.step_month()
        self.assertTrue(levers.legal("prepay:home1:100"))

    def test_payoff_ends_the_loan_edits(self):
        run = trial(RETIRED_COUPLE)
        levers = run.levers
        self.assertTrue(levers.apply("extra:student_loan:all"))
        run.step_month()
        loan = run.model.household.items["student_loan"]
        self.assertEqual(loan.principal, 0.0)
        self.assertFalse(levers.legal("extra:student_loan:0"))

    def test_lump_shares_one_surplus_and_respects_room(self):
        run = trial(WORKING_COUPLE)
        lump = run.levers.lever("lump")
        roth = "adult1_roth_ira"
        room = run.model.household.items[roth].remaining_contribution_room()
        self.assertLessEqual(lump.amount(roth, "100"), room)
        before = lump.amount("brokerage1", "100")
        run.levers.apply("lump:brokerage1:50")
        after = lump.amount("brokerage1", "100")
        self.assertAlmostEqual(after, before / 2, delta=0.02)

    def test_reading_the_lump_amount_changes_nothing(self):
        # A lump's amount reads the engine's tax holdback (its projection of the year's tax); read for every target
        # every month here, with no edit, the record is the household as written's (on the household and seed where
        # the read once changed a December settlement).
        from life_model_gym.reward.trials import simulate_trial

        def read(trial):
            lump = trial.levers.lever("lump")
            for target in trial.levers.targets("lump"):
                lump.amount(target, "100")
            return []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec = prepare_trial_spec(ready(RETIRED_COUPLE))
            played = LiveTrial(spec, 31).run(read)
            self.assertEqual(played, simulate_trial(spec, 31)[0])

    def test_no_edits_once_finished(self):
        run = trial(RETIRED_COUPLE, years=1)
        run.run(None)
        self.assertEqual(run.levers.edits(), [])
        self.assertFalse(run.levers.legal("order:hh:roth"))

    def test_later_homes_become_targets(self):
        # A retired couple that sells its home and buys another in 2028: the new mortgage is a target once bought.
        run = trial(7, years=4)
        self.assertNotIn("home2", run.levers.targets("extra"))
        while (run.model.year, run.model.month) < (2028, 7):
            run.step_month()
        self.assertIn("home2", run.levers.targets("extra"))
        self.assertTrue(run.levers.legal("extra:home2:500"))
        self.assertFalse(run.levers.legal("extra:home1:500"))  # sold


if __name__ == "__main__":
    unittest.main()


class AsWritten(unittest.TestCase):
    """The ``written`` value puts the household as written's setting back."""

    def test_restoring_every_family_gives_the_household_as_written(self):
        from life_model_gym.reward.trials import simulate_trial

        edits = [
            "k401:k401_1:max,pre",
            "k401:k401_2:15,roth",
            "ira:adult1:roth",
            "sweep:adult1:6",
            "extra:home1:500",
            "extra:car_loan:250",
            "order:hh:pretax",
            "save:adult1:10",
            "card:credit_card:full",
        ]
        run = trial(WORKING_COUPLE)
        levers = run.levers
        self.assertFalse([e for e in levers.edits() if e.value == WRITTEN])  # nothing to restore yet
        for token in edits:
            levers.apply(token)
        restoring = {(e.family, e.target) for e in levers.edits() if e.value == WRITTEN}
        self.assertEqual(restoring, {tuple(t.split(":")[:2]) for t in edits})
        for token in edits:
            family, target, _ = token.split(":")
            self.assertTrue(levers.apply(f"{family}:{target}:{WRITTEN}"))
            self.assertTrue(levers.written(family, target))
            self.assertFalse(levers.apply(f"{family}:{target}:{WRITTEN}"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = simulate_trial(_prepared(WORKING_COUPLE), SEED)[0]
        self.assertEqual(run.run(None), expected)

    def test_restoring_later_equals_the_written_value(self):
        # The couple's 401(k)s defer nothing and the order is the default: restoring is the edit to those values.
        later = 20
        restored = trial(WORKING_COUPLE).run(
            {0: ["k401:k401_1:max,pre", "order:hh:roth"], later: [f"k401:k401_1:{WRITTEN}", f"order:hh:{WRITTEN}"]}
        )
        edited = trial(WORKING_COUPLE).run(
            {0: ["k401:k401_1:max,pre", "order:hh:roth"], later: ["k401:k401_1:0,pre", "order:hh:dflt"]}
        )
        self.assertEqual(restored, edited)

    def test_a_dated_contribution_event_blocks_restoring(self):
        from life_model.api import merge_patch

        event = {"action": "stop_contribution", "person": "adult1", "at": {"year": 2028}, "account": "k401_1"}
        data = merge_patch(ready(WORKING_COUPLE), {"events+": [event]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = LiveTrial(prepare_trial_spec(data), SEED)
        run.levers.apply("k401:k401_1:10,pre")
        self.assertFalse(run.levers.legal(f"k401:k401_1:{WRITTEN}"))
        run.levers.apply("k401:k401_2:10,pre")  # no event into the other 401(k): it can be restored
        self.assertTrue(run.levers.legal(f"k401:k401_2:{WRITTEN}"))
        self.assertIn(Edit("k401", "k401_2", WRITTEN), run.levers.edits("k401"))
        self.assertNotIn(Edit("k401", "k401_1", WRITTEN), run.levers.edits("k401"))


class Provider(unittest.TestCase):
    """The registry as the decision environment's lever provider (duck-typed slots and bound levers)."""

    def test_slots_bind_and_edit(self):
        import pickle

        from life_model_gym.envs.levers.provider import RegistryProvider

        provider = RegistryProvider(slots={"k401": 2, "extra": 2})
        pickle.loads(pickle.dumps(provider))
        slots = {slot.name: slot for slot in provider.slots()}
        self.assertEqual(slots["k401:0"].values[0], WRITTEN)
        self.assertEqual(slots["prepay:0"].values[0], "none")
        self.assertTrue(slots["prepay:0"].one_way)
        self.assertEqual(slots["order:0"].token(2), "order:0=roth")
        run = trial(WORKING_COUPLE)
        bound = provider.bind(run.model, spec_data(_prepared(WORKING_COUPLE)), ("adult1", "adult2"))
        self.assertEqual(bound.target("k401:0"), "k401_1")
        self.assertEqual(bound.target("k401:1"), "k401_2")
        self.assertIsNone(bound.target("hsa:0"))
        self.assertEqual(bound.setting("order:0"), 0)
        roth = slots["order:0"].values.index("roth")
        self.assertTrue(bound.legal(run.model, "order:0", roth))
        self.assertFalse(Edit("order", "hh", WRITTEN) in run.levers.edits())  # already as written: not offered
        bound.apply(run.model, "order:0", roth)
        self.assertEqual(bound.setting("order:0"), roth)
        self.assertTrue(bound.legal(run.model, "order:0", 0))
        bound.apply(run.model, "order:0", 0)
        self.assertEqual(bound.setting("order:0"), 0)
        self.assertFalse(bound.legal(run.model, "prepay:0", 0))
        self.assertTrue(bound.legal(run.model, "prepay:0", 1))
        self.assertEqual(len(bound.features(run.model)), len(provider.feature_names()))
