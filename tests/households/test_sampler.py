# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The household sampler: determinism, splits, forced facets and valid specs."""

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from life_model_gym.households import (
    FACETS,
    HELD_OUT_ECONOMY,
    SamplerConfig,
    ScenarioHousehold,
    is_held_out,
    sample_household,
    sample_households,
)
from life_model_gym.households.facets import is_possible
from life_model_gym.households.sampler import household_seed, sample_facets, with_held_out_economy

SCENARIOS_DIR = Path(__file__).resolve().parents[2] / "src" / "life_model_gym" / "households"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _text(spec):
    return json.dumps(spec, sort_keys=True)


def _findings(spec):
    from life_model import api

    return api.validate(spec, include_accepted=True)


def _unaccepted(spec):
    accepted = set(spec["meta"].get("accepted_warnings", ()))
    return [f for f in _findings(spec) if f.level == "error" or f.code not in accepted]


class TestDeterminism(unittest.TestCase):
    def test_same_seed_same_bytes(self):
        for seed in (0, 1, 12345, 2**40 + 7):
            self.assertEqual(_text(sample_household(seed).spec), _text(sample_household(seed).spec))

    def test_independent_of_count_and_order(self):
        five = sample_households(5, 3)
        two = sample_households(2, 3)
        self.assertEqual([_text(h.spec) for h in two], [_text(h.spec) for h in five[:2]])
        backwards = [sample_household(household_seed(3, i)) for i in reversed(range(5))]
        self.assertEqual([_text(h.spec) for h in reversed(backwards)], [_text(h.spec) for h in five])

    def test_seeds_differ(self):
        texts = {_text(h.spec) for h in sample_households(20, 0)}
        self.assertEqual(len(texts), 20)

    def test_scenario_id_is_stable_and_distinct(self):
        a, b = sample_household(7), sample_household(7)
        self.assertEqual(a.scenario_id, b.scenario_id)
        self.assertNotEqual(a.scenario_id, sample_household(8).scenario_id)
        self.assertNotEqual(a.scenario_id, sample_household(7, SamplerConfig(split="any")).scenario_id)

    def test_same_bytes_in_a_fresh_interpreter_with_another_hash_seed(self):
        """Nothing but the seed goes in: a new process with another string-hash seed regenerates the same
        dataset byte for byte."""
        code = (
            "import hashlib, json, sys\n"
            f"sys.path[:0] = [{str(REPO_ROOT / 'src')!r}, {str(REPO_ROOT)!r}]\n"
            "from life_model_gym.households import sample_households\n"
            "text = json.dumps([h.spec for h in sample_households(8, 99)], sort_keys=True)\n"
            "print(hashlib.sha256(text.encode()).hexdigest())\n"
        )
        here = hashlib.sha256(
            json.dumps([h.spec for h in sample_households(8, 99)], sort_keys=True).encode()
        ).hexdigest()
        for hash_seed in ("0", "12345"):
            env = {**os.environ, "PYTHONHASHSEED": hash_seed}
            out = subprocess.run(
                [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, cwd=REPO_ROOT
            )
            self.assertEqual(out.stdout.strip(), here)

    def test_the_generator_reads_no_files_environment_or_clock(self):
        banned_modules = {"os", "time", "datetime", "pathlib", "io", "glob", "shutil", "tempfile", "uuid", "secrets"}
        for path in sorted(SCENARIOS_DIR.glob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    names = {(node.module or "").split(".")[0]}
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, {"open", "input"}, f"{path.name}:{node.lineno}")
                    continue
                else:
                    continue
                self.assertFalse(names & banned_modules, f"{path.name}:{node.lineno} imports {names & banned_modules}")
            self.assertNotIn("my-models", path.read_text(), path.name)


class TestSplitsAndForcing(unittest.TestCase):
    def test_train_never_draws_a_held_out_combination(self):
        for seed in range(400):
            facets = sample_facets(household_seed(5, seed))
            self.assertTrue(is_possible(facets), facets)
            self.assertFalse(is_held_out(facets), facets)

    def test_heldout_draws_only_held_out_combinations(self):
        households = sample_households(40, 5, split="heldout")
        for h in households:
            self.assertTrue(is_possible(h.facets), h.facets)
            self.assertTrue(is_held_out(h.facets), h.facets)
            self.assertEqual(_unaccepted(h.spec), [], h.facets)

    def test_the_any_split_reaches_held_out_combinations(self):
        found = sum(is_held_out(sample_facets(s, SamplerConfig(split="any"))) for s in range(600))
        self.assertGreater(found, 0)

    def test_force(self):
        for seed in range(10):
            h = sample_household(seed, SamplerConfig(force={"housing": "plans_to_buy", "state": "CA"}))
            self.assertEqual(h.facets["housing"], "plans_to_buy")
            self.assertEqual(h.facets["state"], "CA")
            self.assertTrue(any(e.get("buy_home") for e in h.spec.get("events", [])))
            self.assertEqual(h.spec["people"][0]["state"], "CA")

    def test_force_an_impossible_or_reserved_combination(self):
        with self.assertRaises(ValueError):
            sample_household(0, SamplerConfig(force={"life_stage": "retired", "income_type": "stock_comp"}))
        reserved = {"life_stage": "pre_retirement", "event": "job_loss"}
        with self.assertRaises(ValueError):
            sample_household(0, SamplerConfig(force=reserved))
        h = sample_household(0, SamplerConfig(force=reserved, split="heldout"))
        self.assertTrue(is_held_out(h.facets))
        no_reservation = {"life_stage": "early_career", "household": "single", "income_type": "salary"}
        with self.assertRaises(ValueError):
            sample_household(0, SamplerConfig(force=no_reservation, split="heldout"))

    def test_unknown_force_or_split(self):
        with self.assertRaises(ValueError):
            SamplerConfig(force={"housing": "castle"})
        with self.assertRaises(ValueError):
            SamplerConfig(split="validation")

    def test_config_is_immutable(self):
        config = SamplerConfig(force={"state": "NY"})
        with self.assertRaises(TypeError):
            config.force["state"] = "TX"


def _earners(spec):
    """The ids of the people with a job or business at the start."""
    return [p["id"] for p in spec["people"] if p.get("jobs") or p.get("self_employment")]


def _step_downs(spec):
    return [e for e in spec.get("events", []) if e["action"] == "change_spending"]


def _holders(spec):
    """The ids of the people holding a share of the household's living spending."""
    return [p["id"] for p in spec["people"] if p.get("spending")]


def _living(spec):
    return sum(p["spending"]["amount_annual"] for p in spec["people"] if p.get("spending"))


class TestRetirementSpending(unittest.TestCase):
    """A working household plans to spend less once it retires: for each earner, one ``change_spending`` event on
    each holder of the household's spending, dated to that earner's retirement, so the household's whole living
    spending falls by the earner's factor; the earners' factors multiply to a ratio in the design range."""

    def _working(self, household, n=12, **force):
        config = SamplerConfig(force={"household": household, **force})
        return [h for h in (sample_household(seed, config) for seed in range(n)) if h.facets["life_stage"] != "retired"]

    def test_one_step_per_earner_and_holder_at_the_earners_retirement(self):
        from life_model_gym.households import ranges

        lo, hi = ranges.RETIREMENT_SPENDING_RATIO
        for household in ("single", "couple_one_earner", "couple_two_earners"):
            households = self._working(household, event="none")
            self.assertTrue(households, household)
            for h in households:
                spec = h.spec
                earners, holders = _earners(spec), _holders(spec)
                self.assertEqual(len(earners), 2 if household == "couple_two_earners" else 1, h.facets)
                self.assertEqual(holders, ["adult1"] if household == "single" else ["adult1", "adult2"])
                steps = {e["id"]: e for e in _step_downs(spec)}
                self.assertEqual(len(steps), len(earners) * len(holders), h.facets)
                ratio = 1.0
                for earner in earners:
                    person = next(p for p in spec["people"] if p["id"] == earner)
                    ids = (
                        [f"retirement_spending_{earner}"]
                        if len(holders) == 1
                        else [f"retirement_spending_{earner}__{holder}" for holder in holders]
                    )
                    pcts = set()
                    for step_id, holder in zip(ids, holders, strict=True):
                        step = steps[step_id]
                        self.assertEqual(step["person"], holder)
                        self.assertEqual(step["at"], {"age": person["retirement_age"], "person": earner})
                        self.assertLess(step["change_pct"], 0)
                        self.assertNotIn("amount_annual", step)  # a percent change keeps a change to the amount
                        pcts.add(step["change_pct"])
                    self.assertEqual(len(pcts), 1)  # every holder's share falls by the earner's factor
                    ratio *= 1 + pcts.pop() / 100
                self.assertGreaterEqual(ratio, lo - 0.002, h.facets)
                self.assertLessEqual(ratio, hi + 0.002, h.facets)

    def test_an_early_retirement_moves_the_step(self):
        for household in ("single", "couple_one_earner", "couple_two_earners"):
            for h in self._working(household, n=6, event="early_retirement"):
                retire = next(e for e in h.spec["events"] if e["action"] == "retire")
                steps = [e for e in _step_downs(h.spec) if e["at"]["person"] == retire["person"]]
                self.assertEqual(len(steps), len(_holders(h.spec)))
                # Dated by age like the retirement itself, never anchored to the retire event (a plan may drop it).
                for step in steps:
                    self.assertEqual(step["at"], {"age": retire["at"]["age"], "person": retire["person"]})
                self.assertTrue(all("relative" not in e["at"] for e in _step_downs(h.spec)))

    def test_a_plan_that_moves_the_retirement_stays_valid(self):
        from life_model_gym.actions.compile import compile_plan
        from life_model_gym.actions.steps import Plan

        for household in ("single", "couple_two_earners"):
            for h in self._working(household, n=4, event="early_retirement"):
                for token in ("retire:adult1@age67", "retire:adult1@now"):
                    spec = compile_plan(h.spec, Plan.parse(token))
                    self.assertEqual(_unaccepted(spec), [], (token, h.facets))

    def test_retirees_are_already_at_their_retired_level(self):
        for seed in range(10):
            h = sample_household(seed, SamplerConfig(force={"life_stage": "retired"}))
            self.assertEqual(_step_downs(h.spec), [], h.facets)
            self.assertGreater(_living(h.spec), 0)

    def test_the_step_happens_in_the_month_each_earner_retires(self):
        """Simulated month by month: the household's living spending changes within a year only in the month an
        earner stops working, and by that earner's planned factor."""
        from life_model import api

        cases = [
            ("single", {}),
            ("couple_one_earner", {}),
            ("couple_two_earners", {}),
            ("single", {"event": "early_retirement"}),
            ("couple_two_earners", {"event": "early_retirement"}),
        ]
        for household, extra in cases:
            force = {"household": household, "life_stage": "pre_retirement", "children": "none", **extra}
            h = sample_household(5, SamplerConfig(force=force))
            spec = json.loads(_text(h.spec))
            for person in spec["people"]:
                person["mortality"] = "immortal"  # so nobody dies before retiring
            factors = {}
            for e in _step_downs(spec):
                factors.setdefault(e["at"]["person"], set()).add(e["change_pct"])
            model = api.build(spec, checks="strict", collect_data=False)
            people = {p.name: p for p in model.agents if type(p).__name__ == "Person"}

            def living(people=people):
                return sum(p.spending.base for p in people.values())

            earners = {pid: people[f"Adult {pid[-1]}"] for pid in _earners(spec)}
            retired = {pid: False for pid in earners}
            seen = set()
            base = living()
            self.assertAlmostEqual(base, _living(spec), delta=0.01)
            for _ in range(12 * 15):
                year = model.year
                model.step()
                if all(retired.values()):
                    break
                now = {pid: person.retirement_triggered for pid, person in earners.items()}
                newly = [pid for pid in earners if now[pid] and not retired[pid]]
                retired = now
                factor = 1.0
                for pid in newly:
                    (pct,) = factors[pid]
                    factor *= 1 + pct / 100
                    seen.add(pid)
                if model.year == year:  # within a year only the planned step changes the base
                    self.assertAlmostEqual(living(), base * factor, delta=0.01, msg=(h.facets, newly))
                base = living()
            self.assertEqual(seen, set(earners), h.facets)

    def test_the_ratio_is_a_labelled_design_range(self):
        from life_model_gym.households import ranges

        lo, hi = ranges.RETIREMENT_SPENDING_RATIO
        self.assertTrue(0.6 <= lo < hi <= 0.95)


def _designed_share(spec, survivor):
    """The share of the couple's living spending the survivor keeps: their own budget plus the deceased's
    ``survivor_pct`` of the deceased's."""
    own, other = (p["spending"] for p in sorted(spec["people"], key=lambda p: p["id"] != survivor))
    total = own["amount_annual"] + other["amount_annual"]
    return (own["amount_annual"] + other["survivor_pct"] / 100 * other["amount_annual"]) / total


def _with_death(spec, dead, year, end_year):
    """A copy of ``spec`` where nobody dies but ``dead``, in June of ``year`` (a June birthday), and the run ends in
    ``end_year``."""
    spec = json.loads(_text(spec))
    for person in spec["people"]:
        person["mortality"] = "immortal"
        person["birth"] = f"{2026 - person['age'] - 1}-06"
    if dead is not None:
        spec.setdefault("events", []).append({"id": "death", "at": {"year": year}, "person": dead, "action": "die"})
    spec["meta"]["end_year"] = end_year
    return spec


class TestSurvivorSpending(unittest.TestCase):
    """Each adult of a couple holds half of the household's living spending and both carry the same
    ``survivor_pct``, so a survivor keeps a drawn share of the couple's spending whichever spouse dies first; a
    single person holds all of it."""

    def test_the_split_and_the_survivor_share(self):
        from life_model_gym.households import ranges

        lo, hi = ranges.SURVIVOR_SPENDING_SHARE
        for household in ("couple_one_earner", "couple_two_earners"):
            for seed in range(8):
                h = sample_household(seed, SamplerConfig(force={"household": household}))
                first, second = (p["spending"] for p in h.spec["people"])
                total = first["amount_annual"] + second["amount_annual"]
                self.assertAlmostEqual(first["amount_annual"] / total, ranges.SPOUSE_SPENDING_SHARE, delta=0.01)
                self.assertEqual(first["survivor_pct"], second["survivor_pct"])
                self.assertEqual(first.get("schedule"), second.get("schedule"))
                self.assertEqual(second["growth_pct"], "economy")
                for survivor in ("adult1", "adult2"):
                    self.assertGreaterEqual(_designed_share(h.spec, survivor), lo - 0.01)
                    self.assertLessEqual(_designed_share(h.spec, survivor), hi + 0.01)
        for seed in range(8):
            h = sample_household(seed, SamplerConfig(force={"household": "single"}))
            self.assertEqual(_holders(h.spec), ["adult1"])
            self.assertNotIn("survivor_pct", h.spec["people"][0]["spending"])

    def test_the_survivor_keeps_the_designed_share_in_either_death_order(self):
        """Simulated month by month beside the same couple with nobody dying: from the death on, for 18 months, the
        survivor's living spending is the designed share of what the couple would have spent."""
        from life_model import api

        for household, stage in (("couple_one_earner", "retired"), ("couple_two_earners", "mid_career")):
            h = sample_household(5, SamplerConfig(force={"household": household, "life_stage": stage, "event": "none"}))
            for dead, survivor in (("adult1", "adult2"), ("adult2", "adult1")):
                spec = _with_death(h.spec, dead, 2028, 2030)
                for person in spec["people"]:
                    person["spending"].pop("schedule", None)  # no age step inside the window
                spec["events"] = [e for e in spec["events"] if e["action"] == "die"]  # only the death in the window
                alive = json.loads(_text(spec))
                alive["events"] = [e for e in alive["events"] if e["action"] != "die"]
                models = [api.build(s, checks="strict", collect_data=False) for s in (spec, alive)]

                def living(model):
                    return sum(
                        p.spending.base
                        for p in model.agents
                        if type(p).__name__ == "Person" and p.family.members and p in p.family.members
                    )

                family = next(p for p in models[0].agents if getattr(p, "name", None) == f"Adult {survivor[-1]}").family
                while len(family.members) == 2:
                    self.assertLess((models[0].year, models[0].month), (2028, 8))
                    for model in models:
                        model.step()
                self.assertEqual([m.name for m in family.members], [f"Adult {survivor[-1]}"])
                share = _designed_share(spec, survivor)
                for month in range(18):
                    kept, couple = living(models[0]), living(models[1])
                    self.assertGreater(kept, 0)
                    self.assertAlmostEqual(kept / couple, share, delta=0.01, msg=(household, dead, month))
                    for model in models:
                        model.step()

    def test_the_step_down_after_a_death(self):
        """A death before either earner retires: the deceased's own step-down events are skipped, and the surviving
        earner's retirement multiplies the survivor's whole budget by exactly that earner's factor."""
        from life_model import api

        force = {"household": "couple_two_earners", "life_stage": "pre_retirement", "children": "none", "event": "none"}
        # A couple where both still have three or more years of work left, so the death in 2027 comes first, and who
        # would retire in different years (a dead earner's planned step still fires on its date; see the README).
        h = next(
            h
            for h in (sample_household(seed, SamplerConfig(force=force)) for seed in range(80))
            if all(p["retirement_age"] - p["age"] >= 3 for p in h.spec["people"])
            and len({p["retirement_age"] - p["age"] for p in h.spec["people"]}) == 2
        )
        for dead, survivor in (("adult2", "adult1"), ("adult1", "adult2")):
            spec = _with_death(h.spec, dead, 2027, 2046)
            survivor_person = next(p for p in spec["people"] if p["id"] == survivor)
            factor = (
                1
                + next(
                    e["change_pct"] for e in spec["events"] if e["id"] == f"retirement_spending_{survivor}__{survivor}"
                )
                / 100
            )
            model = api.build(spec, checks="strict", collect_data=False)
            person = next(p for p in model.agents if getattr(p, "name", None) == f"Adult {survivor[-1]}")
            family = person.family
            base = sum(m.spending.base for m in family.members)
            stepped = False
            while (model.year, model.month) <= (2045, 12) and not stepped:
                year, was_retired = model.year, person.retirement_triggered
                model.step()
                now = sum(m.spending.base for m in family.members)
                if len(family.members) == 1 and person.retirement_triggered and not was_retired:
                    self.assertEqual(model.year, year)
                    self.assertAlmostEqual(
                        now / base, factor, delta=1e-6, msg=(dead, survivor_person["retirement_age"])
                    )
                    stepped = True
                base = now
            self.assertTrue(stepped, (dead, survivor))
            log = model.event_log.to_frame()
            skipped = log[log["message"].astype(str).str.startswith("change_spending skipped")]
            self.assertGreaterEqual(len(skipped), 1)


def _pay(spec):
    jobs = sum(job["salary_annual"] for p in spec["people"] for job in p.get("jobs", []))
    return jobs + sum(p["self_employment"]["net_profit_annual"] for p in spec["people"] if p.get("self_employment"))


def _payment(principal, rate_pct, months):
    rate = rate_pct / 1200
    return principal * rate / (1 - (1 + rate) ** -months) if rate else principal / months


class TestCoherence(unittest.TestCase):
    """What a worker household's pay must carry is held to it."""

    @classmethod
    def setUpClass(cls):
        cls.workers = [h for h in sample_households(300, 41) if h.facets["life_stage"] != "retired"]

    def test_rent_and_debt_payments_fit_the_pay(self):
        from life_model_gym.households import ranges

        for h in self.workers:
            pay, primary = _pay(h.spec), h.spec["people"][0]
            for item in primary["housing"]:
                if item["kind"] == "rental":
                    self.assertLessEqual(item["rent_monthly"] * 12, ranges.HOUSING_COST_MAX_SHARE * pay + 120, h.facets)
            service = 0.0
            for debt in primary.get("debts", []):
                if debt["kind"] == "credit_card":
                    service += debt["payment_monthly"] * 12
                else:
                    months = debt.get("term_months") or debt["term_years"] * 12
                    service += 12 * _payment(debt["original_amount"], debt["rate_pct"], months)
            self.assertLessEqual(service, ranges.DEBT_SERVICE_MAX_SHARE * pay * 1.05 + 600, h.facets)

    def test_children_costs_fit_the_pay(self):
        from life_model_gym.households import ranges

        for h in self.workers:
            # The children at the start (a planned birth comes later, on top).
            kids = [c for c in h.spec["people"][0].get("children", []) if c["birth_year"] <= ranges.START_YEAR]
            total = sum(c["cost_override_annual"] + c.get("care_expenses_annual", 0) for c in kids)
            self.assertLessEqual(total, ranges.CHILD_COST_MAX_SHARE * _pay(h.spec) + 200 * len(kids) + 500, h.facets)

    def test_living_spending_leaves_room_below_take_home(self):
        for h in self.workers:
            self.assertLess(_living(h.spec), _pay(h.spec), h.facets)

    def test_spending_pressure_moves_spending_against_pay(self):
        """Forced per value on the same seeds, living spending as a share of pay rises with spending pressure."""
        import statistics

        medians = []
        for value in FACETS["spending_pressure"]:
            config = SamplerConfig(force={"spending_pressure": value, "life_stage": "mid_career"})
            ratios = [_living(h.spec) / _pay(h.spec) for h in (sample_household(seed, config) for seed in range(40))]
            medians.append(statistics.median(ratios))
        self.assertEqual(medians, sorted(medians), medians)
        self.assertGreater(medians[-1], medians[0] * 1.25, medians)

    def test_social_security_records_start_no_earlier_than_1978(self):
        from life_model_gym.households import ranges

        config = SamplerConfig(force={"life_stage": "retired", "health": "medicare"})
        oldest = 0
        for seed in range(40):
            h = sample_household(seed, config)
            for person in h.spec["people"]:
                oldest = max(oldest, person["age"])
                history = person["social_security"].get("earnings_history", {})
                self.assertTrue(all(int(year) >= ranges.FIRST_EARNINGS_YEAR for year in history), h.facets)
            codes = {f.code for f in _findings(h.spec)}
            self.assertNotIn("ss_earnings_before_1978", codes)
        self.assertGreater(oldest, 75)  # careers that began before 1978 were sampled


class TestSpecs(unittest.TestCase):
    def test_a_sample_validates_without_findings(self):
        for h in sample_households(60, 21):
            self.assertIsInstance(h, ScenarioHousehold)
            self.assertEqual(set(h.facets), set(FACETS))
            self.assertEqual(_unaccepted(h.spec), [], (h.seed, h.facets))

    def test_every_single_facet_value_composes(self):
        for name, values in FACETS.items():
            for value in values:
                h = sample_household(31, SamplerConfig(force={name: value}))
                self.assertEqual(h.facets[name], value)
                self.assertEqual(_unaccepted(h.spec), [], (name, value, h.facets))

    def test_specs_are_plain_json_with_synthetic_names(self):
        allowed_orgs = re.compile(r"^(Employer [A-H]|Business [A-H]|Example [A-Za-z ]+)$")
        for h in sample_households(30, 4):
            self.assertEqual(json.loads(_text(h.spec)), h.spec)
            for person in h.spec["people"]:
                self.assertRegex(person["name"], r"^Adult \d$")
                for child in person.get("children", []):
                    self.assertRegex(child["name"], r"^Child \d$")
                for job in person.get("jobs", []):
                    self.assertRegex(job["company"], allowed_orgs)
                for account in person["accounts"]:
                    if "company" in account:
                        self.assertRegex(account["company"], allowed_orgs)

    def test_the_spec_states_its_modeling_choices(self):
        for h in sample_households(20, 8):
            for person in h.spec["people"]:
                self.assertEqual(person["mortality"], "stochastic")
                self.assertIn(person["state"], FACETS["state"])
                self.assertTrue(person["healthcare"]["medicare"])
            for holder in _holders(h.spec):
                spending = next(p for p in h.spec["people"] if p["id"] == holder)["spending"]
                self.assertEqual(spending["growth_pct"], "economy")
                self.assertGreater(spending["amount_annual"], 0)
            self.assertEqual(len(_holders(h.spec)), len(h.spec["people"]))

    def test_the_held_out_economy_copy(self):
        h = sample_household(3, SamplerConfig(force={"economy": "lower_returns"}))
        copy = with_held_out_economy(h.spec)
        self.assertNotIn("scenario", copy["meta"])  # a named scenario would fix the economy
        economy = copy["economy"]
        for name, value in HELD_OUT_ECONOMY.items():
            self.assertEqual(economy[name], value)
        stochastic = economy["stochastic"]
        self.assertEqual(stochastic["inflation_mean_pct"], HELD_OUT_ECONOMY["inflation_pct"])
        self.assertEqual(stochastic["equity_mean_pct"], HELD_OUT_ECONOMY["equity_return_pct"])
        self.assertNotIn("bond_return_pct", economy)  # the facet's own overrides are replaced, not merged
        self.assertEqual(h.spec["economy"]["equity_return_pct"], 5.0)  # the input is not changed
        self.assertNotIn("scenario", h.spec["meta"])
        self.assertEqual(_unaccepted(copy), [])

    def test_no_household_has_the_held_out_economy(self):
        for h in sample_households(50, 2, split="any"):
            self.assertNotIn("scenario", h.spec["meta"])
            economy = h.spec.get("economy", {})
            self.assertNotEqual({k: v for k, v in economy.items() if k != "stochastic"}, dict(HELD_OUT_ECONOMY))

    def test_a_household_runs_under_strict_checks(self):
        from life_model import api

        # The whole run: a shorter one would end before the planned retirement events (a strict-mode warning).
        for h in sample_households(2, 17):
            meta = h.spec["meta"]
            result = api.run(h.spec, checks="strict", seed=1)
            self.assertEqual(list(result.years), list(range(meta["start_year"], meta["end_year"] + 1)))


if __name__ == "__main__":
    unittest.main()
