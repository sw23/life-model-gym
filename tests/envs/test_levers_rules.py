# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The five rule-executor families (``spend``, ``alloc``, ``claim``, ``retire``, ``roth``) and ``location`` as live
levers.

* **One mechanism.** A registry edit in month ``m`` gives exactly the record of the monthly environment's built-in
  edit in month ``m``, through the environment (a provider slot against the built-in slot) and outside it (the
  driver), and is legal in exactly the months the built-in edit is.
* **Beyond the grid.** ``retire`` now against the compiled ``retire:<person>@now`` and the engine's ``retire`` event;
  ``retire`` by months against the spec's ``retirement_age`` (an exact number of months: no month slips);
  ``roth`` bracket fills and amounts against the engine's ``convert_to_roth`` event; ``location`` against the
  account's ``allocation_pct``; the glide path against the accounts' ``allocation_pct`` (one year) and its January
  re-set.
* **The provider** leaves the built-in families out by default and adds them on request; ``prepare_spec`` is off
  unless asked for.
"""

import functools
import unittest
import warnings

from life_model.api import merge_patch

from life_model_gym.actions.compile import compile_plan
from life_model_gym.actions.steps import PLAN_SEPARATOR
from life_model_gym.envs.levers import REGISTRY, LiveTrial, catalogue_env_config, lever_ready_spec, run_schedule
from life_model_gym.envs.levers.provider import BUILTIN_FAMILIES, RegistryProvider
from life_model_gym.envs.sampled_env import SampledConfig, SampledEnv
from life_model_gym.eval.lever_checks import record_diff, shorter
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.trials import prepare_trial_spec, simulate_trial

#: Training-split households of root 0 (index into the first twenty): a working couple (3), an earner aged 60 who
#: retires at 63 in November 2028 and claims at 65 (2), a retired couple with traditional IRAs (19), a retired couple
#: aged 79 and 76 taking required distributions (0).
COUPLE, NEAR_RETIREMENT, RETIREES, OLDER = 3, 2, 19, 0
SEED = 31


@functools.cache
def _seeds() -> tuple[int, ...]:
    return tuple(split_household_seeds("train", 0, 20))


@functools.cache
def ready(index: int, years: int = 4) -> dict:
    return lever_ready_spec(shorter(draw_household("train", _seeds()[index]).spec, years))


@functools.cache
def converting(years: int = 4) -> dict:
    """The retired couple with conversions compiled in (December of five years): the first adult's to the top of the
    22% bracket, the second's to the 12%."""
    return compile_plan(ready(RETIREES, years), PLAN_SEPARATOR.join(("roth:adult1:22,5@now", "roth:adult2:12,5@now")))


def record(data: dict, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return simulate_trial(prepare_trial_spec(data), seed)[0]


def live(data: dict, schedule, seed: int = SEED):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_schedule(data, seed, schedule, lever_ready=False)


def live_at(data: dict, month_index: int, act, seed: int = SEED):
    """Run to ``month_index``, call ``act(trial)``, run to the end: ``(record, what act returned)``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = LiveTrial(prepare_trial_spec(data), seed)
        while run.month_index < month_index:
            run.step_month()
        out = act(run)
        return run.run(None), out


def _with_events(data: dict, events: list[dict]) -> dict:
    return merge_patch(data, {"events+": events})


def _redated(data: dict, event_id: str, at: dict) -> dict:
    index = next(i for i, e in enumerate(data["events"]) if e.get("id") == event_id)
    return merge_patch(merge_patch(data, {"events": {index: {"at": None}}}), {"events": {index: {"at": at}}})


MONTHLY = {"cadence": "month", "reference_trials": 2}


@functools.cache
def environment(kind: str) -> SampledEnv:
    """``builtin``: the five built-in families; ``spend``: the built-in spend slot only; ``registry``: the built-in
    spend slot and the registry's other four; ``registry_spend``: the registry's spend slot."""
    if kind == "builtin":
        return SampledEnv(SampledConfig(levers="all", **MONTHLY))
    if kind == "spend":
        return SampledEnv(SampledConfig(levers="spend", **MONTHLY))
    families = ("spend",) if kind == "registry_spend" else ("alloc", "claim", "retire", "roth")
    return SampledEnv(SampledConfig(levers="spend", lever_providers=(RegistryProvider(families=families),), **MONTHLY))


def episode(env: SampledEnv, data: dict, month: int, token: str | None):
    """One monthly episode with ``token`` (an edit of the environment) in ``month``: the final ``info`` and the months
    the edit was legal in."""
    legal = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, info = env.reset(options={"spec": data, "trial_seed": SEED})
        m = 0
        while True:
            if token is not None and env.action_masks()[env.edit_index(token)]:
                legal.append(m)
            _, _, terminated, _, info = env.step_month([token] if m == month and token else [])
            if info.get("illegal_edits"):
                raise AssertionError(f"illegal through the environment: {info['illegal_edits']}")
            m += 1
            if terminated:
                return info, legal


def schedule_episode(env: SampledEnv, data: dict, schedule: dict):
    """One monthly episode with ``schedule`` (month index -> the environment's edit tokens): the final ``info``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env.reset(options={"spec": data, "trial_seed": SEED})
        m = 0
        while True:
            _, _, terminated, _, info = env.step_month(schedule.get(m, []))
            if info.get("illegal_edits"):
                raise AssertionError(f"illegal through the environment: {info['illegal_edits']}")
            m += 1
            if terminated:
                return info


#: (household, environment of the built-in edit, its token, the registry's environment, its token, the driver's edit,
#: month index). Month 30 is July 2028 and 34 November 2028, the month the retirement is due; month 26 is March 2028.
CASES = (
    ("couple", "spend", "spend=-10", "registry_spend", "spend:0=-10", "spend:hh:-10", 7),
    ("couple", "spend", "spend=+20", "registry_spend", "spend:0=20", "spend:hh:20", 13),
    ("couple", "builtin", "alloc:0=60", "registry", "alloc:0=60", "alloc:adult1:60", 7),
    ("couple", "builtin", "alloc:0=40", "registry", "alloc:0=40", "alloc:adult1:40", 0),
    ("near", "builtin", "claim:0=yes", "registry", "claim:0=now", "claim:adult1:now", 26),
    ("near", "builtin", "retire:0=delay", "registry", "retire:0=delay", "retire:adult1:delay", 30),
    ("near", "builtin", "retire:0=delay", "registry", "retire:0=delay", "retire:adult1:delay", 34),
    ("converting", "builtin", "roth:0=skip", "registry", "roth:0=skip", "roth:adult1:skip", 15),
)


def _household(name: str) -> dict:
    return {"couple": ready(COUPLE), "near": ready(NEAR_RETIREMENT, 5), "converting": converting()}[name]


class TheEnvironmentsEdits(unittest.TestCase):
    def test_a_registry_edit_is_the_built_in_edit(self):
        for name, builtin, token, registry, registry_token, edit, month in CASES:
            data = _household(name)
            with self.subTest(edit=edit, month=month):
                expected, legal = episode(environment(builtin), data, month, token)
                played, registry_legal = episode(environment(registry), data, month, registry_token)
                self.assertEqual([t for *_, t in played["edit_log"]], [registry_token])
                self.assertEqual(
                    played["record"], expected["record"], record_diff(played["record"], expected["record"])
                )
                self.assertEqual(registry_legal, legal)  # legal in the same months
                outside, _, levers = live(data, {month: [edit]})
                self.assertEqual(len(levers.history), 1)
                self.assertEqual(outside, expected["record"], record_diff(outside, expected["record"]))
                self.assertNotEqual(expected["record"], record(data))

    def test_written_puts_spend_and_alloc_back(self):
        # A cut and an allocation in the first month, put back a year later: the environment's own edits.
        data = ready(COUPLE)
        builtin = {0: ["spend=-10", "alloc:0=40"], 12: ["spend=written", "alloc:0=written"]}
        expected = schedule_episode(environment("builtin"), data, builtin)
        played, _, levers = live(
            data, {0: ["spend:hh:-10", "alloc:adult1:40"], 12: ["spend:hh:written", "alloc:adult1:written"]}
        )
        self.assertEqual(played, expected["record"], record_diff(played, expected["record"]))
        self.assertTrue(levers.written("spend", "hh") and levers.written("alloc", "adult1"))
        back = live(data, {0: ["spend:hh:-10", "alloc:adult1:40", "spend:hh:written", "alloc:adult1:written"]})[0]
        self.assertEqual(back, record(data))

    def test_spend_and_alloc_now_against_the_compiled_steps(self):
        data = ready(COUPLE)
        for step in ("spend:hh:-10@now", "spend:hh:20@now", "alloc:adult1:60@now", "alloc:adult2:40@now"):
            with self.subTest(step=step):
                played = live(data, {0: [step.split("@")[0]]})[0]
                compiled = record(compile_plan(data, step))
                self.assertEqual(played, compiled, record_diff(played, compiled))


class Claim(unittest.TestCase):
    def test_the_earliest_month_is_the_first_month_throughout_which_the_person_is_62(self):
        # The engine (and the environment) allow a claim from the first month the person is 62 throughout: the month
        # after the birth month without a day of birth (the general case). The earner was born in November 1965, so
        # December 2027 is the first legal month.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = LiveTrial(prepare_trial_spec(ready(NEAR_RETIREMENT, 5)), SEED)
        person = run.model.household.people["adult1"]
        first = None
        while first is None and not run.finished:
            if run.levers.legal("claim:adult1:now"):
                first = (int(run.model.year), int(run.model.month), person.months_old)
            run.step_month()
        self.assertEqual(first, (2027, 12, 62 * 12 + 1))


class Retire(unittest.TestCase):
    def test_now_against_the_compiled_step_and_the_event(self):
        data = ready(NEAR_RETIREMENT, 5)
        self.assertEqual(live(data, {0: ["retire:adult1:now"]})[0], record(compile_plan(data, "retire:adult1@now")))
        # In July 2027: the engine's retire event that month, with the planned spending change moved to it.
        at = {"year": 2027, "month": 7}
        written = _with_events(
            _redated(data, "retirement_spending_adult1", at), [{"action": "retire", "person": "adult1", "at": at}]
        )
        played = live(data, {18: ["retire:adult1:now"]})[0]
        self.assertEqual(played, record(written), record_diff(played, record(written)))
        self.assertEqual(played.work_stops, (("adult1", 2027, 8),))  # July paid, then retired

    def test_delays_by_months_take_effect_in_exactly_that_month(self):
        # Planned: 63 in November 2028 (works through November). d3 in August 2028 retires at 63.25 (February 2029),
        # d6 at 63.5 (May 2029): the spec's retirement_age of exactly that many months gives the same record.
        data = ready(NEAR_RETIREMENT, 5)
        for value, months, stop in (("d3", 3, (2029, 3)), ("d6", 6, (2029, 6))):
            with self.subTest(value=value):
                played, _, _ = live(data, {31: [f"retire:adult1:{value}"]})
                year, month = divmod(1965 * 12 + 10 + 63 * 12 + months, 12)
                written = merge_patch(data, {"people": {0: {"retirement_age": (63 * 12 + months) / 12}}})
                written = _redated(written, "retirement_spending_adult1", {"year": year, "month": month + 1})
                self.assertEqual(played, record(written), record_diff(played, record(written)))
                self.assertEqual(played.work_stops, (("adult1", *stop),))
        # Delays of 3, 6, 9 and 12 months made of d3 and d6 edits in consecutive months from October 2028: the first
        # month without work is the planned one plus the delay, never a month off.
        for total in range(3, 13, 3):
            schedule, months, m = {}, 0, 33
            while months < total:
                step = 6 if total - months >= 6 else 3
                schedule.setdefault(m, []).append(f"retire:adult1:d{step}")
                months += step
                m += 1
            played = live(data, schedule)[0]
            year, month = divmod(2028 * 12 + 11 + total, 12)
            self.assertEqual(played.work_stops, (("adult1", year, month + 1),), total)

    def test_legality(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = LiveTrial(prepare_trial_spec(ready(NEAR_RETIREMENT, 5)), SEED)
        levers = run.levers
        self.assertEqual(levers.lever("retire").legal_values("adult1"), ("now",))  # due in more than a year
        while (run.model.year, run.model.month) < (2028, 1):
            run.step_month()
        self.assertEqual(levers.lever("retire").legal_values("adult1"), ("delay", "d3", "d6", "now"))
        levers.apply("retire:adult1:now")
        self.assertEqual(levers.lever("retire").legal_values("adult1"), ())  # retiring this month: nothing else


class Roth(unittest.TestCase):
    def test_a_bracket_fill_and_an_amount_against_the_event(self):
        data = ready(RETIREES)
        played = live(data, {15: ["roth:adult1:b22"]})[0]
        event = {"action": "convert_to_roth", "person": "adult1", "fill_bracket_pct": 22.0, "at": {"year": 2027}}
        self.assertEqual(played, record(_with_events(data, [event])))
        self.assertNotEqual(played, record(data))

        def convert(run):
            amount = run.levers.lever("roth").amount("adult1", "p50")
            run.levers.apply("roth:adult1:p50")
            return amount

        played, amount = live_at(data, 15, convert)  # 64 and 60: no required distribution yet
        event = {"action": "convert_to_roth", "person": "adult1", "amount": amount, "at": {"year": 2027, "month": 4}}
        event["source"] = next(a["id"] for a in data["people"][0]["accounts"] if a["kind"] == "traditional_ira")
        self.assertGreater(amount, 0)
        self.assertEqual(played, record(_with_events(data, [event])))

    def test_a_conversion_now_pays_the_years_required_distribution_first(self):
        # A retiree past the distribution age: an amount conversion of the IRA is legal in any month; converting all
        # of it in March distributes what the year's distribution still lacks first and converts the rest, so the
        # invariant checker passes.
        data = ready(OLDER, 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = LiveTrial(prepare_trial_spec(data), SEED)
            run.model.checks = "strict"
            roth = run.levers.lever("roth")
            while run.model.month < 3:
                run.step_month()
            self.assertIn("p100", roth.legal_values("adult2"))
            ira, room = roth._convertible(run.model.household.people["adult2"])
            self.assertGreater(ira.rmd_for_year, 0)
            self.assertEqual(room, ira.balance)
            run.levers.apply("roth:adult2:p100")
            run.step_month()  # March: the distribution's rest, then the conversion
            self.assertEqual(ira.balance, 0)
            self.assertAlmostEqual(ira.stat_required_min_distrib, ira.rmd_for_year, places=6)
            run.run(None)  # raises InvariantError on a distribution left unpaid

    def test_once_a_year_and_once_a_month(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = LiveTrial(prepare_trial_spec(ready(RETIREES)), SEED)
        levers = run.levers
        levers.apply("roth:adult1:b12")
        self.assertNotIn("b22", levers.lever("roth").legal_values("adult1"))
        levers.apply("roth:adult1:p25")
        self.assertNotIn("p25", levers.lever("roth").legal_values("adult1"))
        self.assertIn("skip", levers.lever("roth").legal_values("adult1"))  # the fill it just scheduled
        run.step_month()
        self.assertIn("p25", levers.lever("roth").legal_values("adult1"))
        self.assertNotIn("b12", levers.lever("roth").legal_values("adult1"))


class Allocation(unittest.TestCase):
    def test_location_against_the_accounts_allocation(self):
        data = ready(COUPLE)
        played = live(data, {0: ["location:brokerage1:40"]})[0]
        index = next(i for i, a in enumerate(data["people"][0]["accounts"]) if a.get("id") == "brokerage1")
        patch = {"people": {0: {"accounts": {index: {"allocation_pct": {"equity": 40, "bond": 60}}}}}}
        self.assertEqual(played, record(merge_patch(data, patch)))
        self.assertNotEqual(played, record(data))

    def test_glide_path_for_a_year_against_the_accounts_allocation(self):
        data = ready(COUPLE, 1)
        equity = 110 - int(data["people"][0]["age"])
        kinds = ("brokerage", "401k", "traditional_ira", "roth_ira", "hsa")
        accounts = {
            i: {"allocation_pct": {"equity": equity, "bond": 100 - equity}}
            for i, a in enumerate(data["people"][0]["accounts"])
            if a["kind"] in kinds
        }
        played = live(data, {0: ["alloc:adult1:g110"]})[0]
        self.assertEqual(played, record(merge_patch(data, {"people": {0: {"accounts": accounts}}})))

    def test_glide_path_resets_each_january_until_changed(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = LiveTrial(prepare_trial_spec(ready(COUPLE)), SEED)
        levers = run.levers
        levers.apply("alloc:adult1:g110")
        lever = levers.lever("alloc")
        accounts = [a for a, _ in lever._accounts("adult1")]
        person = run.model.household.people["adult1"]
        seen = []
        while (run.model.year, run.model.month) < (2028, 6):
            age = person.age  # the age when January's re-set fires (before the month's step)
            january = run.model.month == 1
            run.step_month()
            if january:
                seen.append((age, {a.allocation["equity"] for a in accounts}))
        self.assertEqual([equity for _, equity in seen], [{(110 - age) / 100} for age, _ in seen])
        self.assertEqual(len({age for age, _ in seen}), len(seen))  # a year older each January
        self.assertEqual(levers.settings()[("alloc", "adult1")], "g110")
        levers.apply("alloc:adult1:written")
        self.assertTrue(levers.written("alloc", "adult1"))
        pending = [e for e in run.model.household.life_events.life_events if "glide path" in e.name]
        self.assertEqual(pending, [])  # the next January's re-set is gone


class TheProvider(unittest.TestCase):
    def test_built_in_families_are_left_out_unless_asked_for(self):
        default = {slot.family for slot in RegistryProvider().slots()}
        self.assertFalse(default & set(BUILTIN_FAMILIES))
        self.assertIn("location", default)
        every = {slot.family for slot in RegistryProvider(builtin=True).slots()}
        self.assertEqual(every, set(REGISTRY))
        some = {slot.family for slot in RegistryProvider(builtin=("claim",)).slots()}
        self.assertEqual(some & set(BUILTIN_FAMILIES), {"claim"})
        with self.assertRaises(ValueError):
            RegistryProvider(builtin=("k401",))
        with self.assertRaises(ValueError):  # alloc:0 twice
            SampledEnv(SampledConfig(levers="all", lever_providers=(RegistryProvider(builtin=True),), **MONTHLY))

    def test_prepare_spec_is_off_by_default(self):
        data = shorter(draw_household("train", _seeds()[COUPLE]).spec, 2)
        self.assertIs(RegistryProvider().prepare_spec(data), data)
        prepared = RegistryProvider(lever_ready=True).prepare_spec(data)
        self.assertEqual(prepared, lever_ready_spec(data))
        ids = {a.get("id") for p in prepared["people"] for a in p["accounts"]}
        self.assertTrue({"adult1_traditional_ira", "adult1_roth_ira"} <= ids)

    def test_catalogue_config(self):
        config = catalogue_env_config()
        self.assertEqual((config.cadence, config.levers), ("month", "spend"))
        (provider,) = config.lever_providers
        self.assertTrue(provider.lever_ready)
        self.assertEqual(set(provider.families), set(REGISTRY) - {"spend"})
        builtin = catalogue_env_config("builtin")
        self.assertEqual(builtin.levers, "all")
        self.assertFalse(set(builtin.lever_providers[0].families) & set(BUILTIN_FAMILIES))
        env = SampledEnv(catalogue_env_config(reference_trials=2))
        self.assertIn("alloc:0=g110", env.edits)
        self.assertIn("retire:0=d3", env.edits)


if __name__ == "__main__":
    unittest.main()
