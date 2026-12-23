# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the trade-off remedies (the tuned rule's spending bands and retirement delay, confirmed per household)
and for splitting a policy's gain by slot and by utility term."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from life_model_gym.actions.steps import Plan, Step
from life_model_gym.baselines.adviser.advise_text import _tradeoff_lines
from life_model_gym.baselines.adviser.reactive import (
    TRADEOFF_SHARE,
    WITH_GUARDRAIL,
    ReactiveBudget,
    ReactiveResult,
    reactive_rules,
)
from life_model_gym.baselines.adviser.tradeoffs import (
    TRADEOFF_KINDS,
    TUNED_RULE_PARAMS,
    band_threshold,
    delay_threshold,
    is_tradeoff_key,
    raise_threshold,
    rule_params,
    run_tradeoff,
    split_tradeoff_key,
    tradeoff_key,
    tradeoff_policy,
)
from life_model_gym.baselines.policies import SlotSubset
from life_model_gym.eval.rule_gain import LEVER_SETS, parse_subset, term_rows
from life_model_gym.reward.objective import work_months, work_years
from life_model_gym.reward.trials import run_paired
from tests.baselines.test_reactive import (
    COUPLE,
    END,
    RETIREE,
    SEEDS,
    START,
    YEARS,
    WorkWorld,
    World,
    _hard,
    _record,
    _result,
)

CHECKPOINT = Path(__file__).resolve().parents[2] / "checkpoints" / "wide" / "wide_s1.json"


class Remedies:
    """A stub trade-off runner: a remedy's record is the plan's on the same seed with its effect applied, by kind.
    ``delay`` removes the shortfall of every future (and moves each person's work stop two years later),
    ``bands`` raises living spending 10% and adds a shortfall to the futures in ``harmed``, and ``both`` changes
    nothing (a do-nothing remedy). Records every call."""

    def __init__(self, harmed=(), world=None):
        self.world = world
        self.harmed = {int(s) for s in harmed}
        self.guardrails: list = []
        self.calls: list[tuple[str, str, tuple[int, ...], frozenset[int]]] = []

    def __call__(self, plan, kind, seeds, written, guardrail=None):
        self.calls.append((plan, kind, tuple(int(s) for s in seeds), frozenset(written)))
        self.guardrails.append(guardrail)
        out = []
        for s in seeds:
            base = written[int(s)]
            if guardrail is not None and self.world is not None:  # the remedy on top of the plan with the guardrail
                base = self.world.record(Plan((*Plan.parse(plan).steps, Step.parse(guardrail))).token(), s)
            if kind == "delay":
                stops = tuple(
                    (pid, year + 2 if year is not None else None, month) for pid, year, month in base.work_stops
                )
                out.append(replace(base, shortfall_years=(), shortfall_total=0.0, work_stops=stops,
                                   rules_active=(("retire:alex", (2030,)),)))  # fmt: skip
            elif kind == "bands":
                living = tuple(round(v * 1.1, 2) for v in base.living)
                short = (2038,) if int(s) in self.harmed else base.shortfall_years
                out.append(replace(base, living=living, consumption=living, shortfall_years=short,
                                   shortfall_total=5000.0 if short else 0.0,
                                   rules_active=(("spend:hh:20", tuple(range(START, END + 1))),)))  # fmt: skip
            else:
                out.append(base)
        return out


#: Most futures run short with the plan alone in the stub world the remedies are tried on.
SHORT = 0.6


def _flag_on(world, remedies, status="at_risk", spec=COUPLE, **kwargs):
    return reactive_rules(spec, _result(status), runner=world, policy_runner=remedies, tradeoffs=True, **kwargs)


# --------------------------------------------------------------------------------------------------
# Off by default
# --------------------------------------------------------------------------------------------------


def test_with_the_flag_off_nothing_changes_and_no_remedy_runs():
    remedies = Remedies()
    plain = reactive_rules(COUPLE, _result("at_risk"), runner=WorkWorld())
    off = reactive_rules(COUPLE, _result("at_risk"), runner=WorkWorld(), policy_runner=remedies)
    assert off.to_dict(timing=False) == plain.to_dict(timing=False)
    assert off.tradeoffs is None and "tradeoffs" not in off.to_dict() and remedies.calls == []
    assert json.dumps(off.to_dict(timing=False), sort_keys=True) == json.dumps(
        plain.to_dict(timing=False), sort_keys=True
    )


def test_with_the_flag_on_the_spending_rules_are_unchanged_and_the_option_is_recorded():
    off = reactive_rules(COUPLE, _result("at_risk"), runner=WorkWorld())
    on = _flag_on(WorkWorld(), Remedies())
    a, b = off.to_dict(timing=False), on.to_dict(timing=False)
    assert b.pop("tradeoffs")["rule"] == "wide_s1"
    budget_fields = ("trials", "trials_by_part", "max_trials")
    assert {k: v for k, v in a.items() if k not in budget_fields} == {
        k: v for k, v in b.items() if k not in budget_fields
    }
    assert on.max_trials == off.max_trials + int(TRADEOFF_SHARE * 800)
    # A household on track gets no trade-off, but the result says the option was used.
    track = _flag_on(World(base_short=0.0), Remedies(), status="on_track", spec=RETIREE)
    assert track.tradeoffs is not None and track.tradeoffs.stopped == "not_applicable" and not track.tradeoffs.measured


# --------------------------------------------------------------------------------------------------
# Selection and confirmation
# --------------------------------------------------------------------------------------------------


def test_remedies_are_screened_on_screening_seeds_and_confirmed_on_evaluation_seeds():
    remedies = Remedies()
    r = _flag_on(WorkWorld(base_short=SHORT), remedies)
    t = r.tradeoffs
    screening, evaluation = set(SEEDS.screening), set(SEEDS.evaluation)
    for plan, kind, seeds, written in remedies.calls:
        assert set(seeds) <= screening or set(seeds) <= evaluation
        assert set(seeds) <= written  # the plan's own records stand in for the environment's as-written runs
    confirmed_on_e = {kind for _, kind, seeds, _ in remedies.calls if set(seeds) <= evaluation}
    assert confirmed_on_e == {m.kind for m in t.measured}
    # The do-nothing remedy is never eligible; the one that helps everywhere is confirmed and offered first.
    both = next(c for c in t.candidates if c.step == "both")
    assert not both.eligible and both.gain.mean == 0 and t.measure("both") is None
    assert t.offered and t.offered[0] in ("delay", "bands")
    delay = t.measure("delay")
    assert delay.confirmed and delay.gain.low > 0 and delay.adds_shortfall == 0 and delay.removes_shortfall > 0
    assert delay.work_years_mean == 4.0 and delay.delayed == delay.trials == len(evaluation)
    assert delay.terms["leisure"] < 0  # two more working years each cost leisure
    assert t.level == pytest.approx(1 - 0.05 / 3)
    assert t.trials == sum(len(seeds) for _, _, seeds, _ in remedies.calls) <= t.max_trials


def test_a_remedy_that_adds_a_shortfall_on_the_evaluation_futures_is_not_confirmed():
    plain = Remedies()
    clean = _flag_on(WorkWorld(base_short=SHORT), plain)
    assert "bands" in clean.tradeoffs.offered
    harmed = next(s for s in SEEDS.evaluation if _hard(s) >= SHORT + 0.1)  # clear of shortfalls with the plan
    r = _flag_on(WorkWorld(base_short=SHORT), Remedies(harmed=[harmed]))
    bands = r.tradeoffs.measure("bands")
    assert bands is not None and bands.adds_shortfall == 1 and bands.gain.mean > 0 and not bands.confirmed
    assert "bands" not in r.tradeoffs.offered


def test_no_retirement_remedy_without_a_working_adult():
    r = _flag_on(World(), Remedies(), spec=RETIREE)
    errors = {c.step: c.error for c in r.tradeoffs.candidates}
    assert errors["delay"] and errors["both"] and errors["bands"] is None
    assert r.tradeoffs.level == pytest.approx(0.95)


def test_the_remedies_have_their_own_allowance(monkeypatch):
    off = reactive_rules(COUPLE, _result("at_risk"), runner=WorkWorld(base_short=SHORT))
    r = _flag_on(WorkWorld(base_short=SHORT), Remedies())
    assert r.tradeoffs.max_trials == int(TRADEOFF_SHARE * 800) and r.trials == off.trials + r.tradeoffs.trials
    monkeypatch.setattr("life_model_gym.baselines.adviser.reactive.TRADEOFF_SHARE", 50 / 800)
    small = _flag_on(WorkWorld(base_short=SHORT), Remedies())
    assert small.tradeoffs.stopped == "budget" and small.tradeoffs.trials <= small.tradeoffs.max_trials == 50
    assert {
        k: v
        for k, v in small.to_dict().items()
        if k not in ("tradeoffs", "trials", "trials_by_part", "max_trials", "wall_seconds", "cpu_seconds")
    } == {
        k: v
        for k, v in r.to_dict().items()
        if k not in ("tradeoffs", "trials", "trials_by_part", "max_trials", "wall_seconds", "cpu_seconds")
    }


def test_a_result_with_tradeoffs_round_trips_and_reads_as_a_choice():
    r = _flag_on(WorkWorld(base_short=SHORT), Remedies())
    assert ReactiveResult.from_json(r.to_json()) == r
    lines = "\n".join(_tradeoff_lines(r, r.tradeoffs, 40000.0))
    assert "TRADE-OFFS YOU MAY CHOOSE" in lines and "not an efficiency step" in lines and "your choice" in lines
    assert "keeps working a year past the planned retirement" in lines and "more work per future" in lines
    assert "20% less in any year" in lines and "20% more in any year that starts with at least 20 years of it" in lines


# --------------------------------------------------------------------------------------------------
# The remedies themselves
# --------------------------------------------------------------------------------------------------


def test_the_remedy_keys_round_trip():
    key = tradeoff_key("k401:k401_1:15,pre@now", "bands")
    assert is_tradeoff_key(key) and split_tradeoff_key(key) == ("k401:k401_1:15,pre@now", "bands", None)
    assert not is_tradeoff_key("spend:hh:-10@if-fundlt15")
    with pytest.raises(ValueError):
        tradeoff_key("base", "other")


def test_the_remedies_are_the_tuned_rule_restricted_to_their_slots():
    assert band_threshold() == pytest.approx(8.1838, abs=1e-3) and delay_threshold() == pytest.approx(47.13, abs=1e-2)
    if CHECKPOINT.exists():
        saved = json.loads(CHECKPOINT.read_text())["params"]
        assert saved == TUNED_RULE_PARAMS
    for kind in TRADEOFF_KINDS:
        policy = tradeoff_policy(kind)
        assert isinstance(policy, SlotSubset) and not policy.reads_vector


def test_a_remedy_that_cannot_act_gives_the_plans_own_record():
    # A retiree has no retirement to delay: the remedy through the environment is the plan through run_paired.
    seeds = [11, 12]
    plain = run_paired(RETIREE, ["base"], seeds, scenario="stochastic")["base"]
    records = run_tradeoff(RETIREE, "base", "delay", seeds, scenario="stochastic")
    for a, b in zip(records, plain):
        assert replace(a, rules_active=()) == b and a.rules_active == ()
    # The plan's records stand in for the environment's own as-written runs; the record is the same.
    again = run_tradeoff(RETIREE, "base", "delay", seeds, scenario="stochastic", written=dict(zip(seeds, plain)))
    assert again == records


def test_the_bands_cut_and_raise_spending_by_funding():
    seeds = [21]
    plain = run_paired(RETIREE, ["base"], seeds, scenario="stochastic")["base"][0]
    record = run_tradeoff(RETIREE, "base", "bands", seeds, scenario="stochastic")[0]
    years = dict(record.rules_active)
    assert set(years) <= {"spend:hh:-20", "spend:hh:20"} and years
    assert sum(len(v) for v in years.values()) < len(record.years)  # between the two levels spending is as written
    assert sum(record.living) != sum(plain.living)


def test_the_raise_starts_at_its_own_level():
    assert raise_threshold() == 20 > band_threshold()
    tuned, higher = rule_params(band_threshold()), rule_params()
    assert tuned == TUNED_RULE_PARAMS
    from life_model_gym.baselines.policies import WideRule

    for funding, before, now in ((5, -20, -20), (12, 20, 0), (19.9, 20, 0), (20, 20, 20), (40, 20, 20)):
        assert WideRule(tuned).base.spend_pct(funding) == before
        assert WideRule(higher).base.spend_pct(funding) == now


# --------------------------------------------------------------------------------------------------
# Splitting a gain
# --------------------------------------------------------------------------------------------------


class _Always:
    name = "always"
    reads_vector = False

    def reset(self, info):
        self.reset_with = info

    def act(self, observation, info):
        return np.ones(len(info["slots"]), dtype=np.int64)


def test_a_slot_subset_keeps_the_other_slots_as_written():
    info = {"slots": ("spend", "alloc:0", "alloc:1", "claim:0", "claim:1", "retire:0", "retire:1", "roth:0", "roth:1")}
    inner = _Always()
    subset = SlotSubset(inner, LEVER_SETS["spend+retire"])
    subset.reset({"x": 1})
    assert inner.reset_with == {"x": 1}
    assert list(subset.act(np.zeros(3), info)) == [1, 0, 0, 0, 0, 1, 1, 0, 0]
    assert list(SlotSubset(inner, LEVER_SETS["all"]).act(np.zeros(3), info)) == [1] * 9
    with pytest.raises(ValueError):
        SlotSubset(inner, ("pay",))
    assert parse_subset("subset:spend+retire:rules/x.json") == (("spend", "retire"), "rules/x.json")
    with pytest.raises(ValueError):
        parse_subset("subset:spend")


def test_work_years_count_the_months_until_work_stops():
    people = (("alex", 1968), ("sam", 1966))
    written = _record(1, living=(1.0,) * YEARS, short=False, people=people, stops={"alex": 2031, "sam": 2030})
    later = _record(1, living=(1.0,) * YEARS, short=False, people=people, stops={"alex": 2034, "sam": 2030})
    assert work_months(written) == {"alex": 60, "sam": 48}
    assert work_years(later, written) == 3.0 and work_years(written, written) == 0.0
    # Someone still working at the end counts every month of the run.
    never = replace(written, work_stops=(("alex", None, None), ("sam", 2030, 1)))
    assert work_months(never)["alex"] == YEARS * 12


def test_term_rows_pair_episodes():
    rows = {"p": [{"parts": {"balanced": {"total": 2.0, "leisure": -0.1}}, "work_years": 1.0}],
            "q": [{"parts": {"balanced": {"total": 0.5, "leisure": 0.0}}, "work_years": 0.0}]}  # fmt: skip
    results = [{"household_seed": 7, "rows": rows}]
    assert term_rows(results, "p", profile="balanced") == [(7, 2.0)]
    assert term_rows(results, "p", profile="balanced", term="leisure", minus="q") == [(7, -0.1)]
    assert term_rows(results, "p", profile="balanced", term="work_years") == [(7, 1.0)]


def test_the_command_passes_the_tradeoffs_flag_and_leaves_it_off_by_default(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    import life_model_gym.baselines.adviser.advise as adviser

    seen = {}

    def fake(path, profile, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            to_text=lambda: "report\n",
            reactive=None,
            final=None,
            trials=0,
            budget_name="default",
            budget={"max_trials": 1},
        )

    monkeypatch.setattr(adviser, "advise", fake)
    spec = tmp_path / "household.json"
    spec.write_text(json.dumps(RETIREE))
    assert adviser.main([str(spec)]) == 0 and seen["tradeoffs"] is False
    assert adviser.main([str(spec), "--tradeoffs"]) == 0 and seen["tradeoffs"] is True
    capsys.readouterr()


def test_play_terms_gives_the_environments_paired_values_split_into_terms():
    from life_model_gym.envs.episodes import reserved_seeds
    from life_model_gym.eval.compare import play_household
    from life_model_gym.eval.rule_gain import play_terms
    from life_model_gym.households.splits import split_household_seeds

    household = split_household_seeds("validation", 0, 1)[0]
    seed = next(s for s in range(1000, 2000) if s not in reserved_seeds(2))
    task = {
        "split": "validation",
        "household_seed": household,
        "episodes": [(seed, "balanced")],
        "policies": ["threshold_default", "subset:spend:threshold_default"],
        "profiles": ["balanced", "legacy"],
        "reference_trials": 2,
    }
    terms = play_terms(task)
    played = play_household({**task, "policies": ["threshold_default"]})
    row = terms["rows"]["threshold_default"][0]
    assert row["paired"] == played["rows"]["threshold_default"][0]["paired"]
    assert row["parts"]["balanced"]["total"] == pytest.approx(row["paired"], abs=1e-9)
    for profile in ("balanced", "legacy"):
        parts = row["parts"][profile]
        assert parts["total"] == pytest.approx(
            sum(parts[t] for t in ("consumption", "shortfall", "bequest", "leisure"))
        )
    assert row["work_years"] == 0.0  # the threshold rule has no retirement slot


# --------------------------------------------------------------------------------------------------
# With an offered guardrail
# --------------------------------------------------------------------------------------------------

GUARDED = ReactiveBudget(confirm_most=3, max_trials=300)


def test_with_a_guardrail_offered_every_remedy_is_also_tried_with_it_and_measured_against_the_offer():
    world = WorkWorld(base_short=0.25)
    remedies = Remedies(world=world)
    r = reactive_rules(COUPLE, _result("at_risk"), runner=world, policy_runner=remedies, tradeoffs=True, budget=GUARDED)
    t = r.tradeoffs
    assert r.chosen is not None and t.guardrail == r.chosen.step
    assert [c.step for c in t.candidates] == [*TRADEOFF_KINDS, *(f"{k}{WITH_GUARDRAIL}" for k in TRADEOFF_KINDS)]
    assert set(remedies.guardrails) == {None, r.chosen.step}
    assert t.level == pytest.approx(1 - 0.05 / 6) and t.max_trials == 2 * int(TRADEOFF_SHARE * 800)
    # Raising spending on the plan beats the plan but drops the guardrail's cuts: it is not offered. On top of the
    # guardrail it keeps them and is confirmed against the offer.
    bands = next(c for c in t.candidates if c.step == "bands")
    assert bands.gain.mean > 0 and not bands.eligible and t.measure("bands") is None
    both = t.measure(f"bands{WITH_GUARDRAIL}")
    assert both is not None and both.confirmed and both.guardrail == r.chosen.step
    assert both.versus_offer.low > 0 and both.adds_vs_offer == 0
    assert t.offered == (f"bands{WITH_GUARDRAIL}",)
    # Without a guardrail offered the same remedy alone is offered.
    plain = _flag_on(WorkWorld(base_short=0.25), Remedies())
    assert plain.chosen is None and plain.tradeoffs.guardrail is None and "bands" in plain.tradeoffs.offered
    assert ReactiveResult.from_json(r.to_json()) == r
    text = "\n".join(_tradeoff_lines(r, t, 40000.0))
    assert "keep the spending rule above" in text and "with the spending rule above, by the same two tests" in text


def test_a_remedy_with_the_guardrail_plays_the_guardrails_cut_first():
    seeds = [31]
    guard = "spend:hh:-15@if-fundlt20"
    plain = run_paired(RETIREE, [guard], seeds, scenario="stochastic")[guard][0]
    # A retiree has nothing to delay: the delay with the guardrail is the plan with the guardrail.
    record = run_tradeoff(RETIREE, "base", "delay", seeds, scenario="stochastic", guardrail=guard)[0]
    assert replace(record, rules_active=()) == replace(plain, rules_active=())
    key = tradeoff_key("base", "bands", guard)
    assert split_tradeoff_key(key) == ("base", "bands", guard)
    with pytest.raises(ValueError):
        tradeoff_policy("bands", "retire:alex@if-fundlt10")


def test_the_delay_in_the_rule_executor_is_the_environments_delay():
    from life_model_gym.baselines.adviser.tradeoffs import _run
    from life_model_gym.reward.trials import HEIR_TAX_RATE

    seeds = [41, 42]
    for guard in (None, "spend:hh:-10@if-fundlt20"):
        env = _run(COUPLE, "base", "delay", seeds, "stochastic", HEIR_TAX_RATE, {}, None, guard)
        rules = run_tradeoff(COUPLE, "base", "delay", seeds, scenario="stochastic", guardrail=guard)
        for a, b in zip(env, rules):
            assert replace(a, rules_active=()) == replace(b, rules_active=())
        assert any(t.startswith("retire:") and y for r in rules for t, y in r.rules_active)


def test_remedies_split_over_worker_processes_give_the_same_records():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    seeds = [51, 52, 53]
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        for kind in ("bands", "delay"):
            one = run_tradeoff(COUPLE, "base", kind, seeds, scenario="stochastic")
            two = run_tradeoff(COUPLE, "base", kind, seeds, scenario="stochastic", workers=2, executor=pool)
            assert one == two
