# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Household limits: a change ruled out is never simulated or offered, by the search or the stage after it, and
without limits nothing changes."""

import json
from dataclasses import replace

import pytest

from life_model_gym.actions.steps import Step, combined_remedy, remedy_steps
from life_model_gym.baselines.adviser.reactive import ReactiveBudget, reactive_rules
from life_model_gym.baselines.adviser.tradeoffs import allowed_tradeoffs
from life_model_gym.oracle.limits import NO_LIMITS, HouseholdLimits
from life_model_gym.oracle.search import SearchResult
from tests.baselines.test_reactive import COUPLE, RETIREE, WorkWorld, World, _result
from tests.baselines.test_tradeoffs import SHORT, Remedies, _flag_on

ALEX, SAM = 63, 64  # their planned retirement ages in COUPLE


def _ladder(limits, data=COUPLE):
    return {(lever.name, lever.target): limits.trim(data, lever) for lever in remedy_steps(data)}


def test_spending_is_bounded_by_the_tighter_of_the_cut_and_the_minimum():
    assert HouseholdLimits(max_spending_cut_pct=12).largest_cut_pct(COUPLE) == 12
    # COUPLE's written base spending is 2 x 20,000: 36,000 leaves room for 10%.
    both = HouseholdLimits(max_spending_cut_pct=12, min_spending_annual=36_000)
    assert both.largest_cut_pct(COUPLE) == pytest.approx(10)
    assert [v for v, _ in _ladder(both)[("spending", "hh")].levels] == [-5, -10]
    assert HouseholdLimits(min_spending_annual=50_000).largest_cut_pct(COUPLE) == 0
    assert both.allows_spending(COUPLE, 20) and not both.allows_spending(COUPLE, -15)


def test_nobody_is_moved_past_the_latest_age_but_a_later_plan_stands():
    limits = HouseholdLimits(latest_retirement_age=65)
    ladder = _ladder(limits)
    assert [v for v, _ in ladder[("retirement", "alex")].levels] == [1, 2]
    assert [v for v, _ in ladder[("retirement", "sam")].levels] == [1]
    assert [v for v, _ in ladder[("retirement", "alex+sam")].levels] == [1]
    assert len(limits.trim(COUPLE, combined_remedy(COUPLE)).levels) == 1
    assert _ladder(HouseholdLimits(latest_retirement_age=60))[("retirement", "alex")] is None
    assert HouseholdLimits(latest_retirement_age=60).allows_retirement(COUPLE, "alex", ALEX)
    # A rule may delay three years, so the longest delay is what has to fit.
    assert not HouseholdLimits(latest_retirement_age=SAM + 2).allows_delay(COUPLE, "sam")
    assert HouseholdLimits(latest_retirement_age=SAM + 3).allows_delay(COUPLE, "sam")


def test_refused_families_and_bad_values():
    limits = HouseholdLimits(refuse=("roth", "sell"))
    assert not limits.allows_step(COUPLE, Step.parse("roth:alex:22,5@now"))
    assert limits.allows_step(COUPLE, Step.parse("sweep:alex:6@now"))
    assert HouseholdLimits.from_dict(json.loads(json.dumps(limits.to_dict()))) == limits
    assert not NO_LIMITS and limits and HouseholdLimits.from_dict(None) is NO_LIMITS
    for bad in ({"refuse": ("nonsense",)}, {"max_spending_cut_pct": 120}, {"latest_retirement_age": -1}):
        with pytest.raises(ValueError):
            HouseholdLimits(**bad)


def test_the_stage_tries_only_what_the_limits_allow():
    plain = reactive_rules(COUPLE, _result("at_risk"), runner=WorkWorld())
    same = reactive_rules(COUPLE, _result("at_risk"), runner=WorkWorld(), limits=NO_LIMITS)
    assert same.to_dict(timing=False) == plain.to_dict(timing=False)
    world = WorkWorld()
    r = reactive_rules(COUPLE, _result("at_risk"), runner=world, limits=HouseholdLimits(max_spending_cut_pct=10))
    assert plain.sizes == (-10, -15) and r.sizes == (-10,)
    assert not any("spend:hh:-15" in plan for plans, _ in world.calls for plan in plans)
    none = reactive_rules(
        COUPLE, _result("at_risk"), runner=WorkWorld(), limits=HouseholdLimits(max_spending_cut_pct=1)
    )
    assert none.stopped == "no_candidates"
    budget = ReactiveBudget(retire_share=0.2)
    limits = HouseholdLimits(latest_retirement_age=ALEX + 3)  # Alex's longest delay fits, Sam's does not
    r = reactive_rules(COUPLE, _result("at_risk"), runner=WorkWorld(), budget=budget, limits=limits)
    assert {c.step.split(":")[1].split("@")[0] for c in r.retirement.candidates} == {"alex"}


def test_a_delay_is_still_tried_when_every_spending_rule_is_ruled_out():
    remedies = Remedies()
    limits = HouseholdLimits(max_spending_cut_pct=0)
    r = _flag_on(WorkWorld(base_short=SHORT), remedies, limits=limits)
    assert r.stopped == "no_candidates" and r.chosen is None and not r.candidates
    assert r.tradeoffs.offered == ("delay",) and {kind for _, kind, _, _ in remedies.calls} == {"delay"}


def test_a_raise_is_not_refused_by_a_limit_on_cuts():
    limits = HouseholdLimits(max_spending_cut_pct=0)
    r = reactive_rules(RETIREE, _result("on_track"), runner=World(base_short=0.0), limits=limits)
    assert r.kind == "prosperity" and r.sizes == (10, 20)
    assert (
        reactive_rules(
            RETIREE, _result("on_track"), runner=World(base_short=0.0), limits=HouseholdLimits(refuse=("spend",))
        ).stopped
        == "no_candidates"
    )


def test_tradeoffs_outside_the_limits_are_listed_and_never_run():
    for limits, refused in (
        (HouseholdLimits(max_spending_cut_pct=10), {"bands", "both"}),
        (HouseholdLimits(latest_retirement_age=66), {"delay", "both"}),
    ):
        remedies = Remedies()
        t = _flag_on(WorkWorld(base_short=SHORT), remedies, limits=limits).tradeoffs
        assert {c.step for c in t.candidates if c.error} == refused
        assert not {kind for _, kind, _, _ in remedies.calls} & refused


def test_the_limits_come_from_the_search_result_and_round_trip():
    limits = HouseholdLimits(max_spending_cut_pct=10)
    result = replace(_result("at_risk"), limits=limits)
    assert reactive_rules(COUPLE, result, runner=WorkWorld()).sizes == (-10,)
    assert SearchResult.from_dict(result.to_dict()).limits == limits
    assert "limits" not in _result("at_risk").to_dict()


def test_the_legacy_profile_is_offered_the_delay_and_not_the_bands():
    assert allowed_tradeoffs("balanced") == ("delay", "bands", "both") and allowed_tradeoffs("legacy") == ("delay",)
    remedies = Remedies()
    t = reactive_rules(
        COUPLE, _result("at_risk", "legacy"), runner=WorkWorld(base_short=SHORT), policy_runner=remedies, tradeoffs=True
    ).tradeoffs
    assert {c.step.split("+")[0] for c in t.candidates} == {"delay"}
    assert {kind for _, kind, _, _ in remedies.calls} == {"delay"}
