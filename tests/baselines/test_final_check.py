# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The last check: its futures are nobody else's, every offer is measured against its real alternative, and an offer
that does not hold is taken back and never replaced."""

import json
from dataclasses import replace

import pytest

from life_model_gym.baselines.adviser.final_check import (
    ADDED_SHORTFALL_LIMIT,
    FinalCheck,
    added_shortfall_bound,
    final_check,
    offers_of,
)
from life_model_gym.baselines.adviser.reactive import reactive_rules
from life_model_gym.oracle.search import SearchBudget, final_seeds, search_seeds
from tests.baselines.test_reactive import BUDGET, COUPLE, RETIREE, SEEDS, WorkWorld, World, _result
from tests.baselines.test_tradeoffs import GUARDED, SHORT, Remedies, _flag_on

N = 40
FINAL = final_seeds(0, BUDGET, N)


def _check(rules, world, remedies=None, status="at_risk", profile="balanced", data=COUPLE):
    return final_check(
        data, _result(status, profile), rules, profile=profile, trials=N, runner=world, policy_runner=remedies
    )


@pytest.mark.parametrize("budget", [BUDGET, SearchBudget(), SearchBudget.for_dataset(1), SearchBudget.for_profiles(4)])
def test_the_reserved_futures_are_disjoint_from_every_seed_the_adviser_may_use(budget):
    seeds = search_seeds(7, budget)
    used = {*seeds.screening, *seeds.evaluation, *seeds.confirmation}
    final = final_seeds(7, budget, 300)
    assert len(set(final)) == 300 and not used & set(final)
    assert final_seeds(7, budget, 100) == final[:100]


def test_every_offer_is_measured_and_only_on_the_reserved_futures():
    world, remedies = WorkWorld(base_short=SHORT), Remedies()
    rules = _flag_on(world, remedies)
    assert len(rules.tradeoffs.offered) > 1
    world.calls.clear(), remedies.calls.clear()
    final = _check(rules, world, remedies)
    assert {s for _, seeds in world.calls for s in seeds} == set(FINAL)
    assert {s for _, _, seeds, _ in remedies.calls for s in seeds} == set(FINAL)
    assert {r.name for r in final.rows if r.family == "tradeoff"} == set(rules.tradeoffs.offered)
    assert final.trials == N and not set(FINAL) & {*SEEDS.screening, *SEEDS.confirmation}


def test_a_tradeoff_is_measured_against_the_offered_guardrail_too():
    world = WorkWorld()
    remedies = Remedies(world=world)
    rules = _flag_on(world, remedies, budget=GUARDED)
    assert rules.chosen is not None and rules.tradeoffs.offered
    final = _check(rules, world, remedies)
    for name in rules.tradeoffs.offered:
        assert [r.versus for r in final.of(name)] == ["plan", "guardrail"]
    assert [r.versus for r in final.of("guardrail")] == ["plan"]


def test_an_offer_that_adds_a_shortfall_here_is_withdrawn_and_nothing_replaces_it():
    world, clean = WorkWorld(base_short=SHORT), Remedies()
    rules = _flag_on(world, clean)
    assert "bands" in rules.tradeoffs.offered
    safe = [s for s in FINAL if not world.record("base", s).shortfall_years]
    harmful = Remedies(harmed=safe[:3])
    before = json.dumps(rules.to_dict(timing=False), sort_keys=True)
    final = _check(rules, world, harmful)
    assert "bands" in final.withdrawn and final.of("bands")[0].adds_shortfall == 3
    assert "delay" not in final.withdrawn
    assert {r.name for r in final.rows} <= {"plan", "guardrail", "retirement", *rules.tradeoffs.offered}
    assert json.dumps(rules.to_dict(timing=False), sort_keys=True) == before


def test_a_raise_that_hurts_is_withdrawn_but_a_guardrail_is_only_flagged():
    world = World(base_short=0.0)
    rules = reactive_rules(RETIREE, _result("on_track"), runner=world)
    assert rules.kind == "prosperity" and rules.offered
    held = _check(rules, world, status="on_track", data=RETIREE)
    assert held.withdrawn == () and held.rows[0].holds
    hurt = _check(rules, World(base_short=0.0, harmed=FINAL[:4]), status="on_track", data=RETIREE)
    assert hurt.withdrawn == ("prosperity",)
    rules = reactive_rules(COUPLE, _result("at_risk"), runner=WorkWorld(), budget=GUARDED)
    assert rules.kind == "guardrail" and rules.offered
    final = _check(rules, WorkWorld(base_short=0.9))
    assert not final.of("guardrail")[0].holds and final.withdrawn == ()


def test_the_limit_on_added_shortfalls_is_the_profiles():
    world, one = WorkWorld(base_short=SHORT), None
    rules = _flag_on(world, Remedies())
    safe = [s for s in FINAL if not world.record("base", s).shortfall_years]
    one = Remedies(harmed=safe[:1])
    assert 1 / N > ADDED_SHORTFALL_LIMIT["balanced"] and "bands" in _check(rules, world, one).withdrawn
    assert ADDED_SHORTFALL_LIMIT["security_first"] == 0


def test_nothing_is_simulated_when_nothing_is_said():
    world = World(base_short=0.0)
    rules = replace(reactive_rules(RETIREE, _result("on_track"), runner=world), chosen=None)
    world.calls.clear()
    assert offers_of(_result("on_track"), rules, "balanced") == ()
    final = _check(rules, world, status="on_track", data=RETIREE)
    assert final.rows == () and final.simulated == 0 and world.calls == []


def test_the_bound_on_a_harm_never_seen():
    for n, high in ((64, 0.0457), (128, 0.0231), (299, 0.00997)):
        assert added_shortfall_bound(0, n) == pytest.approx(high, abs=5e-5)
        assert added_shortfall_bound(0, n) == pytest.approx(1 - 0.05 ** (1 / n))
    assert added_shortfall_bound(1, 64) > added_shortfall_bound(0, 64)


def test_the_check_round_trips():
    world, remedies = WorkWorld(base_short=SHORT), Remedies()
    final = _check(_flag_on(world, remedies), world, remedies)
    assert final.rows and FinalCheck.from_dict(json.loads(json.dumps(final.to_dict()))) == final
