# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Tests for the adviser on generated households with small budgets.

The searches are asked about a few steps only, so each household costs seconds. The command's
real budgets are exercised by the one ``slow`` test.
"""

import functools
import json
import os
import re
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from life_model_gym.baselines.adviser.advise import (
    BASES,
    Advice,
    OutputPathError,
    advise,
    budget_named,
    check_output_path,
    describe_step,
    evaluate,
    evaluation_seeds,
    main,
)
from life_model_gym.baselines.adviser.advise_text import condition_words, retire_rule_words, rule_words
from life_model_gym.baselines.adviser.reactive import ReactiveBudget, ReactiveResult, reactive_rules
from life_model_gym.guards import NetworkDisabledError, network_disabled
from life_model_gym.households import sample_household
from life_model_gym.oracle.limits import HouseholdLimits
from life_model_gym.oracle.search import SearchBudget
from tests.baselines.test_reactive import COUPLE, WorkWorld, _result

REPO = Path(__file__).resolve().parents[2]
#: One: the suite runs in parallel already. A test about several workers names its own number.
WORKERS = 1

#: A small budget: few screening, confirmation and evaluation trials.
SMALL = SearchBudget(
    max_trials=800,
    profile_allowance=400,
    screen_start=6,
    screen_max=12,
    confirm_trials=12,
    evaluation_trials=32,
    max_steps=2,
    max_attempts=3,
    headroom="spending",
)

#: A smaller budget still, for the command's end-to-end run (which scores every applicable step).
TINY = SearchBudget(
    max_trials=400,
    profile_allowance=200,
    screen_pilot=2,
    screen_start=4,
    screen_max=8,
    confirm_trials=8,
    evaluation_trials=16,
    confirm_max=16,
    max_steps=1,
    max_attempts=2,
    headroom="spending",
)

#: A retired couple, at risk as written, whose cash sweep has evidence under SMALL (some futures run short).
AT_RISK_SEED = 4
AT_RISK_STEPS = ("sweep:adult1:3@now",)
#: A retired single person, on track as written: a larger cash floor is not shown to help or to hurt under SMALL,
#: and a pre-tax-first withdrawal order is shown not to help.
ON_TRACK_SEED = 3
NO_EVIDENCE_STEPS = ("sweep:adult1:12@now",)
NOT_HELPING_STEPS = ("order:hh:pretax@now",)
#: A retired couple failing as written, with few applicable steps (the command's end-to-end run).
FEW_STEPS_SEED = 1
#: Steps that cannot be scored: a typo, a preference step and a step for an account the household lacks.
UNUSABLE = ("not-a-step", "spend:hh:-5@now", "k401:nobody.401k:10,pre@now")


def spec_of(seed: int) -> dict:
    return sample_household(seed).spec


@pytest.fixture(scope="module")
def at_risk() -> Advice:
    return advise(
        spec_of(AT_RISK_SEED),
        steps=AT_RISK_STEPS + UNUSABLE,
        budget=SMALL,
        workers=WORKERS,
    )


@pytest.fixture(scope="module")
def no_evidence() -> Advice:
    return advise(spec_of(ON_TRACK_SEED), steps=NO_EVIDENCE_STEPS, budget=SMALL, workers=WORKERS)


@pytest.fixture(scope="module")
def unverified() -> Advice:
    """Nothing usable asked for: the search simulates only the household as written."""
    return advise(spec_of(ON_TRACK_SEED), steps=UNUSABLE, budget=SMALL, workers=WORKERS)


# --------------------------------------------------------------------------------------------------
# Steps in words
# --------------------------------------------------------------------------------------------------


def test_a_funding_band_is_described_in_words():
    assert condition_words("fund8to15") == "savings covering at least 8 and fewer than 15 years of living spending"


def test_each_family_is_described_in_words():
    data = {"people": [{"id": "alex", "name": "Alex", "accounts": [{"kind": "401k", "id": "alex_401k"}]}]}
    words = {
        "k401:alex_401k:15,pre@now": "Put 15% of pay into the 401(k) alex_401k of Alex as pre-tax (traditional) "
        "contributions, and stop any Roth contributions there, starting now",
        "k401:alex.401k:0,pre@now": "Stop contributing to Alex's 401(k), starting now",
        "ira:alex:roth@age50": "starting when Alex turns 50",
        "sweep:alex:6@now": "above 6 months",
        "sweep:alex:off@now": "Stop the yearly move of Alex's spare cash",
        "alloc:alex:60@now": "60% stocks and 40% bonds",
        "alloc:alex:100@now": "Invest Alex's market accounts entirely in stocks",
        "extra:alex.home:250@now": "Pay $250 of extra principal every month on the mortgage on Alex's home",
        "prepay:alex.home:50@y2030": "Once (in 2030), pay 50%",
        "claim:alex@age70": "Alex claims Social Security at age 70",
        "roth:alex:22,rmd@age65": "up to the top of the 22% federal tax bracket, until required minimum",
        "order:hh:roth@now": "Roth money first",
        "spend:hh:-10@now": "Spend 10% less on living costs",
        "retire:alex@age62": "Alex retires at age 62",
        "hsa:alex.hsa:max@now": "Contribute the yearly limit to Alex's HSA",
    }
    for token, expected in words.items():
        assert expected in describe_step(token, data), token
    assert describe_step("bogus") == "Unrecognized step bogus"
    assert describe_step("claim:jo@age67") == "jo claims Social Security at age 67"  # no spec: the id


# --------------------------------------------------------------------------------------------------
# Asking about certain steps
# --------------------------------------------------------------------------------------------------


def test_a_single_step_or_string_is_refused():
    with pytest.raises(TypeError, match="sequence of steps"):
        advise(spec_of(ON_TRACK_SEED), steps="order:hh:roth@now", budget=SMALL)


def test_only_the_steps_asked_for_are_tried_and_unusable_ones_are_reported(at_risk):
    p = at_risk.considered
    assert not p.every_step
    assert p.asked == AT_RISK_STEPS + UNUSABLE
    reasons = {r.step: r.reason for r in p.rejected}
    assert reasons == {
        "not-a-step": "not_a_step",
        "spend:hh:-5@now": "preference",
        "k401:nobody.401k:10,pre@now": "not_applicable",
    }
    assert p.scored == 1
    text = at_risk.to_text()
    assert "Only the 4 step(s) asked for were considered" in text
    assert "Not used: k401:nobody.401k:10,pre@now: does not apply to this household" in text


def test_no_usable_step_means_nothing_verified(unverified):
    assert unverified.basis == "nothing_verified"
    assert unverified.next_step is None and unverified.future_steps == ()
    assert unverified.considered.scored == 0
    text = unverified.to_text()
    assert "No step was simulated, so there is no evidence for any step and none is recommended." in text


@pytest.mark.slow
def test_by_default_every_applicable_step_is_scored():
    advice = advise(spec_of(ON_TRACK_SEED), budget=SMALL, workers=WORKERS)
    assert advice.considered.every_step
    assert advice.considered.candidates > 10
    assert "Every step that applies to this household was considered" in advice.to_text()


# --------------------------------------------------------------------------------------------------
# The advice
# --------------------------------------------------------------------------------------------------


def test_a_supported_step_comes_with_its_evidence_and_words(at_risk):
    assert at_risk.basis == "supported" and at_risk.basis in BASES
    step = at_risk.next_step
    assert step is not None and step.step == AT_RISK_STEPS[0] and step.basis == "supported"
    # a step is accepted only on the whole evaluation set (or more), and the text reads the count from the result
    assert step.evidence.low > 0 and step.evidence.trials >= SMALL.evaluation_trials and step.evidence.paired
    assert step.description.startswith("Once a year, move Adult 1's cash above 3 months")
    text = at_risk.to_text()
    assert "NEXT STEP\n  - Once a year, move Adult 1's cash above 3 months" in text
    assert "Evidence: adding it raised the profile's score by +" in text
    assert f"{step.evidence.trials} paired futures each" in text
    assert "No step has evidence" not in text


def test_the_plan_check_is_said_in_one_sentence(at_risk):
    check = at_risk.plan_check
    assert check is not None and check.dropped == ()
    assert 0 <= check.adds_shortfall + check.removes_shortfall <= at_risk.evaluation.trials
    text = at_risk.to_text()
    assert (
        f"Checked as a whole against the household as written on the same {at_risk.evaluation.trials} simulated "
        f"futures, the steps remove a shortfall from {check.removes_shortfall} future"
    ) in text
    dropped = replace(check, dropped=("order:hh:roth@now",), dropped_words=("Draw Roth money first",))
    text = replace(at_risk, plan_check=dropped).to_text()
    assert "Dropped by that check" in text and "Draw Roth money first. Step token: order:hh:roth@now" in text
    assert "Checked as a whole" not in replace(at_risk, plan_check=None).to_text()  # an older search has no check


def test_when_shortfalls_happen_is_counted_from_the_same_futures(at_risk):
    e = at_risk.evaluation
    assert e.status.status == "at_risk" and e.trials == SMALL.evaluation_trials
    t = e.timing
    assert t is not None
    assert t.trials == e.trials and t.trials_short == round(e.shortfall_share * e.trials) > 0
    assert 2026 <= t.first_year.low <= t.first_year.median <= t.first_year.high
    assert t.short_years >= t.trials_short and 0 <= t.years_while_working <= t.short_years
    assert "timing_trials" not in at_risk.to_dict()  # counted from the search's records: nothing simulated again
    assert "TrialRecord" not in repr(at_risk.to_dict()) and "shortfall_years" not in json.dumps(at_risk.to_dict())
    assert "When it happens:" in at_risk.to_text()


def test_evaluate_alone_matches_the_advice(at_risk):
    alone = evaluate(spec_of(AT_RISK_SEED), budget=SMALL, workers=WORKERS)
    assert alone.to_dict() == at_risk.evaluation.to_dict()
    assert len(evaluation_seeds(0, SMALL)) == SMALL.evaluation_trials


def test_a_household_not_on_track_gets_remedies_in_words(at_risk):
    r = at_risk.remedies
    assert r is not None and at_risk.headroom is None
    assert r.basis in ("sufficient", "none_sufficient")
    text = at_risk.to_text()
    assert "WHAT IT WOULD TAKE TO BE ON TRACK" in text
    chosen = r.chosen if r.chosen is not None else r.best
    assert chosen.description in text


def test_a_remedy_not_worth_it_says_so(at_risk):
    r = at_risk.remedies
    flagged = replace(at_risk, remedies=replace(r, basis="sufficient", chosen=r.chosen or r.best, not_worth_it=True))
    assert "Not worth it for this profile" in flagged.to_text()
    assert "Not worth it" not in replace(at_risk, remedies=replace(r, not_worth_it=False)).to_text()


def test_no_evidence_is_said_plainly_and_nothing_is_recommended(no_evidence):
    assert no_evidence.basis == "no_evidence" and no_evidence.search_basis == "equivalent"
    assert no_evidence.next_step is None and no_evidence.future_steps == ()
    text = no_evidence.to_text()
    assert "No step has evidence." in text and "does not recommend one" in text
    assert "Evidence: adding it raised" not in text


def test_a_step_shown_not_to_help_is_not_recommended():
    advice = advise(spec_of(ON_TRACK_SEED), steps=NOT_HELPING_STEPS, budget=SMALL, workers=WORKERS)
    assert advice.basis == "nothing_helps" and advice.next_step is None
    assert "every step tried was shown to do no better than the household as written" in advice.to_text()


def test_a_household_on_track_gets_headroom_in_words(no_evidence):
    assert no_evidence.evaluation.status.status == "on_track" and no_evidence.evaluation.timing is None
    h = no_evidence.headroom
    assert h is not None and no_evidence.remedies is None
    assert [ladder.lever for ladder in h.ladders] == ["spending"]
    assert h.not_evaluated == ("retirement:adult1",) or h.not_evaluated == ()
    text = no_evidence.to_text()
    assert "ROOM TO SPARE" in text and "The household could spend" in text


def round_trips(advice: Advice) -> None:
    data = advice.to_dict()
    text = json.dumps(data, sort_keys=True)
    back = Advice.from_dict(json.loads(text))
    assert back == advice.__class__.from_dict(data)
    assert back.to_dict() == data
    assert back.to_text() == advice.to_text()
    assert "wall_seconds" not in data and "wall_seconds" in advice.to_dict(timing=True)


# One test per fixture: a test needing all three would keep every test of this file in one parallel worker.
def test_advice_for_a_household_at_risk_is_json_safe_and_round_trips(at_risk):
    round_trips(at_risk)


def test_advice_without_evidence_is_json_safe_and_round_trips(no_evidence):
    round_trips(no_evidence)


def test_advice_with_nothing_usable_is_json_safe_and_round_trips(unverified):
    round_trips(unverified)


def test_advice_of_another_version_is_refused(at_risk):
    with pytest.raises(ValueError, match="run the adviser again"):
        Advice.from_dict({**at_risk.to_dict(), "version": 99})


def test_same_input_and_seed_give_the_same_advice_for_any_worker_count(no_evidence):
    again = advise(spec_of(ON_TRACK_SEED), steps=NO_EVIDENCE_STEPS, budget=SMALL, workers=2)
    assert again.workers == 2 and no_evidence.workers == WORKERS
    assert again.to_dict() == no_evidence.to_dict()
    assert again.to_text() == no_evidence.to_text()


# --------------------------------------------------------------------------------------------------
# The reactive rules
# --------------------------------------------------------------------------------------------------

GUARDRAIL_TITLE = "A SPENDING RULE INSTEAD OF AN ALWAYS-ON CHANGE"
PROSPERITY_TITLE = "SPENDING MORE WHEN SAVINGS ARE AMPLE"
RETIRE_TITLE = "WORKING LONGER ONLY IF SAVINGS ARE LOW AT RETIREMENT"
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def section(text: str, title: str) -> str:
    start = text.index(title)
    ends = [text.find(end, start) for end in ("THE LAST CHECK", "STEPS CONSIDERED")]
    return text[start : min(e for e in ends if e >= 0)]


def result_numbers(advice: Advice) -> set[str]:
    """Every way the report writes a number of the stage's result: each value as it is, in percent, rounded; the
    digits in its tokens; the futures short of each status; each gain in money; the number of candidates."""
    out: set[str] = set()
    reference = advice.reference_consumption

    def add(value: float) -> None:
        for x in (value, abs(value), value * 100, abs(value) * 100):
            out.update({f"{x:g}", f"{x:.0f}", f"{x:.1f}", f"{x:.2f}", f"{x:.3f}"})

    def walk(x) -> None:
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, (int, float)):
            add(float(x))
        elif isinstance(x, str):
            out.update(re.findall(r"\d+", x))
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, dict):
            if {"mean", "low", "high", "level", "trials", "paired"} <= set(x):
                out.add(f"{abs(x['mean'] * reference):,.0f}")
            if {"shortfall_share", "trials", "tolerance"} <= set(x):
                out.add(str(round(x["shortfall_share"] * x["trials"])))
            for v in x.values():
                walk(v)

    walk(advice.reactive.to_dict(timing=False))
    out.add(str(len(advice.reactive.candidates)))
    return out


def test_a_rule_is_described_in_words():
    assert rule_words("spend:hh:-10@if-fundlt15") == (
        "Spend 10% less in any year that starts with savings covering fewer than 15 years of living spending; "
        "spend normally otherwise"
    )
    assert rule_words("spend:hh:20@if-fundge20").startswith("Spend 20% more in any year that starts with savings ")
    assert "the stock market at least 30% below its peak (after inflation)" in rule_words("spend:hh:-5@if-bearge30")
    assert describe_step("spend:hh:-10@if-fundlt15") == rule_words("spend:hh:-10@if-fundlt15")


def test_a_household_not_on_track_gets_a_guardrail_with_numbers_from_the_result(at_risk):
    r = at_risk.reactive
    assert r is not None and r.kind == "guardrail" and r.measured
    m = r.chosen or r.best
    text = at_risk.to_text()
    assert (
        text.index("WHAT IT WOULD TAKE TO BE ON TRACK") < text.index(GUARDRAIL_TITLE) < text.index("STEPS CONSIDERED")
    )
    part = section(text, GUARDRAIL_TITLE)
    assert f"  - {rule_words(m.step)}." in part and f"Rule token: {m.step}" in part
    assert "How often it applies" in part and "always-on change" in part
    allowed = result_numbers(at_risk)
    for number in NUMBER.findall(part):
        assert number in allowed, number
    assert f" and {r.trials} for the spending rules" in text
    # No guardrail on the grid suffices: the closest is shown as such.
    closest = replace(at_risk, reactive=replace(r, chosen=None, best=m)).to_text()
    assert "No spending rule tried brings the household within its tolerance" in section(closest, GUARDRAIL_TITLE)


def test_a_retirement_delay_is_described_in_words():
    names, ages = {"alex": "Alex", "sam": "Sam"}, {"alex": 63.0, "sam": 64.0}
    assert retire_rule_words("retire:alex@if-fundlt15", names, ages) == (
        "Alex keeps working a year past the planned retirement (at 63) when that year starts with savings covering "
        "fewer than 15 years of living spending, and another year each January that still does, at most 3 years; "
        "otherwise Alex retires as planned"
    )
    both = retire_rule_words("retire:alex@if-fundlt10+retire:sam@if-fundlt10", names, ages)
    assert both.startswith(
        "Alex and Sam each keep working a year past their planned retirement (Alex at 63, Sam at 64)"
    )
    assert "at most 3 years each" in both
    assert rule_words("retire:alex@if-fundlt20").startswith("alex keeps working a year past the planned retirement")
    data = {"people": [{"id": "alex", "name": "Alex"}]}
    assert describe_step("retire:alex@if-fundlt20", data) == retire_rule_words("retire:alex@if-fundlt20", names)


def _with_delays(advice: Advice, **world) -> tuple[Advice, ReactiveResult]:
    """``advice`` with a stage result that has retirement delays (from the stub world of the stage's tests)."""
    stub = reactive_rules(
        COUPLE,
        _result("at_risk", retire=True),
        runner=WorkWorld(**world),
        budget=ReactiveBudget(confirm_most=3).with_retire_rules(),
    )
    return replace(advice, reactive=stub), stub


def test_a_retirement_delay_is_reported_with_numbers_from_the_result(at_risk):
    advice, r = _with_delays(at_risk, work=0.2)
    d = r.retirement
    m = d.chosen
    assert m is not None and m.fired and m.versus_remedy is not None and m.versus_guardrail is not None
    text = advice.to_text()
    assert text.index(GUARDRAIL_TITLE) < text.index(RETIRE_TITLE) < text.index("STEPS CONSIDERED")
    part = section(text, RETIRE_TITLE)
    assert f"  - {retire_rule_words(m.step, d.names, d.planned_ages, d.cap_years)}." in part
    assert f"Rule token: {m.step}" in part and "brings the household within its tolerance" in part
    assert f"delayed a retirement in {m.fired} of {m.trials} futures, by {m.years_fired_mean:g} year" in part
    assert (
        "always-on later retirement" in part
        and f"Against the spending rule above ({rule_words(r.chosen.step)})" in part
    )
    allowed = result_numbers(advice)
    for number in NUMBER.findall(part):
        assert number in allowed, number
    # The trials of both parts are counted in the report's last line.
    assert f" and {r.trials} for the reactive rules" in text
    # No delay suffices: the one that removes the most shortfalls is shown as the closest.
    closest = replace(advice, reactive=replace(r, retirement=replace(d, chosen=None))).to_text()
    assert "No retirement delay tried brings the household within its tolerance" in section(closest, RETIRE_TITLE)
    # A delay that never fired says so, and the section is left out without delays to try.
    never = replace(m, fired=0, years_mean=0.0, years_fired_mean=0.0, years_high=0)
    quiet = replace(advice, reactive=replace(r, retirement=replace(d, chosen=never, best=never))).to_text()
    assert f"it delayed no retirement in any of the {m.trials} futures" in section(quiet, RETIRE_TITLE)
    assert RETIRE_TITLE not in replace(advice, reactive=replace(r, retirement=None)).to_text()
    unfired = replace(d, stopped="never_fired", measured=(), chosen=None, best=None, remedy=None)
    part = section(replace(advice, reactive=replace(r, retirement=unfired)).to_text(), RETIRE_TITLE)
    assert f"None of the {len(d.candidates)} delays tried moved a retirement" in part


def test_advice_with_retirement_delays_round_trips(at_risk):
    advice, _ = _with_delays(at_risk)
    back = Advice.from_json(advice.to_json())
    assert (
        back.to_dict() == advice.to_dict()
        and back.reactive.retirement == advice.reactive.retirement
        and back.to_text() == advice.to_text()
    )
    # Advice saved before the stage tried retirement delays (a stage result of version 1) still loads.
    old = advice.to_dict()
    old["reactive"] = {k: v for k, v in old["reactive"].items() if k != "retirement"}
    old["reactive"]["version"] = 1
    loaded = Advice.from_dict(old)
    assert loaded.reactive.retirement is None and loaded.reactive.version == 1
    assert RETIRE_TITLE not in loaded.to_text() and GUARDRAIL_TITLE in loaded.to_text()


def test_a_household_on_track_gets_a_prosperity_rule_with_numbers_from_the_result(no_evidence):
    r = no_evidence.reactive
    assert r is not None and r.kind == "prosperity" and no_evidence.remedies is None
    text = no_evidence.to_text()
    assert text.index("ROOM TO SPARE") < text.index(PROSPERITY_TITLE) < text.index("STEPS CONSIDERED")
    assert GUARDRAIL_TITLE not in text
    part = section(text, PROSPERITY_TITLE)
    allowed = result_numbers(no_evidence)
    for number in NUMBER.findall(part):
        assert number in allowed, number
    if r.chosen is not None:
        assert r.chosen.adds_shortfall == 0 and r.chosen.status.within
        assert "cannot rule out a rare harm" in part
    none = replace(no_evidence, reactive=replace(r, chosen=None, best=None)).to_text()
    assert "No rule to spend more qualifies" in section(none, PROSPERITY_TITLE)


def test_without_the_stage_the_report_is_the_search_alone(unverified, monkeypatch):
    import life_model_gym.baselines.adviser.advise as adviser

    def refuse(*args, **kwargs):
        raise AssertionError("the stage ran")

    monkeypatch.setattr(adviser, "reactive_rules", refuse)
    plain = advise(spec_of(ON_TRACK_SEED), steps=UNUSABLE, budget=SMALL, workers=1, reactive=False)
    assert plain.reactive is None and unverified.reactive is not None
    # The rule the stage offered is all the last check had to measure here, so without the stage it has nothing.
    assert unverified.final.rows and {r.name for r in unverified.final.rows} == {"prosperity"}
    assert plain.final.rows == () and plain.final.simulated == 0
    assert plain.to_text() == replace(unverified, reactive=None, final=None).to_text()
    assert PROSPERITY_TITLE in unverified.to_text() and PROSPERITY_TITLE not in plain.to_text()
    assert "for the spending rules" not in plain.to_text()
    without = {k: v for k, v in unverified.to_dict().items() if k not in ("reactive", "final")}
    assert {k: v for k, v in plain.to_dict().items() if k not in ("reactive", "final")} == without


def test_the_command_skips_the_stage_with_no_reactive(tmp_path, monkeypatch, capsys, unverified):
    import life_model_gym.baselines.adviser.advise as adviser

    seen = {}

    def fake(path, profile, **kwargs):
        seen.update(kwargs)
        return unverified if kwargs["reactive"] else replace(unverified, reactive=None)

    monkeypatch.setattr(adviser, "advise", fake)
    spec = tmp_path / "household.json"
    spec.write_text(json.dumps(spec_of(ON_TRACK_SEED)))
    assert adviser.main([str(spec), "--no-reactive"]) == 0
    assert seen["reactive"] is False
    assert "for the spending rules" not in capsys.readouterr().out
    assert adviser.main([str(spec)]) == 0
    assert seen["reactive"] is True and seen["retire_rules"] is False
    assert f"+ {unverified.reactive.trials} for the spending rules" in capsys.readouterr().out
    assert adviser.main([str(spec), "--retire-rules"]) == 0
    assert seen["reactive"] is True and seen["retire_rules"] is True


def test_retirement_delays_are_tried_only_when_asked(monkeypatch, at_risk):
    import life_model_gym.baselines.adviser.advise as adviser

    budgets = []
    real = adviser.reactive_rules

    def spy(*args, **kwargs):
        budgets.append(kwargs["budget"])
        return real(*args, **kwargs)

    monkeypatch.setattr(adviser, "reactive_rules", spy)
    spec = spec_of(AT_RISK_SEED)
    plain = advise(spec, steps=AT_RISK_STEPS + UNUSABLE, budget=SMALL, workers=WORKERS)
    asked = advise(spec, steps=AT_RISK_STEPS + UNUSABLE, budget=SMALL, workers=WORKERS, retire_rules=True)
    assert budgets == [ReactiveBudget(), ReactiveBudget().with_retire_rules()]
    # Off by default: no delay is tried and the report has no section for them.
    assert plain.reactive.retirement is None and RETIRE_TITLE not in plain.to_text()
    assert plain.reactive.trials == at_risk.reactive.trials and plain.reactive.max_trials == at_risk.reactive.max_trials
    # Nobody in this retired couple works, so asking for delays changes no trial and no word of the report.
    assert asked.reactive.retirement is None and asked.to_text() == plain.to_text()
    assert asked.reactive.trials == plain.reactive.trials
    assert adviser._reactive_budget(True, "quick", retire_rules=True) == ReactiveBudget.quick().with_retire_rules()
    assert adviser._reactive_budget(False, "default", retire_rules=True) == ReactiveBudget.off()


# --------------------------------------------------------------------------------------------------
# Local only
# --------------------------------------------------------------------------------------------------


def test_the_adviser_runs_with_the_network_disabled(unverified):
    with network_disabled() as guard:
        advice = advise(spec_of(ON_TRACK_SEED), steps=UNUSABLE, budget=SMALL, workers=1)
    assert guard.attempts == []
    assert advice.to_dict() == unverified.to_dict()


def test_a_network_attempt_fails_the_run_even_when_swallowed():
    def steps():
        try:
            socket.create_connection(("example.invalid", 443), timeout=1)
        except OSError:
            pass  # swallowed: the adviser must still notice
        yield from ()

    with pytest.raises(NetworkDisabledError, match="network access"):
        advise(spec_of(ON_TRACK_SEED), steps=steps(), budget=SMALL, reactive=False)


#: Environment variable naming the directory where :func:`probe_worker_network` leaves its marks.
PROBE_DIR = "ADVISE_TEST_PROBE_DIR"


def probe_worker_network(initializer) -> None:
    """Pool initializer for the test: run the adviser's own initializer, then try to open a socket, and leave a
    mark (``refused-<pid>`` or ``opened-<pid>``) in the probe directory."""
    initializer()
    outcome = "opened"
    try:
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).close()
    except NetworkDisabledError:
        outcome = "refused"
    (Path(os.environ[PROBE_DIR]) / f"{outcome}-{os.getpid()}").write_text("")


def test_a_worker_process_cannot_open_a_socket(tmp_path, monkeypatch):
    import life_model_gym.baselines.adviser.advise as adviser

    own = adviser._worker_initializer()
    monkeypatch.setattr(adviser, "_worker_initializer", lambda: functools.partial(probe_worker_network, own))
    monkeypatch.setenv(PROBE_DIR, str(tmp_path))
    advise(spec_of(ON_TRACK_SEED), steps=UNUSABLE, budget=SMALL, workers=2)
    searched = set(os.listdir(tmp_path))
    evaluate(spec_of(ON_TRACK_SEED), budget=SMALL, workers=2)  # its own pool, guarded the same way
    marks = set(os.listdir(tmp_path))
    assert searched and marks - searched, marks
    assert all(m.startswith("refused-") for m in marks), marks
    assert str(os.getpid()) not in {m.split("-", 1)[1] for m in marks}  # the marks come from worker processes


# --------------------------------------------------------------------------------------------------
# Budgets
# --------------------------------------------------------------------------------------------------


def test_the_quick_budget_keeps_every_statistical_level():
    default, quick = budget_named("default"), budget_named("quick")
    assert default == SearchBudget.for_profiles(1)
    for name in (
        "alpha",
        "status_level",
        "evaluation_trials",
        "confirm_trials",
        "confirm_max",
        "max_steps",
        "max_attempts",
    ):
        assert getattr(quick, name) == getattr(default, name), name
    assert quick.confirm_level == default.confirm_level
    assert quick.screen_max < default.screen_max and quick.headroom == "spending"
    assert quick.max_trials < default.max_trials
    with pytest.raises(ValueError, match="unknown budget"):
        budget_named("fast")


# --------------------------------------------------------------------------------------------------
# Where a report may be written
# --------------------------------------------------------------------------------------------------


def git_repo(root: Path) -> Path:
    """A throwaway git work tree that ignores ``private/`` and tracks ``notes.txt``."""
    root.mkdir()
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)

    def run(*args: str) -> None:
        subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True)

    run("init", "-q")
    (root / ".gitignore").write_text("private/\n")
    (root / "notes.txt").write_text("tracked\n")
    run("add", ".gitignore", "notes.txt")
    return root


def test_out_is_refused_inside_a_repository_unless_ignored(tmp_path):
    repo = git_repo(tmp_path / "repo")
    for inside in ("report.txt", "sub/report.json", "notes.txt"):
        with pytest.raises(OutputPathError, match="not git-ignored"):
            check_output_path(repo / inside, repo_root=repo)
    (repo / "private").mkdir()
    assert check_output_path(repo / "private" / "report.txt", repo_root=repo) == repo / "private" / "report.txt"
    outside = tmp_path / "report.txt"
    assert check_output_path(outside, repo_root=repo) == outside
    with pytest.raises(OutputPathError, match="does not exist"):
        check_output_path(tmp_path / "elsewhere" / "report.txt", repo_root=repo)
    link = tmp_path / "link"
    link.symlink_to(repo, target_is_directory=True)
    with pytest.raises(OutputPathError):
        check_output_path(link / "report.txt", repo_root=repo)  # resolves into the repository
    with pytest.raises(OutputPathError, match="directory"):
        check_output_path(tmp_path, repo_root=repo)
    source = tmp_path / "household.json"
    source.write_text("{}")
    with pytest.raises(OutputPathError, match="household file itself"):
        check_output_path(source, source=source, repo_root=repo)


def test_out_is_refused_in_this_repository():
    with pytest.raises(OutputPathError, match="not git-ignored"):
        check_output_path(REPO / "tests" / "advice.json")
    with pytest.raises(OutputPathError, match="not git-ignored"):
        check_output_path(REPO / "README.md")  # tracked: never ignored


def test_the_command_refuses_out_in_the_repository_before_simulating(tmp_path, capsys):
    spec = tmp_path / "household.json"
    spec.write_text(json.dumps(spec_of(ON_TRACK_SEED)))
    target = REPO / "advice-should-not-exist.txt"
    assert main([str(spec), "--out", str(target)]) == 2
    assert not target.exists()
    assert "not git-ignored" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------------
# The command, end to end
# --------------------------------------------------------------------------------------------------

RUNNER = """\
import sys

import life_model_gym.baselines.adviser.advise as advise
from life_model_gym.oracle.search import SearchBudget

if __name__ == "__main__":
    small = SearchBudget(**{small!r})
    advise.budget_named = lambda name: small  # the command's budgets are too large for a fast test
    sys.exit(advise.main(sys.argv[1:]))
"""


def tree(root: Path) -> set[str]:
    return {
        str(p.relative_to(root))
        for p in root.rglob("*")
        if "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
    }


def test_the_command_writes_only_the_report(tmp_path):
    home, tmp, work = tmp_path / "in", tmp_path / "tmp", tmp_path / "work"
    for d in (home, tmp, work):
        d.mkdir()
    spec = home / "household.json"
    spec.write_text(json.dumps(spec_of(FEW_STEPS_SEED)))
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER.format(small=TINY.to_dict()))
    out = work / "advice.json"
    before = [tree(REPO / d) for d in ("src", "data")]
    env = dict(os.environ, TMPDIR=str(tmp), PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / "src")]))
    done = subprocess.run(
        [
            sys.executable,
            str(runner),
            str(spec),
            "--json",
            "--out",
            str(out),
            "--workers",
            "2",
            "--trial-seed",
            "5",
        ],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr
    assert "Wall time" in done.stdout and "trials simulated:" in done.stdout
    advice = Advice.from_json(out.read_text())
    assert advice.trial_seed == 5 and advice.considered.every_step
    assert advice.basis in BASES
    assert sorted(os.listdir(work)) == ["advice.json"]  # nothing else in the working directory
    assert os.listdir(tmp) == []  # no temporary file left behind
    assert sorted(os.listdir(home)) == ["household.json"]  # the household file untouched
    assert json.loads(spec.read_text()) == spec_of(FEW_STEPS_SEED)
    assert [tree(REPO / d) for d in ("src", "data")] == before  # nothing written in the checkout


@pytest.mark.slow
def test_the_command_prints_a_readable_report_with_the_quick_budget(tmp_path):
    spec = tmp_path / "household.json"
    spec.write_text(json.dumps(spec_of(ON_TRACK_SEED)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / "src")]))
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "life_model_gym.baselines.adviser",
            str(spec),
            "--budget",
            "quick",
            "--workers",
            "2",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
    )
    assert done.returncode == 0, done.stderr
    for heading in ("WHERE THE HOUSEHOLD STANDS", "NEXT STEP", "FUTURE STEPS", "STEPS CONSIDERED", "Wall time"):
        assert heading in done.stdout
    assert "budget 'quick'" in done.stdout
    assert os.listdir(tmp_path) == ["household.json"]


# --------------------------------------------------------------------------------------------------
# The last check and the limits
# --------------------------------------------------------------------------------------------------


def test_the_report_says_what_held_on_the_futures_kept_aside(at_risk):
    final = at_risk.final
    assert final.trials == SMALL.evaluation_trials and final.rows
    text = at_risk.to_text()
    part = text[text.index("THE LAST CHECK") : text.index("STEPS CONSIDERED")]
    for row in final.rows:
        assert f"{abs(row.gain.mean):.3f}" in part and f"{row.adds_shortfall} future" in part
    assert f"{final.simulated} for the last check" in text


def test_a_withdrawn_rule_is_not_offered_in_the_report(unverified):
    rule = unverified.reactive.chosen.step
    gone = replace(unverified, final=replace(unverified.final, withdrawn=("prosperity",)))
    part = gone.to_text()[gone.to_text().index(PROSPERITY_TITLE) :]
    assert "Withdrawn, it did not hold in the last check" in part and f"Rule token: {rule}" not in part


def test_limits_bind_the_whole_run_and_are_named(tmp_path, capsys):
    limits = HouseholdLimits(max_spending_cut_pct=5)
    advice = advise(spec_of(AT_RISK_SEED), steps=AT_RISK_STEPS, budget=TINY, workers=WORKERS, limits=limits)
    choices = [advice.remedies.chosen, *advice.remedies.alternatives, advice.remedies.best]
    assert all(c.value >= -5 for c in choices if c is not None and c.lever == "spending")
    assert set(advice.reactive.sizes) <= {-5}
    assert "living spending cut by at most 5%" in advice.to_text()
    assert Advice.from_dict(advice.to_dict()).limits == limits
    refused = advise(
        spec_of(AT_RISK_SEED), budget=TINY, workers=WORKERS, limits=HouseholdLimits(refuse=("sweep", "alloc"))
    )
    tried = {s.split(":")[0] for s in (step.step for step in refused.proven_steps)}
    assert not tried & {"sweep", "alloc"} and refused.considered.candidates > 0
    path = tmp_path / "h.json"
    path.write_text(json.dumps(spec_of(AT_RISK_SEED)))
    with pytest.raises(SystemExit):
        main([str(path), "--refuse", "nonsense"])
    assert "unknown families of change" in capsys.readouterr().err
