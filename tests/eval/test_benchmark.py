# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The benchmark: its households are nobody's, its rules are fixed in code, and its verdict needs what it says."""

import numpy as np
import pytest

from life_model_gym.baselines.adviser.final_check import ADDED_SHORTFALL_LIMIT
from life_model_gym.eval import benchmark as bm
from life_model_gym.eval.benchmark import MIN_HOUSEHOLDS, fresh_households, leisure_reversals, report, summary, verdict
from tests.baselines.test_advise import TINY

FUTURES = 64


def _offer(gain, *, adds=0, leisure=-0.1, withdrawn=False, name="both"):
    values = list(np.full(FUTURES, float(gain)) + np.tile([0.2, -0.2], FUTURES // 2))
    zeros = [0] * FUTURES
    return {
        "name": name, "family": "tradeoff", "versus": "plan", "withdrawn": withdrawn, "gain": values,
        "leisure": [leisure] * FUTURES, "adds": [1] * adds + zeros[adds:], "removes": [1] * 3 + zeros[3:],
        "work": [1.0] * FUTURES, "cut": zeros, "raised": zeros,
    }  # fmt: skip


def _results(households, profile="balanced", split="test"):
    """One result per entry: its offers for ``profile`` (None: not searched)."""
    return [
        {
            "split": split,
            "household_seed": i,
            "searched": offers is not None,
            "cpu_seconds": 1.0,
            "profiles": {} if offers is None else {profile: {"status": "at_risk", "offers": offers}},
        }
        for i, offers in enumerate(households)
    ]


def _verdict(households, profile="balanced"):
    return verdict(summary(_results(households, profile), profile))


def test_the_households_were_never_drawn_before(monkeypatch):
    for split in bm.PROTOCOL["splits"]:
        assert len(set(fresh_households(split, 40))) == 40
    monkeypatch.setattr(bm, "HOUSEHOLD_ROOT", bm.SPENT_ROOTS[-1])
    with pytest.raises(ValueError, match="already drawn"):
        fresh_households("test", 5)
    with pytest.raises(ValueError):
        fresh_households("train", 5)


def test_enough_clean_households_with_a_gain_make_a_default():
    assert _verdict([[_offer(1.0)]] * MIN_HOUSEHOLDS) == ("default", [])


@pytest.mark.parametrize(
    ("households", "reason"),
    [
        ([[_offer(1.0)]] * (MIN_HOUSEHOLDS - 1), "a default needs"),
        ([[_offer(1.0)]] * 20 + [[_offer(-1.0)]] * 20, "not shown"),
        ([[_offer(1.0, adds=1)]] * 40, "over that limit"),
        ([[_offer(1.0)]] * 38 + [[_offer(-3.0)]] * 2, "worst twentieth"),
        # The first offer of each is good and the second is not: scoring only the first would miss it.
        ([[_offer(1.0), _offer(0.5, adds=4, name="bands")]] * 40, "of futures short"),
    ],
)
def test_what_keeps_an_option_opt_in(households, reason):
    word, reasons = _verdict(households)
    assert word == "opt_in" and any(reason in r for r in reasons), reasons


def test_a_loss_turns_it_off_and_no_offers_prove_nothing():
    assert _verdict([[_offer(-1.0)]] * 10)[0] == "off"
    assert _verdict([[], None])[0] == "opt_in"


def test_withdrawn_offers_and_unsearched_households_are_counted_apart():
    s = summary(_results([[_offer(1.0), _offer(-5.0, withdrawn=True, name="bands")], None, []]), "balanced")
    assert s["households"] == 3 and s["searched"] == 2
    assert s["every_offer"]["offers"] == 1 and s["every_offer"]["mean"] == pytest.approx(1.0)
    assert s["withdrawn"]["offers"] == 1 and s["withdrawn"]["mean"] == pytest.approx(-5.0)
    assert s["all_households"]["households"] == 3 and s["all_households"]["mean"] < 1.0


def test_the_interval_resamples_households_not_futures():
    s = summary(_results([[_offer(4.0)], [_offer(0.0)], [_offer(0.0)]]), "balanced")
    assert s["every_offer"]["low"] < 0.1 and s["every_offer"]["high"] > 3.5


def test_the_leisure_value_is_varied_without_simulating():
    results = _results([[_offer(0.15, leisure=-0.1)], [_offer(2.0, leisure=-0.1)]])
    assert leisure_reversals(results, "balanced", 0.1)["reversed"] == 0
    # At 0.3 a retired year costs three times as much: 0.15 - 2 x 0.1 < 0.
    turned = leisure_reversals(results, "balanced", 0.3)
    assert turned["reversed"] == 1 and turned["mean"] == pytest.approx((0.15 + 2.0) / 2 - 0.2)


def test_the_report_names_each_verdict_and_its_reasons():
    text = report(_results([[_offer(1.0)]] * 5) + _results([None, []], split="heldout_economy"))
    assert "## test: 5 households, 5 searched" in text and "## heldout_economy" in text
    assert "`balanced`: opt_in: 5 households had an offer; a default needs" in text
    assert "no household had an offer" in text


@pytest.mark.slow
def test_one_household_end_to_end(monkeypatch):
    import life_model_gym.baselines.adviser.final_check as fc

    seen = {}
    real = fc.run_offers

    def spy(data, offers, seeds, **kwargs):
        seen.setdefault("seeds", []).append(tuple(seeds))
        return real(data, offers, seeds, **kwargs)

    monkeypatch.setattr(fc, "run_offers", spy)
    seed = next(s for s in fresh_households("heldout_economy", 6))
    task = {"split": "heldout_economy", "household_seed": seed, "budget": TINY, "profiles": ("balanced",),
            "final_trials": 8, "futures": 6}  # fmt: skip
    r = bm.run_household(task)
    assert r["searched"] and set(r["profiles"]) == {"balanced"}
    assert all(len(offer["gain"]) == 6 for offer in r["profiles"]["balanced"]["offers"])
    scoring, final = ([set(s) for s in seen["seeds"] if len(s) == n] for n in (6, 8))
    assert all(not a & b for a in scoring for b in final)
    assert set(ADDED_SHORTFALL_LIMIT) == set(bm.PROTOCOL["profiles"])
