# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""What an intake mistake costs: the advice given on a rebuilt household, scored on the true one.

Counting how often the next step matches overstates the damage: two nearly tied steps can swap order at no cost, and a
step that is missing can be worth a great deal. So each household's advice is found four ways and every plan is played
on the *true* synthetic household, on futures no search used:

* ``true``: the household itself (the reference);
* ``form``: rebuilt from its own complete form, so what differs is what the form cannot hold;
* ``stated``: rebuilt from what the description says, every stated fact right, the questions answered and the listed
  defaults accepted, so what is added is what was not said;
* ``draft``: rebuilt from the model's draft after the review, so what is added is what was read wrongly.

A plan's **regret** is the gain of the reference plan less its own, in the profile's efficiency score. A plan that does
not apply to the true household (it names an account that is not there) is counted apart, with no regret. The reviewer
and the answers are oracles, so ``draft`` is a best case, not evidence of how people review.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = ["ARMS", "plan_regret", "rebuilt_specs", "regret_summary"]

ARMS = ("true", "form", "stated", "draft")


def rebuilt_specs(case: Any, extractor: Callable[[str], Any] | None) -> dict[str, dict[str, Any] | None]:
    """The spec of each arm for an evaluation case (None when none could be built; ``draft`` only with an
    ``extractor``)."""
    from life_model_gym.intake import review as rv
    from life_model_gym.intake.form import IntakeForm, form_to_dict, form_to_spec, spec_to_form
    from life_model_gym.intake.session import oracle_answerer, run_session

    from ..households.splits import draw_household

    spec = draw_household(case.split, case.household_seed).spec
    truth = spec_to_form(spec)
    out: dict[str, dict[str, Any] | None] = {"true": spec, "form": form_to_spec(truth).spec}

    def session(extract: Callable[[str], Any], confirmer: Any) -> dict[str, Any] | None:
        _, result, _, _ = run_session(
            case.text,
            extractor=extract,
            confirmer=confirmer,
            answerer=oracle_answerer(truth),
            read=lambda prompt: "",
            write=lambda line: None,
        )
        return result.spec

    expected = case.description.expected
    stated = form_to_dict(expected) if isinstance(expected, IntakeForm) else dict(expected)
    out["stated"] = session(lambda text: stated, rv.oracle_confirmer(expected))
    if extractor is not None:
        out["draft"] = session(extractor, rv.oracle_confirmer(expected))
    return out


def plan_regret(
    spec: Mapping[str, Any],
    plans: Mapping[str, str],
    profile: Any,
    seeds: Sequence[int],
    *,
    reference: Any = None,
) -> dict[str, dict[str, Any]]:
    """Each of ``plans`` (arm -> plan token, ``true`` among them) on the true household ``spec``: ``applies``, its mean
    ``gain`` over the household as written and its ``regret`` with the paired 95% interval, and the futures it makes
    short that the reference plan keeps clear. ``reference`` is the household's
    :class:`~life_model_gym.reward.objective.Reference` (default: measured on ``seeds``)."""
    from life_model_gym.actions.compile import compile_plan
    from life_model_gym.actions.steps import Plan
    from life_model_gym.reward.objective import efficiency_utility, reference_from_records
    from life_model_gym.reward.stats import paired_interval
    from life_model_gym.reward.trials import prepare_trial_spec, run_paired

    if "true" not in plans:
        raise ValueError("plans needs the reference plan, 'true'")
    runnable, refused = {}, {}
    for arm, token in plans.items():
        try:
            plan = Plan.parse(token)
            prepare_trial_spec(compile_plan(dict(spec), plan))
        except Exception as error:  # noqa: BLE001 - whatever the reason, it cannot be carried out on this household
            refused[arm] = f"{type(error).__name__}: {error}"
            continue
        runnable[arm] = plan.token()
    if "true" not in runnable:
        raise ValueError(f"the reference plan does not apply to its own household: {refused['true']}")
    written = Plan.EMPTY.token()
    records = run_paired(dict(spec), list(dict.fromkeys([written, *runnable.values()])), seeds)
    reference = reference or reference_from_records(records[written])
    score = {t: [efficiency_utility(r, profile, reference) for r in rs] for t, rs in records.items()}
    best = runnable["true"]
    out: dict[str, dict[str, Any]] = {}
    for arm in plans:
        token = runnable.get(arm)
        if token is None:
            out[arm] = {"applies": False, "why": refused[arm]}
            continue
        lost = paired_interval([a - b for a, b in zip(score[best], score[token])])
        out[arm] = {
            "applies": True,
            "gain": sum(a - b for a, b in zip(score[token], score[written])) / len(seeds),
            "regret": lost.mean,
            "low": lost.low,
            "high": lost.high,
            "adds_shortfall": sum(
                bool(a.shortfall_years) and not b.shortfall_years for a, b in zip(records[token], records[best])
            ),
        }
    return out


def regret_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per arm over households (each a row with ``arms``: arm -> ``status``, ``next_step`` and :func:`plan_regret`'s
    entry): how often the status and the next step match the reference, plans that do not apply, and the regret."""
    import statistics

    from ..eval.compare import summarize

    out = {}
    for arm in ARMS[1:]:
        got = [(i, r["arms"][arm], r["arms"]["true"]) for i, r in enumerate(rows) if r["arms"].get(arm) is not None]
        scored = [(i, a["regret"]) for i, a, _ in got if a.get("applies")]
        out[arm] = {
            "households": len(got),
            "same_status": sum(a["status"] == t["status"] for _, a, t in got),
            "same_next_step": sum(a["next_step"] == t["next_step"] for _, a, t in got),
            "does_not_apply": len(got) - len(scored),
            "regret": summarize(scored),
            "median_regret": statistics.median(v for _, v in scored) if scored else None,
            "worst_regret": max((v for _, v in scored), default=None),
            "clearly_worse": sum(a["low"] > 0 for _, a, _ in got if a.get("applies")),
            "other_step_no_cost": sum(
                a["next_step"] != t["next_step"] and a.get("applies", False) and a["low"] <= 0 for _, a, t in got
            ),
        }
    return out
