# The tuned rule: what a policy has to beat

The code is in `src/life_model_gym/eval/` (`compare.py`, `rule_gain.py`) and `baselines/adviser/tradeoffs.py`.

The rule here was tuned, and every number measured, when the environment's spending levels were as written, -20, -10, +10 and
+20%. They now go from -25 to +100%, as a plan's do.

## The tuned rule against the adviser

How much does the best tuned rule gain over the adviser, and where? `balanced` profile, yearly decisions. Every number is a
paired difference in utility units (about one year of reference consumption), a lifetime minus the household as written on
the same future, with a household-bootstrap 95% interval. `test` and `heldout_economy` were scored once, after every choice
was made; tuning used the `train` split and selection the `validation` split only.

**Scoring** (`compare.py`). `play_household(task)` plays rules on one household's episodes exactly as `policy_eval` does and
keeps every episode's paired value and how often each slot was used. A task may also carry *variants* (a rule played on
another spec of the household, such as a compiled plan) and *plans* (plan tokens run by `trials.run_paired`); both are valued
against the household's own reference and its as-written record on the same trial seed. `advise_and_play(task)` takes a
dataset record of the household or runs the search with the `dataset` budget, runs `reactive_rules`, and scores the plan,
the plan with its offered rule and the plan with a tuned rule on top, on futures that skip every seed the adviser used
(`adviser_seeds`). `paired(results, policies, minus)` averages several rules episode by episode and subtracts another set;
`summarize` gives the interval with the counts.

**The adviser** (`test`: every `balanced` record of the dataset, 71 households, stored plans reused; `heldout_economy`:
the 39 `balanced` records and the next 21 households of the dataset's stream, searched now; 8 futures each).
`wide_s1` was chosen on validation (150 x 4) among three seeds of the wide rule and five of the threshold rule before any
of these splits was scored.

| Comparison | `test` (n=568, h=71) | `heldout_economy` (n=480, h=60) |
|---|---|---|
| plan - as written | +1.56 [+0.80, +2.47] | +3.45 [+2.49, +4.58] |
| adviser - as written | +3.45 [+2.65, +4.40] | +3.49 [+2.55, +4.63] |
| tuned rule - adviser | +2.01 [+0.42, +3.99] | +4.74 [+2.92, +6.57] |
| plan + tuned rule - adviser | +3.05 [+1.36, +5.06] | +7.46 [+5.74, +9.20] |
| plan + tuned rule - adviser, on track as written | +0.27 [+0.05, +0.53] (h=38) | +0.52 [-0.42, +1.57] (h=6) |
| plan + tuned rule - adviser, at risk | +2.58 [+1.43, +3.69] (h=27) | +3.42 [+1.98, +5.29] (h=12) |
| plan + tuned rule - adviser, failing | +22.77 [+9.42, +35.39] (h=6) | +9.60 [+7.55, +11.87] (h=42) |

The gain over the adviser is in what the adviser leaves alone by design: its search proves efficiency steps and treats
living spending and working years as preferences, which the tuned rule changes every year. The household as written
through `run_paired` scored exactly 0 against the environment's in every episode of all 131 households, and the plan
through the environment equalled the plan through `run_paired` exactly.

## Where the tuned rule's gain comes from, and trade-off remedies

The tuned wide rule `wide_s1` ([above](#the-tuned-rule-against-the-adviser)) gains +4.84 on `test` and +8.02 on
`heldout_economy` over the household as written, and +3.05 / +7.46 over the adviser. Three questions before anything
is built on it: which of its slots carry the gain and through which terms of the objective; whether it holds under
the profiles it was not tuned for; and whether the adviser can capture it per household with confirmation.
Nothing below was tuned or selected on the splits it is scored on.

**Tools.** `src/life_model_gym/eval/rule_gain.py`: `SlotSubset(policy, levers)` plays a policy with every slot outside `levers` kept
as written (descriptor `subset:spend+retire:<policy>`); `play_terms(task)` plays descriptors on one household's
episodes exactly as `compare.play_household` does and keeps, per episode and profile, each utility term against the
household as written, the years of work added (`work_years`) and the change in lifetime living spending;
`term_rows` pairs them for `compare.summarize`. A rule that reads only the rule executor's measures (both kinds here) acts the same under every profile, so one episode is scored under all four.

**Where the gain comes from** (`wide_s1`, `balanced`; 150 households x 4 futures; n=600, h=150 per split; by status as written on 64 further futures):

| Slots kept | `test` | minus full rule | `heldout_economy` | minus full rule |
|---|---|---|---|---|
| spending only | +3.24 [+2.13, +4.80] | -1.60 [-2.42, -0.93] | +2.34 [+1.58, +3.27] | -5.68 [-6.69, -4.70] |
| stock share only | +0.12 [-0.04, +0.32] | -4.72 [-6.49, -3.53] | +0.58 [+0.27, +0.90] | -7.45 [-8.85, -6.21] |
| retirement delay only | +1.33 [+0.72, +2.08] | -3.51 [-5.14, -2.41] | +4.93 [+3.96, +5.96] | -3.09 [-4.22, -2.15] |
| claiming only | +0.01 [-0.00, +0.03] | -4.83 [-6.57, -3.63] | +0.04 [+0.01, +0.08] | -7.99 [-9.45, -6.65] |
| spending + retirement | +4.66 [+3.48, +6.40] | -0.18 [-0.37, -0.04] | +7.58 [+6.33, +9.03] | -0.44 [-0.74, -0.17] |
| everything | +4.84 [+3.64, +6.57] | 0 | +8.02 [+6.68, +9.48] | 0 |

| Slots, households (`test` h / `heldout_economy` h) | `test`: consumption, shortfall, bequest, leisure = total; extra work | `heldout_economy` |
|---|---|---|
| spending, on track (95 / 21) | +3.26, -0.06, -0.12, 0 = +3.08; 0 | +2.26, -0.00, -0.08, 0 = +2.17; 0 |
| spending, at risk (46 / 43) | +1.96, -0.56, -0.19, 0 = +1.21 [-0.44, +2.99] | +0.60, +0.71, +0.01, 0 = +1.32 |
| spending, failing (9 / 86) | -1.77, +17.14, -0.04, 0 = +15.33 | -2.41, +5.24, +0.07, 0 = +2.90 |
| retirement, on track | +0.14, 0, +0.09, -0.13 = +0.11; 1.31 y | +0.20, 0, +0.09, -0.22 = +0.08; 2.21 y |
| retirement, at risk | +0.22, +2.74, +0.20, -0.19 = +2.97; 1.86 y | +0.25, +1.45, +0.15, -0.22 = +1.64; 2.19 y |
| retirement, failing | +0.29, +5.73, +0.13, -0.28 = +5.87; 2.79 y | +0.34, +7.56, +0.17, -0.31 = +7.76; 3.10 y |
| everything, all | +2.97, +1.98, +0.06, -0.16 = +4.84; 1.58 y | -0.03, +8.14, +0.19, -0.27 = +8.02; 2.71 y |

Spending and the retirement date carry 96% (`test`) and 95% (`heldout_economy`) of the gain; stock share and
claiming add little. The two levers win in different ways:

- *The retirement delay* (delay a due retirement while savings cover fewer than 47 years of written spending: in
  effect three more years of work for every worker) wins through the shortfall term where there are shortfalls,
  and costs about 0.1 per extra year in leisure (what `balanced` puts on a retired year). Where the household is on
  track it is worth +0.1. It never added a shortfall in 1,200 episodes and its worst episode is -0.18.
- *The spending bands* (-20% below 8.2 years of funding, +20% at or above) win, in households with savings, by
  spending 2-3 years of reference consumption more over a lifetime, which `balanced` values far above the estate it
  costs (-0.1 to -0.2); and in failing households by cutting, which shrinks the shortfall term more than it costs in
  consumption. They carry the whole left tail: the full rule is worse than as written in 7.5% (`test`) and 13.2%
  (`heldout_economy`) of episodes, worse by more than 1 in 20 and 53, worst -27.6 and -8.4; on `test` it makes a
  future run short that did not in 3 futures (spending alone: 11), against 15 it fixes (shortfall years 24 added,
  383 removed; `heldout_economy`: 0 futures, 12 added, 1,478 removed).

**Other profiles** (`test`, the same 600 episodes scored under each profile; not retuned):

| Profile | `wide_s1` - as written | on track | at risk | failing | threshold rule - as written | `wide_s1` - threshold rule | households below 0 (wide / threshold) | worst episode |
|---|---|---|---|---|---|---|---|---|
| `balanced` | +4.84 [+3.64, +6.57] | +3.30 (h=95) | +4.21 (h=46) | +24.28 (h=9) | +2.96 [+2.36, +3.68] | +1.88 [+0.98, +3.16] | 9 / 17 | -27.6 |
| `security_first` | +8.03 [+4.69, +12.87] | +3.25 (h=76) | +5.00 (h=61) | +50.22 (h=13) | +3.80 [+2.24, +5.73] | +4.23 [+1.88, +7.74] | 10 / 17 | -71.3 |
| `spend_more` | +3.46 [+2.69, +4.58] | +2.53 (h=106) | +3.42 (h=37) | +17.68 (h=7) | +2.26 [+1.87, +2.72] | +1.20 [+0.63, +2.04] | 8 / 17 | -17.0 |
| `legacy` | +4.48 [+2.46, +6.70] | +2.05 [-0.16, +3.97] (h=95) | +5.73 (h=46) | +23.82 (h=9) | +5.05 [+3.66, +6.63] | -0.57 [-2.64, +1.56] | 35 / 25 | -122.6 |

The mean gain holds under every profile, but where the profile values the estate (`legacy`) the spending bands are
worth +0.83 [-0.42, +2.50], the gain on households on track spans zero, the rule is no better than the tuned threshold
rule, and 35 of 150 households lose on average. The worst episodes (-122.6, -103.8, -103.2) are the stock-share
rule, not the spending: it lowers the equity share as funding grows, and in households whose savings cover far more
than their spending that costs `legacy`'s estate term 110 to 128 (the stock share alone: -118.5 in the worst). The retirement delay holds under every profile; it shrinks to +0.67 under `spend_more`, which values a
retired year at 0.2.

**Can the adviser capture it per household?** Not as it was, for three reasons found on the households of the adviser
comparison above that are not on track with their plan (`test` 31, `heldout_economy` 53): the candidate was missing (a household not on track is offered only
spending cuts, never the +20% raise in years with savings; the retirement delays are off by default and their
conditions, 10 to 20 years of funding, fire too rarely: 7 of 19 never fired on the screening seeds); the stage that
would offer them ran out of its budget (the guardrail stage stopped for budget in 22 of 31 and 52 of 53 households
and offered a guardrail in 7 and 3); and, above all, its confirmation asks another question. A guardrail or delay is
offered only when it brings the household *within its tolerance*. The pooled rule's gain is a utility gain, not a
change of status. Run again on the 19 `test` households with a retirement ahead, the 10/15/20-year delays had gains
over the plan of up to +9.9 on the evaluation futures, with the interval above zero and no shortfall added in 10 of
the 12 measured, yet only 1 brought its household within tolerance. That, with delays measured against the
always-on later retirement, is why the earlier measurement confirmed a delay for 1 of 29 households while the rule
gains this much. The gain is not carried by a few households on `heldout_economy` (median household +5.62, 54 of 60
positive, the top 5 carry 26%); on `test` it is more concentrated (median +0.54, top 5 carry 64%), and per-household
confirmation captures those too.

**Trade-off remedies** (`reactive_rules(..., tradeoffs=True)`, `advise(..., tradeoffs=True)`, `--tradeoffs`; off by
default, see "Trade-off remedies" in `src/life_model_gym/baselines/adviser/reactive.py`). For a household not on track with its plan the stage
also tries the tuned rule's parts, as tuned: `delay` (a due retirement moved a year while savings cover fewer than 47
years of written spending, at most 3 times per adult), `bands` (-20% below 8.2 years, +20% from 20 years; +20% in every
other year when the measurements below were made, see "The raise") and `both`. Under `legacy` only `delay` is tried
(`PROFILE_TRADEOFFS`): there the bands alone were worth +0.83 [-0.42, +2.50] and the delay alone +3.37 [+2.53, +4.37].
They are screened on the screening seeds (eligible: a positive mean gain and no shortfall added) and confirmed on the
64 evaluation futures by the profile's full utility: the two-sided `1 - alpha / m` interval above zero (m the
remedies that apply) and no future made short that was not. When the stage offers a spending guardrail, each remedy is
also tried together with it (`<kind>+guardrail`: the guardrail's cut while its condition holds, the remedy
otherwise), and every remedy, alone or with the guardrail, must also pass the same screening and confirmation tests
against the adviser's own offer, the plan with the guardrail, on the same futures (m then counts up to 6, and the
allowance doubles); so a remedy never replaces an offered guardrail without being measured against it. The delay runs
in the trials' rule executor (the plan's rules with the delay's funding threshold), which gives exactly the
environment's records (checked on 5 household-and-guardrail cases x 4 futures and in the tests); `bands` and `both`
with a guardrail need its cut on the environment's spending grid (-10 or -20%), so with a -15 or -25% guardrail only
`delay+guardrail` is tried with it. Each confirmed remedy is reported as a
trade-off the person chooses, with the years of work it asks, the years it cuts and raises spending, the change of
lifetime spending, its status and each utility term; it is never a step of the plan. Their trials have their own
allowance (25% of the search's), after the other rules. With the flag on, the result carries
`reactive.tradeoffs` (`stopped: not_applicable` for a household on track).

Measured on the households of the adviser comparison above (stored searches reused, the 19 searched ones searched again with identical
plans; the same 8 scoring futures, none of them a seed the adviser used); the household takes the first remedy
offered (by screening gain), else the adviser's output:

| Comparison | `test` (n=568, h=71) | `heldout_economy` (n=480, h=60) |
|---|---|---|
| adviser - as written | +3.45 [+2.65, +4.40] | +3.49 [+2.55, +4.63] |
| adviser + trade-offs - as written | +6.07 [+4.03, +8.49] | +10.80 [+8.77, +12.86] |
| adviser + trade-offs - adviser | +2.61 [+0.92, +4.64] | +7.31 [+5.57, +9.13] |
| plan + `wide_s1` - adviser | +3.05 [+1.36, +5.06] | +7.46 [+5.74, +9.20] |
| plan + `wide_s1` - (adviser + trade-offs) | +0.44 [+0.03, +0.84] | +0.15 [-0.38, +0.66] |
| share of the gap recovered (household bootstrap) | 85.6% [62.7%, 98.1%] | 98.0% [90.8%, 105.8%] |
| at risk as written: + trade-offs - adviser | +1.66 [+0.72, +2.69] (h=27) | +2.55 [+1.02, +4.53] (h=12) |
| failing as written: + trade-offs - adviser | +23.41 [+10.14, +35.78] (h=6) | +9.71 [+7.65, +11.83] (h=42) |
| households not on track offered a remedy | 20 of 31 (both 12, delay 5, bands 3) | 44 of 53 (both 26, delay 12, bands 6) |
| first remedy offered, on the evaluation futures: extra work per future; lifetime living spending; leisure term | 2.70 years; +4.1%; -0.27 | 3.21 years; -0.4%; -0.32 |
| scoring futures short with the remedy and not with the adviser / the reverse | 3 / 15 (of 160) | 0 / 37 (of 352) |
| episodes worse than the adviser (by more than 1; worst) | 7 of 568 (2; -55.1) | 25 of 480 (16; -6.15) |
| null: sign-flipped evaluation differences passing confirmation (nominal) | 0.81% of 9,800 (1.11%) | 1.03% of 20,800 (0.98%) |

The table above is from the stage before remedies were measured against an offered guardrail. The remaining gap is
in households on track (+0.27 and +0.52, where no remedy is tried) and in households at risk. A candidate that did
nothing on screening (gain exactly 0) is never eligible. Two harms showed on the scoring futures: in one `test`
household `both` made a future run short that the household as written did not (the +20% raise; none of its 64
evaluation futures showed it), and the -55.1 was a household where `delay` replaced the spending guardrail the
adviser offered (spend 25% less while savings cover fewer than 20 years) and that future needed the guardrail's cuts.

**Measured against an offered guardrail.** Rerun on the 10 households where the stage offers a guardrail (7 `test`,
3 `heldout_economy`; same searches and scoring futures; the adviser's own rows recomputed here equal the stored
ones). In the -55.1 household the stage now offers `delay+guardrail` instead of `delay` (+9.99 over the plan,
+1.36 [+0.56, +2.15] over the plan with the guardrail; on track on its 64 evaluation futures), and that household's
8 scoring futures go from -4.17 (worst -55.1) to +1.84 (worst 0) against the adviser. In 4 others a remedy offered
before is no longer offered: it beat the plan but made futures run short that the guardrail kept clear (for
example `both` at +5.50 over the plan and +5.20 over the offer, but short in 1 future the offer was not). With those
households replaced:

| Trade-offs - adviser | before | measured against the guardrail |
|---|---|---|
| `test` (n=568, h=71) | +2.61 [+0.92, +4.64]; recovered 85.6% | +2.63 [+0.94, +4.65]; recovered 86.1% [62.9%, 101.7%] |
| `test`, episodes worse than the adviser (by more than 1; worst) | 7 (2; -55.10) | 5 (0; -0.36) |
| `test`, futures short with the remedy and not with the adviser / the reverse | 3 / 15 | 1 / 16 |
| `heldout_economy` (n=480, h=60) | +7.31 [+5.57, +9.13]; recovered 98.0% | +7.03 [+5.28, +8.83]; recovered 94.2% [84.9%, 103.5%] |
| `heldout_economy`, at risk (h=12) | +2.55 [+1.02, +4.53] | +1.16 [+0.38, +1.96] |
| `heldout_economy`, episodes worse than the adviser (by more than 1; worst) | 25 (16; -6.15) | 25 (16; -6.15) |

The sign-flip null on the guardrail households (differences against the plan and against the offer) passed 0.72%
of 3,200 tests (nominal 0.91%). The price of the stricter test is the at-risk gain on `heldout_economy` (+2.55 to
+1.16), where offered remedies are now held back for adding a shortfall against the guardrail.

**The raise.** "No raise unless the delay is also taken" would not have removed the added shortfall (the remedy was
`both`). A raise only from a higher funding level would: on the 47 households whose first offer raises spending
(`test` 15, `heldout_economy` 32), the same remedies with their +20% only from 15 or from 20 years of funding (the
prosperity rule's existing levels, not tuned) on the same scoring futures make no future run short that the
household as written did not (as offered: 1), and their gain is no lower: minus the remedy as offered, from 15 years
+0.91 [-0.30, +2.58] (`test`, n=120, h=15) and +0.46 [+0.12, +0.81] (`heldout_economy`, n=256, h=32), from 20 years
+0.67 [-0.69, +2.44] and +0.49 [-0.01, +0.95]. These variants were not confirmed per household and were looked at on
the test splits, so nothing was changed on that evidence.

It has since been chosen on `validation` (2026-12-22, engine 7), by a rule fixed before the run: of 8.2 (as tuned), 15
and 20 years, the level at which the fewest futures run short that the plan keeps clear. On the 107 `validation`
households not on track with their stored plan, 16 futures each that no search used:

| Raise from | `bands`: futures made short / kept clear | `balanced` | `security_first` | `spend_more` | `both`: made short / kept clear | `balanced` | `security_first` | `spend_more` |
|---|---|---|---|---|---|---|---|---|
| 8.2 years (as tuned) | 49 / 88 | +2.93 | +5.60 | +2.09 | 12 / 153 | +6.18 | +13.38 | +3.96 |
| 15 years | 31 / 104 | +3.40 | +7.56 | +2.20 | 4 / 174 | +6.34 | +14.54 | +3.88 |
| 20 years | 12 / 109 | +3.57 | +8.52 | +2.21 | 2 / 181 | +6.29 | +14.97 | +3.75 |

The raise as tuned was the source of almost all the harm, and not raising it early costs next to nothing. The level is
now 20 (`tradeoffs.RAISE_FROM_YEARS`). It is the highest of the three tried; a higher one was not looked at.

**`workers > 1`.** `reactive_rules(..., tradeoffs=True)` with `workers=2` (the remedies' seeds split over the pool,
`run_tradeoff`'s executor path) gave the same `to_dict(timing=False)` SHA-256 as `workers=1` on three `test`
households (one with a guardrail offered and `delay+guardrail` confirmed), in about half the wall time.

**The benchmark** (`benchmark.py`, 2026-12-22, engine 7). The measurements above used households that had shaped the
rule, scored only the first offer and ran `balanced`. `python -m life_model_gym.eval.benchmark` answers the question a default needs:
the adviser as shipped at its full budget, all four profiles, every offer scored on 64 futures nothing used, against
the strongest thing the adviser already offers. Its households and futures come from roots used for nothing else, and
its verdict is a function in the code, written before the first run. A pilot of 24 households (18.2 CPU-hours; the 7 on
track as written under every profile get no trade-off and are not searched):

| Profile | `test` (16 h): offers, gain, futures made short / kept clear | `heldout_economy` (8 h) | More work a future | Verdict |
|---|---|---|---|---|
| `balanced` | 13 to 7 h: +12.59 [+2.47, +33.84], median h +3.90, 1 / 88 of 832 | 13 to 6 h: +7.13 [+3.17, +11.68], 0 / 78 of 832 | 1.7, 2.3 years | opt in |
| `security_first` | 17 to 9 h: +24.24 [+3.29, +59.31], median +5.08, 0 / 92 of 1,088 | 13 to 6 h: +20.85 [+10.22, +32.03], 0 / 93 of 832 | 1.7, 2.5 | opt in |
| `spend_more` | 8 to 5 h: +12.12 [+2.16, +28.13], median +2.86, 1 / 87 of 512 | 13 to 6 h: +4.09 [+1.72, +6.85], 0 / 73 of 832 | 1.8, 2.3 | opt in |
| `legacy` (`delay` only) | 5 to 5 h: +18.50 [+4.56, +44.28], median +7.22, 0 / 40 of 320 | 6 to 6 h: +7.55 [+2.84, +13.84], 0 / 33 of 384 | 2.4, 2.8 | opt in |

Every household that got an offer gained from its offers on average, under every profile and on both splits. The large
means are a few households in deep trouble; the medians are the better guide to a typical one. The last check withdrew
3 offers, one of which did make a scoring future short and two of which would have been fine. If a retired year were
worth as much as 0.5 years of spending (`balanced` has 0.1), at most 2 of 17 offers in a cell would stop being worth it.

**So the flag stays off, for one reason: too few households.** Five to nine with an offer cannot bound how many would be
given a harmful one (one `test` household was, one future in 64, and the true share could be half); the verdict asks for
at least 30 clean ones per profile, or 46 with one harmful. At the pilot's rate that is 80 to 150 `test` households, 50
to 100 CPU-hours. The command resumes from the pilot's file.

**Commands** (the code is `src/life_model_gym/eval/rule_gain.py`,
`src/life_model_gym/baselines/adviser/tradeoffs.py` and the `tradeoffs` option of `src/life_model_gym/baselines/adviser/reactive.py` and `src/life_model_gym/baselines/adviser/advise.py`):

```bash
python -m life_model_gym.baselines.adviser h.yaml --tradeoffs                    # the adviser with the trade-off remedies
python -m life_model_gym.eval.benchmark run --split test --households 100 --workers 8 --out reports/tmp/bench.jsonl
python -m life_model_gym.eval.benchmark report reports/tmp/bench.jsonl
```

```python
from life_model_gym.eval.rule_gain import play_terms, term_rows
from life_model_gym.eval.compare import summarize

wide = "checkpoints/wide/wide_s1.json"
row = play_terms(
    {
        "split": "test",
        "household_seed": seed,
        "episodes": [(trial_seed, "balanced")],
        "policies": [f"subset:spend+retire:{wide}", wide],
        "profiles": ["balanced", "legacy"],
        "reference_trials": 16,
    }
)
summarize(term_rows([row], wide, profile="legacy", term="bequest"))
```
