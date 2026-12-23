# The adviser baseline

`src/life_model_gym/baselines/adviser/advise.py` is the user-facing entry point: it takes any household spec, runs entirely on this machine,
and answers where the household stands, what the next step is and what the future steps are. Its result types are
in `advise_result.py` and its wording (each step token in words, and the report) in `advise_text.py`.

```bash
python -m life_model_gym.baselines.adviser path/to/household.yaml                       # a readable report on stdout
python -m life_model_gym.baselines.adviser h.yaml --profile security_first --workers 4  # another profile, 4 processes
python -m life_model_gym.baselines.adviser h.yaml --budget quick                        # a cheaper search (below)
python -m life_model_gym.baselines.adviser h.yaml --json --out my-models/advice.json    # the full Advice as JSON, to a file
python -m life_model_gym.baselines.adviser h.yaml --tradeoffs --latest-retirement-age 67 --max-spending-cut 10   # with limits (below)
```

**What it costs.** The advice needs a few thousand simulated lifetimes, and a core simulates one to four a second
depending on the household: 10 to 30 minutes on one core with `default`, about 8 with `quick` (the median of ten
households; 20 at most), divided by `--workers`. The first plan asked for under a minute a household; that is not
met and is no longer a target.

**Limits** (`limits.py`). A profile puts a price on working longer or spending less; it cannot say a change is out of the
question. `--latest-retirement-age`, `--max-spending-cut`, `--min-spending` and `--refuse FAMILY` can. They bind before
anything is simulated, so a large gain elsewhere never buys one back, and they bind the household's changes, not its
own plan (someone who already means to work past the age keeps that plan). A rule that may delay a retirement by up to
three years is tried only when three years fit.

**The last check** (`final_check.py`). The numbers that chose a plan, a rule or a trade-off are not an independent
measure of it: the search's first 64 confirmation futures *are* its evaluation futures, and the stage after it chooses
and confirms on the same ones. So 128 more futures (64 with `quick`) are kept aside, and once everything is settled the
plan and every offer are measured on them, once, each against its real alternative (a trade-off against the spending
rule when one is offered). A trade-off or a rule to spend more that does not hold there is withdrawn; nothing takes its
place, since choosing a substitute would spend the futures. A plan or a guardrail that does not hold is flagged. Beside
every count of added shortfalls stands how high the chance could still be: none in 128 futures leaves up to 2.3%, none
in 64 up to 4.6% (exact, one-sided 95%, one comparison at a time).

**Add-ons.** Once the plan is finished, paying a credit card in full is tried on top of it (`search.ADD_ONS`) and
confirmed like any step. In the extended vocabulary's pilot it was worth something every time and often very little, and
because a plan holds four steps it sometimes took the place of one worth more. Tried afterwards it takes nobody's place:
on the 121 `validation` households with a card not paid in full, adding it to the stored plan gained clearly in 98 and
lost clearly in 2 before any confirmation (mean +0.020, median +0.002 years of spending), and of 15,488 fresh futures it
made 2 short and kept 4 clear. A dataset's searches do not have it.

Options: `--profile NAME` (default `balanced`), `--workers K`, `--trial-seed N` (default 0), `--budget
default|quick`, `--json`, `--out FILE`, `--no-reactive` (skip the reactive rules below), `--retire-rules` (also try
the retirement delays below; off by default), `--tradeoffs` (also try the trade-off remedies of [the tuned rule](tuned_rule.md);
off by default). The command prints
its wall time and the trials it simulated (the search's and the rules stage's).

From Python, `advise(spec, profile="balanced", steps=None, budget=None, workers=1, trial_seed=0, reactive=True,
retire_rules=False, tradeoffs=False)` runs one search (`search_household`), then the reactive-rules stage (`reactive=False` skips it;
`retire_rules=True` adds the retirement delays, `tradeoffs=True` the trade-off remedies), and returns an
`Advice`; `evaluate(spec, profile)`, `next_step(spec, profile)` and
`future_steps(spec, profile)` answer one question each (`evaluate` simulates only the household as written; the
other two run `advise`, so call `advise` when more than one answer is wanted). The same input, profile, steps,
budget and trial seed give the same `Advice.to_dict()` for any number of workers; `to_dict()` is JSON-safe and
`Advice.from_dict` rebuilds it. `to_text()` is the report the command prints.

**What the output means.**

| Part | What it is |
|---|---|
| `evaluation` | The household as written: its status (`on_track`, `at_risk`, `failing`, see [Status](reward.md#status)) with the 90% interval of the share of futures with a shortfall year, the 10th, 50th and 90th percentiles of wealth left at the end (after an heir's tax, start-year money), and, when some futures run short, when: the first short year and each person's age then, the busiest five-year stretch, how many short years come while someone still works, and in how many futures a death came first. These are counts over the trial records, not diagnoses. |
| `next_step` | The supported efficiency step that takes effect now with the largest gain, or none. |
| `future_steps` | The other supported steps, in the order they take effect. |
| each step | Its token, the step in words, when it takes effect, and its evidence: the marginal gain in years of living spending with its interval, level and number of paired futures, as the result records them (a step is accepted only on the whole evaluation set or more, 64 or 96 futures by default). |
| `plan_check` | The search's check of the whole plan against the household as written on the evaluation futures: its paired gain, the futures in which it removes a shortfall and those in which it adds one, and any step it dropped from the end because the whole plan did not come out ahead. The report says this in one sentence and names a dropped step; a result from a search without the check has none. |
| `basis` | `supported` (a step has evidence), `no_evidence` (nothing was shown to help but something was not ruled out: keep the household as written), `nothing_helps` (every step tried was shown not to help), `nothing_verified` (no step was simulated), `no_viable` (failing even with the largest remedy tried: no step is offered). The search's own basis is kept as `search_basis`. |
| `remedies` | When the household is not on track with the steps: the smallest sufficient change of spending or working years with its status, alternatives, or the closest level when nothing suffices; `not_worth_it` when the profile values the change below the risk it removes. |
| `headroom` | When it is on track: how much more it could spend, and how much earlier each worker could retire, and stay within the tolerance, with the next level's status; ladders the budget left out are listed as not measured, never as zero. |
| `reactive` | The reactive-rules stage (below): for a household not on track, the spending guardrail that brings it within its tolerance (or the closest one) with how often it cut spending, its status, and how the profile values it against the plan and against the always-on remedy, and, when someone still works, the retirement delay (`reactive.retirement`) with how often it fired, its status, and how the profile values it against the plan, the always-on later retirement and the guardrail; for one on track, a rule to spend more when savings are ample, offered only when it adds no shortfall; None when the stage was skipped. |
| `considered` | Which steps were considered, and the steps asked for that were not used and why. |
| `trials` | Futures the search simulated; the rules stage counts its own (`reactive.trials`). |

When no step has evidence the report says so in those words and recommends nothing; a `not_worth_it` remedy is
called not worth it for the profile.

**Reactive rules.** `src/life_model_gym/baselines/adviser/reactive.py`'s `reactive_rules(spec, result, profile=, budget=, workers=)`
runs after the search and never changes it or its result: it reads the proven plan, the status with it, the
remedies and the search's seeds, and simulates its own trials. Every rule it tries is a conditional `spend` or
`retire` step added to the plan.

- *Guardrails*, for a household not on track with its plan: living spending cut by `c`% in any year that starts with
  savings covering fewer than 10, 15 or 20 years of living spending (`fundlt10`, `fundlt15`, `fundlt20`) or with the
  stock market at least 20 or 30% below its real peak (`bearge20`, `bearge30`). The cuts are the search's smallest
  sufficient unconditional cut and the next size up (`guardrail_cuts`), or 20 and 25% when no cut on the grid
  sufficed.
- *Prosperity rules*, for a household on track: living spending raised by 10 or 20% in any year that starts with
  savings covering at least 15 or 20 years (`fundge15`, `fundge20`).
- *Retirement delays*, **off by default** (`--retire-rules`, `retire_rules=True` or
  `ReactiveBudget.with_retire_rules()` turn them on): on the generated households below a delay was confirmed for 1
  of 29 households not on track, and it was usually worse for the profile than the search's always-on later
  retirement. When on, for a household not on track with a working adult whose planned retirement is ahead (a job
  or business and a planned retirement age above the current age; `retire_rule_candidates`): `retire:<person>@if-fundltN`
  for N in 10, 15 and 20. In the January of the year the retirement is due, when savings cover fewer than N years of
  living spending, it moves a year later; the next January is checked the same way, at most 3 times
  (`RETIRE_DELAY_CAP_YEARS`), and the first January with savings at N years or more ends the delays. Each working
  adult is tried alone, and with two or more all of them together under the same condition (one `retire` step per
  person; the grammar allows one rule per family and target). A delay *fires* in a future when it moves a retirement
  at least once; its years are the delays summed over its people. A delay whose retirement falls after the run is
  listed with the reason and not simulated.

Selection and confirmation follow the search. The plan runs again on the screening seeds `A` and the evaluation
seeds `E` (the search does not keep those trials; the stage's status of the plan on `E` is the search's
`status_after`). Every candidate runs on the first half of `A`, the 4 best on all of `A`. A candidate is eligible
when its share of screening futures with a shortfall is at most the largest share an on-track plan can show on `E`
(and, for a prosperity rule, when it adds a shortfall to no screening future and has a positive mean gain in the
profile's full utility); eligible ones rank by that gain, the others (guardrails) by fewest futures short. The
first in that order is measured on `E`: a guardrail is *sufficient* when the plan with it is `on_track` there, by
the search's rule; a prosperity rule *qualifies* when it is on track, adds a shortfall to no future of `E` that had
none, and has a positive mean gain. When the first does not, the second is measured (at most 2); the first that
passes is offered. When no guardrail measured suffices, the one that removes a shortfall from the most futures of
`E` is reported as the closest. For the rule reported, everything comes from `E`: its status, the futures in which
it adds and removes a shortfall, the years per future in which it changed spending (mean and range, from
`rules_active`), the profile's full-utility difference against the plan, and for a guardrail against the search's
unconditional remedy (its chosen remedy, or the closest level when none sufficed), each paired with the plain 95%
interval.

The retirement delays go through the same steps after the guardrails, by the guardrails' rules (eligible and
sufficient by the same tests, ranked the same way, at most 2 measured), valued with the same full utility, which
charges for the years of retirement given up as well as for the spending. One difference: a delay that moved no
retirement in any screening future is the plan itself on those seeds and cannot pass, so it is not measured; when
none moved one, `reactive.retirement.stopped` is `never_fired` and nothing is measured. For the delay reported, the result
(`reactive.retirement`) gives from `E`: its status, the futures in which it adds and removes a shortfall, the futures
in which it fired and its years of delay (mean over all futures, mean over those it fired in, most), its
full-utility difference against the plan, against the search's always-on later retirement for the same people (the
retirement ladder's least severe sufficient level, or its level with the smallest upper end of the interval when
none sufficed; none when the search walked no such ladder), and against the guardrail the stage offers, when it
offers one, each paired on the same futures.

What this guarantees: no rule is chosen on the trials that measure it, except that a second candidate is measured
only because the first failed on `E` (the one selection on `E`, as the search's remedies choose among levers there).
Sufficiency carries the search's one-sided 5% error for the rule measured (10% with two measured, by the union
bound); a retirement delay is screened and confirmed separately and carries the same error on its own. The gain
intervals are not corrected for multiplicity. A prosperity rule that adds no shortfall on 64
futures can still add one in a rare future not among them (see [What the trials cannot see](oracle.md)), and the report says
so. A rule acts on its January measurement only, so a fall that starts in March is met the next year. Funding is
measured on written spending, so a guardrail's own cut never switches it off; the market condition reads the
economy alone, so unlike the household's own drawdown (`ddge`) it does not fire while a retiree spends savings down
as planned.

**Retirement delays on generated households.** On 30 `validation` households at risk (24) or failing (6) as
written, each with a working adult whose retirement is ahead (the record's profile, the default budget with the
delays turned on, trial seed 0; measured before delays that never fired on the screening seeds were skipped), 29
were not on track with their plan and got delays. One delay was offered (3%, exact 95% interval 0 to 18%),
against 7 guardrails (24%) and 16 sufficient unconditional remedies (55%) on the same households. The delay reported
(offered or closest) fired in 38% of the evaluation futures on average (household bootstrap 95% interval 24 to
52%), for 3.2 years when it did (2.7 to 3.7; summed over its people), never at all in 10 of the 29; it cut the share of futures short by 4.8
points (2.0 to 8.1; 89 futures fixed, none broken, of 1,856), not enough to reach the tolerance. Against the plan its
full-utility gain was +4.5 years of living spending (+2.4 to +6.9), but against the always-on later retirement for
the same people (in 21 of 29 the ladder's closest level, none sufficing) it was -4.2 (-6.7 to -2.1; below zero in 19 of 29,
above in 1): here the full utility values the earnings of extra working years above the leisure they cost (a delay
gains even in households where it fixes no future), so working longer in every future beats working up to 3 years
longer in some. Against an offered guardrail (7 households) it was -0.4 (-2.3 to +2.3). On 200 fresh futures
each, the offered delay kept the sign of all three comparisons, and of the 18 closest delays that fired, all kept the
sign of the gain against the plan and 16 the sign against the always-on change. Run again with delays that never
fired on the screening seeds skipped, the 10 households whose reported delay never fired got no delay either (9
stopped as `never_fired`), and their retirement part simulated 182 trials on average instead of 349.

The stage's budget (`ReactiveBudget`) caps the spending rules' trials at 30% of the search's `max_trials` (600 for
the default budget) and never passes the cap; a batch that does not fit is not run and the result says the budget
stopped it. When turned on, the retirement delays run after them under their own allowance, 20% of the search's
`max_trials` (400; `retire_share`, or `retire_max_trials`; `retire_share` is 0 by default, and then the stage, its
trials and its cap are what they are without the delays), which the spending rules never use, so the spending rules' answer is the
same with and without delays to try; `reactive.retirement.stopped` says when the allowance stopped them. `quick`
(with the quick search budget) screens on the first half of `A` only, measures one rule and caps the spending rules
at 20%; `off` runs nothing. `ReactiveResult` records the trials it used by part (`reference`, `screening`,
`confirmation`, `remedy`, `retire_reference`, `retire_screening`, `retire_confirmation`, `retire_remedy`), why it
stopped, and round-trips through JSON; `to_dict(timing=False)` is the same for any number of workers. The report's section
follows the remedies or the headroom: the rule in words ("Spend 10% less in any year that starts with savings
covering fewer than 15 years of living spending; spend normally otherwise"), how often it applied, what it did to
the share of futures that run short, how the profile values it against the always-on change, and its token. A
retirement delay has a section of its own after the guardrail's ("Alex keeps working a year past the planned
retirement (at 63) when that year starts with savings covering fewer than 15 years of living spending, and another
year each January that still does, at most 3 years; otherwise Alex retires as planned"), with in how many futures it
fired and for how many years, the same status and shortfall lines, and its value against the plan, the always-on
later retirement and the guardrail above. An `Advice` of version 2 (before the stage) still loads, with no
`reactive`; a stage result of version 1 (before retirement delays) loads with no `retirement`, and the advice's own
version is unchanged.

**What the evidence cannot see.** A supported step has passed paired tests on the evaluation futures, but a step
that harms only a small share of futures (roughly 1 in 64 or rarer) can still pass: the harmed futures may be
missing from those trials, or too few to move the interval. The plan check is the backstop on the same futures,
not a guarantee; [What the trials cannot see](oracle.md) gives the odds.

**Shortfall timing.** The timing is counted from the search's own records of the household as written on the
evaluation seeds (`SearchResult.evaluation_records`), the same futures its status counts, so nothing is simulated
again. The records stay in memory: the advice holds the counts, never a trial record.

**Budgets.** `default` is `SearchBudget.for_profiles(1)`. `quick` keeps every statistical level of the default
(`alpha`, `status_level`, the evaluation and confirmation trials and looks, `max_steps`, `max_attempts`) and gives
up: the earlier-retirement headroom ladders (reported as not measured), all but one promising candidate per family
and target doubling its screening trials, and screening past 16 trials per candidate instead of 32 (a step whose
gain is small next to its noise is less likely to reach confirmation, and the reference consumption is the median
of 16 futures). Its per-profile allowance is 600 trials instead of 1000, so a long plan may stop for budget sooner;
the report says when the budget ran out. The evaluation seeds follow the screening seeds, so the two budgets measure
a household on different futures and their numbers differ by sampling. On one generated household
(`sample_household(3)`, a retired single person, 21 applicable steps, trial seed 0, `balanced`, 4 workers) `default` simulated 688 trials in 23.4 s and `quick` 560 in 19.0 s; both found one supported step,
not the same one (a Roth conversion and an all-equity allocation, each worth a few hundredths of a year of
spending).

**Asking about certain steps.** `advise(spec, steps=[...])` considers only those steps (tokens or `Step`s) instead of every
one that applies. The simulator still decides: a step left out is missed, never one asked for made to look supported. A step
that does not parse, does not apply to the household, changes spending or working years (a preference, never a step) or
changes nothing is listed in `considered.rejected` with its reason and does not stop the run; with none usable the basis is
`nothing_verified`.

**Privacy and local-only rules.** The adviser is the one place a person may point the tools at their own household
file:

- It reads any path it is given and writes the household, or anything derived from it, nowhere but stdout and an
  explicit `--out FILE`: no cache, no temporary file, nothing under `data/`.
- `--out` is refused inside this repository unless git ignores the path (a tracked file is not ignored), refused
  for the input file itself and for a directory, and allowed outside the repository; `my-models/` is ignored, so a
  real household's report belongs there.
- Every call runs under `network_disabled()`: a socket or name lookup raises, and an attempt a library swallowed
  still fails the call. No hosted API, download or telemetry. With `--workers` above 1, every worker process the
  adviser starts (the search's pool and `evaluate`'s) runs `disable_network_in_worker` first, so a worker cannot
  open a socket either; an attempt a library swallows inside a worker is refused but not reported back.
- Tuning, evaluation and dataset code take generated households only and refuse
  private paths (`require_synthetic_source`).
