# Actions: steps, plans and conditional rules

What a household can change, as short tokens that compile into a changed household spec. The code is in
`src/life_model_gym/actions/`.

## Steps: three kinds of output

A step is one decision (a family, a target, grid parameters, a timing); a plan is an ordered tuple
of steps (`src/life_model_gym/actions/steps.py` has the token grammar and every family's grid). The families come in
two kinds:

- **Efficiency families** (`k401`, `ira`, `hsa`, `sweep`, `alloc`, `extra`, `prepay`, `claim`,
  `roth`, `order`) change how the same living spending and the same working years are financed.
  Only these are searched for a plan, a next step and future steps.
- **Preference families** (`spend`, `retire`) change how much the household spends or how long
  anyone works. How a household uses slack (spending more, stopping work sooner, leaving more
  behind) is a preference, not something a simulation proves, so the search never proposes them
  as steps. They serve two other outputs:
  - **remedies** for a household that is not on track: spending cut by 5, 10, 15, 20 or 25%, each
    working adult retiring 1 to 5 years after the planned retirement (rounded up to a whole age;
    a retire event earlier than `retirement_age` counts as the plan), both adults together in a
    two-earner couple, and, when no single change is enough, the `i`-th cut together with everyone
    working the `i`-th number of years longer;
  - **headroom** for a household that is on track: spending 5, 10, 20, 30, 50, 75 or 100% higher, and,
    separately for each working adult, retiring 1, 2, 3 or 5 years earlier (or now, when that age
    has passed).

`spend` takes -25 to +100% (`-25, -20, -15, -10, -5, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100`) so the ladders
are ordinary tokens (`spend:hh:-15@now`, `retire:alex@age67`); every family keeps its tokens and
compiles the same way whatever the search does with it. `applicable_steps` still lists `spend`
(-10, -5, 5, 10) and `retire` candidates; the search asks it for the efficiency families only.

### Vocabularies

A **vocabulary** is the set of families and grid values the candidates come from (`steps.VOCABULARIES`).
`base` (`FAMILIES`, the twelve families above) is the default of `applicable_steps`, the search and every
caller, and the one the stored datasets were made with. `extended` (`EXTENDED_FAMILIES`)
holds every base family and value unchanged and adds the values and families the live levers
(`src/life_model_gym/envs/levers/`) act with, all efficiency:

| Family | Added | Target | Timings | Compiles to |
|---|---|---|---|---|
| `ira` | `off` | person | now, age, year | the person's IRA contribution plans dropped (`now`) or ended the month before |
| `hsa` | `0` | HSA | now, age, year | the HSA's contribution plans dropped or ended, as `ira:off` |
| `save` | `0`, `5`, `10`, `15` (% of W-2 pay) | person | now, age, year | a bank `pay_pct` plan into the first brokerage account (opened if needed); later, a `change_contribution` event; `0` stops |
| `extra` | `0`, `all` | loan | now | `extra_principal_monthly` 0, or at least the principal owed (paid off in the first month) |
| `card` | `min`, `fixed`, `full` | credit card | now | the card's `payment_strategy` (`fixed` needs its `payment_monthly`) |

A token means the same in every vocabulary: `Step.parse` accepts any family and value of any vocabulary
(`TOKEN_FAMILIES`) and `compile_plan` compiles it; the vocabulary decides only what is a candidate. A live
edit's token is the static step's token without `@timing` (`save:adult1:10` is `save:adult1:10@now`), and an edit
before the first month gives exactly the trial record of the compiled `@now` step
(`tests/actions/test_compile_vocabulary.py`, every added step on five generated households in the fast suite,
twenty full runs in the slow one). `lump` is **live only**: its amount is the owner's bank cash after the tax
holdback at the moment it acts, which at a later timing differs from trial to trial and at `now` needs the built
model's tax holdback and contribution room, which a spec patch cannot read.

`search_household(..., vocabulary="extended")` (or `python -m life_model_gym.oracle --vocabulary extended`) draws its
default candidates from the extended vocabulary; a base search lists a given step outside the base vocabulary as
`invalid` and does not score it. The result records the vocabulary (`SearchResult.vocabulary`): a base result is
written exactly as before (no `vocabulary` field, the same `RESULT_VERSION`), an extended one carries
`"vocabulary": "extended"`. The dataset records (`records.py`) do not carry it yet, so a dataset of extended
searches would need a record field before it is generated.

**Measured: base against extended.** On 40 validation households (root 0, run trial seed 0), with the dataset
budget and the `balanced` profile, the extended search changed the plan of 15 households and gave no household a
plan the base search did not (37 have one either way); it accepted `card:full` 7 times, `save:15` 4 times and
`extra:all` 3 times. Re-scored on 200 fresh trials per household, every accepted added step kept a positive
marginal gain, but the whole plan gained no more than the base plan: extended minus base was +0.008 utility units
(household-bootstrap 90% interval -0.009 to +0.034) over the 40, +0.022 (-0.024 to +0.089) over the 15 whose plans
differ, driven by one card paid in full (+0.50; the adviser now tries that step after the plan, see [the adviser](adviser.md))
against one household whose extended search took another path with no added step (it lost a Roth IRA step: -0.16). It cost
6% more trials and 5% more CPU. The default stays `base`.

### How to add a family

1. **`steps.py`.** A `Family` (target kind, positional grid, timings, doc, `kind` efficiency or preference, `once`)
   in the vocabulary it belongs to: a new vocabulary, or `EXTENDED_FAMILIES` (never `FAMILIES`, which is pinned by
   the stored datasets; adding a value to a base family is a new vocabulary too). Keep `TOKEN_FAMILIES` holding
   every vocabulary's families and values. Only timings the spec can express (a standing field with no event to
   change it later is `now` and `condition` only).
2. **Candidates.** A `_candidates_<family>(data, family)` in `_CANDIDATES`: which targets, every grid value but the
   one in force, nothing that cannot apply. A widened base family must give the base list unchanged on the base
   grid. Update `EXTENDED_CANDIDATE_BOUNDS` (or the new vocabulary's bounds) and the `applicable_steps` docstring.
3. **`compile.py`.** A `_compile_<family>(data, step)` in `_COMPILERS` and its row in the module table: a pure spec
   patch, `StepNotApplicable` for a target the household does not have or a step the spec cannot carry, one id
   per item a change names (`_ensure_id`, `_add_account`).
4. **Tests.** In `test_steps_vocabulary.py`: the base pins still hold, the added values are listed in `ADDED`, the
   candidates and their round trip. In `test_compile_vocabulary.py`: the compiled spec validates and does what the
   doc says on a generated household, and now-equivalence with the live lever (add the value to `ADDED` there, and
   a household to `HOUSEHOLDS` if none has the target).
5. **The live counterpart.** A `LiveLever` in `src/life_model_gym/envs/levers/` with the same family name, target references and
   values, and the family in `steps.LIVE_COUNTERPARTS` (`test_steps_vocabulary.py` checks that each listed family
   has a live lever taking exactly its extended grid). A live family with no static step is listed in
   `steps.LIVE_ONLY_FAMILIES` with the reason; one in neither list is named in a test warning. When a static family
   is added for a live-only one, move it from `LIVE_ONLY_FAMILIES` to `LIVE_COUNTERPARTS`. A family that cannot be
   a static step (its value is only known when it acts, as `lump`'s) stays live only.
6. **The search and the data.** Run the base checks (`python -m life_model_gym.oracle.generate verify
   data/sample_train.jsonl -k 2` must print `same`). Making a new vocabulary the default changes every
   result: bump `RESULT_VERSION`, regenerate the datasets, and retrain what reads them.

## State-contingent rules

A step timed `if-<cond>` (`spend:hh:-10@if-ddge25`: spend 10% less while the portfolio is 25% or more below its
high-water mark) is a **rule**. A household spec cannot express one, so `compile_plan` still raises
`ConditionalStepUnsupported` for a caller that wants a pure spec; `src/life_model_gym/actions/rules.py`'s `compile_with_rules(spec,
plan)` splits the plan into the compiled spec (the unconditional steps, compiled as always) and the rules.
`run_paired` does the split itself for any plan with a conditional step, and `run_trials(spec, seeds, rules=...)`,
`run_jobs({key: (spec, seeds, rules)})` and `simulate_trial(spec, seed, rules=...)` take the rules directly; rules
pickle, so the process-pool paths carry them to the workers. The search never proposes a rule; the adviser's
reactive-rules stage (see [the adviser](adviser.md)) tries a few after the search.

**When a rule is evaluated.** `simulate_trial` owns the month loop, so the rules run there, with no change to the
engine: once a simulated year, before the year's first month (before `model.step()` of January, or of the run's
first month in the first year). By then the previous December's year end (taxes, escalators, rebalancing) is done
and nothing of the new year has happened: not its economy draw, its income, its events or its bills.

**What a condition can see.** That moment's balances and spending budgets, and the earlier evaluations of the same
trial:

- *investable balances*: the nominal balances of every bank account (reserves included), fixed-income holding,
  brokerage account, 401(k), IRA, Roth IRA, HSA, inherited pre-tax and registered account a living household member
  holds, without 529 plans; homes, vehicles, donor-advised funds, annuities, pensions and insurance cash values are
  left out and debts are not netted; pre-tax money counts at face value;
- *drawdown*: real investable balances (divided by the price level at the start of the year) as a percent below
  their high-water mark, the highest real balance at any evaluation so far, this one included (0 at the first);
- *funding*: investable balances over the coming year's written living spending (every living member's base
  spending and active categorized lines, with a conditional `spend` step's own change taken out), in years;
- *market drawdown*: the stock market's real total-return level as a percent below its high-water mark. The level
  is the product, over the calendar years of the run already simulated (through last December), of `(1 + equity
  return) / (1 + inflation)` as the economy realized them; it is 1.0 at the first evaluation, so the drawdown is 0
  in the first simulated year (the run's first calendar year counts whole, as the deflator counts it). It reads the
  economy only, so a retiree spending savings down as planned does not move it, while it moves *drawdown*.

Only earlier years' inflation and equity returns are read from the economy, and nothing draws a random number, so
a trial's economy and mortality paths are the same with and without rules and plans with rules stay paired with
plans without them.

**Conditions** (`if-<cond>`; any lower-case name is a well-formed token, these are the ones that run):

| Token | Holds when |
|---|---|
| `ddge15`, `ddge25`, `ddge35` | drawdown is at least 15, 25 or 35 percent |
| `ddlt15`, `ddlt25`, `ddlt35` | drawdown is below 15, 25 or 35 percent |
| `fundlt<N>` | funding is under N years |
| `fundge<N>` | funding is N years or more (always, with no spending) |
| `fund<A>to<B>` | funding is at least A and under B years |
| `bearge20`, `bearge30`, `bearge40` | market drawdown is at least 20, 30 or 40 percent |

The funding thresholds are 2, 4, 6, 8, 10, 12, 15, 18, 20, 25, 30, 40 and 50 years.

No condition latches: each is decided afresh every year from that year's state, with no hysteresis band. The
reversible families follow their condition year by year; a band is not needed for them because funding is measured
on written spending (a cut cannot switch its own condition off), drawdown moves only with balances, and switching
a lever costs nothing in the engine; market drawdown moves only with the economy. The one-way families act once (`claim`) or a bounded number of times (`retire`).

**Families.** Each one, in a year its condition holds, has the effect of an unconditional step:

| Family | While the condition holds | Unconditional twin |
|---|---|---|
| `spend` | Every living person's base living spending is the written base times `1 + pct/100` (rounded to cents when the change starts); when the condition stops holding the written base comes back, with whatever growth, schedule steps, spending events and survivor shares applied in between. Categorized lines are not changed. | `spend:hh:<pct>@now` |
| `alloc` | Every account of the person that follows the economy at the start gets `e`% equity and the rest bonds; when it stops holding, each gets back its previous allocation. | `alloc:<person>:<e>@now` |
| `claim` | Social Security is claimed in the first year, from age 62 (`year - birth year`) to 70, whose January finds the condition holding and that is earlier than the planned claim, at that age (from the birth month; at 62, from the first month the person is 62 throughout, the engine's earliest month); otherwise the planned claim stands. | `claim:<person>@y<year>` |
| `retire` | In the January of the year retirement is due (`retirement_age`, or an earlier `retire` event), the retirement moves a year later; checked again the next year, at most 3 times (`RETIRE_DELAY_CAP_YEARS`). As for `retire` at an age, the person's `retire` events are dropped, `retirement_age` moves and the planned spending change at retirement (`retirement_spending_<person>` events) is re-dated with it; the Social Security claim stays. | `retire:<person>@age<planned + k>` |
| `roth` | The window and bracket compile into the spec as for `roth:...@now`; each January of the window in which the condition holds, that year's December conversion is skipped. Here the condition names the years to skip. | the plan without the step |

A record of a plan with rules carries `rules_active`: per rule, the years it acted (`spend` and `alloc`: each year
the change is in force; `claim`: the year it claims; `retire`: each year it delays; `roth`: each year it skips).
`TrialRecord.rule_years(token)` reads it. A record without rules has the field empty and serializes exactly as before
(the key is left out).

**Bands.** Several `spend` steps, or several `alloc` steps of one person, can share the lever when no two of their
conditions can hold together:

```text
spend:hh:-20@if-fundlt8+spend:hh:20@if-fund8to15+spend:hh:50@if-fundge15
```

In a year that moves the household to another band, the written state comes back before the new band's change
applies, so the order of the steps does not matter. This is what a rule tuned on funding bands does in the
environment, and such a plan scores the same as the rule on every future.

**Conflicts.** Otherwise one rule per family and target: two conditional steps on one lever, or a conditional and an
unconditional one (`spend:hh:-5@now+spend:hh:-10@if-ddge25`), raise `ConflictingSteps`. Rules on different
levers combine and act in plan order on the same evaluation.

**What the tests hold** (`tests/actions/test_rules.py`):

- a trial in which a rule never acts gives exactly the record of the plan without it (for `roth`: of its
  `@now` twin), on a fixed economy for every family and on generated households and stochastic seeds;
- a trial in which a rule acts in every year it can gives exactly the record of its unconditional twin (`spend` and
  `alloc` from the first year, `claim` at the first eligible year, `retire` delayed to the cap, `roth` skipping
  every year: the plan without it); every comparison is exact, none needs a tolerance;
- the economy path, the economy digest and the death timings are the same with and without rules;
- an evaluation draws no random number and asks the economy for no year from the one being entered on; with every
  equity return after a year replaced, each decision up to the January after it is unchanged;
- records are the same for 1 and 2 worker processes and on repeated runs;
- every condition and conditional step token round-trips, and the conflicts above raise;
- a plan with three spending bands and a retirement delay scores what the environment pays the same rule, future by
  future (`tests/reward/test_score.py`);
- the guardrail does what it says on a hand-checkable household (spending in a triggered year is the written
  spending times `1 - cut`, and the written spending returns when the condition stops holding), and so does a
  raise (`1 + pct`);
- the market level is the product of the past years' real equity returns, 1.0 in the first year; a crash in one
  year changes nothing up to its January and is seen in the January after; a cash-only retiree spending down
  triggers `ddge15` but never `bearge20`.

**Not supported** (`ConditionalStepUnsupported`): a condition outside the table; the families `k401`, `ira`,
`hsa`, `sweep`, `extra`, `prepay` and `order` (no rule runs them; `order` and `extra` would be cheap, the
contribution families would need the contribution plans moved mid-run); and a model with more than one currency
(the measures are read in one). A rule is evaluated only in January, so a condition that starts to hold in March
acts the next year; `roth` decides in January for a conversion made in December. Conditional steps are not
candidates of `applicable_steps` or the search; the adviser's reactive-rules stage (below) tries conditional `spend`
steps, and when asked for a household not on track conditional `retire` steps, after the search, on top of the
plan it proved.
