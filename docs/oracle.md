# Oracle: the search, and datasets of its answers

The code is in `src/life_model_gym/oracle/`.

## The search oracle

```bash
python -m life_model_gym.oracle --seed 12 --workers 8                   # a generated household
python -m life_model_gym.oracle --spec path/to/household.yaml --profile legacy --profile balanced
python -m life_model_gym.oracle --spec h.yaml --scenario spec            # a spec under its own meta.scenario
python -m life_model_gym.oracle --seed 12 --json                         # the full SearchResult
```

The command is also the inference-time verifier, so `--spec` accepts any path; the outputs of a
session for a real household belong in the user's private, git-ignored area, never in the repository.
`search_household(..., candidates=[...])` verifies a given list of steps instead of every applicable
one (a `spend` or `retire` step among them is listed as `preference` and not scored, and a step outside the
search's vocabulary as `invalid`). `vocabulary="extended"` (`--vocabulary extended`) takes the candidates from the
extended vocabulary (see [Vocabularies](actions.md#vocabularies)); the default is `base`. The readable output leads with the status and headroom, then the
next step, the future steps and their evidence, then remedies, then what was ruled out.

**Seeds.** Screening seeds `A` (32), confirmation seeds `B` (24) and further evaluation seeds,
all disjoint; the evaluation set `E` is `B` and 40 more (64).

**Efficiency steps.**

1. The household as written runs on `A` (its trials give the reference) and on `E` (its status).
2. **Screening selects; it controls no error.** A candidate that compiles to exactly the household
   as written is `no_effect` without a trial. Every other efficiency candidate runs a pilot on the
   first 4 seeds of `A`; one with no effect (every paired difference exactly zero) or whose plain
   95% interval is below zero (ruled out) stops there. The rest run on 8 seeds and stop the same
   way. Promising candidates (positive mean, one-sided p below 0.25) double their trials, up to 32,
   unless already clearly ahead (p below 0.01); of the candidates of one family and target (which
   set the same thing, so at most one enters a plan) only the 2 with the largest gains keep
   doubling per profile. Then, per profile, up to 6 candidates are *carried* to confirmation
   (`screened_in`): those with a positive mean gain, not ruled out, with the smallest p-values, at
   most one per family and target and one per compiled spec.
3. **Confirmation controls the error.** Per profile, the carried steps are tried in order of
   screening gain by the efficiency utility. A conflicting step is skipped; after the first step
   the combined plan must still show a positive mean gain over the current plan on the screening
   seeds (a selection check). The combined plan's paired gain over the current plan is then tested
   on confirmation seeds disjoint from `A` (`E` and 32 more) at 24, 64 and 96 trials: the look at 24
   can only stop the test for futility (mean gain not positive); a step is accepted only at 64 or
   96 trials, when its two-sided `1 - alpha / (6 × 2)` interval lies above zero. So a step is
   always accepted on all 64 evaluation trials, the trials that give the status with the plan. The plan stage may
   use all of the profile's budget except what the plan's status needs, so leftover trials go to
   confirmation first. At most 4 steps and 6 tests. After a step is accepted, Roth conversion
   candidates that only the changed household has (a conversion of the pre-tax money a deferral
   step starts) are tried too; having no screening, each must show a positive mean gain on all of
   `A` before its confirmation, and it counts as one of the 6 tests. A step's reported gain and
   interval are those of the look that accepted it, on confirmation seeds only.
4. **Plan check.** The whole plan's paired gain over the household as written on the 64
   evaluation trials is recorded (`ProfileResult.plan_check`: mean, interval, trials, and the
   trials in which the plan adds or removes a shortfall). While that mean is not positive the last
   step is dropped (`dropped_by_plan_check` in `attempts`). Every prefix was already run on those
   trials, so this costs nothing; it never accepts anything.

**The guarantee.** Per household and profile, the family is that profile's confirmation tests (at
most 6), each of the hypothesis that adding the step to the plan accepted so far does not raise
the expected efficiency utility. Only the two accepting looks spend error (a futility stop cannot
accept anything); each has one-sided error at most `alpha / (2 × 6 × 2)`, so by the union bound the chance that the plan holds any step whose hypothesis is true is at most
`alpha / 2` = 2.5%, however many candidates were screened: selection uses the screening seeds and
earlier confirmation decisions only. It is nominal in two ways. It rests on the paired t-interval
at each look, which simulations confirm for do-nothing steps, normal and heavy-tailed symmetric
noise and positively skewed noise (family-wise rates 0 to 1.9%), but **not** for a step whose
gains are small and frequent and whose losses are large and rare. And later steps are tested on
the same confirmation seeds that accepted earlier ones, with the plan so far taken as given.

**What the trials cannot see.** A step that harms a small share of futures can still pass when
the harmed futures are missing from the accepting trials, or too few. The chance that 64 trials
hold no harmed future at all:

| Share of futures harmed | 1% | 2% | 5% | 10% |
|---|---|---|---|---|
| 64 trials see none | 53% | 27% | 3.7% | 0.1% |
| 96 trials see none | 38% | 14% | 0.7% | under 0.01% |

Seeing a harmed future does not settle it either. In simulation, a step whose gain is nothing on
average, made of a small gain in most trials and a large loss in the rest, is accepted by a
profile's confirmation stage (6 tests) with this frequency:

| Large losses in | 30% of trials | 10% | 3% |
|---|---|---|---|
| Accepting at 64 and 96 trials | 4.4% | 19% | 61% |
| Accepting from 24 trials (before) | 9% | 48% | 88% |

Raising the equity share or paying a mortgage down can have that shape (more wealth in most
futures, a shortfall in a rare bad one). No margin or family-specific rule is added for it; the
plan check is a backstop on the evaluation trials.

**Ladders.** Remedy and headroom levels are ordered so that a level can hold only if every level
before it does (a milder cut, more spending or less work never runs short less often). The search
checks the far end first (the most severe remedy, the largest headroom), then the near end, then
halves the gap, every level on the same 64 evaluation seeds with its own test at the full level;
a five-level ladder costs one check when the far end settles it and at most four otherwise. The
error bound rests on monotonicity in each trial: a trial short at one level is short at every later
level on the same seed (same economy, same deaths). Then the count short only grows along the
ladder, the answer is exactly what a walk from the near end gives (a fixed-sequence test), and a
ladder's answer is wrong with probability at most 5% whatever the number of checks; without it, a
union bound gives 5% per check on the path. Each ladder counts the breaks of that monotonicity it
can see (`violations`).

**Remedies** (when `status_after` is not `on_track`). Each lever's answer is its least severe level
that brings the plan on track (wrong with probability at most 5%, as above). When the chosen
remedy's gain under the profile's full utility has an interval entirely below zero, the result
says so (`Remedies.not_worth_it`): reaching the tolerance costs the profile more than the reduced
risk is worth to it. The levers' answers are ranked by the profile's full utility (paired against the plan on `E`); the
first is the remedy, the others are listed as alternatives with what each achieved. When no single
lever suffices the combination is walked the same way; when nothing on the grid suffices the
result says so and reports the best level found. A level whose first 32 trials already have more
shortfalls than an on-track level may have stops there, so a clearly failing level costs half.

**Headroom** (when `status_after` is `on_track`). For the spending ladder and each working adult's
retirement ladder the headroom is the largest level that stays on track (0 when the smallest does
not), reported with its shortfall share and interval and those of the next level up, so the reader
can see how sharp the limit is. It is beyond what holds with probability at most 5% per ladder, and
a share below the resolution is never claimed. When every level holds, the top of the grid is a
lower bound. A ladder the budget stops before any level settles it is reported as not evaluated
(value `None`), never as 0, and a ladder the budget leaves out is listed in `not_evaluated`.
Headroom is measured on the recommended plan and is never a step.

**Basis**, from the efficiency search:

- `clear`: an efficiency step is proven, or every candidate was shown not to help;
- `equivalent`: nothing proven, something not ruled out; the plan stays as written;
- `no_viable`: the household is `failing` even with the best remedy on the grid. Its proven steps
  are listed, but there is no next or future step.

**Budget.** `SearchBudget.max_trials` caps the trials per household and is never exceeded. Each
profile has its own allowance (`profile_allowance`, default 1000): the reference and screening
may use `max_trials - profiles × allowance` (1000 by default; `SearchBudget.for_profiles(n)` is the
default for `n` profiles), and profile `i` may use everything not reserved for the profiles after
it, so what screening or an earlier profile leaves passes on and no profile can leave a later one
without its confirmation runs. Within a profile the plan stage keeps back what the plan's status
needs. `SearchResult.budget_use` reports the trials each stage simulated (`reference`,
`screening`, and per profile `plan`, `status`, `remedies`, `headroom`). Trials are cached by
compiled spec and seed, so nothing is simulated twice and all profiles share them. Plans whose
trials did not meet the same random draws as the plan they are compared with get Welch's unpaired
interval, marked `paired: false`. One process pool serves the whole search, and
`to_dict(timing=False)` is identical for any number of workers. `SearchBudget.for_dataset(n)` is a
cheaper budget for generating a dataset: the same evidence settings, a smaller allowance per
profile (600), only the best promising candidate of each family and target doubling its screening
trials, and only the spending headroom ladder (the retirement ladders, the costliest part of a
two-earner couple's search, are listed as not evaluated, never as zero).

**A sample** (made before the cost changes below). On 40 generated training households (generator version 3, `sample_households(40,
root_seed=42)`, trial seed 0, `balanced`, default budget, 8 workers): 36 were
on track as written, 2 at risk and 2 failing; with the efficiency plan 37, 2 and 1; with a remedy
39 on track and 1 failing (`no_viable`). Bases: 31 `clear`, 8 `equivalent`, 1 `no_viable`. Plans
held 0 to 4 efficiency steps (8, 6, 8, 10 and 8 households), and 31 had a next step (sweep 10,
alloc 7, k401 4, roth 3, ira 3, extra 2, prepay 1, order 1). Some families sit at a grid edge most
of the time: `alloc` at 100% equity (16 of 17), `sweep` at the 3-month floor (16 of 16), `extra`
at 1000 a month (5 of 6), and `k401` at 15% of pay (8 of 11; 1 at the maximum). Three households needed a remedy: working 3
more years, spending 10% less, and one where nothing on the grid sufficed. Spending headroom was
+50%, the top of the grid, for 23 of the 37 households on track (0 for 3, +5 to +30% for 11);
retiring 5 years earlier stayed within tolerance on 22 of 36 retirement ladders. The search
simulated a median of 1388 trials (496 to 2000; 8 households, all two-earner couples, ran out of budget,
5 of them in a headroom ladder) and spent a median of 690 CPU seconds (60 to 3100, 0.10 to 1.7 a trial).
On the first generator's households (more fragile: 23 on track, 9 at risk, 8 failing) remedies
were needed by 17 and sufficed for 5.

**Cost.** On 20 generated households (generator version 4, `sample_households(20, root_seed=7)`,
trial seed 0, `balanced` with a log wealth term so that only the procedure differs), the ladder
search, the pilot look, the shared hypotheses and the per-target limit cut the trials per household
from a mean of 1416 (median 1516) to 942 (median 924): reference 96 and 96, screening 636 and 493,
plan 194 and 147, status 28 and 32, remedies 67 and 58, headroom 395 and 117. Bases were unchanged
(14 clear, 4 equivalent, 2 no viable), and 4 households hit the budget before against none after.
CPU time fell from a mean of 853 to 425 seconds a household on a machine shared with other jobs.
With the profile's own risk aversion the default budget used a mean of 948 trials and
`SearchBudget.for_dataset()` 797 (median 758). Across the 47 ladders searched no trial broke the
monotonicity the ladder search relies on.

**Selection, confirmation and the household's own wealth: a pilot.** On a 60-household pilot
(generator version 6, `python -m life_model_gym.oracle.generate run --split train --root-seed 20261216
--households 60`, dataset budget, one profile per household), confirming carried candidates in
looks and measuring wealth against the household's own median turned 31 clear and 29 equivalent
results into 50 and 10; among households at risk as written, 2 of 19 clear became 11. Trials per
household rose from a median of 806 to 1028 of 1600 (CPU 354 to 440 seconds), most of it spent on
confirmation. The equivalent results left are mostly households at risk where the carried steps'
gains (a few tenths of a year) sit inside an interval widened by the trials in which a shortfall
appears or disappears: 96 confirmation trials at the per-look level are too few for them, and a
regression to the mean after screening (screening winners with a negative mean at the first look)
accounts for most of the other failed tests. With acceptance moved to the full 64 evaluation trials the same pilot gave
51 clear and 9 equivalent, a median of 1076 trials (CPU 420 seconds), the status stage no longer
simulating anything, and the plan check never removing a step; none of the 51 plans adds a
shortfall in any evaluation trial (they remove 79 in all).

**Reading a result.** `SearchResult.profiles[name]` holds `status_before`, `status_after`, the
`plan` (efficiency steps in the order added, each with its marginal gain and interval on `B`),
the `next_step` (the proven step that takes effect now with the largest gain, or none), the
`future_steps` (the rest, in the order they take effect), `headroom` or `remedies` (every ladder
walked, each level's status), and the `basis`. `SearchResult.candidates` lists every candidate
with its trials, gain and interval per profile, screening status, whether it was paired, and
readable outcomes (share of trials with a shortfall, 10th/50th/90th percentile after-tax terminal
net worth, median consumption relative to `R`). Gains are in years of reference consumption.
For a caller in the same process, `SearchResult.evaluation_records` holds the household as written
on the evaluation seeds (one `TrialRecord` each; `to_dict()` leaves them out unless
`records=True`), `search_seeds(root_seed, budget)` / `evaluation_seeds(...)` give the seeds the
search uses, and `search_household(..., initializer=, initargs=)` runs a function in each worker
of the pool it creates (`executor=` uses the caller's own pool instead).

## Dataset

`python -m life_model_gym.oracle.generate` turns generated households into records by running the search
oracle on each. Its inputs are seeds and counts only (root seed, number of households, split, profile
policy, budget name, trial seed, workers, output directory): there is no option for a household spec,
so nothing in the dataset path reads a user-supplied household. Every path it is given goes through
`require_synthetic_source`, and the run executes under `network_disabled` in the parent and in every
worker.

The datasets in `data/` other than the checked-in sample were made with result version 5, before
the engine and objective changes of result version 6 (phase-out MAGI, HSA months, mid-year `max` 401(k),
the mortgage-rate series, conversions after the required distribution, the earliest Social Security
month, an owned home's housing in the objective). `generate verify` reports their records as stale; a
reader tells them apart by `search.result_version`. The sample is regenerated with the current code.

```bash
python -m life_model_gym.oracle.generate run --split train --root-seed 1 --households 1000 --workers 4 --out data
python -m life_model_gym.oracle.generate run --split validation --root-seed 1 --households 150 --workers 4 --out data
python -m life_model_gym.oracle.generate run --split heldout_combo --root-seed 1 --households 100 --profiles all --out data
python -m life_model_gym.oracle.generate verify data/train.jsonl -k 5    # regenerate 5 records, compare bytes
python -m life_model_gym.oracle.generate sample --workers 4                      # regenerate the checked-in sample
```

A run writes `<name>.jsonl` (the records, sorted), `<name>.datasheet.json` and `.txt`, and, when a search
raised, `<name>.failures.jsonl`, with its shards and manifest in `<out>/.work-<name>/` (`--work-dir`
moves them). `--name` sets the file stem (default: the split).

### Splits

Every household seed belongs to exactly one split, by a hash of the seed alone (`split_of_seed`, a bucket
in 0..999): `train` 0-699, `validation` 700-799, `test` 800-899, `heldout_combo` 900-949,
`heldout_economy` 950-999. A split's households are the seeds of the stream
`household_seed(root_seed, i)`, `i = 0, 1, ...` (the stream `sample_households` uses), that fall in its
bucket, in stream order. So the first `n` households of a split do not depend on how many are drawn, and
no two splits share a household seed whatever root seeds they are drawn from. Then:

| Split | Household |
|---|---|
| `train`, `validation`, `test` | `sample_household(seed)`: the sampler's training split, which never draws a held-out facet combination; the household's own economy. |
| `heldout_combo` | `sample_household(seed, SamplerConfig(split="heldout"))`: held-out facet combinations only. |
| `heldout_economy` | The training-split household of the seed with `with_held_out_economy` applied (the held-out economy block; `meta` names no scenario, so trials still draw a random economy around it). Its records say `economy: held_out`. |

Every search runs under the `stochastic` scenario.

### Trial seeds

Each household is searched on simulated economies of its own. Its search's root seed is
`household_trial_root(trial_seed, household_seed)` (`src/life_model_gym/oracle/records.py`): the first 8 bytes of the
SHA-256 of `life-model-dataset:trial-root:<trial seed>:<household seed>`, as a 63-bit integer, where the
trial seed is the run's `--trial-seed` (default 0). Two households of a run share no trial economy but by
chance, so statistics across households do not see one set of economies repeated; a household's root depends on the two seeds alone, not on how many households the run has, the
worker count or resumes. The search itself is unchanged: only the root it is given differs per household.

Files of record version 2 were made by a dataset tool that gave every household the run's trial seed as
its root, so all their households were searched on the same simulated economies. Each record is still a
valid result for its household and still loads, but statistics across those households are correlated through the shared economies, and this version cannot regenerate them (see `verify` below).

### Profiles and budget

`--profiles one` (the default) searches each household under one profile, chosen from its seed
uniformly over `security_first`, `balanced`, `spend_more` and `legacy`; `--profiles all` searches the
four in one call (they share the reference and screening trials, so it costs less than four searches)
and writes four records. `--budget dataset` (the default when the search offers it,
`SearchBudget.for_dataset`) or `default` (`SearchBudget.for_profiles`); the record keeps the name and
every budget field.

### Records

One JSON line per (household, profile), written canonically (sorted keys, no spaces, UTF-8) and sorted
by (split, household seed, profile). The full layout is in the `src/life_model_gym/oracle/records.py` docstring:

- `record_version`, `split`;
- `household`: `scenario_id`, `seed`, `generator_version`, `economy`, `facets`, `spec_digest`
  (SHA-256 of the canonical spec) and the full `spec` as searched;
- `profile`: `name` and its `params` as used;
- `search`: `result_version`, `run_trial_seed` (the run's `--trial-seed`), `trial_root_seed` (the
  household's own root, `household_trial_root(run_trial_seed, household seed)`, the root the search ran
  with; a record whose two seeds disagree is refused on load), `budget_name`, `budget`, the `profiles`
  searched together (they share the household's budget, so they are part of how a record is reproduced),
  `scenario` and the search's own household summary;
- `result`: the profile's result (`basis`, `status_before`, `status_after`, `plan` with each step's
  evidence, `plan_token`, `next_step`, `future_steps`, `attempts`, `outcomes`, `headroom`, `remedies`),
  every candidate's score under this profile, the reference, the baseline, the household's trials,
  whether it hit its budget, `budget_use` (reference, screening, this profile's stages, total) and
  `budget_stopped` (`screening` and this profile's `plan`, `status`, `remedies` and `headroom`: whether the
  budget stopped each before it finished, as the search reported it);
- `stages`: per stage (`screening`, `plan`, `status`, `remedies`, `headroom`) `complete`, `budget` (the
  budget stopped it), `left_out` (headroom only: the budget's `headroom` setting left out a ladder, and the
  ladders that ran finished) or `not_applicable`, read from `budget_stopped` and checked on load.

Records hold no timing, CPU time, worker count, host, path, user name or date: a record is a function of
its seeds and the code. The layout is record version 3; version 2 is the same without
`search.run_trial_seed`, its `trial_root_seed` being the run's trial seed for every household
(`trial_seeding(record)` gives `per_household` or `shared`). `verify` picks `k` records at random
(`--pick-seed`) and, without searching, reports a version-2 record as `stale` with the message that the
file predates per-household trial seeds and cannot be regenerated by this version (never as a byte
difference), a record made by other code versions as `stale`, and `differs` when the seed now draws a
different household under the same generator version; otherwise it reruns the search with the record's
run trial seed (so the household's own root) and compares the bytes (`same` or the first difference).
`load_record` reads versions 2 and 3 and refuses any other `record_version` with a message to regenerate.

`label_usability(record)` says, per output kind, whether the record holds a measured answer: `usable`,
`not_evaluated` (unknown, never zero) or `not_applicable`; a `not_evaluated` one also gives its
`cause`, `budget` (the budget stopped the stage it comes from) or `left_out` (the budget's
`headroom` setting left the ladder out, so it never ran). A `clear` plan is usable when
screening and the plan stage finished; `equivalent` ("no step has evidence") under the same
condition; `no_viable` when the remedy walk finished; remedies and each headroom ladder when their walks
finished.

The stage states come from what the search reports (`SearchResult.budget_stopped`), not from reading the
numbers: a result without it (made before the search reported it) is refused with a message to rerun
the search and regenerate, never guessed at. On load a record is refused when its flags disagree with the
result they describe: the plan flag with a plan attempt the budget stopped, the remedies and headroom
flags with their ladders' `complete`, and any flag with `budget_exhausted` false. A ladder left out by the
budget's `headroom` setting is named in `headroom.not_evaluated` and is not a stop. A headroom ladder the
budget cut short before any level settled it has the value `null`: not evaluated, never zero (`0` means
the first level is already outside the tolerance, a measured answer); a finished ladder without a value is
refused. Each ladder also carries `violations`, the trials short at an earlier level but not at a later
one on the same seed (breaks of the monotonicity the ladder walk relies on).

### Resuming and failures

Finished households go to shards in the work directory (written to a temporary file, then renamed), and
`manifest.json` lists every completed household seed. Run the same command again to resume: what is
done is skipped, a stray temporary file is removed, and a work directory made with other parameters or
other code versions is refused. A kill or a sleep loses at most the households in flight and those not
yet flushed (`--shard-size`, default 8, or 60 seconds). The final dataset is rebuilt from the shards and
sorted, so its bytes do not depend on the worker count, the shard boundaries or the number of resumes;
asking for more households extends a run and fewer gives the first `n`.

A household whose search raises is written to the failures file (seed, exception type and message, and
the innermost frame as `module:function:line`) and the run carries on; `--retry-failures` searches them
again. A worker process that dies (not a search that raises) is restarted and its household rerun once,
then recorded as `WorkerDied`. The command exits 1 when more than `--max-failure-share` of the
households failed (default 2%: a few failures in a thousand are bugs to look at, more means the dataset
no longer samples the generator), 2 on a usage or path error, and 130 when interrupted (Ctrl-C or
SIGTERM flushes what has finished first).

### Datasheet

Next to the data: versions (record, generator, result), the trial seeding (`trial_seeding.rule`:
`per_household`, or `shared` for version-2 records; a datasheet written before the field existed is of a
version-2 file and so `shared`), the run's parameters and the split rule,
counts, profile counts, records and clear-basis records per facet value, basis shares, status shares
as written and with the plan, plan sizes, next-step families, the share needing a remedy and the share
of those with a sufficient one, the headroom distribution (ladders the budget cut short counted as
`not_evaluated`, never as a value), the headroom ladders left out by the budget's `headroom` setting
(count, share of all headroom ladders, by lever) and those cut short, the ladders with monotonicity
`violations` above zero (count and share of every headroom and remedy ladder walked, and the trials
involved), per stage the records in each state and the share of records, of the records where the stage
applies and of households the budget stopped, usable outputs per kind and the `not_evaluated` ones
by cause, failures, and trials and CPU-seconds per household (the CPU time stays out of the records). Three gates are reported as PASS or FAIL without
stopping the run: `equivalent` basis under 25% of records, at least 200 clear-basis records for every
facet value (79 values, so passing takes well over 2,000 clear records), and `no_viable` under 3%.

### The sample

`data/sample_train.jsonl` (with `sample_train.datasheet.json` and `.txt`) holds 12
training households (root seed 0, one profile each, the `dataset` budget). The generator and the search still change,
so it is regenerated with one command, `python -m life_model_gym.oracle.generate sample --workers 4`; a test fails
with that instruction when its versions differ from the code's.

As generated (record version 3 with per-household trial seeds from trial seed 0, generator 6, result
5, the `dataset` budget of 1600 trials): one profile per household (balanced 4, security_first 4,
spend_more 3, legacy 1); 11 bases `clear` and 1 `equivalent`; 6 on track, 5 at risk and 1 failing
both as written and with the plan; 6 needed a remedy, 3 had a sufficient one and 1 remedy search was
cut short by the budget; plans of 0 to 4 steps (1, 5, 2, 3 and 1 households) and next steps sweep 4,
alloc 2, extra 2, k401 1, roth 1, none 2. Spending headroom for the 6 on track ran from +5% to +100%;
the `dataset` budget leaves the retirement ladders out, so no `headroom_retirement` output is usable. No
search failed; a search simulated a median of 808 trials (260 to 1588). Twelve records are far too few
for the per-facet gate, which fails (no facet value with 200 clear records); the other two pass.
Regenerating it took 22 minutes at 3 workers (3,276 CPU-seconds).

### Throughput

Measured on a 60-household pilot (training split, one profile each, the `dataset` budget, 8 workers,
on one laptop): 36,541 CPU-seconds in all, a median of 420 per household and a mean of
609, because a few households cost several times the median. A long run keeps every worker busy except
at its very end, so its wall time is close to households x mean CPU-seconds / workers. With the same
mix of households:

| Households | CPU-hours | Wall time at 4 workers | at 10 workers |
|---|---|---|---|
| 1,000 | 170 | 42 hours | 17 hours |
| 3,000 | 510 | 5.3 days | 2.1 days |
| 10,000 | 1,690 | 18 days | 7 days |

A mean from 60 households whose costs span two orders of magnitude is uncertain by roughly 25% either
way; `--profiles all` costs more per household (a 3,400-trial budget), CPU time on a busy machine runs
higher than on an idle one, and workers beyond the machine's performance cores run slower.

**A pool across households, not inside each search.** On 4 households with a reduced budget (400
trials), the two layouts used the same CPU (685 and 671 seconds) and wrote byte-identical records. A
pool inside each search (households in turn) kept 92% of 4 workers busy; a pool across households (4
single-process searches at once) only 48%, because with as many households as workers the run lasts as
long as its slowest household. The pool across households wins only on long runs: its idle time is at
most one household at the very end (under 1% of a 1,000-household run at 4 workers), while a pool inside
each search loses its sequential stages (confirmations, ladder levels walked one after another, early
stops) on every household, 8% at 4 workers here and more with more workers. For a few households,
`python -m life_model_gym.oracle --workers` finishes sooner.
