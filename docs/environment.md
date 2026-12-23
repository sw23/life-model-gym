# The decision environment

`src/life_model_gym/envs/spec_env.py` turns the simulator into a decision environment for decision rules. Its module
docstring is the full reference (every action slot, every observation feature with its scaling, both rewards); this
is the summary.

**An episode** is one simulated future of one household: `reset` picks the household, the trial seed (the economy
and mortality path) and the preference profile, and each `step` takes one decision and simulates one year. The
decision is taken where the rule executor evaluates its conditions (see [conditional rules](actions.md#state-contingent-rules)): before the first
simulated month of each year, after last December's year end. The month loop is `simulate_trial`'s, paused at each
year start. It is built from any generated household spec, not one fixed
household.

**Actions** (`MultiDiscrete`, index 0 of every slot is the household as written, so the all-zero action is the
reference policy):

| Slot | Values | Masked |
|---|---|---|
| `spend` | as written, -20, -10, +10, +20% of written living spending | when nobody has living spending |
| `alloc:<k>` | as written, 40, 60, 80, 100% equity in adult `k`'s accounts that follow the economy | without such accounts |
| `claim:<k>` | no, yes: claim Social Security now | unless alive, 62 to 70, not yet claimed, and earlier than planned |
| `retire:<k>` | no, yes: delay retirement another year | except in the January retirement is due, up to the rules' cap of 3 delays |
| `roth:<k>` | no, yes: skip this year's Roth conversion | when no conversion is scheduled that year |

Two adult slots are always laid out; a single household's second adult is masked. Each lever is the conditional
step's own (the environment's executor holds one rule per grid level and switches it with the action), so an
action's effect in a year is exactly what the conditional step does in a year its condition holds. `levers="spend"`,
`"spend_alloc"` or `"all"` restricts the action space. `action_masks()` gives a mask per slot and `info["action_mask"]`
their concatenation; an illegal value is played as written and named in `info["illegal_slots"]`
(`strict_actions=True` raises instead).

**Observations** are a fixed-length vector (`feature_names()`) of what the household can know that January: the rule
executor's measures (funding in years, drawdown, market drawdown and level), ages and each adult's state (alive,
working, retired, claimed, years to planned retirement), written spending relative to pay, debts and homes, the
shares of investable balances by tax class, last year's real stock return and inflation, the time index, last
year's choices and the profile's parameters. The table with each feature's scaling is in the module docstring.

**Rewards.** `paired` (the default) pays, at termination, the episode's utility (`objective.utility` under the
episode's profile) minus the utility of the reference policy, the household as written, on the same household,
trial seed and profile. A long life or a good economy lifts both, so the paired return measures what the decisions
changed. `absolute` pays the
utility in yearly increments: each year's consumption term and the change in the shortfall term, then at termination
the rest (the last year, the bequest and leisure terms, which exist only for the finished trial); the increments sum
to the utility up to float summation. `paired_dense` pays the paired return year by year: each year the `absolute`
increment minus the one the household as written earned in the same year of the same future (0 once that future has
ended), and at termination the rest, so the rewards sum to the `paired` return (within `1e-9`) and the household as
written earns exactly 0 every year; the as-written yearly path is simulated once per household and trial seed and
cached with its record. The household's `Reference` comes from 16 trials of the household as written
on the search's screening seeds for a fixed root (`REFERENCE_ROOT_SEED`), cached per household; an episode's trial
seed is never one of them. The reference policy's record is simulated once per household and trial seed and cached
(`SimulationCache`, shared by `make_vec_env`'s copies, which run in one process).

**What the tests hold** (`tests/envs/test_spec_env.py`): an episode with every slot as written ends with exactly
`simulate_trial(spec, seed)`'s record (single and couple, retired and working households); `FixedRule` playing a
conditional step of each family through the environment ends with exactly `run_paired`'s record of that step and
acts in the same years; the absolute rewards sum to the utility within `1e-9`, a year without a shortfall pays
exactly its consumption term, the paired reward is the total minus the reference total and the reference policy
scores exactly 0; observations up to a year are unchanged when every later equity return is changed; masks and
illegal actions behave as above; the same household, trial seed, profile and actions give the same episode bit for
bit whatever ran before; an environment on the `train` split never draws another split's household; and gymnasium's
`check_env` passes. `tests/eval/test_policy_eval.py` holds the `paired_dense` identities.

**Monthly decisions** (`EnvConfig(cadence="month")`; the default `"year"` is everything above, unchanged). The
trial pauses before every simulated month, and the policy may change any number of levers there through an *edit
loop*: the action is one `Discrete` index, `advance` (0) or an edit. An edit sets one lever of one target to one
value (`spend=-10`, `alloc:0=60`, `claim:0=yes`, `retire:0=delay`, `roth:0=skip`), takes no simulated time and pays
no reward; `advance` simulates the month. An edit **persists**: it is the setting in force until changed again
(`info["settings"]`), not the month's choice. With every lever there are 21 edits (22 actions).

| Lever | Monthly edit | Legal when |
|---|---|---|
| `spend` | as written, -20, -10, +10, +20% (the yearly grid), from this month | someone has living spending |
| `alloc:<k>` | as written, 40, 60, 80, 100% equity; the accounts are rebalanced to the target that month | adult `k` has accounts that follow the economy |
| `claim:<k>` | claim Social Security from this month, at the exact age | alive, 62 to 70 by exact age, from the first month the person is 62 throughout (the engine's `earliest_claim_period`), not yet paid, earlier than planned |
| `retire:<k>` | delay the due retirement a year (the yearly lever) | any month of the year it is due, up to its month; at most 3 delays |
| `roth:<k>` | skip this year's conversions that have not run (December for a bracket fill) | such a conversion is still ahead this year |

*Masks* (`action_masks()`, one boolean per action; `info["action_mask"]` the same):
`advance` is always legal; an edit is masked when its slot has no target in the household, when it sets the value in
force, when the lever does not allow it now, and when its slot was already edited this month. That last rule is what
ends every month's loop (at most one edit per slot, then only `advance`): masking only the value in force would not,
since a lever with three values could alternate forever. It costs nothing, as edits take no time. *An illegal edit*
(masked or out of range) is ignored and counts as `advance`, named in `info["illegal_edits"]` (`strict_actions=True`
raises), so an illegal choice never changes anything, it only ends the month early. *Rule policies* use
`env.step_month(edits)`, the month's edits as a list (an illegal one ends the list), then `advance`; `AsWritten`,
`FixedRule`, `Constant` and `ThresholdPolicy` give them (`month_edits`: their targets on the month's observation,
edits only where a target moved), `RandomPolicy` takes a random legal action every step, and
`YearlyReplay(policy)` plays a yearly rule-like policy monthly exactly as the yearly environment plays it (in each
year's first month, on `info["year_observation"]`, the yearly observation with marks over year starts only, and
`info["year_masks"]`; a yearly claim, which claims at the age reached that year in the birth month, is made in the
birth month).

*The observation* (`feature_names("month")`) is the 65 yearly features, with monthly definitions where the yearly one
reads a year end (the rule executor's measures at the start of the month: balances as of the end of last month, the
price level and the market's real level through last month, high-water marks over every month; the time features
by month; `prev_*` the settings in force; `roth_scheduled` and `claim_legal` for this month), then 11 month features
(`month_of_year`, `first_month_of_year`, `months_since_change`, `edits_this_month`, last month's real equity return
and inflation, the year-to-date real equity return, living spending and shortfall, and each adult's
`retire_legal`). The module docstring has each definition. *Rewards* are the yearly ones; `absolute` and
`paired_dense` pay a year's increment at the `advance` that closes the year. The spending grid is kept: a finer grid
is a separate question from timing, and keeping it lets the yearly and monthly environments be compared on the same
levers and the same saved rule format.

*More levers.* `EnvConfig(lever_providers=(...))` adds levers from a `LeverProvider`: a fixed layout of `EditSlot`s
(positional names stable across households, value tokens, one-way or not) bound per trial to a `BoundLevers` (each
slot's target or None, the setting in force, legality now, `apply`, features). Their edits follow the built-in ones
in the action space and their features follow the month features; the same masks, persistence and illegal-edit rule
apply.

*What the tests hold* (`tests/envs/test_spec_env_monthly.py`): monthly with no edits gives exactly `simulate_trial`'s
record; a yearly action sequence replayed as edits in each year's first month gives exactly the yearly environment's
record (spend, alloc, retire and roth; a claim edit in January claims at January's exact age, so a yearly claim is
replayed in the birth month), and `YearlyReplay` does for every lever; edits never move the economy digest or the
deaths; for each lever family the engine's month-level ledger is unchanged before the edit's month and changes from
it (spending a tenth lower from that month, growth at the new mix, benefits from that month, wages continuing past
the due month, no December conversion), and a retirement delay decided in January, May or the due month itself gives
the same record; masks after every edit, the edit loop's end, persistence, the illegal-edit rule (both interfaces,
strict and not), determinism whatever ran before; observations up to a month unchanged when later months' returns
change; January funding, market level, yearly observation and masks equal the yearly environment's; the reward
identities; `check_env`; and a provider's edits, masks, features and persistence.

**Households.** The environment plays the household it is given (`options={"spec": ...}`).
`life_model_gym.envs.sampled_env.SampledEnv` draws generated ones by the dataset generator's split rule, so `split="train"`
never sees a validation, test or held-out household; a path goes through `require_synthetic_source`.

**Policies** (`src/life_model_gym/baselines/policies.py`): `AsWritten`, `FixedRule` (conditional-step tokens such as
`spend:hh:-10@if-fundlt15`), `Constant`, `RandomPolicy` and `ThresholdPolicy` (spending by funding band, equity by age
and funding; a flat parameter vector with bounds for a derivative-free tuner). `evaluate_policy(policy, households,
n, profile, trial_root_seed=)` returns one paired difference per episode on common random numbers; its summary gives
standard errors over episodes and over households and a household-bootstrap interval. Each household gets `n`
futures of its own (`household_trial_seeds`: a SHA-256 hash of the root trial seed, the household and an index,
never a reference seed). Households that share an economy block meet the same economy path on the same trial seed,
so one seed list for every household would make their outcomes move together while the household bootstrap treats
them as independent; a seed list is still accepted for replaying given futures and warns (`SharedFuturesWarning`)
when it covers several households. Every policy evaluated with the same root meets the same futures on a household.
