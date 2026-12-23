# Live levers and the household action catalogue

This package makes household decisions **live**: an edit applied to a running model between two months, taking
effect from the month about to be simulated and persisting until changed. It holds:

- a [catalogue](#the-action-catalogue) of what a household can decide, read against the engine: what the engine
  models and where, whether a change in the middle of a run is well defined, what the plan vocabulary and the rule
  executor already have, each action's class, how much of it is in the household's hands, a value grid and target,
  and what blocks a live lever;
- the [lever registry](#the-interface) (`base.py`, `context.py`, `catalogue.py`, and `provider.py` for the decision
  environment) with thirty-two live families in one catalogue, each classed efficiency or preference
  (`catalogue.FAMILY_KINDS`, `families_of_kind`):
  - in `families.py`, the seven static families the rule executor does not run (`k401`, `ira`, `hsa`, `sweep`,
    `extra`, `prepay`, `order`) and `save`, `lump` (now also into a savings account, a fixed-income holding, a 529
    plan or a donor-advised fund) and `card`;
  - in `rule_families.py`, the five families the rule executor runs (`spend`, `alloc`, `claim`, `retire`, `roth`),
    carried out by the decision environment's own mechanics and extended beyond its grid (a glide path, retiring now
    or a few months later, conversions), and the per-account allocation `location`;
  - in `more_families.py`, the families that need no engine change: 529 saving
    (`college`), the 401(k)'s after-tax bucket (`aftertax`), spending lines (`line`) and planned purchases
    (`purchase`), withdrawal floors (`floor`), the self-employed plan rate (`sep`) and a pension's form (`pension`);
  - in `builder_families.py`, the nine families that build or remove engine objects through the engine's live entry
    point (`life_model.spec.live.apply_event`), all one-way and all preferences but `refi`: part time (`parttime`), a
    bridge job (`bridge`) and a return to work (`rework`), selling the home and renting (`sell`), downsizing
    (`downsize`), moving state (`state`), re-timing the spec's planned home purchase (`buy`), a home-equity draw
    (`heloc`) and a refinance at the market mortgage rate (`refi`, an efficiency family) (see
    [Work, housing and home equity](#work-housing-and-home-equity));
- a [driver](#the-driver) (`driver.py`) that runs a trial with a schedule of edits. What timing each lever is worth is
  [measured separately](lever_timing.md).

Every lever uses the engine's public objects, its own event
handlers or its live entry point (see [Engine use](#engine-use)). Of the families that need the household builder at
run time, nine are built; buying an annuity and a cash reserve are left out for want of an engine event that does
what the action means
([Builder-dependent families](#builder-dependent-families) says what each would need).

## The interface

```python
from life_model_gym.envs.levers import bind, run_schedule, Edit

levers = bind(model, spec_data)  # once per live trial, before the first month or between any two
levers.edits()  # [Edit("k401", "k401_1", "max,pre"), ...]: legal now, not already in force
levers.settings()  # {("k401", "k401_1"): "0,pre", ("order", "hh"): "dflt", ...}
levers.apply("k401:k401_1:max,pre")  # True: done; False: it restated the value in force
record, model, levers = run_schedule(spec, seed, {0: ["ira:adult1:roth"], 18: ["ira:adult1:off"]})
```

- **Edit** (`base.Edit`): `(family, target, value)` with the token `<family>:<target>:<value>`. Targets are the
  static vocabulary's (`src/life_model_gym/actions/steps.py`): a person id, `hh`, or an item's id / positional reference; the value is
  the family's parameters joined by commas. An edit whose value is on the static grid is the static step's token
  without its `@timing` (`Edit.step_token()` adds it back), so `k401:k401_1:10,pre` applied before the first month
  is `k401:k401_1:10,pre@now`.
- **Registry** (`base.REGISTRY`, `@register`): family name to a `LiveLever` subclass. A lever implements four
  methods: `targets()` (the household's targets of the family now, including items an event created since the
  start, such as a mortgage on a home bought in 2028), `legal_values(target)` (this month), `current(target)` (the
  value in force, read from the live model, so it reflects the spec's own events; None when what is in force is not
  on the grid) and `apply(target, value)`. A `one_time` family (`prepay`, `lump`) holds no setting: an edit acts once,
  in its month, and the family may be edited once a month per target (`lump`: several targets share one surplus).
- **Bound set** (`base.bind(model, spec_data, families=None)` returns a `LeverSet`): `edits(family=None)`,
  `settings()`, `legal(edit)`, `apply(edit)` (raises `IllegalEdit` for an edit not legal now; returns False for a
  value already in force), `apply_all(edits)`, `history` (`(month index, year, month, edit)` per applied edit).
  Nothing is legal while a stage is running or after the run has finished. Any number of edits may be applied in a
  month, in order; legality is re-read for each, so an earlier edit can make a later one illegal (two `lump` edits
  share the month's surplus). `legal_values(family, target)` gives every value `legal` accepts for a target in one
  pass (`written` included). The targets are read once per pause (`LiveContext.epoch()`: the months simulated, the
  stage running and the number of items the model holds; only a month's simulation can change them), and a target
  first seen is snapshotted then, before any edit of the pause; legal values are always read from the live model.
- **As written** (`base.WRITTEN`): the edit `<family>:<target>:written` puts a standing target's as-written setting
  back: the setting in force when the levers were bound (before the first month in the driver), taken as a snapshot
  of the objects themselves (the contribution plans into the accounts, with their amounts and rates, and the payroll
  elections; the savings policy; the extra principal; the order; the card's strategy). `edits()` offers it while
  another setting is in force; `written(family, target)` says whether it is. It is not legal for a contribution
  target the spec changes with a dated `change_contribution` or `stop_contribution` event (a snapshot would not
  replay the event). Restoring every edit in the month it was made gives the as-written record exactly, and
  restoring later equals the edit to the written grid value.
- **Timing.** An edit is applied at the decision point between months: before `model.step()` of month `m`, so in a
  January before the year-start stage. It acts from month `m`: a deferral reaches month `m`'s paycheck, a bank
  contribution and a prepayment happen after month `m`'s bills, an extra principal payment is made with month `m`'s
  bills, the sweep runs at that year's year end. It persists until another edit of the same `(family, target)`.
- **No future, no draws.** A lever reads balances, budgets, jobs, loans and the month's date; it never asks the
  economy for a year not yet simulated and never draws a random number, so every sequence of edits meets the same
  economy and the same deaths on one trial seed (`test_levers_driver.py` plays up to three random legal edits a
  month over eight-year runs and compares the economy digest, the deaths and the model's random-stream state).
- **Lever-ready spec** (`driver.lever_ready_spec(spec)`): the `ira`, `lump`, `save` and `sweep` levers route money
  into a traditional and a Roth IRA, or a brokerage account. When the household has none, the spec is given an
  empty one at the start, exactly as `compile_plan` opens one for an `ira` or `sweep` step (same ids,
  `<person>_<kind>`). An empty account changes no number: on all twenty households checked (and twelve in the fast
  suite) the as-written record is identical with and without them. Without the preparation the levers still bind;
  edits into a missing account are simply not legal.
- **For the decision environment** (`provider.py`). `src/life_model_gym/envs/spec_env.py` takes further levers from lever providers
  (fixed edit slots, value 0 the household as written). `RegistryProvider(families=None, slots=None, *,
  builtin=False, lever_ready=False)` is one over this registry, by duck typing (it imports nothing from `spec_env.py`):
  `K` slots `<family>:<j>` per family (`DEFAULT_SLOTS`, overridable) bound at the episode's start to the family's
  first `K` targets in spec order (targets past `K` are kept in `RegistryBound.surplus` and logged at debug level; a
  missing one is None, which the environment masks; an empty slot takes a target an event creates later); values
  `written` (or `none` for a one-way family) followed by the lever's grid, so tokens are stable (`k401:0=max,pre`);
  a setting off the grid reports index 0.
  - *Features* (`features.py`). A mask says an edit is allowed, not that it is wise: a 3% and a 9% mortgage are equally
    legal to refinance. So every slot adds to the observation whether it has a target, its setting, and the facts its
    decision rests on: `refi:0_rate_gap` and `_yearly_saving_to_costs`, `k401:0_unclaimed_match` and `_room`,
    `extra:0_rate` and `_spare_cash`, `retire:0_due` and `_delays`, and so on (`FEATURES` lists all thirty; `spend` and
    `order` have only their setting). They read what the household could look up between two months: no draw, no change
    to the model, nothing not yet simulated. Money is in years of written spending. They cost about 3% of a month.
  - *Families.* By default every registered family but the five the environment has built in
    (`BUILTIN_FAMILIES`: `spend`, `alloc`, `claim`, `retire`, `roth`), so no lever has two slots; `builtin=True` (or
    some of the five by name) adds them, for an environment whose `levers` leave them out (their slot names, such
    as `alloc:0`, would otherwise collide with the environment's, which the environment refuses) or for use outside
    the environment.
  - *Lazy legality.* A slot's legal values and its setting are read the first time the month asks for them and kept
    for the rest of the month; an applied edit forgets only the slots of the families it can change (its own and
    the lever's `affects`: `lump` slots share one surplus; a `spend` or `retire` edit forgets every slot, since a
    spending change moves the cash floors other families measure and retiring ends the contribution levers; an
    `alloc` edit forgets `location`). `tests/envs/test_levers_provider.py` holds, after random edits of every
    family, every slot's cached legal values and setting to what the levers say when asked afresh.
  - *Lever-ready episodes* (opt-in, `lever_ready=True`). The environment asks each provider for
    `prepare_spec(spec)` before it builds an episode (the only change to `spec_env.py`: a provider without the method,
    and a `RegistryProvider` without the option, leaves the spec untouched, so every existing configuration is
    byte-identical); with the option the episode is built from `lever_ready_spec(spec, families)`, so the `ira`,
    `lump`, `save`, `sweep` and `sep` slots have targets in every household.
  - *The whole catalogue.* `catalogue_env_config(rule_mode="registry", slots=None, **overrides)` (`catalogue.py`)
    returns the monthly `EnvConfig` with every family attached and lever-ready episodes: by default the
    environment's own `spend` slot (`levers="spend"`) and the registry's other thirty-one families, including
    `alloc`, `claim`, `retire` and `roth` with their values beyond the built-in grid (the environment's per-adult
    lever features then no longer follow those four, since they read its own executor; the slots' own features do);
    `rule_mode="builtin"` keeps
    the environment's five built-in families (`levers="all"`, with their features) and adds the registry's other
    twenty-seven. The nine work, housing, home-equity and refinance families have `DEFAULT_SLOTS` of two
    (`parttime`, `bridge`, `rework`: jobs and people) or one (the others), all one-way slots (value 0 `none`).

  `tests/envs/test_levers_provider.py` holds an episode with the provider and no edit to the plain monthly
  environment (and to `simulate_trial`), an edit through the environment in month `m` to this package's driver with
  that edit in month `m` (one case per family), the provider to pickling, and the masks to offering only edits the
  levers accept. Throughput (one process, caches warm
and no reference trial inside the timing, 10 training households x 2 futures over their full runs, no edit, on a
machine shared with other runs, so compare within the table only):

| Environment | Months/s | Of its plain environment |
|---|---|---|
| plain monthly (`levers="all"`) | 1,388 | - |
| with the provider, the first ten families, before the legality work (the earlier code patched back on) | 723 | 52% |
| with the provider, the first ten families | 1,160 | 84% |
| plain monthly (`levers="spend"`) | 1,408 | - |
| `catalogue_env_config()`: the whole catalogue, lever-ready episodes | 1,091 | 77% |

With the work, housing and home-equity families (the same design, a later run on the same
one machine, so compare within these three rows):

| Environment | Months/s | Of its plain environment |
|---|---|---|
| plain monthly (`levers="spend"`) | 1,549 | - |
| the catalogue without the eight families (twenty-two registry families, lever-ready) | 1,235 | 80% |
| `catalogue_env_config()`: the whole catalogue, thirty registry families | 1,196 | 77% |

A second run gave 1,493, 1,192 (80%) and 1,180 (79%): the eight families cost about 1 to 3% of the catalogue's
throughput with no edit.

With random legal registry edits (up to two a month, the invariant checker strict) the
first ten families ran 569 simulated months/s and 1,128 decisions/s (15,584 decisions, 7,724 edits) and the whole
catalogue 616 months/s and 1,229 decisions/s (15,669 decisions, 7,809 edits; with `rule_mode="builtin"` 582 and
1,156), each with no invariant error and no illegal edit. With the eight work, housing and home-equity families
(the same design): random edits of every registry slot ran 441 months/s and 878
decisions/s (15,636 decisions, 7,776 edits, 232 of them of the eight families: `state` 71, `bridge` 74, `rework` 52,
`buy` 13, `parttime` 10, `downsize` 8, `sell` 4; `heloc` has no target in the mix), and random edits of the eight
families' slots alone 105 months/s (10,938 decisions, 3,078 edits: `state` 2,316, `bridge` 544, `rework` 168,
`parttime` 20, `buy` 18, `sell` 8, `downsize` 4); each with no invariant error, no other error and no illegal edit.
Each such edit validates the whole spec through the live entry point (about 20 ms an edit, from the two runs),
which is why a run that moves state every other month is slow; with no edit they cost only their legality (the table
above). The whole-catalogue
run first failed once, in the `roth` lever, not these: a `p<share>` conversion from an IRA a surviving spouse had
inherited was refused by the live entry point's validator (the account is still the decedent's in the spec); such a
conversion now takes the life-event path the lever already used for an IRA without a spec id. Without the provider: `bind(model, spec_data)` once per episode,
  `levers.edits()` at each monthly pause and `levers.apply(edit)` per chosen edit; `settings()` is a ready
  observation of the standing choices. `REGISTRY` is the pluggable catalogue: a family added with `@register`
  appears in `bind` and the provider without other changes.

## The levers

Each lever below lists its values (a value not on the static grid is marked *live only*), its target, when it is
legal, what it does and when, how the year's mechanics treat a change in the middle of a year, and which
equivalence tests hold exactly. "Now-equivalent" means: a trial with the edit applied before the first month gives
the same `TrialRecord` as a trial of `compile_plan(spec, "<edit>@now")`, field for field, for every applicable step
of the family on the households tested (five households in the fast suite; twenty full runs, 400 steps, in the slow
test and once by hand). "Event-equivalent" means: a trial with the edit applied before month `m` gives the same record
as a trial of the spec carrying the engine's dated event for the action dated month `m`.

### `k401`: deferral rate and routing

- **Values**: `0,pre` (stop both buckets), `<6|10|15|max>,<pre|roth>`. **Target**: a 401(k) offered by a job of
  the person (`k401_1`, `john.401k`). **Legal**: the owner is alive and the plan's job is not retired.
- **Does**: the engine's `change_contribution` (the bucket's rate, or `max_out`) and `stop_contribution` (the other
  bucket) handlers, exactly the events `compile_plan` writes for `k401:...@age` / `@y`. The deferral is booked with
  the month's pay.
- **Mid-year**: the 402(g) limit is the year's; `max` is the percent of plan pay that reaches the room the year has
  left over the job's paychecks left (`Job401kAccount.election_percent`: the limit with the catch-up less the year's
  deferrals so far, over this month's and the later months' plan pay), re-derived every January, so `max` set in July
  still reaches the year's limit by December when pay allows, as the `ira` and `hsa` `max` plans do; the job's 402(g)
  room check stops deferrals at the limit. The employer match is paid per paycheck and,
  with the plan's true-up (the engine's default), topped up in December to the formula on the year's totals, so a
  mid-year change is matched on the year's deferrals. Pre-tax and Roth deferrals of one year land on one return.
  The engine's payroll true-up re-books a month whose election an events-stage handler changed; a live edit is made
  before the month's pay, so the pay is booked once at the new election, and the tests show the two give the same
  record.
- **Holds exactly**: now-equivalent (every grid step); event-equivalent in July (`15,roth`, `max,pre`, `0,pre` on
  two 401(k)s); an edit in January equals the compiled `@y<year>` step; the first ledger difference from the
  household as written is in the edit month's `pre_step`.

### `ira`: IRA kind

- **Values**: `trad`, `roth`, `off` (*live only*). **Target**: a U.S. person with an IRA of the kind (a lever-ready
  spec gives everyone with a job or business one of each). **Legal**: alive with a job or business not yet retired
  from.
- **Does**: contribute the year's IRA limit from the bank to the person's first IRA of the kind, through the
  engine's `stop_contribution` (every other IRA with a plan) and `change_contribution` (`max_out`) handlers. A plain
  monthly plan already on the chosen IRA is changed in place, as the event changes it; a plan with a window or only
  some months is replaced, as `compile_plan` replaces it. The contribution is made after the month's bills, within
  the cash left after the tax holdback.
- **Mid-year**: the limit is the year's and is shared by the person's traditional and Roth IRAs (`limit_group`), and
  contributions count to the calendar year (contributions made in January to April for the prior year are not
  modelled). A `max` plan spreads what the year's limit leaves over the remaining months, so a plan started in July
  contributes the year's whole limit by December when cash allows; a switch of kind mid-year starts a new plan whose
  own count is zero, but the shared room caps the year at the limit, so the switch front-loads the remaining room.
  The deduction and Roth phase-outs are year-end adjustments on the full year's income, whenever in the year the money
  went in; their MAGI includes the year's taxable Social Security benefits, in the order of Pub. 590-A's Appendix B
  worksheets (before the deduction for the deduction's MAGI, after it for the Roth limit's).
- **Holds exactly**: now-equivalent; event-equivalent in July for both kinds, and for a switch from traditional
  (January) to Roth (July) against the three events; January equals the compiled `@y<year>` step (a plan `start`
  window); first ledger difference in the edit month's `post_step`.

### `hsa`: HSA contributions

- **Values**: `max`, `0` (*live only*). **Target**: an HSA. **Legal**: the owner is alive, under 65 and working.
- **Does**: a `max_out` contribution plan into the HSA, through payroll while the person has a W-2 job (a §125
  deferral, out of wages and FICA) and from the bank otherwise, as the builder makes it from `compile_plan`'s plan;
  `0` is the engine's `stop_contribution`.
- **Mid-year**: the limit (self-only or family, with the 55 catch-up) is the year's for the months of HDHP coverage
  the HSA states (`hdhp_start` / `hdhp_end`: a twelfth a month; the last-month rule is not modelled, the engine has no
  testing period), and the plan contributes what it leaves over the remaining months, so a July start reaches the
  year's limit; a month the owner is entitled to Medicare (an owner with Medicare, from its eligibility age) is not
  eligible either. An edit starts contributions, not coverage: a household covered all year that starts in July is
  allowed the whole year's limit, as the law allows (a year's contributions can be made until the return is due); no
  generated household states a coverage window.
- **Holds exactly**: now-equivalent; January equals the compiled `@y<year>` step (two households); event-equivalent
  in July, on two households, against the dated `change_contribution` with `max_out` and `source: payroll` (the
  engine's event now takes a payroll source for an HSA). First ledger difference in the edit month's `pre_step`
  (payroll).

### `sweep`: the cash floor

- **Values**: `3`, `6`, `12` (months of written living spending), `off`. **Target**: a person with a bank account
  and a brokerage account. **Legal**: alive, with living spending.
- **Does**: a `SavingsPolicy` sweeping the person's cash above the floor into their first brokerage account once a
  year, after the year's taxes; `off` removes it. The floor is fixed when the edit is made: `n` months of the
  household's written living spending at that moment (every living member's base spending and active categorized
  lines, rounded to 100). Before the first month that is exactly the floor `compile_plan` writes (`n` months of the
  starting spending); later it follows the spending as it has grown, and an edit with the value in force does not
  refresh it (re-issue another value and back, or schedule the refresh, as the measurement's "refreshed each
  January" schedule does by editing every January).
- **Mid-year**: the sweep into a taxable account runs at the year end, after the settlement, with the policy in
  force then: an edit in any month of a year (December included, since the edit precedes December's stages) decides
  that year's sweep. The engine sweeps into a brokerage account with no allocation: it follows the equity return.
- **Holds exactly**: now-equivalent; a person without a sweep starting one in July equals a spec policy with the
  same floor and `start_year` that year; the first ledger difference is at that year's year end.

### `extra`: extra principal and payoff

- **Values**: `0`, `100`, `250`, `500`, `1000` (a month), `all` (*live only*: the remaining principal, paid with this
  month's payment). **Target**: a mortgaged home (the static family's), a car or student loan, and a mortgaged home
  an event buys later (by its id, from its purchase). **Legal**: the loan has principal, its home is not sold and its
  owner is alive; a mortgage with a prepayment privilege (lump-sum cap) is excluded, as the engine refuses extra
  principal on one.
- **Does**: sets the loan's `extra_principal_monthly`, which the engine pays with every month's scheduled payment
  through the household's bills (and so through the waterfall when cash is short). `all` pays the loan off this
  month; the loan then stops being a target.
- **Mid-year**: nothing annual but the interest: the year's interest (and the mortgage interest deduction) is what
  was charged month by month.
- **Holds exactly**: now-equivalent. No dated event sets extra principal (the static family has `now` only), so there
  is no event-equivalence; the first ledger difference is in the edit month.

### `prepay`: one-time mortgage prepayment

- **Values**: `50`, `100` (percent of surplus cash). **Target**: a mortgaged home, including one bought later.
  **Legal**: once a month per home, while the mortgage is open and anyone has living spending. One-time.
- **Does**: schedules the engine's `prepay_mortgage` event (its handler, `_prepay_mortgage`) for this month's last
  day, after the month's bills (`post_step`): it pays the fraction of the owner's bank cash above the tax holdback
  and a floor of six months of written living spending (fixed when the edit is made, as `sweep`'s floor).
- **Mid-year**: the tax holdback is last year's balance due until April plus this year's tax accrued and not yet
  withheld (`available_cash_after_tax`), so a prepayment in March leaves the coming April payment in the bank.
- **Holds exactly**: now-equivalent; event-equivalent in July, on a spec mortgage and on a mortgage an event takes
  out in 2028 (a target the static family cannot have).

### `order`: the withdrawal order

- **Values**: `dflt`, `roth`, `pretax`, `taxable` (the static grid). **Target**: `hh`. **Legal**: anyone alive.
- **Does**: sets the household's `Family.withdrawal_order`, which every payment unit reads when it pays: the month's
  bills from the edit month, and December's tax settlement with the order in force then. Required distributions,
  contribution plans and conversions are not waterfall draws and do not move.
- **Holds exactly**: now-equivalent. No dated event; on a household that first draws past cash in May 2047, an edit
  in May changes May's draws and an edit in June leaves May alone. **Finding**: on the first twelve training
  households over their full runs, changing the order from the start changed the record in only two (the waterfall
  rarely draws past cash: savings policies, pay, pensions and required distributions keep the bank funded).

### `save`: saving from pay into a brokerage account (no static family yet)

- **Values**: `0`, `5`, `10`, `15` (percent of the month's gross W-2 pay). **Target**: a person with a job and a
  brokerage account. **Legal**: alive with a W-2 job not retired from.
- **Does**: the engine's `change_contribution` with `pay_pct` into the person's first brokerage account (a bank-
  sourced plan, after the month's bills, within the cash left after the tax holdback); `0` is `stop_contribution`.
- **Mid-year**: no limit; the contribution is monthly.
- **Holds exactly**: from the start, equal to the spec's `contribution_plans` entry; event-equivalent in July, and a
  start-then-stop schedule equals the spec plan plus a dated `stop_contribution`.

### `lump`: one-time contribution from surplus cash (no static family yet)

- **Values**: `50`, `100` (percent of the owner's surplus cash). **Target**: a traditional or Roth IRA, an HSA, a
  brokerage account, the owner's other bank accounts (not a reserve, and not their first spendable bank, which pays
  the bills and is the source: in the generated mix a 3.5% savings account beside a checking account), a
  fixed-income holding (a CD, Treasury or bond fund: more of it at its own terms; an I bond is left out, its
  purchases being capped per year by the Treasury, which the engine does not model), a 529 plan, or a donor-advised
  fund. **Legal**: the owner is alive; for an IRA, working; for an HSA, under 65 and working; for a holding, not
  matured; the account has room this year (a 529: its annual and lifetime room); and the owner's bank cash above the
  floor, less what the month's earlier `lump` edits committed, is at least two units of money. Legality leaves the
  tax holdback out: the engine's projection behind it is now a pure read (a test holds reading it every month to the
  household as written), but it costs about 1.5 ms a person and month, more than the rest of the levers' legality,
  so reading it for every slot would cost the environment a quarter of its throughput; the amount includes it, so in
  a month whose holdback takes the whole surplus a legal edit moves nothing. One-time.
- **Does**: fixes an amount when the edit is made: the fraction of the owner's bank cash after the tax holdback, less
  six months of written living spending and less what earlier `lump` edits of the month committed, capped at the
  account's remaining room this year. The engine's `contribute` event (its `_contribute` handler) moves it in this
  month's events stage, after the month's income.
- **Mid-year**: an IRA or HSA contribution counts to the calendar year's room, so a January lump front-loads the year
  and a December lump fills what is left; a later `max` plan into the same account is capped by the same room.
- **Holds exactly**: equal to a dated `contribute` event of the same amount, in the first month (into a Roth IRA)
  and in July (a Roth IRA and a brokerage account; and on two other households a savings account, a Treasury and a
  529 plan). Direct giving is not a target: the
  engine's donations are yearly `Donation` agents built from the spec, so a one-off gift has no engine object a lever
  can fund (a donor-advised fund is the target that exists; no generated household has one).

### `card`: a credit card's payments (no static family yet)

- **Values**: `min`, `fixed` (the statement's `payment_monthly`; legal only when the card has one), `full`.
  **Target**: a credit card. **Legal**: the owner is alive.
- **Does**: sets the card's `payment_strategy`, which the engine reads for each month's payment with the bills.
- **Holds exactly**: from the start, equal to the spec's `payment_strategy` field (`minimum`, `full_balance`); the
  first ledger difference is in the edit month.

### `spend`: the spending level (preference)

- **Values**: `-20`, `-10`, `10`, `20` (percent of the written base; the decision environment's grid). **Target**:
  `hh`, when anyone has living spending. **Legal**: whenever the household's levers are (as the environment's slot).
- **Does**: the environment's `spend` slot: the rule executor's `spend` levels switched by `_switch` on the shared
  executor (`LiveContext.rule_levers()`), every living person's base spending the written base times
  `1 + pct/100`, rounded to cents when the change starts; `written` restores the written base scaled by what has
  happened to the changed base since (growth, schedule steps, `change_spending` events). **Affects**: every family
  (the cash floors of `sweep`, `prepay`, `lump` and `floor` are months of written spending).
- **Mid-year**: a budget is spent in twelfths, so a change acts from its month.
- **Holds exactly**: a registry edit in month `m` equals the environment's built-in `spend` edit in month `m`
  (through the environment and through the driver, legal in the same months), `-10` and `+20`; an edit and its
  `written` a year later equal the environment's; now-equivalent for `-10` and `20` against `compile_plan`.

### `alloc`: the allocation per person, and a glide path

- **Values**: `40`, `60`, `80`, `100` (percent equity; the environment's grid), `g100`, `g110`, `g120` (*live
  only*: a glide path, `N - age` percent equity, 20 to 100). **Target**: a person with an account that follows the
  economy at the start. **Legal**: always (as the environment's slot).
- **Does**: a level is the environment's `alloc` slot (the rule executor's `alloc` levels): every such account of the
  person gets the target allocation, rebalanced to it now and at each year end; `written` gives each account back its
  allocation at the start. A glide path sets the same accounts to `N - age` now and again each January, before the
  year-start stage, from the age then, through a self-renewing life event (one pending at a time, dropped by the next
  `alloc` edit of the person, which first gives the accounts back their allocation at the start). **Affects**:
  `location`.
- **Holds exactly**: equal to the environment's built-in edit in month `m` (`60` in August, `40` from the start);
  an edit and its `written` a year later equal the environment's; now-equivalent against `compile_plan`
  (`alloc:adult1:60@now`, `alloc:adult2:40@now`); a glide path over a one-year run equals the accounts'
  `allocation_pct` at `N - age`; each January the accounts hold `N - age` of that January's age.

### `location`: one account's allocation (asset location)

- **Values**: `0`, `40`, `60`, `80`, `100` (percent equity). **Target**: an account that follows the economy at the
  start (brokerage, 401(k), IRAs, HSA), of anyone, by its model key. **Legal**: the owner is alive and holds it.
- **Does**: the account's target allocation (`set_allocation`), rebalanced to now and at each year end; `written`
  gives it back its allocation at the start. The last allocation edit wins: an `alloc` edit of the owner (a level,
  `written`, or a glide path's January re-set) sets all the owner's accounts, this one included.
- **Holds exactly**: from the start, equal to the account's `allocation_pct`. No dated event sets an allocation.

### `claim`: claim Social Security now

- **Values**: `now`. **Target**: a person with a Social Security record who could claim earlier than planned within
  the run. **Legal**: alive, 62 to 70 by exact age, not yet paid benefits, and this month earlier than the planned
  claim (the environment's `claim` slot). One-time.
- **Does**: `SocialSecurity.claim()` at the exact age, through the executor's `claim_now`; benefits from this month.
- **Earliest month.** The first legal month is the engine's `SocialSecurity.earliest_claim_period`: the first month
  *throughout* which the person is 62 (20 CFR 404.311; an age is attained the day before the birthday), the month
  after the birth month, or the birth month itself for a birthday on the 1st or 2nd (the spec's optional
  `birth_day`; without it the month after). The lever and the environment's slot share this legality
  (`src/life_model_gym/envs/spec_env.py`, `claim_legal_month`); the test reads December 2027 for a November 1965 birth. The early
  reduction counts from that month.
- **Holds exactly**: equal to the environment's built-in edit (March 2028).

### `retire`: delay, retire now, or by months (preference)

- **Values**: `delay` (a year; the environment's grid), `d3`, `d6`, `now` (*live only*). **Target**: a person who
  works or whose retirement falls within the run. **Legal**: alive, not retired; `delay` in the months of the year the
  retirement is due up to and including its month (as the environment's slot); `d3` and `d6` while it is due within
  twelve months, all delays together at most `RETIRE_DELAY_CAP_YEARS` years; `now` while the person works. One-way.
  **Affects**: every family.
- **Does**: `delay` is the executor's `retire` lever (`_once`); `d3`/`d6` move the retirement by the executor's own
  `_move_retirement` to an age of an exact number of months, `months / 12` (the person's `retire` events dropped,
  the planned spending change at retirement re-dated); `now` schedules the engine's `retire` event (`_retire`) for this
  month's events stage, after this month's pay, drops the person's later `retire` events and moves the
  `retirement_spending_<person>` events to this month, as `retire:<person>@now` compiles. The claim does not move.
- **Fractional ages are safe.** The engine retires in the month `age_years_fractional >= retirement_age`, with
  `age_years_fractional = months_old / 12`; the lever sets `retirement_age` to `months / 12` with `months` the exact
  age in months, the same expression, so the comparison holds in exactly that month (and `get_period_at_age`
  rounds the age to nine decimals before taking the month). The tests hold delays of 3, 6, 9 and 12 months, made of
  `d3` and `d6` edits, to the first month without work being the planned one plus the delay, and `d3`/`d6` to the
  spec's `retirement_age` of 63.25 and 63.5.
- **Holds exactly**: `delay` equals the environment's built-in edit (in July and in November, the due month); `now`
  equals `compile_plan(..., "retire:<person>@now")` from the start and, in July 2027, the spec with a `retire` event
  that month and the spending change re-dated to it; `d3`, `d6` equal the spec's `retirement_age` (above).

### `roth`: skip this year's conversion, fill a bracket, or convert now

- **Values**: `skip` (the environment's grid), `b12`, `b22`, `b24`, `p25`, `p50`, `p100` (*live only*). **Target**:
  every adult. **Legal**: `skip` while a conversion of the person dated this year has not run (the environment's
  slot); the others while the person is alive, a U.S. person with traditional-IRA money; a bracket fill once a year,
  an amount once a month. One-way.
- **Does**: `skip` is the executor's `skip_roth_ahead` (a conversion the lever scheduled is skipped too); `b<rate>`
  schedules the engine's `convert_to_roth` event (the U.S. fragment's handler) with `fill_bracket_pct`, which runs in
  December before the year's taxes on the year's income; `p<share>` converts that share of one traditional IRA's
  balance (the largest), fixed when the edit is made, through the same event with `amount` and that IRA as `source`,
  in this month's events stage (pro rata to basis, ordinary income this year). From an IRA that owes a required
  distribution this year the engine's `convert_to_roth` first distributes what the year's distribution still lacks
  (taxed as the distribution, not converted) and converts the rest up to the amount, so a conversion is legal in any
  month.
- **Holds exactly**: `skip` equals the environment's built-in edit (April 2027, on conversions compiled from
  `roth:<person>:22,5@now`); `b22` in April equals the spec's `convert_to_roth` with `fill_bracket_pct: 22` that year;
  `p50` in April equals the same event with the amount and source that month; for a retiree past the distribution
  age, `p100` in March pays the year's distribution first, converts the rest and passes the invariant checker.

### `college`: saving into a 529 plan

- **Values**: `0`, `100`, `250`, `500` (dollars a month). **Target**: a 529 plan of a U.S. person. **Legal**: the
  owner is alive and holds it.
- **Does**: a bank-sourced contribution plan of `12 x monthly` a year whose window starts this month (a dollar plan
  spreads its year's target over the months left; the window prorates the first year, so the plan moves `monthly` a
  month rather than the year's amount squeezed into the months left), after the month's bills, within the cash left
  after the tax holdback and the plan's room; `0` is the engine's `stop_contribution`.
- **Holds exactly**: from the start and in July, equal to the spec's `contribution_plans` entry with that `start`.
  The state deduction (`plan_state`) is informational in the engine.

### `aftertax`: the 401(k)'s after-tax bucket

- **Values**: `0`, `5`, `10` (percent of plan pay). **Target**: a W-2 401(k) whose plan takes after-tax money (the
  spec gives it an after-tax election or balance, or the in-plan Roth conversion: a plan feature, not a choice; no
  generated household has one). **Legal**: the owner is alive and the job not retired.
- **Does**: the engine's `change_contribution` handler with `bucket: after_tax` and `pay_pct` (a payroll election,
  within the year's §415(c) limit); with the in-plan conversion each contribution lands in the Roth bucket. `0` is
  `stop_contribution` of the bucket.
- **Holds exactly**: in July, equal to the dated `change_contribution` event (a plan with the in-plan conversion);
  from the start, equal to the account's `after_tax_contrib_pct`.

### `line`: a spending line (preference)

- **Values**: `-50`, `stop`. **Target**: a categorized line of a living-spending budget (`<person>.<category>`; no
  generated household has one). **Legal**: the owner is alive and the line is active this year (or stopped by the
  lever).
- **Does**: `-50` halves the line's amount, `stop` ends it from this month (its `end_year` set to last year, put back
  by `written`); `written` scales a halved line back by the same factor, keeping the growth it had meanwhile.
- **Holds exactly**: from the start, equal to the spec's line at half its amount, and to the spec without the line;
  halving and `written` in the same month is the household as written.

### `purchase`: a planned purchase (preference)

- **Values**: `now`, `d1`, `d2`, `cancel`. **Target**: a `one_time_expense` or `recurring_expense` event of the spec,
  by its id. **Legal**: a payment of it is still ahead, once a month; `now` only for a one-time expense not due this
  month. One-way.
- **Does**: re-dates the scheduled life events (a year or two later, in the same month; `now`: this month) or drops
  every payment still ahead. A payment put past the run's last year is not made.
- **Holds exactly**: from the start, equal to the spec's event re-dated a year or two later, or to this month; in July,
  `now` equal to the event dated that month; `cancel` equal to the spec without the event.

### `floor`: withdrawal floors

- **Values**: `0`, `1`, `2` (years of written living spending, as it is when the edit is made, rounded to 100).
  **Target**: `roth` (tax-free), `pretax` (tax-deferred), `taxable`, when the household holds an account of the
  class. **Legal**: anyone alive with living spending.
- **Does**: sets the household's `Family.withdrawal_floors` for the class (kept for the others); the payment units
  read it whenever they pay, so from this month's bills and in December's settlement. Required distributions and
  conversions are not waterfall draws.
- **Holds exactly**: from the start, equal to the spec's `withdrawal_floors`. No dated event changes it.

### `sep`: the self-employed plan rate

- **Values**: `0`, `10`, `20`, `25` (percent of net self-employment earnings, within the year's limit). **Target**: a
  U.S. person with a business and no solo 401(k). **Legal**: alive, the business not retired.
- **Does**: the job's `plan_contribution_percent`, which the engine reads with December's business payment, into the
  job's SEP IRA (the person's first traditional IRA, attached when none is, as the builder attaches it).
- **Mid-year**: annual: an edit in any month of a year, December's included, decides that year's contribution.
- **Holds exactly**: an edit in January, July or December of the first year equals the spec's `sep_ira_contrib_pct`
  from the start; an edit in the next January does not (the first year goes without).

### `pension`: a pension's form of payment

- **Values**: `life`, `j50`, `j100`, `lump`. **Target**: a pension of the spec (not a survivor's stream). **Legal**:
  the first payment is still ahead (the owner is under the start age); `j50` and `j100` with a living spouse;
  `lump` for a vested pension.
- **Does**: sets the pension's election (`lump_sum`, `survivor_percent`, and for a joint form the `actuarial`
  survivor reduction, so the retiree's benefit falls to equal present value: a joint form with no reduction would
  be free). The engine reads the election when payments start, so an edit in any month before then is the plan's
  election made at the start.
- **Holds exactly**: from the start and ten months in, equal to the spec's `lump_sum_option`, `survivor_pct` and
  `survivor_reduction_pct` (`lump`, `life` and `j100`).

### Work, housing and home equity

The nine families of `builder_families.py` build or remove engine objects (a job, a home, a rental, a new loan) or
re-date the spec's own plan, through the engine's live entry point (`life_model.spec.live.apply_event`), which validates
the event as the spec would and schedules it for the month about to be simulated exactly as the builder compiles the
event dated that month. Each lever's `event(target, value)` is the spec event the edit applies, built from what the
model holds when the edit is made; the tests write that event into the spec dated the edit's month and hold the two
records equal. All but `refi` are **preferences** (`catalogue.FAMILY_KINDS`: an efficiency search takes only
`families_of_kind("efficiency")`) and all are **one-way** (`one_time`: no `written` value, one-way slots in the
provider; legal at most once a month per target). The numbers the household does not control (a job's pay, a sale price,
a rent, a home's price) are never a lever value: each is read from the simulation or set by a fixed convention, stated
below and identical in the live edit and the dated event.

#### `parttime`: cut a job to part time

- **Values**: `50`, `75` (percent of the base pay). **Target**: a W-2 job by its spec id (the spec's and those an
  event starts, not a lever's own job). **Legal**: once per job, while its owner is alive and it is not retired.
- **Does**: `change_job` with `salary_annual` = the share of the job's base salary when the edit is made (rounded to
  cents); the payroll true-up applies it to this month's pay and the job's raises apply to the new base after.
- **What does not scale**: the match is a percent of pay (it scales); a health premium, stock grants and a pension's
  own terms stay the job's as written, so part time here is somewhat too generous.
- **Holds exactly**: January and July 2027 (`50`, `75`) equal the dated `change_job`.

#### `bridge` and `rework`: a job after retiring

- **Values**: `bridge`: `30`, `50`; `rework`: `75`, `100` (percent of the last base pay); both `end`. **Target**: a
  person with a W-2 job in the run. **Legal**: alive, every job of the person retired (by age, a `retire` event or a
  layoff), under 70 (`bridge`) or 67 (`rework`), and no job started by either lever still running; `end` while the
  family's own job runs.
- **Does**: `change_job` with a `new_job`: a W-2 job of "Bridge employer <n>" (one name per job, numbered in the
  order they start: the engine's invariant checker tells a job's income apart by its employer), raises at the
  economy's wage growth, default withholding, no employer plan or health premium. `end` is `change_job` with
  `stop`. The person's retirement does not re-trigger (the engine retires jobs once, at the retirement age), so the job
  runs until `end` or death, except for a person laid off before the retirement age, whose jobs (this one too) retire
  at it (read from `Person.step`, not run).
- **Convention for the pay**: the share of the largest base salary among the person's own W-2 jobs, all retired, as
  the model holds it when the edit is made. A retired job's base keeps its raises (with `raise_pct: economy`, the
  economy's wage growth), so "the last pay" is the pay at leaving, indexed since. The offer itself is an assumption:
  such a job is taken to be available.
- **Holds exactly**: on a worker who retires in November 2028, `bridge:30` in January 2029, `bridge:50` in July 2029
  with `end` in January 2030, and `rework:100` in July 2029, each equal to the dated `change_job` events.

#### `sell`: sell the home and rent

- **Values**: `rent`. **Target**: an owned home by its spec id (the spec's and those an event bought). **Legal**: not
  sold, the owner alive, no scheduled spec event ahead sells it (the household's own plan decides then; `buy`
  re-times or cancels that plan), nothing done to it this month.
- **Does**: `move` with `sell_home` (the engine's sale: the home's simulated value, less the configured selling cost,
  6%; the mortgage and any line it secures paid off; the gain above the §121 exclusion taxed) and `new_rental`.
- **Convention for the rent**: `RENT_YIELD_PCT` = 5% of the home's simulated value a year (a price-to-rent ratio of 20;
  the value is last December's, as the engine appreciates homes at the year end), a twelfth a month, growing at the
  appreciation the economy assumes for homes, so the rent keeps pace with the rental value the objective gives the same
  home (it grew with inflation, a point a year less, in the measurements below). The engine has no rent series; this is a convention, the one the objective
  values an owned home's housing at (`life_model_gym.reward.objective.RENT_YIELD_PCT`, the one constant both use), so selling and
  renting the same home consumes the same housing and the sale's effect shows in wealth.
- **Holds exactly**: January 2027 (a mortgaged home) and July 2027 equal the dated `move`.

#### `downsize`: sell and buy a smaller home for cash

- **Values**: `50`, `75` (percent of the home's simulated value). **Target**, **legal**: as `sell`, and the sale's net
  proceeds (value less selling cost, mortgage and lines) cover the new price and the configured closing cost (2%).
- **Does**: `move` with `sell_home` and `buy_home`: a home whose price is its value (rounded to 100), bought outright
  (no mortgage), in the same state, its property-tax and insurance rates the old home's, its upkeep and HOA dues the
  old home's scaled by the share, growing with the economy. The price is the household's choice of a smaller home,
  not a market number: a home worth the price costs the price.
- **Holds exactly**: January 2027 (`50`) and July 2027 (`75`), two households, equal the dated `move`.

#### `state`: move to another state

- **Values**: `FL`, `TX` (the engine's no-income-tax state packs; Washington's is left out: its capital-gains excise
  is not modeled). **Target**: `hh`. **Legal**: the first living adult is a U.S. resident outside that state, the
  household owns no home (a home ties it to its state: sell it first), nobody works (a job is taken to stay where it
  is), nothing else done to the household this month.
- **Does**: `move` with `state` (the person and the spouse; part-year state returns that year). Rent and spending move
  unchanged; the cost of moving is not modeled.
- **Holds exactly**: January and July 2027 (a retired renter in North Carolina) equal the dated `move`; on two other
  retired renters (Illinois, New York; run by hand, not in the tests) the move equals the dated event and changes
  nothing (read as: those packs leave their retirement income untaxed).

#### `buy`: re-time the planned home purchase

- **Values**: `now`, `d1`, `cancel`. **Target**: a `move` or `buy_home` event of the spec with a home, by its id, while
  it is still scheduled. **Legal**: the buyer alive; `cancel` always; `d1` while the new date is within the run; `now`
  when the purchase is not due this month and the buyer's bank cash, with what the move's own sale would bring, covers
  the re-dated down payment and closing cost.
- **Does**: re-dates the scheduled event itself (as `purchase` does an expense): to this month (`now`), a year later in
  the same month (`d1`), or drops it (`cancel`: the whole planned move, so the rental or the home it would end
  stays). The built spec the live entry point validates later events against is updated to the same event, so a later
  sale of the home it buys is checked against the purchase's new date.
- **Convention for the price**: the home, its mortgage rate and term and its expenses are the spec's; the price, down
  payment and mortgage amount (and its `start_year`) are moved by the home's assumed appreciation over the shift,
  `(1 + g/100) ** (months/12)`: `g` is the home's own `value_growth_pct`, or, for a home that follows the economy, the
  economy's assumed mean home appreciation (`stochastic.home_appreciation_mean`, or `home_appreciation` in a fixed or
  path economy; never a year's draw). Upkeep and HOA dues stay the spec's amounts.
- **Holds exactly**: `now` in January 2027, `d1` and `cancel` in July 2027 (a renter planning to buy in 2028), and
  `d1` in July 2026 (a retired couple planning to sell and buy in 2027), each equal to the spec with the event
  re-dated (or without it).

#### `heloc`: draw on a home-equity line

- **Values**: `10`, `25` (percent of the line's undrawn credit when the edit is made). **Target**: a home-equity line
  the spec gives (no generated household has one; opening a line is not an event). **Legal**: the line's home not
  sold, its owner alive, at least two units of credit undrawn, once a month.
- **Does**: `heloc_draw` to the bank. A preference: borrowing to spend (efficient only to repay dearer debt).
- **Holds exactly**: January (`25`) and July 2027 (`10`), on a generated household given a line of 60,000 at 8.5%,
  equal the dated `heloc_draw`.

#### `refi`: refinance at the market rate

- **Values**: `keep` (the loan's remaining months), `15`, `30` (years). **Target**: an owned home with a mortgage, by
  its spec id (the spec's and those an event bought). **Legal**: the home not sold, its owner alive and a U.S. person,
  a balance left, once a month, and the mortgage *seasoned*: at least `REFI_SEASONING_MONTHS` = 12 months since the
  lever last refinanced it and, for a home bought in the run, since the purchase (a lender's seasoning of a
  rate-and-term refinance is commonly six to twelve months; twelve also keeps a policy from paying closing costs on one
  loan more than once a year).
- **Does**: `refinance` of the home's mortgage without `rate_pct`, so the engine takes the economy's market mortgage
  rate of this month (`economy.mortgage_rate(year, month)`, rounded to a thousandth of a percent), exactly as the dated
  spec event does; no cash out; closing costs the engine's configured `housing.closing_cost_percent` (2%) of the
  balance when the edit is made, rolled into the new loan (`finance_costs`), so no cash is needed. The engine has no
  refinance-specific closing cost; the purchase closing cost is the configured number it holds.
- **The rate is never chosen**, and legality does not ask whether the market is below the loan's rate: whether a
  refinance pays is left to the caller (with financed costs and a reset term, "a point below" is a rule of thumb, not a
  law). `RefiLever.rate_gap(home)` gives the loan's quoted rate less *last month's* market quote
  (`builder_families.market_mortgage_rate`) for a rule to condition on; last month's, because this month's quote
  moves with this month's bond return, and in a January pause the new year is not yet resolved (resolving it early
  would move its draws; a test holds reading the gap every month to the household as written). The observation
  carries it (`refi:0_rate_gap`).
- **Class**: efficiency. With no cash out, a refinance finances the same life differently: the household chooses only
  the term. One-way: a refinance is a new contract.
- **Holds exactly**: January 2027 (`keep`, `15`) and July 2027 (`30`, `keep`), on three generated households with
  mortgages (at 2.9%, 7.1% and 3.7%), equal the dated `refinance` without `rate_pct`; the new quoted rate equals the
  month's market rate and a 30-year term leaves 359 payments after the first.

**Random edits.** `test_levers_builder.py` plays random legal edits of the nine families, up to two a month, on
four households over five years with the invariant checker strict (no violation); the environment smoke runs above
predate `refi`.

## The driver

`run_schedule(spec, seed, schedule)` runs one trial with `schedule` either `{month index: [edits]}` (month 0 is the
first simulated month) or a callable given the `LiveTrial` before each month and returning that month's edits. It
returns `(TrialRecord, model, levers)`. `src/life_model_gym/reward/trials.py` has no per-month hook, so `driver.LiveTrial` writes the
month loop the way `src/life_model_gym/envs/spec_env.py`'s `_TrialRun` does, with its own copies of the record helpers (so a change to
the private helpers of `trials.py` cannot break it silently). A trial with no edit is held to `simulate_trial`'s
record, field for field and JSON for JSON, on six households (two full runs).

`checks.first_divergence(model_a, model_b)` gives the `(year, month, stage)` of the first ledger entry in which two
trials differ, the check the timing tests use; `checks.record_diff` names the record fields that differ.

## Engine use

No engine file changed. Where the engine has a dated event for an action the lever calls that event's handler from
`life_model.spec.events`: `_change_contribution` and `_stop_contribution` (`k401`, `ira`, `hsa` stop, `save`),
`_prepay_mortgage` (`prepay`, as a scheduled `LifeEvent`) and `_contribute` (`lump`, as a scheduled `LifeEvent`).
A handler takes the household builder; it reads only `builder.built` (the id-to-agent map the model keeps after the
build as `model.household`) and `builder.model`, so `context._HandlerHost` passes that pair. The event object is the
spec event built with `model_construct`. Further handlers: `_change_contribution` with the `after_tax` bucket (`aftertax`), and the U.S. fragment's
`convert_to_roth` handler (`life_model.countries.us.spec_builders._convert_to_roth`, for `roth:b<rate>`, given a host
that answers `item(key)` as the fragment's event context does). `retire:now` and `roth:p<share>` go through the
engine's public live entry point, `life_model.spec.live.apply_event` (the `retire` and `convert_to_roth` events
dated this month). These are private functions: the equivalence tests would
fail on any change to them, but a public entry point is sturdier (see [Engine gaps](#engine-gaps)). The five
rule-executor families call the decision environment's own `life_model_gym.envs.spec_env._Levers` (a `RuleExecutor`), one per trial,
bound as the environment binds it, so they share its code rather than repeat it. The other levers set public engine
objects: `ContributionPlan` (`hsa`; `college`, with a `start` window), `SavingsPolicy` (`sweep`),
`Loan.extra_principal_monthly` (`extra`), `Family.withdrawal_order` (`order`) and `Family.withdrawal_floors`
(`floor`), `CreditCard.payment_strategy` (`card`), an account's `set_allocation` (`location`, a glide path),
`SpendingLine.amount` and `end_year` (`line`), a scheduled `LifeEvent`'s `year` and `set_date` (`purchase`, and
`buy`, which also swaps in the re-dated spec event and updates `model.household.spec` to match),
`Job.plan_contribution_percent` and `sep_account` (`sep`) and `Pension.lump_sum`, `survivor_percent` and
`survivor_reduction` (`pension`). A `prepay`, `lump`, `roth`, `retire` or glide-path edit in a household with no
dated events creates the model's `LifeEvents` schedule, as the builder would. The work, housing and home-equity
families but `buy` apply their spec event through `life_model.spec.live.apply_event` (`change_job`, `move`,
`heloc_draw`).

The builder object itself is not kept after the build (only `model.household`), so a handler that calls the
builder's construction methods (`build_job`, `build_home`, `build_account`, `build_rental`, `build_insurance`,
`spending_budget`, `event_schedule`) cannot be called live this way: that is the gap behind several actions below.

## The action catalogue

How to read the columns:

- **Engine**: whether the simulator models the action and where (spec field, event, policy; file and symbol). Paths
  are under `src/life_model/`.
- **Mid-run**: whether changing it in the middle of a run is well defined (**yes**, **annual**: only at a year
  boundary, or **no**), and what the engine does when the corresponding event fires in a month.
- **Have**: the static family of `src/life_model_gym/actions/steps.py` (`static: k401`) and whether it is live: `rules` (the rule
  executor, yearly), `lever` (this package), or `-`.
- **Class**: **E** efficiency (finances the same life better), **P** preference (changes how much is spent, how long
  anyone works, or how they live), **N** not a recommendation (things that happen, never advice).
- **Control**: **full** (in the household's hands) or **option** (the outcome is not), with what would have to be
  assumed.
- **Grid · target**: a proposed discrete grid and what it targets.
- **Lever**: difficulty and risk of a live lever, and any engine gap.

Marks: ✔ = verified by running code in this work (a lever with its tests, or a measured fact); everything else was
read from the code, not run.

### Work and earning

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| W1 | Retire earlier ✔ | yes: `retirement_age`, `retire` event (`spec/events.py:_retire`: jobs retire, `retirement_triggered`) | yes: the event retires every job in its month | static: retire; **lever** (`retire:now`) | P | full | now · person | done: the engine's `retire` event this month, the planned spending change moved with it; the claim does not move |
| W2 | Retire later (work longer) ✔ | yes: `retirement_age` | yes until the job ends; a job that ended cannot restart | static: retire@age; rules; **lever** (`retire:delay`, `d3`, `d6`) | P | option: assumes the employer keeps the job at the written pay path (reasonable for a few years) | delay one year, 3 or 6 months · person | done: by exact months of age (no month slips) |
| W3 | Phase down to part-time ✔ | partly: `change_job` with `salary_annual` (`_change_job`: `job.salary.base`) | yes: the payroll true-up applies a salary change from its month | **lever** (`parttime`) | P | option: assumes the employer agrees and pay scales with hours; the new base is the share of the base when the edit is made | 50%, 75% of base pay · job | done: `change_job` through the live entry point, one-way; a health premium, stock grants and a pension's terms do not scale (too generous) |
| W4 | Bridge job after retiring ✔ | partly: `change_job` `new_job` (`builder.build_job`) | yes as an event | **lever** (`bridge`) | P | option: the pay of a job not yet offered, taken as a share of the last base pay (the largest retired W-2 base, as the model holds it, raised since) | 30%, 50% of last pay, end · person | done: `change_job` `new_job` / `stop` through the live entry point; legal once every job retired, under 70, one at a time |
| W5 | Return to work ✔ | partly: as W4 | yes as an event | **lever** (`rework`) | P | option: as W4 | 75%, 100% of last pay, end · person | done: as W4, under 67 |
| W6 | Change jobs (raise, new employer) | yes: `change_job` | yes | - | P | option: the offer is not the household's (pay, plan, match) | not gridded | leave out: an outcome, not a lever |
| W7 | Start or stop self-employment | partly: `self_employment` (built at the start; `Job(kind="self_employed")`) | no: no event starts or stops a business | - | P | option: profit | - | gap: no event; leave out |

### Spending

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| S1 | Spending level ✔ | yes: `Spending.base`, `change_spending` (`_change_spending`) | yes: a budget is spent in twelfths | static: spend; rules; **lever** | P | full | -20, -10, 10, 20% · hh | done: the environment's own spend levels |
| S2 | Cut or add a spending category ✔ | yes: `spending.categories` (`people/person.py:SpendingLine`, start/end years, `essential`) | yes: a line's amount is read monthly | **lever** (`line`) | P | full | -50%, stop · line | done; no generated household has a line |
| S3 | Make a planned purchase ✔ | yes: `one_time_expense` (`spending.add_expense`) | yes | **lever** (`purchase:now`) | P | full | now · hh | done |
| S4 | Defer a planned purchase ✔ | yes: the scheduled `LifeEvent` (re-dated as rules re-date retirement spending) | yes | **lever** (`purchase:d1`, `d2`) | P | full | 1, 2 years · event | done |
| S5 | Cancel a planned purchase ✔ | yes: drop the scheduled `LifeEvent` | yes | **lever** (`purchase:cancel`) | P | full | cancel · event | done; within reason only for discretionary costs (a car that must be replaced cannot be cancelled forever) |
| S6 | Spending path with age | yes: `spending.schedule` (age, percent) | annual in effect | - | P | full | - | covered by S1 edits |

### Saving

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| V1 | 401(k) rate ✔ | yes: `Job401kAccount.set_election`, `ContributionPlan` (`policies.py`), `change_contribution` | yes (payroll true-up) | static: k401; **lever** | E | full | 0, 6, 10, 15, max · 401(k) | done |
| V2 | 401(k) pre-tax / Roth routing ✔ | yes: buckets | yes; one return holds both | static: k401; **lever** | E | full | pre, roth · 401(k) | done |
| V3 | After-tax 401(k) and in-plan conversion ✔ | yes: `after_tax_contrib_pct`, `in_plan_roth_conversion` (`countries/us/agents/job401k.py`) | yes (415(c) annual) | **lever** (`aftertax`) | E | full where the plan offers it | 0, 5, 10% · 401(k) | done: the `after_tax` bucket through `change_contribution`; legal only where the plan takes after-tax money (no generated plan does) |
| V4 | IRA kind and amount ✔ | yes: IRA kinds, shared `limit_group` (`countries/us/agents/base.py`) | yes (annual room) | static: ira; **lever** (`ira`, `lump`) | E | full | trad, roth, off · person | done |
| V5 | Backdoor Roth | partly: nondeductible contributions through the phase-outs (`countries/us/tax/household.py`), `convert_to_roth` | annual (December conversion) | - | E | full | yes/no · person | read only: `convert_to_roth` applies the pro-rata basis ratio (`ira_basis_ratio`); a backdoor is `lump` into a traditional IRA then `roth:p100`, which no test runs |
| V6 | HSA ✔ | yes: `HealthSavingsAccount`, payroll plan (`people/person.py:payroll_contribution_plans`) | yes; limit not prorated by coverage months | static: hsa; **lever** | E | full | max, 0 · HSA | done |
| V7 | 529 saving ✔ | yes: `Plan529`, bank `ContributionPlan`, `change_contribution` | yes | **lever** (`college`) | E (for a planned college cost) | full | 0, 100, 250, 500 a month · 529 | done: a dollar plan with a `start` window; state deduction (`plan_state`) informational |
| V8 | Taxable saving rate ✔ | yes: bank `ContributionPlan` with `pct_of_pay` into a brokerage | yes | **lever** (`save`) | E | full | 0, 5, 10, 15% · person | done |
| V9 | Cash floor and sweep ✔ | yes: `SavingsPolicy` (`policies.py:SweepRunner`) | yes: runs at the year end | static: sweep; **lever** | E | full | 3, 6, 12 months, off · person | done |
| V10 | One-off transfer into an account ✔ | yes: `contribute` (`_contribute`, `policies.move_from_bank`) | yes | **lever** (`lump`) | E | full | 50, 100% of surplus · IRA, HSA, brokerage, bank, holding, 529, DAF | done; other sources than the bank (brokerage to IRA) are not an event: gap |
| V11 | Cash to a higher-yield bank or a CD / Treasury ✔ | yes: `contribute` into a bank (a transfer) or a `FixedIncomeHolding` (a purchase) | yes | **lever** (`lump`) | E | full | 50, 100% of surplus · bank, holding | done: `lump` into a savings account or more of a CD, Treasury or bond fund (not an I bond) |
| V12 | SEP / solo 401(k) ✔ | yes: `sep_ira_contrib_pct` (`countries/us/spec_builders.py`), paid in December on the year's profit | annual | **lever** (`sep`) | E | full | 0, 10, 20, 25% · business | done: a December decision for the year |
| V13 | ESPP participation | yes: `StockPlan.espp_contribution_pct`, purchase months | annual: by offering period | - | E | full | 0, 5, 10% · job | medium; read only |
| V14 | Equity compensation disposition (sell or hold) | yes: `StockPlan.disposition`, `espp_disposition` | yes | - | E (diversification, given risk preference) | full | sell, hold · job | easy; read only |
| V15 | Earmarked cash reserve | yes: `reserve_cash` (`account/cash_reserve.py`) | yes | - | E | full | 3, 6 months · bank | **left out**: the engine's earmark is never drawn to pay bills until its release date, so as an emergency fund it means the opposite; the cash floors (`sweep`, `floor`) are the emergency fund (engine gap 14) |

### Investing

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| I1 | Allocation per person ✔ | yes: `set_allocation` (`base_classes.py`), yearly rebalance | yes (a target the account rebalances to at the year end) | static: alloc; rules; **lever** | E | full | 40, 60, 80, 100% equity · person | done: the environment's own alloc levels |
| I2 | Allocation per account (asset location) ✔ | yes: per-account `allocation` | yes | **lever** (`location`) | E | full | 0, 40, 60, 80, 100% equity · account | done; the last allocation edit wins |
| I3 | Glide path ✔ | yes: repeated I1 / I2 | yes | **lever** (`alloc:g<N>`) | E | full | N - age, N in 100, 110, 120 · person | done: re-set each January by a self-renewing life event |
| I4 | Rebalancing frequency | no: the engine rebalances yearly | no | - | E | - | - | gap: no choice in the engine; leave out |
| I5 | Cheaper funds | partly: `expense_ratio_pct` | yes, but switching funds in a taxable account would realize gains, which nothing models | - | E | full | - | gap: no sale-and-rebuy action |
| I6 | Tax-loss harvesting | no: FIFO lots, no specific identification, no wash-sale rule (`account/brokerage.py` docstring: any harvesting strategy would overstate its benefit) | no | - | E | full | - | gap; leave out until lot selection and §1091 exist |
| I7 | Gain harvesting in a low-income year | no: no "sell and rebuy" action | no | - | E | full | - | gap, as I5 |

### Debt

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| D1 | Extra principal ✔ | yes: `Loan.extra_principal_monthly` (`base_classes.py`) | yes | static: extra; **lever** | E | full | 0, 100, 250, 500, 1000 · loan | done |
| D2 | Lump-sum payoff ✔ | yes: a payment above the balance is clamped (`make_payment`) | yes | **lever** (`extra:all`) | E | full | all · loan | done |
| D3 | Mortgage prepayment ✔ | yes: `prepay_mortgage` (`housing/home.py:prepay_surplus`, after the bills, last day) | yes | static: prepay; **lever** | E | full | 50, 100% of surplus · home | done |
| D4 | Refinance ✔ | yes: `refinance` (`_refinance`: `loan.refinance(rate, term, costs, cash_out)`); without `rate_pct`, the economy's `mortgage_rate` of the month | yes | **lever** (`refi`) | E | option: the rate is the market's, read from the economy's series, never chosen; closing costs the configured 2% | keep the term, 15, 30 years · home | done: no cash out, costs financed, 12 months' seasoning; no rate rule in legality (`rate_gap` exposed) |
| D5 | Home-equity draw ✔ | yes: `heloc_draw` (`_heloc_draw`) on a line in the spec | yes | **lever** (`heloc`) | P (borrowing to spend; E only to repay dearer debt) | full when the line exists | 10, 25% of the undrawn credit · line | done for a line the spec gives (none in the generated mix); opening a line is not an event (engine gap 13) |
| D6 | Which debt first | yes: per-loan extra principal | yes | static: extra (one loan per step) | E | full | - | covered by D1/D2 per loan |
| D7 | Credit card payments ✔ | yes: `CreditCard.payment_strategy` (`debt/credit_card.py`) | yes | **lever** (`card`) | E | full | min, fixed, full · card | done |
| D8 | Student loan repayment plan | yes: `repayment_plan` (standard, Repayment Assistance Plan) on `StudentLoan` | unverified: the income-driven payment is recomputed from income; a switch mid-year was not read | - | E | full for federal loans | standard, RAP · loan | medium; read only |
| D9 | Bridge loan | yes: `draw_bridge`, `repay_bridge` (`debt/bridge.py`) | yes, dated | - | P (part of a move) | option | - | leave with housing |

### Housing

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| H1 | Buy a home ✔ | yes: `buy_home`, `move.buy_home` (`builder.build_home`) | yes as an event | **lever** (`buy`, the spec's planned purchase only) | P | option: the home, price and mortgage are the spec's; a re-dated price moves by the assumed mean appreciation | now, a year later, cancel · planned event | done for a purchase the spec plans (re-dated in the schedule); a home the spec does not define is left out: its price, rate and the home itself would be invented |
| H2 | Sell a home ✔ | yes: `sell_home` (`_sell_home` → `Home.sell`: the model's value less selling costs) | yes | **lever** (`sell`) | P | option: the sale price is the model's appreciated value and a buyer is assumed | sell and rent · home | done: `move` with `sell_home` and `new_rental` (H4); not legal for a home the spec's own plan sells |
| H3 | Downsize ✔ | yes: `move` with `sell_home` and `buy_home` | yes as an event | **lever** (`downsize`) | P | option: the sale as H2; the new home's price is its value (the household's choice of size) | 50%, 75% of the value, cash · home | done: legal when the proceeds cover the price and closing cost |
| H4 | Rent instead of own ✔ | yes: `move` with `new_rental` (`builder.build_rental`) | yes as an event | **lever** (`sell:rent`) | P | option: the rent, a fixed convention of 5% of the home's simulated value a year | with H2 · home | done with the sale; the objective values the owned home's housing at the same rent convention |
| H5 | Move state ✔ | yes: `move` `state` (`Person.move`; part-year state returns, `countries/us/tax/state.py`) | yes: part-year returns | **lever** (`state`) | P | full (the cost of moving is not modeled) | FL, TX · hh | done: legal once nobody works and no home is owned |
| H6 | Move abroad | yes: `move` `country` | yes | - | P | full | - | leave out (this package is U.S.-only) |

### Retirement income

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| R1 | Claim Social Security ✔ | yes: `claim_social_security` (build-time age), `SocialSecurity.claim(age)` (`countries/us/agents/social_security.py`) | yes (rules claim in a January) | static: claim; rules; **lever** | E | full | now · person | done; the earliest month is the first month the person is 62 throughout (the month after the birth month without a `birth_day`) |
| R2 | Claim another public pension | yes: `claim_public_pension` (`PublicPensionClaim`) | no: the claim age is a build-time input | - | E | full | - | gap for a live claim (no runtime claim call verified) |
| R3 | Pension form (annuity or lump sum; survivor option) ✔ | yes: `Pension(lump_sum=, survivor_pct=, survivor_reduction_pct=)` (`account/pension.py`) | unverified: decided at the start age; a change of the attributes before it was not read | **lever** (`pension`) | E (with longevity risk) | full | life, joint 50, 100% (actuarial), lump sum · pension | done: the election is read when payments start |
| R4 | Buy an annuity | partly: `Annuity` accounts (`insurance/annuity.py`); the engine prices a payout from the balance (`calculate_annuity_factor`: the life table and the configured 3% rate) | no: no event funds one from the bank | - | E (insurance against longevity) | option: the price (the engine's own pricing has no insurer's load) | - | **left out**: the validator refuses `contribute` into an annuity and `add_account`'s balance is money from nowhere (engine gap 12) |
| R5 | Roth conversions ✔ | yes: `convert_to_roth`, `RothConversionPolicy` (`countries/us/policies.py`) | annual (December, before the year's taxes) | static: roth; rules; **lever** (`skip`, `b<rate>`, `p<share>`) | E | full | fill 12, 22, 24% this year, convert 25, 50, 100% now, skip · person | done: the engine's `convert_to_roth` event |
| R6 | Withdrawal order ✔ | yes: `Family.withdrawal_order` (`people/payment_unit.py`) | yes | static: order; **lever** | E | full | dflt, roth, pretax, taxable · hh | done; rarely matters on generated households (see the `order` lever) |
| R7 | Withdrawal floors per source ✔ | yes: `Family.withdrawal_floors` (setter) | yes | **lever** (`floor`) | E | full | 0, 1, 2 years of spending · roth, pretax, taxable | done |
| R8 | Required distributions | yes: `_take_required_min_distribution` (401(k), IRAs) | yes | - | N | - | - | the law, not a choice |

### Insurance

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| N1 | Life insurance: buy | yes: `LifeInsurance` (`insurance/life_insurance.py`) from the spec, premium an input | no: needs the builder | - | E (risk reduction) | option: insurability and price (premiums are inputs; no underwriting) | - | blocked: builder and pricing; leave out |
| N2 | Life insurance: drop | yes: `lapse_policy()` | yes | - | E | full | lapse · policy | easy; only meaningful with a survivor objective, which the utility does not value beyond the estate |
| N3 | Disability insurance | yes: general policy `disability`, `disability` event pays a claim | partly: drop by `cancel_policy()`; a purchase needs the builder | - | E | option: insurability | drop · policy | drop is easy; the value is the disability risk, which the generator does not draw (disability is a dated event) |
| N4 | Long-term care insurance | yes: `ltc` policy, `healthcare.long_term_care` | partly: as N3 | - | E | option: underwriting | drop · policy | as N3 |
| N5 | Umbrella | yes: `umbrella` policy (premium only) | yes | - | E | full | - | leave out: no liability event is modelled, so it can only cost |
| N6 | Health plan choice (HDHP + HSA, marketplace tier) | yes: health policy fields, marketplace credit (`countries/us/tax/ptc.py`) | annual (open enrollment) | - | E | full in open enrollment | plan A/B · person | hard: a January-only choice between plans the spec does not list |

### Taxes and giving

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| T1 | Withholding | yes: `PayrollDeductions(withholding=)` W-4 / flat (`countries/us/payroll.py`) | yes (per paycheck) | - | E (cash timing only) | full | W-4 default, +5% · job | low value: refunds earn nothing and underpayment penalties (Form 2210) are small |
| T2 | Estimated payments | yes: `EstimatedPayments` (safe harbor, current year) | yes: quarterly payments | - | E | full | safe harbor, current year · person | low value, as T1 |
| T3 | How much to give | yes: `Donation` agents (`charity/donation.py`: amount, years) | annual (given in January) | - | P | full | - | preference |
| T4 | Give appreciated stock or a QCD instead of cash | yes: `donation_type` cash, stock, qcd | annual | - | E | full | cash, stock, qcd · donation | easy (`Donation.donation_type`), legality: stock needs a brokerage, QCD 70½ and an IRA |
| T5 | Donor-advised fund (bunching) ✔ | yes: `DonorAdvisedFund`, `contribute` into it | yes | **lever** (`lump` target) | E (given the giving) | full | bunch 2, 3 years · DAF | target done; bunching needs the DAF's grants to replace the yearly donation (no generated household has a DAF) |
| T6 | Filing status (separately or jointly) | yes: marriage `filing_status`, `TaxSystem.pays_separately` | annual (the return's status is the year's) | - | E | full | joint, separate · marriage | medium: a year's election |

### Education and family

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| F1 | College funding level | yes: `Child.college_cost_annual` | yes before college | - | P | full | 50, 100% · child | preference |
| F3 | Gifts to family | partly: trusts (`Trust`), no gift to a person | no | - | P | full | - | gap; preference |
| F4 | Marriage, divorce, children, death, disability | yes: events (`marry`, `divorce`, children in the spec, `die`, `disability`) | yes | - | N | - | - | never advised |

### Also routinely considered

| # | Action | Engine | Mid-run | Have | Class | Control | Grid · target | Lever |
|---|---|---|---|---|---|---|---|---|
| X2 | Medicare premium (IRMAA) and ACA credit cliffs | yes: Medicare premiums, the premium tax credit | annual (on the year's income) | - | E | full | - | covered by conversions, the order and the timing of withdrawals |
| X3 | Medicaid planning | partly: `healthcare.medicaid` switch | no | - | N | - | - | leave out: legal eligibility planning, not something to advise from a simulation |
| X4 | Reverse mortgage | no | no | - | E | option | - | gap |
| X5 | Estate documents, beneficiaries | partly: beneficiaries on policies and trusts | no | - | P | full | - | leave out |

### Headline counts

Counted from the rows above (77 distinct actions; the 529 under family, harvesting under taxes and the emergency fund
are the rows V7, I6/I7 and V9/R7):

- **The engine models** 73: 63 fully and 10 partly (W3-W5, W7, V5, I5, R4, F3, X3, X5); **not modelled**: 4
  (I4 rebalancing frequency, I6 tax-loss harvesting, I7 gain harvesting, X4 reverse mortgage).
- **Mid-run**: 52 well defined in any month, 2 partly (N3, N4: a policy can be dropped, not bought), 10 only at a
  year boundary (S6, V5, V12, V13, R5, N6, T3, T4, T6, X2), 11 not at all (no event, or a build-time input), 2 not
  verified (D8, R3).
- **Class**: 49 efficiency, 25 preference, 3 not a recommendation (R8 required distributions, F4 the life events,
  X3 Medicaid planning).
- **Have**: 41 rows live through this package's thirty-two families (W1-W5, S1-S5, V1-V4, V6-V12, I1-I3, D1-D5,
  D7, H1-H5, R1, R3, R5-R7, T5; H1 for a purchase the spec plans only), 6 of them also through the rule
  executor (W1, W2, S1, I1, R1, R5); 15 rows have a static family (W1, W2, S1, V1, V2, V4, V6, V9, I1, D1, D3, D6,
  R1, R5, R6).

## Builder-dependent families

These need the household builder at run time, which the engine's public live entry point supplies:
`life_model.spec.live.apply_event(model, event)` validates one spec event (schema and validator, refusing past dates,
a call during a stage or after the run, and `die` / `divorce`) and schedules it for the month about to be simulated
exactly as the builder compiles the event dated that month, rebuilding a builder around `model.household` for an
event that builds agents. Nine are built (`builder_families.py`; see
[Work, housing and home equity](#work-housing-and-home-equity) under the levers); two are left out.

### Built: the equivalence table

Each lever's `event(target, value)` is the spec event the edit applies, its numbers read from the model when the edit
is made; "Holds exactly" means: the trial with the edit before month `m` has the same `TrialRecord`, field for field,
as the trial of the spec carrying that event dated month `m` (for `buy`: the spec's own event re-dated, or dropped),
and differs from the household as written (`tests/envs/test_levers_builder.py`). None has a static form, so there
is no "now" equivalence; month 0 is the spec event dated the first month. Every family is one-way and a preference
(P) but `refi`, an efficiency family (E).

| Family | Event | Grid · target | Legal | Number the household does not control: its source | Holds exactly (generated households) |
|---|---|---|---|---|---|
| `parttime` (W3) | `change_job` `salary_annual` | 50, 75 · job | owner alive, job not retired, once per job | none chosen: the share of the base pay the model holds now; the employer's agreement is assumed | Jan and Jul 2027 |
| `bridge` (W4) | `change_job` `new_job`; `end`: `stop` | 30, 50, end · person | every job retired, under 70, one lever job at a time | the pay: a share of the last base pay (the largest retired W-2 base, raised since); the offer is assumed | Jan 2029; Jul 2029 with `end` Jan 2030 |
| `rework` (W5) | as `bridge` | 75, 100, end · person | as `bridge`, under 67 | as `bridge` | Jul 2029 |
| `sell` (H2, H4) | `move` `sell_home` + `new_rental` | rent · home | owned, owner alive, no spec event ahead sells it | the sale price: the model's simulated value less the configured 6%; the rent: 5% of that value a year, growing with inflation (a fixed convention) | Jan 2027, Jul 2027 (two households) |
| `downsize` (H3) | `move` `sell_home` + cash `buy_home` | 50, 75 · home | as `sell`, and the proceeds cover price and closing cost | the sale as `sell`; the new price is the new home's value (the household picks the size); rates the old home's, upkeep scaled | Jan 2027, Jul 2027 (two households) |
| `state` (H5) | `move` `state` | FL, TX · hh | nobody works, no home owned, a U.S. resident elsewhere | none (the cost of moving is not modeled) | Jan and Jul 2027 |
| `buy` (H1) | the spec's `move`/`buy_home` re-dated or dropped | now, d1, cancel · event | scheduled, buyer alive; `now` when cash covers the down payment and closing | the spec's home and mortgage terms; the price moved by the home's own growth or the economy's assumed mean appreciation | `now` Jan 2027; `d1`, `cancel` Jul 2027; `d1` Jul 2026 (another household) |
| `heloc` (D5) | `heloc_draw` | 10, 25 · line | home not sold, owner alive, credit undrawn | none: a share of the undrawn credit the model holds now | Jan and Jul 2027 (a line added to a generated household) |
| `refi` (D4) | `refinance` without `rate_pct`, costs financed | keep, 15, 30 · home | a mortgage balance, owner alive, 12 months seasoned | the rate: the economy's market mortgage rate of the month (the engine reads it); closing costs: the configured 2% of the balance | Jan and Jul 2027 (three households) |

Choices for these families, and why: the rent is one convention, not a grid of rents
(a lever never picks a number the household does not control), and is part of the sale (a sale with nowhere to
live is not an action); `buy` acts only on a purchase the spec plans (a home and price the spec does not define would
be invented); `bridge` has no five-year window (the retirement month is not kept on the job; the age limit does the
work) and `rework` returns at 75% or 100% rather than repeating `bridge`'s shares; `state` waits until nobody works
and no home is owned (a job's state and a home's are not moved by a residence change); `downsize` buys for cash only
(a mortgage would need a rate).

### Left out, and why

- **`refi` (D4), refinance.** Built (above): the economy now has a market mortgage rate (`mortgage_rate` in
  `economy.RATE_NAMES`, every mode; docs/configuration.md, "The market mortgage rate") and a `refinance` without
  `rate_pct` takes it. A cash-out refinance is not in the first version: the cash's use (spending, improvements,
  repaying dearer debt) is a separate choice, and a cash-out at an equity share is a preference, not an efficiency step.
- **`annuity` (R4), buy an annuity.** The engine prices a payout from the balance itself (`Annuity.annuitize`:
  `calculate_annuity_factor` with the life table and the configured 3% rate), so the payout is not the problem; funding
  is. `add_account` with a `balance` opens the contract with money from nowhere (`post_opening`), and the validator
  refuses `contribute` into an annuity (run: "one-time contributions to a annuity account are not supported"). Read,
  not run: were it allowed, `policies._pay_into` would withdraw from the bank and then call `Annuity.deposit`, which
  deducts from the bank again. Needed (engine): an `add_account` option to fund the opening balance from the owner's
  banks (`funded_from: bank`, posted as a transfer), or `contribute` accepting an annuity with `_pay_into` crediting
  its balance and basis directly; and, for a fair price, an insurer's load in the configured pricing.
- **`reserve` (V15), an emergency fund.** `reserve_cash` earmarks cash until a release date and is "never drawn to pay
  bills, even when the household borrows" (`CashReserve`): as an emergency fund it means the opposite, and in this
  model it can only cost. The emergency fund the household controls is already live: the cash floors of `sweep` and
  `floor`. Needed (engine) for an earmark that is an emergency fund: a `CashReserve` option to release to the payment
  waterfall before any borrowing or forced sale.
- **`cover` (N1, N3, N4)**: no event adds an insurance policy (engine gap 9), and the premium is an insurer's.
- **Opening a home-equity line**: no event opens one (engine gap 13); `heloc` draws on a line the spec gives.

## Engine gaps

Described here; those marked fixed have since been changed in the engine (or, for the objective, in
`src/life_model_gym/reward/objective.py`):

1. **A live entry point for spec events** (now provided by the engine). The builder is dropped after the build
   (`spec/builder.py:_populate` keeps only `BuiltHousehold` as `model.household`), so the event handlers that
   construct agents (`build_job`, `build_home`, `build_account`, `build_rental`, `build_insurance`,
   `spending_budget`, `event_schedule`) could not be called mid-run with the lever's host. The engine now has one (`life_model.spec.live.apply_event` and
   `schedule_event`, see [Builder-dependent families](#builder-dependent-families)); `retire:now` and
   `roth:p<share>` use it, the other families still call the private handlers (their equivalence tests would catch
   a change), and W3-W5, H1-H5, D4, D5, R4 and V15 can now be built on it.
2. **HSA payroll through an event** (fixed in the engine): `change_contribution` now takes `source: payroll` for an
   HSA; the `hsa` lever is held to it.
3. **HSA limit proration** (fixed in the engine): the year's HSA limit and catch-up are a twelfth for each month of
   HDHP coverage the HSA states (`hdhp_start` / `hdhp_end`; without them every month, as before), without the
   last-month rule (the engine has no testing period).
4. **No mortgage-rate series** (fixed in the engine): `mortgage_rate` is in `economy.RATE_NAMES` in every mode, a
   spread over the long rate the bond series implies, with a floor, and no draw of its own (the other series are
   bit-identical); a `refinance` without a rate takes it, and the `refi` family is built on it.
5. **No lot selection, wash sales or sale-and-rebuy** (I5-I7).
6. **`max` deferral under-filled a mid-year election** (fixed in the engine): `election_percent` targets the year's
   remaining room over the job's remaining paychecks, so `max` set in July reaches the limit by December when pay
   allows. There is still no "reach the limit by month n" election (a planner's front-loading).
7. **The tax holdback was not a pure read** (fixed in the engine: `available_cash_after_tax` is a pure read by
   default, `refresh_ledger=True` the engine's own recording path; a test holds `lump`'s reading of it every month,
   with no edit, to the household as written on the household below; `lump` legality still leaves it out, for its
   cost). `policies.available_cash_after_tax` asks the filing unit for the
   year's unpaid tax (`USFilingUnit.expected_unpaid_tax` → `projected_taxes`, which extends the income ledger,
   computes the return and rolls back). Called between months from July 2028 on in a generated retired couple's run
   (training household index 0 of root 0, cut to four years, trial seed 31: the year it sells and buys a home), it changed that December's
   settlement and the year's taxes, with nothing else done. Some state the return computation sets survives the
   roll-back; which one was not traced. The levers therefore never call it to decide legality; `lump` and
   `prepay` meet it only when they act (`prepay` inside the engine's own handler, as the dated event does).
8. **The earliest Social Security month** (fixed in the engine): a claim starts no earlier than the first month the
   person is 62 throughout (`SocialSecurity.earliest_claim_period`: the month after the birth month, or the birth
   month for a birthday on the 1st or 2nd, from the person's optional `birth_day`), and the early reduction counts
   from it. The other dates that read the day of birth are item 22.
9. **No event adds an insurance policy**, so even the live entry point cannot buy life, disability or long-term-care
   cover (read from the schema's event union).
10. **A conversion could leave the year's required distribution unpaid** (fixed in the engine): `convert_to_roth`
    (the dated spec event, a standing policy and the `roth` lever alike) now distributes what the year's required
    distribution still lacks first and converts only the rest. The run that showed it (the training household of
    index 0, root 0, cut to 2026, stochastic, `{action: convert_to_roth, person: adult2, amount: 192000, at: {year:
    2026, month: 3}}`, seed 1, strict: `rmd_minimum` failed, distributed 2,215.13 of 8,384.28) now passes. The in-plan
    401(k) conversion is unchanged.
11. **No market rent.** The engine has no rent series or price-to-rent ratio, so the rent after a sale (`sell`) is a
    fixed convention, 5% of the home's simulated value a year.
12. **No event buys an annuity with the household's money.** `add_account`'s balance is an opening balance (money
    from nowhere), and `contribute` into an annuity is refused by the validator (run); `policies._pay_into` would
    also debit the bank twice for one (`bank.withdraw`, then `Annuity.deposit` deducting again; read, not run). The
    change: fund `add_account`'s balance from the owner's banks on request, or let `contribute` credit an annuity's
    balance and basis directly. Until then `annuity` is left out.
13. **No event opens a home-equity line**; `heloc` draws only on a line the spec gives.
14. **An earmark is never drawn in need.** `CashReserve` is held outside the payment waterfall until its release
    date, even when the household borrows, so `reserve_cash` cannot be an emergency fund (`reserve` is left out). The
    change: an option to release the earmark to the waterfall before borrowing or a forced sale.
15. **The invariant checker tells jobs apart by employer.** `no_income_after_job_end` flagged a later job's wages as
    income "after the job ended" when an ended job and a running one had the same employer name (run: two bridge jobs
    of one employer, strict checks). The bridge levers give each job its own employer name; the change would key the
    check on the job itself.
16. **The IRA and Roth phase-outs read a MAGI without the taxable Social Security** (fixed in the engine): the year-end
    adjustment's MAGI now includes the taxable benefits, figured in the order of Pub. 590-A's Appendix B (before the
    IRA deduction for the deduction, after it for the Roth limit); before, it read whatever share a last tax
    computation had left on the ledger (none when no tax was figured during the year).
17. **The objective valued an owned home's housing at nothing** (fixed in `src/life_model_gym/reward/objective.py`): an owner's
    consumption is the home's rental value (`RENT_YIELD_PCT`, the `sell` lever's rent convention) in place of its
    carrying costs and the costs of buying or selling it; see [the measurement](lever_timing.md#work-housing-and-a-home-equity-line-measured).
18. **The Roth limit's MAGI counted Roth conversions** (fixed in the engine): it leaves out the year's conversions to a
    Roth IRA (IRC §408A(c)(3)(B)(i)), so a conversion no longer shrinks the same year's Roth contribution room.
19. **The student loan phase-out read a stale taxable Social Security share** (fixed in the engine): its MAGI is the
    AGI before the deduction with the return's taxable benefits, plus excluded foreign earned income (Form 1040
    worksheet). This was one state a tax projection's roll-back could leave behind for a year-end adjustment to read;
    whether it is the one behind engine gap 7 was not run.
20. **HSA contributions after Medicare** (fixed in the engine): a month an owner with Medicare is entitled (from the
    Medicare eligibility age) is not an eligible month (IRC §223(b)(7)); that year's limit is the earlier months'
    twelfths, later years' zero.
21. **An in-plan 401(k) conversion could leave the plan's required distribution unpaid** (fixed in the engine): it
    distributes what the year's distribution still lacks first (IRC §402(c)(4)(B)); the still-working exception is
    not modelled.
22. **Social Security dates for a birthday on the 1st and fractional claim ages** (fixed in the engine): a person born
    on the 1st (`birth_day`) attains full retirement age and 70 a month before the birth month, one born on January
    1st takes the previous birth year's full retirement age, and delayed credits count the whole months from full
    retirement age to the first month of entitlement (a claim age between months gets the months its first benefit
    shows).
