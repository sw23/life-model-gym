# What the timing of a lever is worth

Measurements of the [live levers](levers.md) by `lever_measure.py`, on generated households.

## Measurement

```bash
python -m life_model_gym.eval.lever_measure --households 40 --futures 8 --workers 2 --out <dir>        # nine families
python -m life_model_gym.eval.lever_measure --households 40 --futures 8 --workers 2 --families card --out <dir2>
python -m life_model_gym.eval.lever_measure --households 40 --futures 8 --workers 2 \
    --families spend,alloc,location,claim,retire,roth,college,purchase,floor,sep,pension --out <dir3>
python -m life_model_gym.eval.lever_measure --households 40 --futures 8 --workers 2 --families lump,lump_cash --out <dir4>
```

Each run writes one line per household (`households.jsonl`) and resumes from it.

Forty training-split households of root 0, eight futures each (`household_trial_seeds`, trial root 1), the stochastic
economy, profile `balanced`, full utility (`life_model_gym.reward.objective.utility`; the reference is each household's own eight
as-written trials). A household's gain is its mean paired difference over its futures; the interval is a 90%
household bootstrap. "Best static" is the family's best step at `now` per household (for `save` and `card` each grid
value from the first month, for `lump` one contribution in the first month), **chosen on the same futures it is
scored on**, which flatters it: a schedule that does not beat it here does not beat it. "Households (acted)": with a
target of the family / where the schedule made at least one edit. "Beats it": households where the schedule's gain
is above the best static step's. Run time: about 2 h 20 min on 2 workers (the card run 2 min).

| Family | Live schedule | Households (acted) | Live - as written | Best static - as written | Live - best static (beats it) |
|---|---|---|---|---|---|
| `k401` | max pre-tax while cash >= 6 mo, else 10% | 26 (26) | +0.352 [+0.126, +0.610] | +0.457 [+0.257, +0.685] | -0.105 [-0.234, +0.010] (8/26) |
| `k401` | max Roth while cash >= 6 mo, else 10% | 26 (26) | +0.255 [+0.047, +0.463] | +0.457 [+0.257, +0.685] | -0.202 [-0.360, -0.066] (8/26) |
| `ira` | Roth IRA while cash >= 6 mo, else off | 37 (31) | +0.684 [+0.285, +1.147] | +1.100 [+0.565, +1.723] | -0.284 [-0.573, -0.063] (8/31) |
| `ira` | traditional IRA while cash >= 6 mo, else off | 37 (31) | +0.685 [+0.272, +1.160] | +1.100 [+0.565, +1.723] | -0.283 [-0.585, -0.043] (3/31) |
| `hsa` | max while cash >= 6 mo, else stop | 8 (7) | +0.379 [+0.017, +1.073] | +0.300 [+0.023, +0.820] | +0.133 [-0.003, +0.401] (1/7) |
| `sweep` | 6-month floor, refreshed each January | 40 (40) | +0.614 [-0.547, +1.639] | +1.239 [+0.638, +1.938] | -0.625 [-1.643, -0.047] (0/40) |
| `sweep` | 3-month floor, refreshed each January | 40 (40) | +0.692 [-0.469, +1.713] | +1.239 [+0.638, +1.938] | -0.547 [-1.589, -0.011] (0/40) |
| `extra` | 500/mo extra while cash >= 6 mo, else 0 | 26 (26) | -0.121 [-0.326, +0.027] | -0.053 [-0.169, +0.007] | -0.068 [-0.173, +0.023] (8/26) |
| `extra` | pay off when cash covers balance + 6 mo | 26 (24) | -0.244 [-0.545, +0.000] | -0.053 [-0.169, +0.007] | -0.191 [-0.468, +0.010] (14/26) |
| `prepay` | 100% of surplus every December | 7 (7) | +0.009 [-0.002, +0.020] | -0.000 [-0.001, +0.001] | +0.009 [-0.002, +0.021] (3/7) |
| `prepay` | 50% of surplus every January | 7 (7) | +0.011 [+0.001, +0.021] | -0.000 [-0.001, +0.001] | +0.011 [+0.000, +0.022] (4/7) |
| `order` | pre-tax first once nobody works | 40 (40) | +0.122 [-0.031, +0.398] | +0.138 [+0.000, +0.414] | -0.017 [-0.043, -0.001] (1/40) |
| `order` | Roth first once nobody works | 40 (40) | -0.000 [-0.000, +0.000] | +0.138 [+0.000, +0.414] | -0.138 [-0.414, -0.000] (1/40) |
| `order` | taxable first once nobody works | 40 (40) | +0.000 [+0.000, +0.000] | +0.138 [+0.000, +0.414] | -0.138 [-0.414, -0.000] (0/40) |
| `save` | 10% of pay while cash >= 6 mo, else 0 | 30 (30) | +0.861 [+0.333, +1.505] | +1.102 [+0.490, +1.838] | -0.241 [-0.450, -0.065] (0/30) |
| `save` | 15% of pay while cash >= 6 mo, else 0 | 30 (30) | +1.090 [+0.485, +1.819] | +1.102 [+0.490, +1.838] | -0.012 [-0.021, -0.005] (0/30) |
| `lump` | surplus into a Roth IRA each January | 40 (30) | +0.615 [+0.238, +1.071] | +0.172 [-1.211, +1.291] | +0.338 [-0.729, +1.717] (16/31) |
| `lump` | surplus into the brokerage each December | 40 (38) | +0.662 [-0.486, +1.669] | +0.172 [-1.211, +1.291] | +0.006 [-0.361, +0.388] (19/31) |
| `card` | pay in full while cash >= 6 mo, else fixed | 12 (12) | +0.006 [+0.001, +0.011] | +0.010 [+0.002, +0.023] | -0.004 [-0.013, +0.000] (0/12) |
| `card` | pay in full while cash >= 6 mo, else minimum | 12 (12) | +0.006 [+0.001, +0.011] | +0.010 [+0.002, +0.023] | -0.004 [-0.013, +0.000] (0/12) |

One utility unit is about a year of the household's reference consumption. The efficiency utility gives the same
signs and nearly the same sizes (in the run's `summary.md`).

**What it says.**

- **No schedule beats its family's best static step by a margin the interval resolves**, except the yearly 50%
  mortgage prepayment, by +0.011 (about 1% of a year's consumption, on 7 households, with the interval touching 0).
  The `hsa` gain (+0.13) rests on one household of seven. Every other comparison with the best static step is
  null or negative, several clearly negative (`ira`, `sweep`, `save` at 10%, `k401` Roth).
- **Gating saving on cash costs money.** Holding contributions back while cash is under six months of spending
  (`k401`, `ira`, `save`, `hsa`) does worse than saving from the start: the households rarely run short (the
  shortfall the gate protects against is rare in the generated mix) and every month held back is growth lost.
- **The large gains are levels, not timing.** Saving more (a higher deferral, an IRA, saving from pay, a recurring
  January Roth contribution) gains +0.3 to +1.1 against the household as written; the same level from the first
  month does as well or better.
- **Extra principal and payoffs lose** on these households (their loan rates are below the expected return of
  what the cash would otherwise earn); paying a card in full gains a little (+0.006 to +0.010) and timing adds
  nothing.
- **The withdrawal order barely matters**: switching at retirement to Roth-first or taxable-first changes nothing;
  pre-tax first helps a few households, as much from the start as from retirement.
- **Sweeps into an all-equity brokerage are heavy-tailed**: the sweep and brokerage-lump schedules have intervals
  from about -0.5 to +1.7 because a retiree whose cash is swept into equities runs short in bad futures (one future
  of one household went from no shortfall to thirteen shortfall years). The sweep target follows the equity return
  because the brokerage it opens has no allocation, as in the static family.

**Caveats.** The schedules are a handful of simple rules, not a search; a better rule could find timing value
these miss. The reference and the best static step are in-sample. The two `lump` rows above are from the first run;
the second batch below re-ran them with the current code (the wider target list, legality without the holdback) and
got the same figures to four decimals.

### The second batch: the rule-executor families and the families beyond the first ten

The same design and households. "Best static" is, for `spend`, `alloc`, `claim`, `retire` and `roth`, the static
vocabulary's best applicable step of the family at any timing it offers (`applicable_steps`, compiled with
`compile_plan`: ages for `claim`, `retire` and `roth`), and for the others the best single edit before the first
month (`location`: `40` or `100` on an account holding money; `lump_cash`: one contribution of the surplus into a
savings account, a holding or a 529; `college`, `floor`, `sep`, `pension`, `purchase`: each value). It is always
**chosen in-sample**, on the futures it is scored on. `aftertax` and `line` have no target in the generated
mix, so they were not measured.

| Family | Live schedule | Households (acted) | Live - as written | Best static - as written | Live - best static (beats it) |
|---|---|---|---|---|---|
| `lump` | surplus into a Roth IRA each January | 40 (30) | +0.615 [+0.238, +1.071] | +0.172 [-1.211, +1.291] | +0.338 [-0.729, +1.717] (16/31) |
| `lump` | surplus into the brokerage each December | 40 (40) | +0.662 [-0.486, +1.669] | +0.172 [-1.211, +1.291] | +0.006 [-0.361, +0.388] (19/31) |
| `lump` (cash) | surplus into the savings account each January | 34 (27) | +0.138 [+0.055, +0.233] | +0.093 [+0.003, +0.212] | +0.039 [+0.009, +0.073] (22/26) |
| `lump` (cash) | surplus into a fixed-income holding each December | 34 (17) | -0.628 [-1.843, +0.073] | +0.093 [+0.003, +0.212] | -0.108 [-0.376, +0.150] (7/26) |
| `spend` | cut 10% while cash < 6 mo, else as written | 40 (30) | +0.282 [-0.245, +1.024] | +2.277 [+1.700, +2.972] | -1.994 [-2.429, -1.590] (4/40) |
| `spend` | cut 10% once nobody works | 40 (40) | -0.086 [-0.798, +0.781] | +2.277 [+1.700, +2.972] | -2.362 [-2.817, -1.908] (1/40) |
| `alloc` | glide path 110 - age from the start | 40 (40) | +0.155 [-0.190, +0.647] | +0.543 [+0.178, +1.058] | -0.388 [-0.581, -0.226] (0/40) |
| `alloc` | 100% equity while anyone works, 60% once nobody works | 40 (40) | +0.501 [+0.082, +1.034] | +0.543 [+0.178, +1.058] | -0.042 [-0.177, +0.105] (9/40) |
| `location` | pre-tax 40% equity, Roth and taxable 100%, from the start | 40 (40) | +0.147 [-0.178, +0.650] | +0.716 [+0.157, +1.487] | -0.508 [-0.840, -0.231] (3/25) |
| `location` | the same once nobody works | 40 (40) | -0.016 [-0.184, +0.202] | +0.716 [+0.157, +1.487] | -0.732 [-1.227, -0.306] (4/25) |
| `claim` | claim the first month nobody works (62-70) | 35 (23) | -0.013 [-0.382, +0.405] | +0.189 [-0.177, +0.588] | -0.202 [-0.554, +0.143] (4/35) |
| `claim` | claim while cash < 6 mo (62-70) | 35 (14) | -0.234 [-0.498, -0.017] | +0.189 [-0.177, +0.588] | -0.423 [-0.902, +0.009] (5/35) |
| `retire` | delay 6 months when due within a year and cash < 6 mo | 31 (10) | +0.240 [+0.012, +0.651] | +1.765 [+0.931, +2.673] | -1.525 [-2.320, -0.800] (2/31) |
| `retire` | retire now once savings cover 25 years of spending (55+) | 31 (26) | -4.878 [-7.698, -2.546] | +1.765 [+0.931, +2.673] | -6.643 [-9.968, -3.921] (0/31) |
| `roth` | fill the 12% bracket each year once nobody works, before 73 | 40 (8) | +0.228 [-0.002, +0.685] | +0.425 [-0.033, +1.192] | -0.087 [-0.250, +0.043] (6/27) |
| `roth` | fill the 22% bracket each year once nobody works, before 73 | 40 (8) | +0.228 [-0.003, +0.684] | +0.425 [-0.033, +1.192] | -0.088 [-0.252, +0.043] (6/27) |
| `college` | 250/mo while cash >= 6 mo, else 0 | 2 (2) | -0.785 [-1.571, +0.001] | +0.004 [+0.003, +0.005] | -0.789 [-1.574, -0.004] (0/2) |
| `purchase` | put off a year when due and cash < 6 mo | 13 (6) | +0.697 [-0.355, +2.470] | +1.283 [-0.119, +3.058] | -0.587 [-1.431, +0.073] (6/13) |
| `purchase` | cancel when due and cash < 3 mo | 13 (4) | +0.644 [-0.207, +2.050] | +1.283 [-0.119, +3.058] | -0.640 [-1.553, +0.092] (7/13) |
| `floor` | keep 1 year of spending in Roth once nobody works | 40 (33) | +0.000 [+0.000, +0.000] | +0.030 [+0.000, +0.090] | -0.030 [-0.090, +0.000] (0/40) |
| `floor` | keep 2 years of spending taxable once nobody works | 40 (40) | -0.013 [-0.076, +0.039] | +0.030 [+0.000, +0.090] | -0.043 [-0.106, -0.001] (1/40) |
| `sep` | 25% while cash >= 6 mo, else 0 | 1 (1) | +0.138 | +0.138 | +0.000 (1/1) |
| `pension` | lump sum if savings cover 15 years of spending a month before it starts, else single life | 11 (2) | -0.018 [-0.036, +0.000] | +0.228 [-0.283, +0.968] | -0.268 [-0.995, +0.231] (3/5) |
| `pension` | joint 100% if married a month before it starts | 11 (3) | -0.008 [-0.018, -0.001] | +0.228 [-0.283, +0.968] | -0.245 [-1.006, +0.278] (2/5) |

**What it says.** The first batch's finding holds: **no simple timed schedule beats its family's best "do it now" (or
static-vocabulary) step by a margin the interval resolves, but one, and that one is a level, not timing.** The
exception is moving surplus cash into the household's 3.5% savings account every January (+0.039 [+0.009, +0.073]
over the best single move, 22 of 26 households): it moves more cash into the higher-yield account over the run than
one move at the start can, a few hundredths of a year's consumption. Otherwise:

- **Preference families are dominated by their level.** Spending 10% more from the start (`spend`'s best static,
  +2.28) and the best static retirement age (+1.76) dwarf every timed rule; cutting spending when cash runs short
  or at retirement, and retiring early once savings look ample (-4.9, the leisure value does not make up for the
  shorter earning years under `balanced`), all lose to them.
- **Allocation:** stocks while working and 60% equity in retirement nearly ties the best single allocation (-0.04,
  interval across 0); the glide path and the asset-location rules lose (-0.39 to -0.73), the location rule partly
  because bonds in the pre-tax accounts lower the expected growth this utility rewards.
- **Claiming and conversions:** claiming at the first month nobody works, or when cash is short, does not beat the
  best claim age (-0.20, -0.42); filling the 12% or 22% bracket each year of retirement before 73 comes within
  -0.09 of the best static conversion plan, interval across 0.
- **Small or rare:** withdrawal floors barely matter (best +0.03); a pension's form matters on the five households
  whose pension starts in the run, but the timed rules lose to the best election from the start; the 529 schedule
  (2 households) and the SEP rate (1 household) are too rare to say anything.

The efficiency utility (in `summary.md`) gives the same signs against the best static step but one (the
brokerage `lump` row, +0.006 under full utility, -0.059 under efficiency, both intervals across zero), and the
savings-account schedule is again the only one above its best static step with an interval above zero (+0.040
[+0.010, +0.074]).

### Work, housing and a home-equity line, measured

```bash
python -m life_model_gym.eval.lever_measure --households 20 --futures 4 --workers 1 \
    --families parttime,bridge,rework,sell,downsize,state,buy,heloc --out <dir>
```

Twenty training-split households of root 0, four futures each (trial root 1), the stochastic economy, profile
`balanced`, against each household as written; a household's gain is its mean paired difference over its futures,
the interval a 90% household bootstrap. These families have no static step, so there is no "best static" column.
"Households (acted)": with a target of the family / where the schedule made at least one edit. This shows the levers do something and in which direction; it
is not advice.

| Family | Schedule | Households (acted) | Full utility: live - as written | Efficiency utility: live - as written |
|---|---|---|---|---|
| `parttime` | 50% from 60 | 14 (14) | -1.351 [-3.572, -0.167] | -1.470 [-3.700, -0.215] |
| `parttime` | 75% from 62 | 14 (12) | -0.079 [-0.116, -0.045] | -0.095 [-0.145, -0.050] |
| `bridge` | 30% bridge job from retiring to 67 | 14 (9) | +0.849 [+0.005, +2.043] | +1.037 [+0.125, +2.301] |
| `bridge` | 50% bridge job from retiring to 65 | 14 (7) | +1.053 [+0.118, +2.290] | +1.118 [+0.132, +2.415] |
| `rework` | back at 100% while cash < 6 mo, stop once cash >= 12 mo | 14 (6) | +0.561 [-0.071, +1.772] | +0.683 [+0.010, +2.001] |
| `sell` | sell and rent the first month nobody works | 11 (11) | +1.669 [+0.821, +2.612] | -0.214 [-0.352, -0.095] |
| `sell` | sell and rent at 75 | 11 (11) | +1.251 [+0.731, +1.856] | -0.184 [-0.303, -0.079] |
| `downsize` | downsize to 50% at 70 | 11 (11) | -5.181 [-7.318, -3.092] | +0.029 [-0.028, +0.090] |
| `downsize` | downsize to 75% the first month nobody works | 11 (11) | -5.539 [-7.840, -3.319] | -0.007 [-0.054, +0.042] |
| `state` | move to Florida the first month it is legal | 20 (6) | +0.011 [+0.001, +0.028] | +0.013 [+0.001, +0.036] |
| `buy` | buy the planned home now | 8 (8) | +0.533 [-0.052, +1.556] | +0.505 [-0.007, +1.516] |
| `buy` | buy it a year later | 8 (8) | +0.022 [+0.001, +0.046] | +0.006 [-0.005, +0.024] |
| `buy` | cancel the planned purchase | 8 (8) | +0.708 [-0.385, +2.027] | -0.325 [-1.092, +0.136] |
| `heloc` | draw 25% of the line when cash < 3 mo | 0 (0) | n/a | n/a |

**What it says, and what it cannot.**

- **Work** reads as expected: working longer for pay adds wealth and so utility (a 30-50% bridge job after retiring,
  +0.8 to +1.1 averaged over the 14 households with a W-2 job, of which the 7 to 9 where someone retires before 65-67
  within the run acted; a return to work when cash runs short, +0.6, 6 acted, interval across zero under full
  utility). Means are over every household with a target, those that never acted counting zero. Part time from 60 loses (-1.35; -0.08 for 75%
  from 62), and under this objective it can only lose: the leisure term counts years after the last month of work,
  and part-time hours are still work, so the time gained is not valued (an objective gap, below).
- **Housing was not readable from the full utility** (the table above is from that objective). It counted housing
  outflows (rent, property tax, insurance, upkeep, HOA) as consumption and the housing an owned home provides as
  nothing, so a sale-and-rent looked like a gain (+1.7, +1.3: the rent counted as consumption) while it lost wealth
  (efficiency -0.21, -0.18), and a downsize like a large loss (-5.2, -5.5: its lower upkeep and taxes counted as
  consuming less) while its wealth effect was nil (+0.03, -0.01). The objective now counts an owner's housing at the
  home's rental value, `RENT_YIELD_PCT` (5%) of its simulated value, in place of the owner costs (engine gap 17).
  Rerun with the same command and households (`sell`, `downsize` and `buy` only): full utility `sell` -1.29
  [-2.03, -0.60] and -0.84 [-1.29, -0.43], `downsize` -10.18 [-14.78, -5.90] and -11.28 [-16.25, -6.59], `buy` now
  +0.50, a year later +0.07, cancel +0.26 [-0.02, +0.56]; the efficiency utility is unchanged to the digit (it holds
  spending fixed). A sale-and-rent is exactly neutral in consumption in the year of the sale (rent and rental value
  are the same 5% of the same value); what remains negative comes from the rent convention: the rent grows with
  inflation while the home's value, and so its rental value, grows with the home appreciation, a point a year more in
  the packaged economy. Under a fixed economy whose home appreciation equals its inflation (3%), on the 8 homeowners
  among these households (4 seeds each, the edit in the first month), a sale-and-rent changes the consumption term by
  at most 0.06 (it was +0.25 to +10.6) and terminal wealth falls in 5 of 8 (in the other 3 the household as written
  runs short and the sale's cash pays for it), and a downsize to half lowers the consumption term by 2.1 to 11.6 and
  raises terminal wealth in all 6 where it is legal: it trades housing consumed for wealth, and under `balanced` the
  wealth it frees is worth less than the housing given up.
- **Selling to rent cannot be advised on.** The 5% rental yield is a convention, and it decides the answer. On 11
  generated homeowners (6 futures each, the sale in the first month, the rent growing with home prices), selling to rent
  is worth +1.24, +0.22, -1.44, -4.40 and -7.65 under `balanced` at yields of 3, 4, 5, 6 and 7%, and better than staying
  in 10, 8, 6, 5 and 3 of them: the advice turns round in 7 of 11 within a plausible range. Downsizing to half is steadier
  (worse in 7 of 8 at every yield under `balanced`) and turns in 2 of 8 under `legacy`. So housing changes stay
  simulated and never recommended until the household states what it would pay in rent.
- **Moving to Florida** gains a little (+0.01 over 20 households; it acted on the 6 where it is ever legal: nobody
  working and no home owned).
- **Buying the planned home earlier** gains on average but the interval crosses zero (8 households: the price moves by
  the assumed mean appreciation, so in a future whose realized appreciation is higher, buying earlier gains);
  a year's delay is near zero.
- **Too few to read:** `heloc` (no generated household has a line); `state` and `rework` act on 6 households each.

### A refinance, measured

The module's `household_result` for `refi` alone, on the first twenty
training-split households of root 0 that hold a mortgage at the start, four futures each, trial root 1, profile
`balanced`. "Never" is the household as written, the zero every row is measured from.

| Schedule | Households (acted) | Futures acted | Full utility: live - as written | Efficiency utility |
|---|---|---|---|---|
| refinance in the first month, keeping the term | 20 (20) | 80 of 80 | -0.003 [-0.009, +0.005] | -0.003 [-0.010, +0.005] |
| refinance to 30 years in the first month | 20 (20) | 80 of 80 | +0.015 [-0.084, +0.107] | +0.013 [-0.091, +0.111] |
| refinance, keeping the term, the first month the market rate is >= 1 point below the loan's | 20 (16) | 50 of 80 (85 refinances) | +0.105 [+0.008, +0.289] | +0.106 [+0.010, +0.289] |

**How often the rule fires.** The generated loans are at 2.7% to 7.5%; the market rate in the first month is 3.3% to
5.7% (each household's economy has its own bond level), so the loan is a point or more above it in the first month on
4 of the 20 households (loans at 6.5% to 7.5%), in 15 of their 16 futures. The rate then moves with the bond
return's surprises (a duration of six years, a monthly persistence of 0.98), so in many futures it falls a point
below even a low loan at some time in the run: the rule refinanced in 50 of the 80 futures, on 16 households, 1.7
times on average where it acted (12 months' seasoning allows a second when rates fall again). It never fired on 4
households, whose loans stayed below the market less one point in every future.

**What it says.** Refinancing regardless of the rate is worth nothing on average: most of these loans are below the
market, so keeping the term costs a little (higher rate, financed costs) and stretching to 30 years trades lower
payments now for interest later, an interval across zero. Refinancing when the market is a point below the loan
gains +0.10 [+0.01, +0.29] (about a tenth of a year's consumption), almost all of it wealth (the efficiency utility
gives the same), driven by the four households with loans above 6.5%. Small, in-sample and on twenty households;
not advice.
