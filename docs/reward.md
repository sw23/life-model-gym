# Reward: what an outcome is worth

The code is in `src/life_model_gym/reward/`. `score_plan(spec, plan)` is the one call that turns a plan into a reward.

## The objective

A plan is judged by the **utility** of each of its trials, computed afterwards from the trial's
record (`src/life_model_gym/reward/trials.py`): consumption per year, shortfall years and their size, terminal
net worth after an heir's tax, deaths, and when each person stopped working. Nothing is simulated
to score a new profile.

**Consumption is living spending, with an owner's housing at its rental value.** A record keeps
each year's consumption (spending and housing outflows) split into `debt_interest` (mortgage
interest of every kind and private mortgage insurance) and `living` (the rest), and within `living`
the `owner_costs` (property tax, home insurance, upkeep, HOA dues, and the closing and selling costs
of a purchase or sale), with `home_value`, the value of the homes owned (a twelfth per month owned).
The objective's consumption (`consumption_of`) is `living - owner_costs + RENT_YIELD_PCT% x
home_value`: an owner consumes the rental value of the home (5% of its value a year,
`src/life_model_gym/reward/objective.py`'s `RENT_YIELD_PCT`, the same constant the `sell` lever's rent uses) in place
of the costs of producing or trading that housing; a renter consumes its rent. So selling and
renting the same home is about neutral in consumption and shows its cost in wealth (the selling
costs, appreciation forgone), and a smaller home trades housing consumed for wealth. Paying a
mortgage down is not scored as consuming less: interest and principal stay out, and the benefit
shows in terminal wealth. Records made before the split fall back to their total, records made
before the owner costs to `living`. The reference below is measured with the same convention, so a
unit is still one year of the household's reference consumption.

**Money is scale-free.** Every amount is a ratio to the household's own reference, measured once
on the household as written (`Plan.EMPTY`) and shared by every plan of the household:

- `R`, the median over the unchanged household's trials of its real consumption (start-year
  money, as above) in its first full simulated year;
- the reference path, the median of each later year's consumption, so a year is measured
  against what the household as written expects to consume that year.

Scaling every dollar in a record and the reference by the same factor leaves the utility unchanged.
One utility unit is about one year of reference consumption.

**The four terms** (full formulas in the module docstring):

| Term | What it is |
|---|---|
| consumption | Each year's CRRA utility of consumption (living spending, an owned home's housing at its rental value) relative to the reference path; a year at the reference counts zero, so living longer at the expected consumption is neither a gain nor a loss. |
| shortfall | Minus a penalty per year with a shortfall (bills carried as new debt) and per log of their real total in years of `R`. Monotone in both; replaces a fixed bankruptcy threshold. |
| bequest | A concave function of terminal net worth after an heir's tax, in years of `R`. Zero or negative estates count zero: debt is never rewarded and never makes a NaN. |
| leisure | A value per year a living person is not working, until an age, counting the share of full time that part-time hours free and the years between retiring and going back to work. **A stated preference, not a fact**: without it working longer always wins; a profile may set it to zero. |

**The efficiency utility** (`efficiency_utility`) ranks efficiency steps. With living spending
and working years held fixed, two plans differ only in shortfalls, in terminal wealth and in when
and how much tax is paid, and taxes show up in the first two: a tax dollar paid is a dollar less
saved (compounded to the end), tax deferred past death is charged at the heir's rate, and a tax
bill the household cannot cover is a shortfall. So the efficiency utility is the shortfall term and
a wealth term alone; the consumption and leisure terms of two efficiency plans can differ only by
accounting, so leaving them out means no step wins by shifting what is counted as consumption. The
full utility (all four terms) ranks remedies, where spending and working years do change.

The wealth term values terminal wealth after the heir's tax against the household's own wealth:
`bequest_weight × u(max(W / M, 0.25))`, with `u` the CRRA function at curvature
`wealth_risk_aversion` (by default the profile's `risk_aversion`) and `M` the household's
reference wealth, the median terminal wealth of the household as written over the reference trials
(fixed before any candidate is scored, and at least one year of `R`). With spending and working
years fixed, wealth left over is the household's remaining spending capacity, so it carries the
risk attitude the profile applies to spending, not the estate preference (`bequest_curvature`,
which keeps its meaning in the full utility). Measured against `M`, a given percentage change in
terminal wealth weighs the same against the shortfall term in every household: 10% more than the
median is worth about `0.1 × bequest_weight`, against `shortfall_year_penalty` for a year short.
Because `u` is CRRA in `W / M`, the scale does not change how the term ranks a household's wealth
outcomes (above the floor). Terminal wealth that is zero, negative or below a quarter of `M`
counts as a quarter of `M` (finite, never a reward for debt); the term is increasing and concave,
bounded above by `bequest_weight / (curvature - 1)` for a curvature above 1, scale-free and
deterministic.

**Allocation advice follows from assumptions.** Which asset allocation wins follows from the
economy block's assumed returns and volatility and from the profile's risk aversion; the search
cannot discover a "right" allocation apart from them. With a log (curvature 1) wealth term the
search is close to growth-optimal and an equity premium makes all-equity win almost everywhere;
with the profile's risk aversion it trades expected wealth against its spread. Under the packaged
stochastic economy (equities 7% with 15% volatility, bonds 3% with 5%) the textbook equity share
for a curvature `g` is about `0.04 / (g × 0.0225) ≈ 1.8 / g`: all-equity at `g` = 1 or 1.5, about
90% at 2 and 60% at 3. On 20 generated households (generator version 4, `sample_households(20,
root_seed=7)`), the allocation with the best screening gain was 100% for 17 to 18 of the 26 adults
with allocation candidates under every profile with a log wealth term, against 17 (`spend_more`),
14 to 15 (`balanced`, `legacy`) and 6 (`security_first`, which mostly keeps its current 55-90%) with
the profile's risk aversion. A household's economy block that assumes other returns gets other
advice.

**Lifespan does not dominate.** A total over a lifetime mostly rewards living longer; this objective does not. Measured on 60 trials each of 10 generated households
(generator version 2, the household as written), years lived (summed over its adults) explain a
median of 10-16% of a household's utility variance, depending on the profile (72% at most, in one
household under `spend_more`), and 0.2-2% pooled within households. For the efficiency utility the
medians are 5-6% (28% for `spend_more`, whose 1% discount shrinks an estate left later) and
0.1-3% pooled.

**Profiles** (`PROFILES`; the parameters are design choices, recorded with every result):

| Profile | Risk aversion | Shortfall: per year / per log size | Bequest weight, curvature | Leisure per year (until 75) | Discount | Shortfall tolerance / failing from | In words |
|---|---|---|---|---|---|---|---|
| `security_first` | 3.0 | 8.0 / 2.0 | 2.0, 1.0 (log) | 0.05 | 0% | 5% / 25% | Never run short; keep a reserve; little value on time not working. |
| `balanced` (default) | 2.0 | 3.0 / 1.0 | 1.0, 1.0 (log) | 0.1 | 0% | 10% / 40% | Avoid shortfalls, steady consumption, an estate with diminishing returns, some value on retirement. |
| `spend_more` | 1.5 | 2.0 / 0.5 | 0.25, 1.0 (log) | 0.2 | 1% | 15% / 50% | Enjoy the money while alive; little weight on the estate. |
| `legacy` | 2.0 | 3.0 / 1.0 | 4.0, 0.5 | 0.05 | 0% | 10% / 40% | Leave as much as possible to heirs. |

Every profile floors the consumption ratio at 0.25 (years far below the path are mostly months in
a care facility that an insurer or Medicaid pays for, which the record does not see).

## Status

Every result says where the household stands, as written (`status_before`) and with the
efficiency plan (`status_after`), from the share of trials with any shortfall year on the
evaluation seeds (64 by default) and its exact (Clopper-Pearson) 90% interval, against the
profile's shortfall tolerance `t` and failing share `f` (table above):

- `on_track`: the interval's upper end is at most `t`. The trials have to show it: an interval that
  straddles the tolerance is `at_risk`, whatever the point estimate.
- `failing`: the interval's lower end is at least `f`.
- `at_risk`: everything else.

A share of trials can only be shown as small as the trials allow: with no shortfall in `n` trials
the upper end is `1 - 0.05^(1/n)`, 4.6% for 64 trials (recorded as `resolution`). So with 64
trials `balanced` is on track with at most 2 shortfalls (3.1%), `security_first` only with none,
`spend_more` with at most 4; a tolerance below the resolution is never reached, and the readable
output says so. Comparing two plans needs far fewer trials than this, which is why a status, a
remedy level and a headroom level are each measured on 64 trials while a confirmation uses 24.
