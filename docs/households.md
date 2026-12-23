# Generated households

`src/life_model_gym/households/` turns a seed into a synthetic U.S. household spec. A household is one value of each
facet (household, children, life stage, income level and type, savings level, account mix, housing, debts,
state, health, insurance, an upcoming event, allocation, economy, spending pressure); the sampler draws the
facets uniformly among the combinations that can exist, then `build.py` draws every number from the design
ranges in `ranges.py`. The output is a function of the seed, the config and `GENERATOR_VERSION` alone: no
file, environment variable or clock is read, the same seed gives a byte-identical spec whatever else is drawn,
and the generator never runs the simulator. Every spec validates with no errors and no warnings.

**Design ranges, not a population.** Every range is chosen for coverage and coherence, not estimated from
real households, so no statistic of the generated mix describes a population.

**Coherent households.** Each amount is drawn from its range and then held to what the household's income
carries: housing, debt payments, children's costs and premiums each to a share of income, all fixed costs
together to a share of take-home pay (scaled down alike past it), a saving plan to what is left, planned
costs (a down payment, a large expense, college) partly saved or budgeted ahead. A household with little saved
plans to retire, retires early and claims Social Security only when it can.

**Spending pressure.** The `spending_pressure` facet (`comfortable`, `balanced`, `stretched`,
`overextended`) sets how hard living spending presses on what the household can sustain. A worker
household's spending is a drawn share of what its expected retirement resources carry over its life
(Social Security, a pension, a lasting draw on savings that grow at a real return set by its allocation, its
planned saving and employer match), held to a ceiling of its take-home budget after fixed costs; past the
ceiling a balanced, stretched or overextended household funds the difference by saving less. A retiree's is a
drawn share of its income and lasting draw on savings. The caps above hold for every value, so an
overextended household spends too much, not on things it cannot carry. Two combinations cannot exist: a
household with nothing saved retiring early, and a retiree with nothing saved spending past its income.

**Planned retirement spending.** A worker household writes the step down as a person would: a
`change_spending` event with a percent change (`RETIREMENT_SPENDING_RATIO`, a 70-90% design range of the
working-years level) dated to each earner's retirement age (the early-retirement age when an early retirement
moves it), split between two earners by pay so the steps multiply to the drawn ratio. Each holder of the
household's spending gets each earner's event: ids `retirement_spending_<earner>` for a single person and
`retirement_spending_<earner>__<holder>` for a couple. A retired household's spending is already its retired
level.

**Couples.** Each adult holds half of the household's living spending (`SPOUSE_SPENDING_SHARE`) and both
carry the same `spending.survivor_pct`, so whichever spouse dies first the survivor keeps a drawn share of
the couple's spending (`SURVIVOR_SPENDING_SHARE`, a 60-80% design range: well over half, less than all).
After a death the deceased's own planned step-down events are skipped by the engine and the survivor's apply
to their whole, enlarged budget. An earner who dies before retiring still has their planned step applied to
the survivor's budget at the date they would have retired (the engine fires an event dated by a person's age
whether or not that person is alive); a spec cannot condition it on the earner being alive.

**Calibration.** As written, on the stochastic economy, the training mix targets: at most 5% of households
short in at least 90% of trials, at most 12% in at least half, 20-30% in at least 10% (at risk or worse), and
35-55% in any; and of the comfortable households (short in under 5% of trials), 30-60% short in at least 10%
once their living spending is raised 30%. `python -m life_model_gym.households.calibration --n 320 --trials 32
--workers 6` reports the bands overall and by facet value; a slow test (`test_calibration.py`)
checks the targets on a fixed sample. The raised-spending target is not met: about 22% of the comfortable
households cross into risk at +30% spending, and pressing the mix hard enough to reach 30% puts more than 30%
of households at risk as written; the slow test holds that share above a floor of 15%.

**Held out.** Four facet combinations never appear in training (`split="heldout"` draws only them), and
`with_held_out_economy(spec)` gives a household the held-out economy: the levels of the engine's
high-inflation scenario written into its `economy` block (fixed rates and stochastic means alike), so its
trials still draw random economies.
