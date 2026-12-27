# Training and scoring policies

> **The spending menu.** Since the environment's spending levels were widened to those of a plan (-25 to +100%), a policy can
> do more than when the numbers on this page were measured: they are for as written, -20, -10, +10 and +20%. A network trained
> on that menu is refused; a rule tuned on it still loads and plays the same.

## Tuning and scoring a rule

No rule's file is loaded at advice time (the adviser holds the parameters it uses in `tradeoffs.py`), and every output stays
in the git-ignored `checkpoints/` and `reports/`. Tuning and evaluation take seeds and counts, never a file
of households; every path they are given goes through `require_synthetic_source`.

**The tuner.** `tune_rules.py` tunes `ThresholdPolicy` (spending by four funding bands, equity by age and funding) by the
cross-entropy method in numpy. The four spending levels are categorical over the environment's grid and
`alloc_on` over off and on: a normal whose spread has shrunk inside one rounding cell would give every candidate
the same level and could never move. Each categorical value keeps a probability of at least 0.1 / its number of
values, and every update is smoothed. The thresholds are sorted after sampling, so `t1 <= t2 <= t3` always.
Each generation scores every candidate on the *same* episodes (common random numbers), drawn afresh from the
training split each generation, and keeps the best quarter by mean paired return. From the second generation, a
quarter of each population is the last generation's elites again (scored afresh) and a quarter is *band moves* of
elites (`merge_split`): two adjacent spending bands merged (redundant ones, with the same level, first) and another
band split at a random point with a new level on one side. That is two thresholds and two levels changing at
once, the move a better rule often needs (a deep cut inserted below the other bands), which independent draws of
each parameter almost never make. Each generation's distribution mean *and* its top elite are validated. The tuned
rule is written as plain JSON: parameters, bounds, lever set, code versions, seeds, the households it saw, its validation score and a
SHA-256 checksum of the rest. `load_rule_policy` refuses a file whose checksum does not match, and nothing is
pickled.

**The wide rule** (`wide_rule.py`, 16 parameters) is the threshold rule and five more: delay a due retirement while funding is
below `retire_below` years (at most `retire_max` times); claim Social Security from `claim_age` or while funding is below
`claim_below`; skip a scheduled Roth conversion while funding is below `roth_below`. At its defaults it acts exactly as the
threshold rule's defaults. It is tuned by the same loop on the same episodes for a seed, decides yearly, and has a file
format of its own with the same guarantees.

**Monthly decisions** (`--cadence month` for `tune_rules` and `policy_eval`; the default is `year`). `tune_rules` tunes the
same threshold rule, re-evaluated every month. A rule's file records its cadence and is refused for another;
`policy_eval --cadence month yearly:<rule>` replays a yearly rule monthly (`YearlyReplay`), so the two are scored on the same
futures.

*What monthly decisions cost and bought on the current levers* (generated households only; balanced profile):

| Environment, policy (one process, caches warm, 12 train households x 2 futures) | Decisions/s | Lifetimes/s |
|---|---|---|
| yearly, as written | 138 | 4.08 |
| yearly, `ThresholdPolicy` | 136 | 4.02 |
| monthly, as written (`step_month` or `advance` steps: the same) | 1,468 | 3.68 |
| monthly, `ThresholdPolicy` every month (`step_month`; one edit at a time: 1,480 and 3.60) | 1,487 | 3.62 |

A simulated lifetime costs about 10% more monthly; the engine simulates months either way. The monthly threshold
rule made 280 edits in 24 lifetimes (about one a year).

| Monthly rule minus the same rule replayed yearly (paired, household-bootstrap 95%) | Train, 60 x 4 | Validation, 60 x 4 (`policy_eval`) |
|---|---|---|
| `threshold_default` | +0.053 [0.005, 0.112] | +0.030 [0.019, 0.040] |
| `spend-10_if_fundlt15` (cut in the month funding falls below 15 years, restore in the month it recovers) | +0.021 [0.015, 0.027] | +0.017 [0.012, 0.023] |
| `spend-10_if_ddge15` (the drawdown guardrail, its marks over every month) | -0.019 [-0.089, 0.072] | not run |

The household as written scored exactly 0 monthly and the yearly replay of `threshold_default` matched the yearly
environment on all 240 `train` episodes. Against the household as written the rules gain 1.70 to 1.76 (train) and 3.14
to 3.17 (validation) for `threshold_default`, so deciding monthly adds about 1-3% to what the rule itself does: a
detectable but small gain for the funding rules and none for the drawdown rule. On these levers timing is not where
the value is.

**The protocol: paired, on common random numbers.** Every score is a *paired* difference: a policy's utility minus
the utility of the household as written on the same household, trial seed and profile. All policies compared play
the same episodes, so a comparison of two policies is also paired, on identical futures. The independent unit is the
household. Standard errors are over household means, and intervals are household-bootstrap 95% intervals.
Households come from the dataset generator's split rule. Tuning uses the `train` split only. Selecting a
generation uses the `validation` split. Final numbers come from `test`, `heldout_combo` or
`heldout_economy`. The `heldout_economy` households are drawn exactly as the dataset draws them: the training-split
household of the seed with its economy block replaced by the held-out one (`draw_household`), which the environment
already does for that split. Each household gets its own trial seeds (`household_trial_seeds`, a stable hash of the
root, the household and an index, never a reference seed), the same for every policy or candidate compared on it. The profile is fixed, or with `mixed` the one the dataset assigns the household.

**Selection rules and minimum sizes.**

| | Selection set | Rule | Minimum |
|---|---|---|---|
| CEM | `validation` split, fixed, never used for elites | after every generation the distribution's mean and the top elite are scored; the returned rule is the validated vector with the best validation mean (generation 0, the untuned defaults, included) | 60 households x 4 futures |
| `policy_eval` | any evaluation split | a difference is called `better` or `worse` only when its 95% interval excludes 0 | 200 paired episodes from 40 households, else no verdict and the reason |

The tuner does not stop before half its budget. `--patience K` (off by default) stops after that once `K`
generations pass without a better validation mean. A best validation score is a maximum over
generations, so it is biased upward. Quote the `test` split from `policy_eval` instead.
`--allow-small` lifts the tuner's minimums for smoke runs only.

A household's status in `policy_eval` (`on_track`, `at_risk`, `failing`) uses the search's rule on the household as
written. By default the futures are the evaluation's own. At 4 futures no household can be shown `on_track`: the
resolution is 53%, above every tolerance, and the report says so. `--status-trials 64` measures the status on 64
further as-written futures, as the search does.

**Parallelism and caches.** `tune_rules --workers N` evaluates one household per task in `N` spawned processes, every
candidate of the generation on that household. The parent keeps each household's reference and as-written records
once a worker has computed them, and sends them with the household's next task
(`SimulationCache.snapshot` / `preload`, plain data). No worker recomputes another's work, and results do not depend
on the number of workers.

**Commands.**

```bash
# One tuning run (rerun the same command to resume after an interruption)
python -m life_model_gym.train.tune_rules --seed 0 --generations 30 --candidates 24 --households 32 --futures 4 \
    --val-households 60 --val-futures 4 --profile balanced --workers 4 --name threshold_s0
python -m life_model_gym.train.wide_rule --seed 1 --generations 12 --candidates 24 --households 32 --futures 4 \
    --val-households 150 --val-futures 4 --workers 4 --name wide_s1

# Score rules on fresh households and futures
python -m life_model_gym.eval.policy_eval checkpoints/wide/wide_s1.json checkpoints/rules/threshold_s0.json \
    --compare threshold_default --compare as_written --split test --households 60 --trials-per-household 4 --workers 4

# A yearly rule against itself decided every month, on the same futures
python -m life_model_gym.eval.policy_eval threshold_default yearly:threshold_default --compare yearly:threshold_default \
    --cadence month --split validation --households 60 --trials-per-household 4 --workers 3
```

**Outputs.** `checkpoints/rules/` and `checkpoints/wide/` hold `<name>.json` (the tuned rule) and
`<name>.state.json` (the resumable state, with every generation's mean, distribution and validation values);
`reports/tmp/` holds `<name>.txt` (the tuning and validation curves and the final validation score with intervals)
and `policy_eval_<...>.txt` and `.json`.

**What the tests hold.**

- `test_policy_eval.py`: the dense reward sums to the paired return and the household as written earns 0 every
  year; the episode sets come from their splits; the verdict rule; the command line refuses a verdict at 2 episodes.
- `test_tune_rules.py`: CEM improves a synthetic objective, keeps the bounds, the grid and the threshold order, is
  deterministic for a seed and resumes to the same result; there is no stop before half the generations; validation
  episodes are disjoint from the elite-selection episodes and from the train split; the rule JSON round-trips and
  refuses a tampered or private file; a one-generation run on the environment writes a loadable rule.
- `test_wide_rule.py`: the defaults act exactly as the threshold rule's; the delay count, the claim and the masks; the file
  round-trips and refuses a tampered one or another cadence; a one-generation run writes a file `policy_eval` scores (slow).
- `test_monthly_rules.py`: a saved rule records its cadence and is refused for the other; a one-generation monthly run writes
  a monthly rule; `policy_eval --cadence month` scores the household as written exactly 0 and `yearly:threshold_default`
  exactly as the yearly evaluation does.

## Training a neural policy

```bash
# From scratch, and warm-started from a tuned rule
python -m life_model_gym.train.train_policy --seed 0 --levers all --envs 4 --subproc --total-steps 300000 \
    --eval-every 25000 --val-households 50 --val-futures 4 --name ppo_s0
python -m life_model_gym.train.train_policy --seed 0 --levers all --envs 4 --subproc --total-steps 300000 \
    --eval-every 25000 --val-households 50 --val-futures 4 --warm-start checkpoints/rules/threshold_s0.json --name ppo_warm_s0

# Score it on fresh households and futures, against a rule and the household as written
python -m life_model_gym.eval.policy_eval checkpoints/ppo/ppo_s0 --compare threshold_default --compare as_written \
    --split validation --households 60 --trials-per-household 4 --workers 4

# Can the learners find an optimum that is known?
python -m life_model_gym.train.known_optimum --method both
```

`train_policy.py` trains PPO (stable-baselines3, `MultiDiscrete` actions) on the environment. There is no masked
PPO here: a value the masks forbid is played as written, as the environment does. The learning rate decays
linearly to 0 and the entropy bonus from 0.01 to 0.001 over the step budget (`--constant-schedules` keeps both
fixed; see the known-optimum check for why). Observations are normalised by
`VecNormalize` (observations only), and the statistics at the chosen checkpoint are saved as JSON next to the
model. `--warm-start RULES.json` first behaviour-clones a tuned rule: the rule plays training episodes, the
normaliser is fitted to the states it visits, the policy head to its actions (cross-entropy) and the value head
to the returns that followed, and PPO continues from there. The model is stable-baselines3's `model.zip`, which
holds PyTorch tensors. That is acceptable only because nothing loads it at advice time; a neural policy the
adviser used would need a pickle-free format first. The device is the CPU by default: this
network is too small for a GPU to help.

**Monthly decisions** (`--cadence month` for `tune_rules`, `train_policy`, and `policy_eval`; the
default `year` changes nothing). `tune_rules` tunes the same `ThresholdPolicy`, re-evaluated every month. `train_policy`
trains PPO on the edit loop with a masked policy (`src/life_model_gym/train/masked_ppo.py`, since `sb3_contrib` is not installed): the
environment's action mask is appended to the observation and left out of the normalisation (`obs_norm.json` then
records `raw_tail`), and `MaskedEditPolicy`, an `ActorCriticPolicy`, gives every masked action a logit of `-1e8`, so a
masked edit is never sampled or chosen and has no share of the entropy, and the rollout and the update compute
log-likelihoods under the same mask (it is part of the stored observation). Masking rather than the environment's
illegal-edit rule matters here: unmasked, about half of a month's action space is illegal at any time and every
illegal choice silently ends the month, so most of the entropy bonus would go to edits that do nothing. A warm start
clones a monthly rule edit by edit. A month is one or more PPO steps (about 13 per year), and the `paired` reward
still pays once, at the end. **Saved policies record their cadence**: a rule file has `"cadence"` and a model's
manifest `config.cadence` (and `edits`, the edit catalogue); a file without one is yearly, which every file written
before the cadence existed is, and a loader refuses a policy made for another cadence (`RulePolicyError`,
`NeuralPolicyError`). `policy_eval --cadence month yearly:<policy>` replays a yearly rule-like policy monthly
(`YearlyReplay`), so the two cadences are scored on the same futures; a neural policy reads the observation vector
and cannot be replayed.

*The lever catalogue in training.* `train_policy --cadence month --catalogue registry` trains on all 32 levers with
their features (`builtin`: the environment's five and the registry's others; default `none`: the five only). The
environment is described in one place (`envs/layout.py`), so training, demonstrations, validation, evaluation and loading
cannot differ, and a model whose features or actions are not today's is refused with the first difference named. Until
this existed, `--cadence month` trained on 22 actions whatever the registry held.

*Does an edit push rewards away?* An edit takes no simulated time but is a PPO step, so with `gae_lambda` 0.95 per step
every edit makes later rewards count for less. `--gae-time year` measures the decay in simulated time instead (a month is
a twelfth root, an edit nothing). It was tested where the optimum is known (`known_optimum.edit_loop_check`: the
consume-and-save problem played as twelve `advance` steps a year with an edit loop), 3 million steps and 5 seeds an arm:

| `gamma`, `gae_lambda` | Share of the gap to the optimum left open, by seed | Mean |
|---|---|---|
| 0.95 per step (the default) | 0.10, 0.24, 0.10, 0.14, 0.18 | 0.15 |
| the same horizon per year (0.54), edits free | 0.12, 0.15, 0.18, 0.16, 0.07 | 0.14 |
| 0.95 per year, edits free | 0.21, 0.21, 0.24, 0.14, 0.14 | 0.19 |

At one horizon the two are the same within their spread, so the default is unchanged and the option is kept. What the
table does say is that this PPO, which comes within 2% of the optimum on the yearly problem, leaves about 15% open on the
same problem played monthly.

A yearly tuning run still resumes its old state file (the identity leaves the default cadence
out). 
*What monthly decisions cost and bought on the current levers* (generated households only; balanced profile):

| Environment, policy (one process, caches warm, 12 train households x 2 futures) | Decisions/s | Lifetimes/s |
|---|---|---|
| yearly, as written | 138 | 4.08 |
| yearly, `ThresholdPolicy` | 136 | 4.02 |
| monthly, as written (`step_month` or `advance` steps: the same) | 1,468 | 3.68 |
| monthly, `ThresholdPolicy` every month (`step_month`; one edit at a time: 1,480 and 3.60) | 1,487 | 3.62 |

A simulated lifetime costs about 10% more monthly; the engine simulates months either way. The monthly threshold
rule made 280 edits in 24 lifetimes (about one a year).

| Monthly rule minus the same rule replayed yearly (paired, household-bootstrap 95%) | Train, 60 x 4 | Validation, 60 x 4 (`policy_eval`) |
|---|---|---|
| `threshold_default` | +0.053 [0.005, 0.112] | +0.030 [0.019, 0.040] |
| `spend-10_if_fundlt15` (cut in the month funding falls below 15 years, restore in the month it recovers) | +0.021 [0.015, 0.027] | +0.017 [0.012, 0.023] |
| `spend-10_if_ddge15` (the drawdown guardrail, its marks over every month) | -0.019 [-0.089, 0.072] | not run |

The household as written scored exactly 0 monthly and the yearly replay of `threshold_default` matched the yearly
environment on all 240 audit episodes. Against the household as written the rules gain 1.70 to 1.76 (train) and 3.14
to 3.17 (validation) for `threshold_default`, so deciding monthly adds about 1-3% to what the rule itself does: a
detectable but small gain for the funding rules and none for the drawdown rule. On these levers timing is not where
the value is. A smoke PPO run (4,096 steps, warm-started from the monthly default rule) trains, saves and reloads;
behaviour cloning reached 0.989 agreement yet the clone played as written (validation exactly 0): about 97% of the
rule's monthly actions are `advance`, so a clone that always advances agrees almost everywhere. Agreement is not a
useful measure for a monthly clone; edit-only agreement (or class weights) would be.

## Checking a learner against a known optimum

**The known-optimum check** (`known_optimum.py`). A retiree's consume/save problem with the environment's interface:
a yearly `MultiDiscrete([5])` action over the same spending changes, stochastic returns from a three-point
distribution, 10% yearly mortality, a 60-year cap, CRRA utility of consumption (curvature 2) and a CRRA bequest.
Wealth is rounded to a 0.25 grid after each year, so the problem is a finite Markov decision process. Backward
induction on that grid gives the exact optimum; any policy that is a function of the year and the wealth is also
evaluated exactly, and by Monte Carlo on common random numbers. A policy's *gap share* is `(V* - V) / (V* - V_0)`,
with `V_0` the do-nothing policy (as written every year). The fast tests hold the solver to closed forms (linear
utility, with and without mortality), exact evaluation to Monte Carlo and to the gymnasium environment, and the
gap-share arithmetic. What the checks verified (at least 2,000 Monte Carlo episodes are required; 4,000 are used):

Gap share of the returned policy, exactly and (in brackets) by Monte Carlo on the 4,000 fresh episodes, per seed:

| Learner and budget | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Wall time per seed |
|---|---|---|---|---|---|---|---|
| CEM, 24 candidates x 30 generations, 1,000 training episodes per generation, validation 2,000 | 0.43% (0.40) | 1.65% (2.26) | 0.87% (1.44) | 0.82% (0.71) | 0.43% (0.15) | 0.43% (0.14) | 1 s |
| CEM, the same on the exact objective (no sampling noise) | 0.87% | 1.47% | 1.01% | 0.43% | 1.00% | 0.43% | 1 s |
| PPO defaults (`ent_coef` 0.01 annealed to 0.001, learning rate decayed linearly to 0), 4M steps | 1.33% (0.09) | 0.99% (1.32) | 1.44% (1.84) | 0.74% (0.97) | | | 265 s |
| PPO with a constant `ent_coef` 0.01 and learning rate 3e-4, 4M steps | 1.35% (1.34) | 2.66% (3.17) | 2.37% (2.34) | 1.30% (1.59) | | | 260 s |

The Monte Carlo standard errors are 0.2-0.6 points. On the exact objective seeds 6 to 11 gave 1.28, 0.67, 0.43, 0.82,
0.43 and 0.82%: CEM is within 2% on all twelve seeds tried. Each run is one process (PPO's four environments in
`DummyVecEnv`), measured with `cem_check` and `ppo_check`; `python -m life_model_gym.train.known_optimum --method both` runs the
default rows for one seed.

**What it took.** *CEM* from the defaults first ended in a local optimum of the band structure, 10.9% of the gap
away: "-10% below about 3.5 years of funding, +20% above". The better rule adds a -20% band below 1.5 years, which
needs two thresholds and two levels to change at once. A method with independent marginals essentially never
samples that; it happened on the exact objective too, and on several variants of the problem. Carrying the elites
and adding band moves (`merge_split`) fixed it, provided each generation's top elite is validated as well as the
distribution's mean (the mean can lag behind elites that have found the better structure). With the mean alone, 9 of
12 seeds were within 2%, and at 12 generations none were. The budget the method needs is about 700 candidate
evaluations (24 x 30); 16 x 40 = 640 gave 11 of 12. On the environment that is 720 times the episodes of a
generation's batch (92,160 episodes at 32 households x 4 futures, 138,240 at 48 x 4) plus up to 61 validations of
240 episodes; the toy's batches (1,000 episodes) are larger than either, so the environment's tuner works with a
noisier ranking than the one verified here. *PPO* settled near 7% without an entropy bonus (6.66% at 300k
steps, 6.98% at 2M). With a constant bonus of 0.01 it came within 2% on 2 of 4 seeds at 4M steps; annealing the bonus
to 0.001 and decaying the learning rate to 0 brought all four within 2%, so those schedules are the trainer's
defaults. The fast test runs the CEM check on seeds 0 to 5 and asserts each is within 2% exactly; the slow test
(`test_ppo_check`) runs PPO with the defaults on seed 0 for 4M steps (about 4.5 minutes) and asserts below 2%,
exactly and by Monte Carlo.
