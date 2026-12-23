<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sw23/life-model-gym/main/.github/assets/logo-dark.svg">
    <img alt="life-model-gym" src="https://raw.githubusercontent.com/sw23/life-model-gym/main/.github/assets/logo-light.svg" width="520">
  </picture>
</h1>

A training environment for household finance decisions. Simulated households, a reward, an oracle and baselines, for training
agents and small language models that say what a household should change.

The simulator behind it is [life-model](https://github.com/sw23/life-model): month-by-month lifetimes with U.S. taxes,
Social Security, Medicare, accounts, debts, housing and random markets.

> **This is not financial advice.** Everything here is measured on generated households, under the simulator's assumptions
> about returns, taxes and mortality. How well any of it serves a real household is not known.

**Status: early.** The pieces below work and are tested. The interface for language models is not built yet, and no trained
policy has beaten the tuned rule so far. Doing that is the point of the project.

## Quick start

```bash
git clone https://github.com/sw23/life-model-gym && cd life-model-gym
pip install -e ".[train,dev]"     # leave out train unless you train neural policies
```

Score a plan. The reward is the gain over the same household left as it is, on the same simulated futures, in years of the
household's own spending:

```python
from life_model_gym.actions.steps import applicable_steps
from life_model_gym.households.splits import draw_household, split_household_seeds
from life_model_gym.reward.score import PlanScorer

household = draw_household("train", split_household_seeds("train", 0, 1)[0])
scorer = PlanScorer(household.spec, profile="balanced", futures=16)

for step in applicable_steps(household.spec)[:5]:
    print(step.token(), scorer.score(step.token()).gain)

scorer.score("sell everything").error  # a plan that makes no sense is an answer, not an exception
```

Decide year by year instead:

```python
import gymnasium
import life_model_gym.envs

env = gymnasium.make("LifeModelGym/Household-v0", profile="balanced")
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Ask the oracle:

```bash
python -m life_model_gym.oracle --seed 12 --workers 8
```

## The parts

A part imports only itself and the parts above it (`tests/test_layers.py` checks it).

| Package | What it is | Guide |
|---|---|---|
| `actions` | Steps a household can take, and plans made of them | [Actions][actions] |
| `reward` | Paired simulated lifetimes, the objective, `score_plan` | [Reward][reward] |
| `households` | Generated households and the splits they belong to | [Households][households] |
| `envs` | The gymnasium environment, yearly or monthly, and its 32 levers | [Environment][environment], [levers][levers], [what their timing is worth][lever_timing] |
| `oracle` | The search for a household's best proven plan, and datasets of its answers | [Oracle][oracle] |
| `baselines` | What a policy has to beat: the household unchanged, fixed rules, a tuned rule, the adviser | [Adviser][adviser], [tuned rule][tuned_rule] |
| `train` | The rule tuners and a PPO trainer, checked on a problem with a known optimum | [Training][training] |
| `eval` | Policies scored on held-out households, on the same futures | [Training][training] |

## Judging a policy

- **Splits.** Every household belongs to one split by a hash of its seed. Train on `train`, choose on `validation`, report on
  `test`, `heldout_combo` (kinds of household training never sees) and `heldout_economy` (an economy it never sees).
- **Same futures.** Every policy meets the same futures, so scores are compared future by future.
- **Households are the unit.** Intervals resample households. A verdict needs at least 40 of them and 200 episodes.
- **Versions change scores.** The simulator is part of the measurement, so report the exact `life-model` and
  `life-model-gym` versions with a result.
- **`test` has been used** while the baselines were built. A benchmark needs a new, sealed set.

The oracle is not an upper bound. It proves cautious steps one at a time and leaves spending and working longer to the
household, so a policy can score higher than it does.

## Where it is going

1. An oracle that maximises the reward over every action a policy has, and its lead over the tuned rule: how much there is to
   win.
2. A task for language models: a household, a goal and a limited number of simulator calls in, a plan out.
3. Small language models trained on it, first from the oracle's answers, then from the reward.
4. A benchmark with sealed households, and a leaderboard.

## Privacy

Training, evaluation and dataset generation use generated households only. Their entry points take seeds, not household
files, and refuse a path inside a `my-models/` directory, where real households are kept. Datasets, checkpoints and reports
are git-ignored, except one small sample in `data/`.

## License

[MIT][license]

<!-- Full addresses: PyPI shows this file too, and relative links break there. -->
[actions]: https://github.com/sw23/life-model-gym/blob/main/docs/actions.md
[reward]: https://github.com/sw23/life-model-gym/blob/main/docs/reward.md
[households]: https://github.com/sw23/life-model-gym/blob/main/docs/households.md
[environment]: https://github.com/sw23/life-model-gym/blob/main/docs/environment.md
[levers]: https://github.com/sw23/life-model-gym/blob/main/docs/levers.md
[lever_timing]: https://github.com/sw23/life-model-gym/blob/main/docs/lever_timing.md
[oracle]: https://github.com/sw23/life-model-gym/blob/main/docs/oracle.md
[adviser]: https://github.com/sw23/life-model-gym/blob/main/docs/adviser.md
[tuned_rule]: https://github.com/sw23/life-model-gym/blob/main/docs/tuned_rule.md
[training]: https://github.com/sw23/life-model-gym/blob/main/docs/training.md
[license]: https://github.com/sw23/life-model-gym/blob/main/LICENSE
