<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/sw23/life-model-gym/main/.github/assets/logo-dark.svg">
    <img alt="life-model-gym" src="https://raw.githubusercontent.com/sw23/life-model-gym/main/.github/assets/logo-light.svg" width="520">
  </picture>
</h1>

<p align="center"><em>A training environment for household finance decisions</em></p>

[![PyPI](https://img.shields.io/pypi/v/life-model-gym)](https://pypi.org/project/life-model-gym/)
[![CI](https://img.shields.io/github/actions/workflow/status/sw23/life-model-gym/ci.yml?branch=main&label=CI)](https://github.com/sw23/life-model-gym/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/life-model-gym)](https://github.com/sw23/life-model-gym/blob/main/LICENSE)

Train agents and small language models to say what a household should change. life-model-gym generates households,
simulates their finances month by month, and pays a reward for decisions that leave them better off. It follows the
[Gymnasium](https://gymnasium.farama.org) API and is built on the [life-model](https://github.com/sw23/life-model)
simulator, which covers U.S. taxes, Social Security, Medicare, accounts, debts, housing and random markets.

**Status: early.** The pieces below work and are tested. The interface for language models is not built yet, and no trained
policy has beaten the tuned rule so far. Doing that is the point of the project.

> **This is not financial advice.** Everything here is measured on generated households, under the simulator's assumptions
> about returns, taxes and mortality. How well any of it serves a real household is not known.

## Features

- **Gymnasium environment:** Yearly or monthly decisions over a household's lifetime, with 32 levers
- **Paired reward:** The gain over the same household left as it is, on the same simulated futures
- **Generated households:** Training, validation and held-out splits, with no real household's data
- **Oracle:** A search for a household's best proven plan, and datasets of its answers
- **Baselines:** Fixed rules, a tuned rule and an adviser for a policy to beat
- **Training and evaluation:** Rule tuners, a PPO trainer, and scoring on households training never sees

## Installation

```bash
pip install life-model-gym
```

This needs Python 3.12 or newer. To train neural policies too, add PyTorch and Stable-Baselines3:

```bash
pip install 'life-model-gym[train]'
```

## Quick Start

### Step the environment

```python
import gymnasium
import life_model_gym.envs

env = gymnasium.make("LifeModelGym/Household-v0", profile="balanced")
observation, info = env.reset(seed=0)

done = False
while not done:
    action = env.action_space.sample()  # your policy goes here
    observation, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

One episode is one simulated lifetime of a generated household, and each step is a year of it.

### Score a plan

A plan is a list of steps a household can take. Its score is the gain over the household left as it is, in years of the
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

### Ask the oracle

Search for one household's best proven plan. This takes minutes:

```bash
python -m life_model_gym.oracle --seed 12 --workers 8
```

## Documentation

Each package has a guide. A package imports only itself and the ones above it.

| Package | What it is | Guide |
|---|---|---|
| `actions` | Steps a household can take, and plans made of them | [Actions][actions] |
| `reward` | Paired simulated lifetimes, the objective, `score_plan` | [Reward][reward] |
| `households` | Generated households and the splits they belong to | [Households][households] |
| `envs` | The gymnasium environment, yearly or monthly, and its 32 levers | [Environment][environment], [levers][levers], [what their timing is worth][lever_timing] |
| `oracle` | The search for a household's best proven plan, and datasets of its answers | [Oracle][oracle] |
| `baselines` | What a policy has to beat: the household unchanged, fixed rules, a tuned rule, the adviser | [Adviser][adviser], [tuned rule][tuned_rule] |
| `intake` | From a written description of a household to its spec, and to advice | [Intake][intake] |
| `train` | The rule tuners and a PPO trainer, checked on a problem with a known optimum | [Training][training] |
| `eval` | Policies scored on held-out households, on the same futures | [Training][training] |
| `intake_lab` | Scoring and fine-tuning what reads the descriptions | [Scoring the readers][intake_lab] |

## Judging a Policy

- **Splits.** Every household belongs to one split by a hash of its seed. Train on `train`, choose on `validation`, report on
  `test`, `heldout_combo` (kinds of household training never sees) and `heldout_economy` (an economy it never sees).
- **Same futures.** Every policy meets the same futures, so scores are compared future by future.
- **Households are the unit.** Intervals resample households. A verdict needs at least 40 of them and 200 episodes.
- **Versions change scores.** The simulator is part of the measurement, so report the exact `life-model` and
  `life-model-gym` versions with a result.
- **`test` has been used** while the baselines were built. A benchmark needs a new, sealed set.

The oracle is not an upper bound. It proves cautious steps one at a time and leaves spending and working longer to the
household, so a policy can score higher than it does.

## Roadmap

1. An oracle that maximises the reward over every action a policy has, and its lead over the tuned rule: how much there is to
   win.
2. A task for language models: a household, a goal and a limited number of simulator calls in, a plan out.
3. Small language models trained on it, first from the oracle's answers, then from the reward.
4. A benchmark with sealed households, and a leaderboard.

## Development

```bash
git clone https://github.com/sw23/life-model-gym
cd life-model-gym
pip install -e ".[train,dev]"
python -m pytest -n auto -m "not slow"
```

[AGENTS.md][agents] has the rest of the commands, the rules the code follows and the release steps. Bug reports and ideas
are welcome in the [issues](https://github.com/sw23/life-model-gym/issues).

## Privacy

Training, evaluation and dataset generation use generated households only. Their entry points take seeds, not household
files, and refuse a path inside a `my-models/` directory, where real households are kept. Datasets, checkpoints and reports
are git-ignored, except one small sample in `data/`.

## How to Cite

If you use this package in your research, please cite it with the version you ran:

```bibtex
@software{life_model_gym,
  author = {Spencer Williams},
  title = {life-model-gym: A Training Environment for Household Finance Decisions},
  url = {https://github.com/sw23/life-model-gym},
  version = {0.1.0a1},
  year = 2026
}
```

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
[intake]: https://github.com/sw23/life-model-gym/blob/main/docs/intake.md
[training]: https://github.com/sw23/life-model-gym/blob/main/docs/training.md
[intake_lab]: https://github.com/sw23/life-model-gym/blob/main/docs/intake_lab.md
[license]: https://github.com/sw23/life-model-gym/blob/main/LICENSE
[agents]: https://github.com/sw23/life-model-gym/blob/main/AGENTS.md
