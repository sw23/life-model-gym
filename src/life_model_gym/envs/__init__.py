# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""The decision environment: one episode is one simulated future of one household.

Importing this package registers ``LifeModelGym/Household-v0`` with gymnasium: a yearly decision for a generated household
of the ``train`` split. Keyword arguments are :class:`~life_model_gym.envs.sampled_env.SampledConfig`'s fields::

    import gymnasium
    import life_model_gym.envs

    env = gymnasium.make("LifeModelGym/Household-v0", profile="balanced")
"""

import gymnasium

gymnasium.register("LifeModelGym/Household-v0", entry_point="life_model_gym.envs.sampled_env:SampledEnv")
