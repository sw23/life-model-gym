# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Action masking for PPO on the monthly environment's edit loop, without ``sb3_contrib``.

The monthly :class:`life_model_gym.envs.spec_env.SpecEnv` has a ``Discrete`` action (``advance`` or one edit) and a mask of the
actions legal now. :func:`with_mask` appends the mask to the observation (:class:`MaskedObservation`, a wrapper),
:func:`tail_normalize` normalises every feature but that tail (``VecNormalize`` with the last ``n`` entries left as
they are, so the mask stays 0/1), and :class:`MaskedEditPolicy` (an ``ActorCriticPolicy``) reads the tail and gives
every masked action a logit of :data:`MASKED_LOGIT`, so it is never sampled, never the deterministic choice and has
no share of the entropy. The mask is a function of the observation the rollout buffer stores, so the log-likelihoods
of the update and of the rollout are computed under the same mask. The network also sees the mask as input.
"""

from typing import Any

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import VecNormalize

__all__ = [
    "MASKED_LOGIT",
    "MaskedEditPolicy",
    "MaskedObservation",
    "SimulatedTimeBuffer",
    "TailVecNormalize",
    "tail_normalize",
]

#: The logit of a masked action (finite, so the entropy has no NaN: its probability is 0 to float precision).
MASKED_LOGIT = -1e8


class MaskedEditPolicy(ActorCriticPolicy):
    """An actor-critic policy whose observation ends with the ``mask_size`` entries of the action mask (1: legal);
    masked actions get :data:`MASKED_LOGIT`. ``mask_size`` is the number of ``Discrete`` actions."""

    def __init__(self, *args: Any, mask_size: int, **kwargs: Any):
        self.mask_size = int(mask_size)
        self._mask: th.Tensor | None = None
        super().__init__(*args, **kwargs)
        if not isinstance(self.action_space, gym.spaces.Discrete) or self.action_space.n != self.mask_size:
            raise ValueError("the mask must have one entry per Discrete action")

    def _get_constructor_parameters(self) -> dict[str, Any]:
        data = super()._get_constructor_parameters()
        data["mask_size"] = self.mask_size
        return data

    def _mask_of(self, obs: Any) -> th.Tensor:
        return th.as_tensor(obs)[..., -self.mask_size :] > 0.5

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor):
        if self._mask is None:
            raise RuntimeError("MaskedEditPolicy needs the observation's mask")
        logits = self.action_net(latent_pi)
        logits = th.where(self._mask, logits, th.full_like(logits, MASKED_LOGIT))
        return self.action_dist.proba_distribution(action_logits=logits)

    def _masked(self, method, obs, *args):
        self._mask = self._mask_of(obs)
        try:
            return method(obs, *args)
        finally:
            self._mask = None

    def forward(self, obs: th.Tensor, deterministic: bool = False):
        return self._masked(super().forward, obs, deterministic)

    def evaluate_actions(self, obs: th.Tensor, actions: th.Tensor):
        return self._masked(super().evaluate_actions, obs, actions)

    def get_distribution(self, obs: th.Tensor):
        return self._masked(super().get_distribution, obs)


class MaskedObservation(gym.Wrapper):
    """The monthly environment with the action mask appended to every observation (as 0.0 / 1.0)."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        n = int(env.action_space.n)
        base = env.observation_space
        self.mask_size = n
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([base.low, np.zeros(n, dtype=np.float32)]),
            high=np.concatenate([base.high, np.ones(n, dtype=np.float32)]),
            dtype=np.float32,
        )

    def _with_mask(self, observation: np.ndarray) -> np.ndarray:
        return with_mask(observation, self.env.unwrapped.action_masks())

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        return self._with_mask(observation), info

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return self._with_mask(observation), reward, terminated, truncated, info


def with_mask(observation: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``observation`` with ``mask`` appended (float32)."""
    return np.concatenate([np.asarray(observation, dtype=np.float32), np.asarray(mask, dtype=np.float32)])


class TailVecNormalize(VecNormalize):
    """``VecNormalize`` (observations only) leaving the last :attr:`raw_tail` entries of each observation as they
    are."""

    raw_tail = 0

    def _normalize_obs(self, obs: np.ndarray, obs_rms: Any) -> np.ndarray:
        out = np.array(obs, dtype=np.float64, copy=True)
        head = out.shape[-1] - self.raw_tail
        scaled = super()._normalize_obs(obs, obs_rms)
        out[..., :head] = scaled[..., :head]
        return out

    def _unnormalize_obs(self, obs: np.ndarray, obs_rms: Any) -> np.ndarray:
        out = np.array(obs, dtype=np.float64, copy=True)
        head = out.shape[-1] - self.raw_tail
        out[..., :head] = super()._unnormalize_obs(obs, obs_rms)[..., :head]
        return out


def tail_normalize(venv: Any, raw_tail: int, **kwargs: Any) -> TailVecNormalize:
    """:class:`TailVecNormalize` over ``venv`` with ``raw_tail`` raw entries."""
    vec = TailVecNormalize(venv, **kwargs)
    vec.raw_tail = int(raw_tail)
    return vec


class SimulatedTimeBuffer(RolloutBuffer):
    """A rollout buffer whose ``gamma`` and ``gae_lambda`` are per simulated year rather than per step.

    Action :attr:`ADVANCE` simulates a month and decays both by their twelfth root, so twelve of them decay as one
    year; every other action is an edit, which takes no simulated time, and decays neither. The advantage of a decision
    is then the same however many edits come between it and the rewards that follow."""

    ADVANCE = 0
    MONTHS = 12

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        final = last_values.clone().cpu().numpy().flatten()
        month = self.actions.reshape(self.buffer_size, self.n_envs) == self.ADVANCE
        gamma = np.where(month, self.gamma ** (1 / self.MONTHS), 1.0)
        trace = gamma * np.where(month, self.gae_lambda ** (1 / self.MONTHS), 1.0)
        running = np.zeros(self.n_envs)
        for step in reversed(range(self.buffer_size)):
            last = step == self.buffer_size - 1
            alive = 1.0 - (dones.astype(np.float32) if last else self.episode_starts[step + 1])
            following = final if last else self.values[step + 1]
            delta = self.rewards[step] + gamma[step] * following * alive - self.values[step]
            running = delta + trace[step] * alive * running
            self.advantages[step] = running
        self.returns = self.advantages + self.values
