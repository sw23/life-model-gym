# Copyright 2026 Spencer Williams
#
# Use of this source code is governed by an MIT license:
# https://github.com/sw23/life-model-gym/blob/main/LICENSE

"""Train a neural decision policy for :class:`life_model_gym.envs.spec_env.SpecEnv` with PPO (stable-baselines3).

``python -m life_model_gym.train.train_policy [--seed 0] [--reward paired|paired_dense] [--levers spend|spend_alloc|all]
[--envs 1] [--subproc] [--net 64,64] [--total-steps 300000] [--eval-every 25000] [--val-households 50]
[--val-futures 4] [--train-households 200] [--futures-per-household 8] [--profile balanced|mixed|NAME]
[--warm-start RULES.json] [--cadence year|month] [--device cpu] [--name NAME]``

**The learner.** PPO with a ``MultiDiscrete`` action, one value per slot of the environment's action vector. There is
no masked PPO here: a value the environment's masks forbid is played as written (the environment's own rule), so the
policy learns which values change nothing. The learning rate decays linearly to ``--lr-final`` (0) and the entropy
bonus from ``--ent-coef`` (0.01) to ``--ent-coef-final`` (0.001) over the step budget (``--constant-schedules`` keeps
both fixed); on the known-optimum problem the bonus was needed to avoid an early collapse and the schedules to settle
within 2% of the optimum on every seed tried. Observations are normalised by a running mean and variance (stable-
baselines3's ``VecNormalize`` on observations only; rewards are not normalised); the statistics in force at the
chosen checkpoint are saved with it as JSON. The default discount is 1: the ``paired`` reward pays once, at the end.

**The monthly edit loop** (``--cadence month``). The action is one ``Discrete`` index (``advance`` or one edit, see
:mod:`life_model_gym.envs.spec_env`). The policy is :class:`life_model_gym.train.masked_ppo.MaskedEditPolicy`: the environment's action mask is
appended to the observation, left out of the normalisation, and every masked action gets a logit of ``-1e8``, so a
masked edit is never sampled and the edit loop of every month ends (each lever at most once a month, ``advance``
always legal). The network sees the mask too. A month is one or more PPO steps, so an episode is about 13 times
longer than a yearly one and the ``paired`` reward still pays once, at the end. The model records the cadence; a
model is refused for another.

*The levers.* ``--catalogue registry`` (or ``builtin``) trains on the whole lever catalogue with its features; without
it the monthly environment has the yearly levers only. Training, demonstrations, validation, evaluation and loading take
their environment from one description (:mod:`life_model_gym.envs.layout`), and a model whose features or actions are not the
ones it gives now is refused.

*Time.* ``gamma`` and ``gae_lambda`` are per simulated year (``--gae-time year``): a month's ``advance`` decays the
advantage's trace by their twelfth root and an edit, which takes no simulated time, does not decay it at all
(:class:`~life_model_gym.train.masked_ppo.SimulatedTimeBuffer`). Per PPO step (``--gae-time step``, as earlier runs), 0.95 leaves
half the credit after 14 steps, about a year of monthly decisions, and every edit made brings later rewards further
away.

**Episodes.** Training households are the first ``--train-households`` of the ``train`` split (from a root derived
from ``--seed``); with ``--envs N`` environment ``i`` plays households ``i, i + N, ...`` of them, so each household's
cache is filled in one place. Each household has ``--futures-per-household`` trial seeds of its own, so its
as-written record is simulated once per future and reused (0: a fresh trial seed every episode, which simulates the
as-written future anew each time). The profile is the named one, or with ``mixed`` the dataset's for the household.
Every draw derives from ``--seed`` and the environment's index. ``--envs`` copies run in this process
(``DummyVecEnv``, sharing one cache) or with ``--subproc`` in spawned processes (``SubprocVecEnv``, a cache each).

**Warm start** (``--warm-start RULES.json``, a policy from :mod:`life_model_gym.train.tune_rules`): the rule policy plays
``--bc-episodes`` training episodes; the observation normaliser is fitted to the states it visits, the policy head is
fitted to its actions by cross-entropy (the log-likelihood of every slot's chosen value) and the value head to the
discounted returns that followed, for ``--bc-epochs`` passes; then PPO continues from there.

**Checkpoint selection.** Before training, at the first PPO update boundary at or past every ``--eval-every`` steps
(so the policy scored is one an update produced) and at the end, the current policy plays deterministically
(the most likely value in every slot) on a fixed validation set: ``--val-households`` households of the
``validation`` split (at least 50) with ``--val-futures`` futures each (at least 200 paired episodes), the same
episodes every time, paired against the household as written. The policy with the best validation mean is kept (the
starting policy included: with a warm start, the behaviour-cloned policy). There is no early stop before half the
step budget; ``--patience K`` stops after that once ``K`` evaluations pass without a better mean (off by default). The
best validation score is a maximum over evaluations and so biased upward: score the model on the ``test`` split with
:mod:`life_model_gym.eval.policy_eval`.

**Outputs** (``checkpoints/ppo/<name>/``): ``model.zip`` (stable-baselines3's file at the chosen
checkpoint; it holds PyTorch tensors and is never loaded at advice time), ``obs_norm.json`` (the normaliser),
``manifest.json`` (the config, seeds, code and library versions, feature and slot names, the validation curve,
SHA-256 checksums of both files) and ``report.txt`` (the validation curve with standard errors), also copied to
``reports/tmp/<name>.txt``. :func:`load_neural_policy` refuses a directory whose files do not match their
checksums or whose features or slots differ from the code's.
"""

import argparse
import hashlib
import json
import math
import platform
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from life_model_gym.baselines.policies import Policy
from life_model_gym.paths import CHECKPOINTS as ALL_CHECKPOINTS
from life_model_gym.paths import REPORTS

__all__ = [
    "MIN_VAL_EPISODES",
    "MIN_VAL_HOUSEHOLDS",
    "NEURAL_FORMAT",
    "NeuralPolicy",
    "ObsNormalizer",
    "TrainConfig",
    "TrainingEnv",
    "behaviour_clone",
    "collect_demonstrations",
    "load_neural_policy",
    "main",
    "train",
    "train_ppo",
]

NEURAL_FORMAT = "life-model-neural-policy"
NEURAL_FORMAT_VERSION = 1
#: The fewest validation households and paired episodes of a real run (``--allow-small`` lifts it).
MIN_VAL_HOUSEHOLDS = 50
MIN_VAL_EPISODES = 200

CHECKPOINTS = ALL_CHECKPOINTS / "ppo"
#: What one step of ``gae_lambda`` and ``gamma`` spans in a monthly run: a PPO ``step``, or a simulated ``year``.
GAE_TIMES = ("step", "year")
#: The run's root seeds (the first three are :data:`life_model_gym.train.tune_rules.DERIVED_SEEDS`).
SEED_NAMES = ("train_root", "validation_root", "validation_trial_root", "futures_root", "episodes_root")


# --------------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainConfig:
    """One PPO run (see the module docstring and ``--help``)."""

    seed: int = 0
    reward: str = "paired"
    levers: str = "all"
    envs: int = 1
    subproc: bool = False
    net: tuple[int, ...] = (64, 64)
    total_steps: int = 300_000
    eval_every: int = 25_000
    val_households: int = 50
    val_futures: int = 4
    train_households: int = 200
    futures_per_household: int = 8
    profile: str = "balanced"
    device: str = "cpu"
    n_steps: int = 1024
    batch_size: int = 256
    n_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01
    lr_final: float | None = 0.0
    ent_coef_final: float | None = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    warm_start: str | None = None
    bc_episodes: int = 400
    bc_epochs: int = 20
    bc_learning_rate: float = 1e-3
    torch_threads: int = 1
    patience: int | None = None
    reference_trials: int = 16
    allow_small: bool = False
    cadence: str = "year"
    catalogue: str = "none"
    gae_time: str = "step"

    def __post_init__(self):
        from life_model_gym.envs.layout import CATALOGUES
        from life_model_gym.envs.spec_env import CADENCES, LEVER_SETS

        if self.catalogue not in CATALOGUES:
            raise ValueError(f"catalogue must be one of {CATALOGUES}, got {self.catalogue!r}")
        if self.catalogue != "none" and self.cadence != "month":
            raise ValueError("a lever catalogue needs cadence='month'")
        if self.gae_time not in GAE_TIMES:
            raise ValueError(f"gae_time must be one of {GAE_TIMES}, got {self.gae_time!r}")

        if self.cadence not in CADENCES:
            raise ValueError(f"cadence must be one of {CADENCES}, got {self.cadence!r}")
        if self.reward not in ("paired", "paired_dense"):
            raise ValueError(f"reward must be paired or paired_dense, got {self.reward!r}")
        if self.levers not in LEVER_SETS:
            raise ValueError(f"levers must be one of {', '.join(LEVER_SETS)}")
        if self.envs < 1 or self.total_steps < 1 or self.eval_every < 1:
            raise ValueError("envs, total_steps and eval_every must be at least 1")
        if self.train_households < self.envs:
            raise ValueError("every environment needs at least one training household")
        episodes = self.val_households * self.val_futures
        if not self.allow_small and (self.val_households < MIN_VAL_HOUSEHOLDS or episodes < MIN_VAL_EPISODES):
            raise ValueError(
                f"the validation set needs at least {MIN_VAL_HOUSEHOLDS} households and {MIN_VAL_EPISODES} paired "
                "episodes (--allow-small for a smoke run)"
            )


# --------------------------------------------------------------------------------------------------
# The policy wrapper and its file
# --------------------------------------------------------------------------------------------------


@dataclass
class ObsNormalizer:
    """``VecNormalize``'s observation transform with its statistics as plain numbers."""

    mean: np.ndarray
    var: np.ndarray
    count: float
    clip: float = 10.0
    epsilon: float = 1e-8
    #: The last entries left as they are (the monthly action mask; 0 for a yearly model).
    raw_tail: int = 0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(obs) - self.mean) / np.sqrt(self.var + self.epsilon)
        scaled = np.clip(scaled, -self.clip, self.clip)  # as VecNormalize.normalize_obs
        if self.raw_tail:
            raw = np.asarray(obs, dtype=np.float64)
            scaled[..., -self.raw_tail :] = raw[..., -self.raw_tail :]
        return scaled.astype(np.float32)

    @classmethod
    def from_vec_normalize(cls, vec: Any) -> "ObsNormalizer":
        rms = vec.obs_rms
        return cls(
            np.array(rms.mean, dtype=np.float64, copy=True),
            np.array(rms.var, dtype=np.float64, copy=True),
            float(rms.count),
            float(vec.clip_obs),
            float(vec.epsilon),
            int(getattr(vec, "raw_tail", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        out = {
            "mean": [float(v) for v in self.mean],
            "var": [float(v) for v in self.var],
            "count": float(self.count),
            "clip": self.clip,
            "epsilon": self.epsilon,
        }
        if self.raw_tail:
            out["raw_tail"] = int(self.raw_tail)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ObsNormalizer":
        return cls(
            np.array(data["mean"], dtype=np.float64),
            np.array(data["var"], dtype=np.float64),
            float(data["count"]),
            float(data["clip"]),
            float(data["epsilon"]),
            int(data.get("raw_tail", 0)),
        )


class NeuralPolicy(Policy):
    """A trained model as a :class:`~life_model_gym.baselines.policies.Policy`: the observation normalised, then the most likely
    value of every slot (``deterministic=True``). A yearly model does not read the masks (the environment plays a
    forbidden value as written); a monthly one (``cadence="month"``) appends ``info["action_mask"]`` to the
    observation, as it was trained, and returns one action index."""

    #: It reads the observation vector (so it cannot be replayed on another cadence).
    reads_vector = True

    def __init__(
        self,
        model: Any,
        normalizer: ObsNormalizer,
        levers: str,
        name: str = "ppo",
        cadence: str = "year",
        catalogue: str = "none",
    ):
        self.model, self.normalizer, self.levers, self.name = model, normalizer, levers, name
        self.cadence, self.catalogue = cadence, catalogue

    def act_batch(self, observations: np.ndarray) -> np.ndarray:
        normalized = self.normalizer(np.asarray(observations).reshape(len(observations), -1))
        actions, _ = self.model.predict(normalized, deterministic=True)
        return np.asarray(actions, dtype=np.int64)

    def act(self, observation: np.ndarray, info: Mapping[str, Any] | None = None) -> Any:
        if self.cadence == "month":
            from .masked_ppo import with_mask

            assert info is not None
            return int(self.act_batch(with_mask(observation, info["action_mask"])[None, :])[0])
        return self.act_batch(np.asarray(observation)[None, :])[0]


def _sha_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def library_versions() -> dict[str, str]:
    import stable_baselines3
    import torch

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "gymnasium": gym.__version__,
    }


class NeuralPolicyError(ValueError):
    """A neural-policy directory this code cannot use as it is."""


def load_neural_policy(
    path: str | Path, *, check_features: bool = True, cadence: str = "year"
) -> tuple[NeuralPolicy, dict[str, Any]]:
    """``(NeuralPolicy, manifest)`` from a directory written by :func:`train` (or its ``model.zip``). Refuses a
    private path, another format, files that do not match their checksums, a model made for another decision
    cadence than ``cadence`` (a manifest without one is yearly), and (``check_features``) a model made for other
    observation features or action slots (monthly: edits) than the code's."""
    from stable_baselines3 import PPO

    from life_model_gym.guards import require_synthetic_source

    root = Path(require_synthetic_source(path))
    if root.suffix == ".zip":
        root = root.parent
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise NeuralPolicyError(f"{root} has no manifest.json: not a neural-policy directory")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != NEURAL_FORMAT or manifest.get("format_version") != NEURAL_FORMAT_VERSION:
        raise NeuralPolicyError(f"{manifest_path} is not a {NEURAL_FORMAT} manifest of version {NEURAL_FORMAT_VERSION}")
    for name, digest in manifest["files"].items():
        file = root / name
        if not file.is_file() or _sha_file(file) != digest:
            raise NeuralPolicyError(f"{file} is missing or does not match its checksum; the directory was changed")
    made_for = manifest["config"].get("cadence", "year")
    if made_for != cadence:
        raise NeuralPolicyError(
            f"{root} was trained for {made_for}ly decisions and cannot be used for {cadence}ly ones"
        )
    catalogue = manifest["config"].get("catalogue", "none")
    if check_features:
        from life_model_gym.envs.layout import LayoutMismatch, check_layout, policy_env_config

        config = policy_env_config(levers=manifest["config"]["levers"], cadence=made_for, catalogue=catalogue)
        try:
            check_layout(manifest, config, str(root))
        except LayoutMismatch as error:
            raise NeuralPolicyError(str(error)) from None
    normalizer = ObsNormalizer.from_dict(json.loads((root / "obs_norm.json").read_text(encoding="utf-8")))
    model = PPO.load(root / "model.zip", device="cpu")
    policy = NeuralPolicy(model, normalizer, manifest["config"]["levers"], name=root.name, cadence=made_for,
                          catalogue=catalogue)  # fmt: skip
    return policy, manifest


# --------------------------------------------------------------------------------------------------
# The training environment
# --------------------------------------------------------------------------------------------------


class TrainingEnv(gym.Wrapper):
    """A :class:`~life_model_gym.envs.spec_env.SpecEnv` drawing its episodes from fixed training households and their futures (see
    the module docstring), with ``info`` cut to what training needs (``paired`` at the end). Its draws come from its
    own generator, seeded at construction; a seed given to ``reset`` is ignored."""

    def __init__(
        self,
        env: Any,
        households: Sequence[int],
        *,
        futures: Mapping[int, Sequence[int]] | None,
        profile: str,
        seed: Sequence[int],
        reserved: Sequence[int],
    ):
        super().__init__(env)
        from life_model_gym.envs.episodes import episode_profile

        if not households:
            raise ValueError("no training household")
        self.households = [int(h) for h in households]
        self.futures = {int(h): [int(s) for s in v] for h, v in (futures or {}).items()}
        self.profiles = {h: episode_profile(profile, h) for h in self.households}
        self.reserved = frozenset(int(s) for s in reserved)
        self.rng = np.random.default_rng([int(s) for s in seed])
        #: Monthly: the action mask is appended to the observation (:mod:`life_model_gym.train.masked_ppo`).
        self.mask_size = 0
        if getattr(env.unwrapped, "cadence", "year") == "month":
            from .masked_ppo import MaskedObservation

            self.mask_size = int(env.action_space.n)
            self.observation_space = MaskedObservation(env).observation_space

    def draw(self) -> dict[str, Any]:
        """The next episode's options."""
        household = self.households[int(self.rng.integers(len(self.households)))]
        seeds = self.futures.get(household)
        if seeds:
            trial = seeds[int(self.rng.integers(len(seeds)))]
        else:
            trial = int(self.rng.integers(0, 2**32))
            while trial in self.reserved:
                trial = int(self.rng.integers(0, 2**32))
        return {"household_seed": household, "trial_seed": int(trial), "profile": self.profiles[household]}

    def _observed(self, observation: np.ndarray) -> np.ndarray:
        if not self.mask_size:
            return observation
        from .masked_ppo import with_mask

        return with_mask(observation, self.env.unwrapped.action_masks())

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        observation, _ = self.env.reset(options=self.draw())
        return self._observed(observation), {}

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        out = {"paired": float(info["paired"])} if terminated else {}
        return self._observed(observation), reward, terminated, truncated, out


# --------------------------------------------------------------------------------------------------
# Behaviour cloning
# --------------------------------------------------------------------------------------------------


def _returns(rewards: Sequence[float], gamma: float) -> list[float]:
    out, running = [0.0] * len(rewards), 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = float(rewards[i]) + gamma * running
        out[i] = running
    return out


def collect_demonstrations(
    policy: Policy, env: Any, draw: Callable[[], Mapping[str, Any]], episodes: int, gamma: float
) -> dict[str, Any]:
    """``policy``'s states, actions and the discounted returns that followed, over ``episodes`` episodes of ``env``
    (a :class:`~life_model_gym.envs.spec_env.SpecEnv`, whose ``info`` rule-like policies read), each started with ``draw()``. In the
    monthly environment each state carries its action mask (as the trainer's observation does) and a policy with
    ``month_edits`` is recorded edit by edit, then ``advance``."""
    monthly = getattr(env, "cadence", "year") == "month"
    observations, actions, returns, paired = [], [], [], []
    for _ in range(int(episodes)):
        observation, info = env.reset(options=dict(draw()))
        policy.reset(info)
        rewards = []
        pending: list[int] = []
        while True:
            if monthly:
                from life_model_gym.envs.spec_env import ADVANCE

                from .masked_ppo import with_mask

                if not pending:
                    if hasattr(policy, "month_edits"):
                        pending = [env.edit_index(e) for e in policy.month_edits(observation, info)] + [ADVANCE]
                    else:
                        pending = [int(policy.act(observation, info))]
                action = np.int64(pending.pop(0))
                state = with_mask(observation, env.action_masks())
            else:
                action = np.asarray(policy.act(observation, info), dtype=np.int64)
                state = np.asarray(observation, dtype=np.float32)
            observations.append(state)
            actions.append(action)
            observation, reward, terminated, truncated, info = env.step(action)
            rewards.append(float(reward))
            if terminated or truncated:
                break
        returns.extend(_returns(rewards, gamma))
        paired.append(float(info.get("paired", sum(rewards))))
    return {
        "observations": np.asarray(observations, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "returns": np.asarray(returns, dtype=np.float32),
        "episode_returns": paired,
    }


def behaviour_clone(
    model: Any,
    vec_normalize: Any,
    demonstrations: Mapping[str, Any],
    *,
    epochs: int,
    learning_rate: float = 1e-3,
    batch_size: int = 256,
    seed: int = 0,
) -> dict[str, Any]:
    """Fit ``model``'s observation normaliser to the demonstrations' states, its policy head to their actions (cross
    entropy) and its value head to their returns (squared error), ``epochs`` passes. Returns the final loss and the
    share of states whose most likely action equals the demonstrated one in every slot."""
    import torch

    observations = np.asarray(demonstrations["observations"], dtype=np.float64)
    vec_normalize.obs_rms.update(observations)
    normalized = vec_normalize.normalize_obs(observations).astype(np.float32)
    policy = model.policy
    device = policy.device
    obs_t = torch.as_tensor(normalized, device=device)
    act_t = torch.as_tensor(np.asarray(demonstrations["actions"]), device=device)
    ret_t = torch.as_tensor(np.asarray(demonstrations["returns"], dtype=np.float32), device=device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    rng = np.random.default_rng([int(seed), 99])
    policy.set_training_mode(True)
    n, last = len(obs_t), math.nan
    for _ in range(int(epochs)):
        order = torch.as_tensor(rng.permutation(n), device=device)
        for start in range(0, n, batch_size):
            index = order[start : start + batch_size]
            values, log_prob, _ = policy.evaluate_actions(obs_t[index], act_t[index])
            loss = -log_prob.mean() + 0.5 * torch.nn.functional.mse_loss(values.flatten(), ret_t[index])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            last = float(loss.item())
    policy.set_training_mode(False)
    with torch.no_grad():
        chosen = policy.get_distribution(obs_t).mode().cpu().numpy()
    shown = np.asarray(demonstrations["actions"]).reshape(n, -1)
    agreement = float(np.mean(np.all(chosen.reshape(n, -1) == shown, axis=1))) if n else math.nan
    return {"samples": int(n), "epochs": int(epochs), "loss": last, "agreement": agreement}


# --------------------------------------------------------------------------------------------------
# The generic loop
# --------------------------------------------------------------------------------------------------


def _selection_callback(base: Any):
    class Selection(base):
        """Evaluates before training, at the first update boundary at or after every ``every`` steps, and at the end;
        keeps the best model; may stop after half the budget when ``patience`` evaluations pass without a better
        mean."""

        def __init__(self, evaluate, every, total, out_dir, patience, say):
            super().__init__(verbose=0)
            self.evaluate, self.every, self.total = evaluate, int(every), int(total)
            self.out_dir, self.patience, self.say = out_dir, patience, say
            self.cadence = "year"
            self.curve: list[dict[str, Any]] = []
            self.best: dict[str, Any] | None = None
            self.stopped: str | None = None
            self.entropy: tuple[float, float] | None = None
            self.next_eval = 0
            self.started = time.perf_counter()

        def _vec_normalize(self):
            return self.model.get_vec_normalize_env()

        def run_evaluation(self) -> None:
            normalizer = ObsNormalizer.from_vec_normalize(self._vec_normalize())
            policy = NeuralPolicy(self.model, normalizer, levers="", name="current", cadence=self.cadence)
            start = time.perf_counter()
            scored = dict(self.evaluate(policy))
            entry = {
                "steps": int(self.num_timesteps),
                "mean": float(scored["mean"]),
                "se": float(scored.get("se", math.nan)),
                "episodes": int(scored.get("episodes", len(scored.get("values", [])))),
                "eval_seconds": time.perf_counter() - start,
                "elapsed_seconds": time.perf_counter() - self.started,
            }
            self.curve.append(entry)
            if self.best is None or entry["mean"] > self.best["mean"]:
                self.best = dict(entry)
                self.model.save(self.out_dir / "model.zip")
                (self.out_dir / "obs_norm.json").write_text(json.dumps(normalizer.to_dict()) + "\n", encoding="utf-8")
            self.say(
                f"steps {entry['steps']:>9}  validation {entry['mean']:+.4f} (SE {entry['se']:.4f})  best "
                f"{self.best['mean']:+.4f} at {self.best['steps']}  {entry['elapsed_seconds']:.0f} s"
            )

        def _on_training_start(self) -> None:
            self.run_evaluation()
            self.next_eval = self.every

        def _on_rollout_start(self) -> None:
            if self.entropy is not None:  # the entropy bonus, linear in the steps done
                start, final = self.entropy
                self.model.ent_coef = start + (final - start) * min(self.num_timesteps / self.total, 1.0)
            # Between PPO updates: the policy evaluated is one an update produced.
            if self.num_timesteps < self.next_eval:
                return
            self.run_evaluation()
            while self.next_eval <= self.num_timesteps:
                self.next_eval += self.every
            if self.patience is not None and self.num_timesteps >= self.total / 2:
                since = sum(1 for e in self.curve if e["steps"] > self.best["steps"])
                if since >= self.patience:
                    self.stopped = f"no better validation mean in {since} evaluations after half the budget"

        def _on_step(self) -> bool:
            return self.stopped is None

        def _on_training_end(self) -> None:
            if not self.curve or self.curve[-1]["steps"] < self.num_timesteps:
                self.run_evaluation()

    return Selection


def train_ppo(
    make_env: Callable[[int], gym.Env],
    evaluate: Callable[[NeuralPolicy], Mapping[str, Any]],
    config: TrainConfig,
    out_dir: str | Path,
    *,
    demonstrations: Mapping[str, Any] | None = None,
    say: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """PPO on ``config.envs`` copies of ``make_env(i)`` with checkpoint selection by ``evaluate`` (see the module
    docstring). Writes ``model.zip`` and ``obs_norm.json`` of the best evaluation into ``out_dir``; returns the
    validation curve, the best entry, the behaviour-cloning statistics and the wall time."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    say = say or (lambda message: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(config.torch_threads))
    started = time.perf_counter()
    factories = [lambda i=i: Monitor(make_env(i)) for i in range(config.envs)]
    venv = SubprocVecEnv(factories, start_method="spawn") if config.subproc else DummyVecEnv(factories)
    policy_class: Any = "MlpPolicy"
    policy_kwargs: dict[str, Any] = {"net_arch": {"pi": list(config.net), "vf": list(config.net)}}
    buffer: dict[str, Any] = {}
    if config.cadence == "month":
        from .masked_ppo import MaskedEditPolicy, SimulatedTimeBuffer, tail_normalize

        if config.gae_time == "year":
            buffer = {"rollout_buffer_class": SimulatedTimeBuffer}

        mask_size = int(venv.action_space.n)
        vec = tail_normalize(venv, mask_size, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=config.gamma)
        policy_class = MaskedEditPolicy
        policy_kwargs["mask_size"] = mask_size
    else:
        vec = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=config.gamma)
    learning_rate: Any = config.learning_rate
    if config.lr_final is not None:
        start_lr, final_lr = float(config.learning_rate), float(config.lr_final)

        def learning_rate(progress_remaining: float) -> float:  # stable-baselines3 passes 1 at the start, 0 at the end
            return final_lr + (start_lr - final_lr) * progress_remaining

    model = PPO(
        policy_class,
        vec,
        learning_rate=learning_rate,
        n_steps=config.n_steps,
        batch_size=config.batch_size,
        n_epochs=config.n_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        ent_coef=config.ent_coef,
        vf_coef=config.vf_coef,
        max_grad_norm=config.max_grad_norm,
        policy_kwargs=policy_kwargs,
        seed=config.seed,
        device=config.device,
        verbose=0,
        **buffer,
    )
    cloned = None
    if demonstrations is not None:
        cloned = behaviour_clone(
            model,
            vec,
            demonstrations,
            epochs=config.bc_epochs,
            learning_rate=config.bc_learning_rate,
            seed=config.seed,
        )
        say(
            f"behaviour cloning: {cloned['samples']} states, agreement {cloned['agreement']:.3f}, "
            f"loss {cloned['loss']:.4f}"
        )
    callback = _selection_callback(BaseCallback)(
        evaluate, config.eval_every, config.total_steps, out, config.patience, say
    )
    callback.cadence = config.cadence
    if config.ent_coef_final is not None:
        callback.entropy = (float(config.ent_coef), float(config.ent_coef_final))
    try:
        model.learn(total_timesteps=config.total_steps, callback=callback, progress_bar=False)
    finally:
        vec.close()
    return {
        "curve": callback.curve,
        "best": callback.best,
        "stopped": callback.stopped or f"the step budget ({config.total_steps})",
        "steps": int(model.num_timesteps),
        "behaviour_cloning": cloned,
        "seconds": time.perf_counter() - started,
    }


# --------------------------------------------------------------------------------------------------
# Training on the environment
# --------------------------------------------------------------------------------------------------


def _validate_on(env: Any, episodes: Sequence[tuple[int, Sequence[tuple[int, str]]]]):
    """An ``evaluate`` function: the policy on every validation episode, paired against as written."""
    from life_model_gym.baselines.policies import play_episode

    def evaluate(policy: Policy) -> dict[str, Any]:
        values, means = [], []
        for household, eps in episodes:
            row = []
            for trial_seed, profile in eps:
                episode, _ = play_episode(
                    env, policy, {"household_seed": household, "trial_seed": int(trial_seed), "profile": profile}
                )
                row.append(episode.paired)
            values.extend(row)
            means.append(float(np.mean(row)))
        se = float(np.std(means, ddof=1) / math.sqrt(len(means))) if len(means) > 1 else math.nan
        return {"mean": float(np.mean(values)), "se": se, "values": values, "episodes": len(values)}

    return evaluate


def _env_config(config: TrainConfig, split: str, reward: str) -> Any:
    """The environment of a run on ``split``: the only place one is described, so every part of a run plays the same
    actions and sees the same features."""
    from life_model_gym.envs.layout import policy_env_config

    return policy_env_config(
        levers=config.levers,
        cadence=config.cadence,
        catalogue=config.catalogue,
        split=split,
        reward=reward,
        reference_trials=config.reference_trials,
    )


def _make_spec_env(
    config: TrainConfig, households: Sequence[int], futures, reserved, cache: Any, rank: int
) -> TrainingEnv:
    from life_model_gym.envs.sampled_env import SampledEnv

    env = SampledEnv(_env_config(config, "train", config.reward), cache=cache)
    return TrainingEnv(
        env,
        list(households)[rank :: config.envs],
        futures=futures,
        profile=config.profile,
        seed=(config.seed, 1, rank),
        reserved=reserved,
    )


class _SpecEnvFactory:
    """A picklable ``make_env`` (subprocess environments build their own cache)."""

    def __init__(self, config, households, futures, reserved, cache=None):
        self.config, self.households, self.futures, self.reserved, self.cache = (
            config,
            households,
            futures,
            reserved,
            cache,
        )

    def __call__(self, rank: int) -> TrainingEnv:
        return _make_spec_env(self.config, self.households, self.futures, self.reserved, self.cache, rank)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["cache"] = None
        return state


def train(
    config: TrainConfig,
    *,
    name: str | None = None,
    checkpoints: str | Path = CHECKPOINTS,
    reports: str | Path = REPORTS,
    say: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """One PPO run on :class:`~life_model_gym.envs.spec_env.SpecEnv` (see the module docstring); returns the paths and the numbers."""
    from life_model_gym.envs.episodes import episode_trial_seeds, evaluation_episodes, reserved_seeds
    from life_model_gym.envs.layout import layout
    from life_model_gym.envs.sampled_env import SampledEnv
    from life_model_gym.envs.spec_env import SimulationCache
    from life_model_gym.guards import require_synthetic_source
    from life_model_gym.households.splits import split_household_seeds
    from life_model_gym.oracle.generate import versions

    from .tune_rules import derived_seeds, load_rule_policy

    say = say or (lambda message: None)
    name = name or f"ppo_s{config.seed}"
    out = Path(require_synthetic_source(Path(checkpoints) / name))
    reports = Path(require_synthetic_source(reports))
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already holds a run; choose another --name")
    seeds = derived_seeds(config.seed, SEED_NAMES)
    reserved = sorted(reserved_seeds(config.reference_trials))
    households = split_household_seeds("train", seeds["train_root"], config.train_households)
    futures = None
    if config.futures_per_household > 0:
        futures = {
            h: episode_trial_seeds(seeds["futures_root"], h, config.futures_per_household, reserved) for h in households
        }
    validation = evaluation_episodes(
        "validation",
        config.val_households,
        config.val_futures,
        config.profile,
        root_seed=seeds["validation_root"],
        trial_root_seed=seeds["validation_trial_root"],
        reserved=reserved,
    )
    train_cache = None if config.subproc else SimulationCache(reference_trials=config.reference_trials)
    factory = _SpecEnvFactory(config, households, futures, reserved, train_cache)
    val_env = SampledEnv(
        _env_config(config, "validation", "paired"),
        cache=SimulationCache(reference_trials=config.reference_trials),
    )
    demonstrations = None
    warm = None
    if config.warm_start:
        rule, data = load_rule_policy(config.warm_start, cadence=config.cadence)
        demo_env = SampledEnv(
            _env_config(config, "train", config.reward),
            cache=train_cache or SimulationCache(reference_trials=config.reference_trials),
        )
        drawer = TrainingEnv(
            demo_env,
            households,
            futures=futures,
            profile=config.profile,
            seed=(config.seed, 2),
            reserved=reserved,
        )
        start = time.perf_counter()
        demonstrations = collect_demonstrations(rule, demo_env, drawer.draw, config.bc_episodes, config.gamma)
        warm = {
            "rule_policy": str(config.warm_start),
            "rule_checksum": data["checksum"],
            "episodes": config.bc_episodes,
            "collect_seconds": time.perf_counter() - start,
            "mean_episode_return": float(np.mean(demonstrations["episode_returns"])),
        }
        say(
            f"demonstrations: {config.bc_episodes} episodes, {len(demonstrations['actions'])} states in "
            f"{warm['collect_seconds']:.0f} s"
        )
    result = train_ppo(factory, _validate_on(val_env, validation), config, out, demonstrations=demonstrations, say=say)
    if warm is not None:
        warm.update(result["behaviour_cloning"] or {})
    manifest = {
        "format": NEURAL_FORMAT,
        "format_version": NEURAL_FORMAT_VERSION,
        "name": name,
        "config": {**asdict(config), "net": list(config.net)},
        "seeds": {"seed": config.seed, **seeds},
        "versions": versions(),
        "library": library_versions(),
        **layout(_env_config(config, "train", config.reward)),
        "train_households": households,
        "validation_households": [h for h, _ in validation],
        "validation_episodes": sum(len(e) for _, e in validation),
        "curve": result["curve"],
        "best": result["best"],
        "stopped": result["stopped"],
        "steps": result["steps"],
        "warm_start": warm,
        "seconds": result["seconds"],
        "files": {f: _sha_file(out / f) for f in ("model.zip", "obs_norm.json")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    report = format_training_report(manifest)
    (out / "report.txt").write_text(report, encoding="utf-8")
    reports.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "report.txt", reports / f"{name}.txt")
    return {
        "directory": out,
        "report": report,
        "manifest": manifest,
        "report_path": reports / f"{name}.txt",
        "validation": validation,
    }


def format_training_report(manifest: Mapping[str, Any]) -> str:
    """The validation curve with standard errors and the chosen checkpoint, as text."""
    config, best = manifest["config"], manifest["best"]
    lines = [
        f"PPO training: {manifest['name']}",
        "",
        (
            f"Seed {config['seed']}; reward {config['reward']}; levers {config['levers']}; {config['envs']} "
            f"environment(s) ({'subprocess' if config['subproc'] else 'in process'}); net {config['net']}; "
            f"{config['total_steps']} steps budget, {manifest['steps']} run; device {config['device']}"
            f"{'; monthly decisions (masked edit loop)' if config.get('cadence') == 'month' else ''}."
        ),
        (
            f"Training: the first {config['train_households']} households of the train split, "
            f"{config['futures_per_household'] or 'a fresh'} future(s) each; profile {config['profile']}."
        ),
        (
            f"Validation: {len(manifest['validation_households'])} households of the validation split x "
            f"{config['val_futures']} futures ({manifest['validation_episodes']} paired episodes), deterministic "
            "actions, the same episodes at every evaluation."
        ),
    ]
    warm = manifest.get("warm_start")
    if warm:
        lines.append(
            f"Warm start: behaviour cloning of {warm['rule_policy']} on {warm['episodes']} episodes "
            f"({warm.get('samples')} states, agreement {warm.get('agreement', math.nan):.3f})."
        )
    lines += ["", f"  {'steps':>9}{'val mean':>11}{'SE':>8}{'eval s':>8}{'elapsed s':>11}"]
    for entry in manifest["curve"]:
        mark = "  <- chosen" if entry["steps"] == best["steps"] else ""
        lines.append(
            f"  {entry['steps']:>9}{entry['mean']:>+11.4f}{entry['se']:>8.4f}{entry['eval_seconds']:>8.0f}"
            f"{entry['elapsed_seconds']:>11.0f}{mark}"
        )
    lines += [
        "",
        f"Stopped: {manifest['stopped']}.",
        f"Chosen: the checkpoint at {best['steps']} steps, validation mean {best['mean']:+.4f} (SE {best['se']:.4f}).",
        "  (the maximum over evaluations, so biased upward: score it on the test split with life_model_gym.eval.policy_eval)",
        f"Wall time {manifest['seconds']:.0f} s.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m life_model_gym.train.train_policy", description=__doc__.splitlines()[0]
    )
    d = TrainConfig(allow_small=True)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--reward", default=d.reward, choices=("paired", "paired_dense"))
    parser.add_argument("--levers", default=d.levers, choices=("spend", "spend_alloc", "all"))
    parser.add_argument("--envs", type=int, default=d.envs)
    parser.add_argument("--subproc", action="store_true", help="run the environments in spawned processes")
    parser.add_argument("--net", default=",".join(map(str, d.net)), help="hidden layer sizes, e.g. 64,64")
    parser.add_argument("--total-steps", type=int, default=d.total_steps)
    parser.add_argument("--eval-every", type=int, default=d.eval_every)
    parser.add_argument("--val-households", type=int, default=d.val_households)
    parser.add_argument("--val-futures", type=int, default=d.val_futures)
    parser.add_argument("--train-households", type=int, default=d.train_households)
    parser.add_argument("--futures-per-household", type=int, default=d.futures_per_household)
    parser.add_argument("--profile", default=d.profile, help="a profile name, or mixed")
    parser.add_argument("--device", default=d.device, help="the torch device (default cpu: the network is small)")
    parser.add_argument("--n-steps", type=int, default=d.n_steps, help="rollout steps per environment and update")
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--n-epochs", type=int, default=d.n_epochs)
    parser.add_argument("--learning-rate", type=float, default=d.learning_rate)
    parser.add_argument("--gamma", type=float, default=d.gamma)
    parser.add_argument("--gae-lambda", type=float, default=d.gae_lambda)
    parser.add_argument("--ent-coef", type=float, default=d.ent_coef)
    parser.add_argument(
        "--lr-final", type=float, default=d.lr_final, help="the learning rate decays linearly to this (default 0)"
    )
    parser.add_argument(
        "--ent-coef-final",
        type=float,
        default=d.ent_coef_final,
        help="the entropy bonus anneals linearly from --ent-coef to this (default 0.001)",
    )
    parser.add_argument("--constant-schedules", action="store_true", help="keep the learning rate and bonus fixed")
    parser.add_argument("--warm-start", default=None, help="a rule-policy JSON to behaviour-clone first")
    parser.add_argument("--bc-episodes", type=int, default=d.bc_episodes)
    parser.add_argument("--bc-epochs", type=int, default=d.bc_epochs)
    parser.add_argument("--torch-threads", type=int, default=d.torch_threads)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--allow-small", action="store_true", help="allow a validation set below 50 households/200")
    parser.add_argument("--cadence", default=d.cadence, choices=("year", "month"), help="decisions per year or month")
    parser.add_argument(
        "--catalogue",
        default=d.catalogue,
        choices=("none", "builtin", "registry"),
        help="the monthly environment's further levers (life_model_gym.envs.layout); default none",
    )
    parser.add_argument(
        "--gae-time",
        default=d.gae_time,
        choices=GAE_TIMES,
        help="monthly: what gamma and lambda decay over, PPO steps (default) or simulated years",
    )
    parser.add_argument("--name", default=None, help="run name (default ppo_s<seed>)")
    args = parser.parse_args(argv)
    config = TrainConfig(
        seed=args.seed,
        reward=args.reward,
        levers=args.levers,
        envs=args.envs,
        subproc=args.subproc,
        net=tuple(int(v) for v in args.net.split(",") if v),
        total_steps=args.total_steps,
        eval_every=args.eval_every,
        val_households=args.val_households,
        val_futures=args.val_futures,
        train_households=args.train_households,
        futures_per_household=args.futures_per_household,
        profile=args.profile,
        device=args.device,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        lr_final=None if args.constant_schedules else args.lr_final,
        ent_coef_final=None if args.constant_schedules else args.ent_coef_final,
        warm_start=args.warm_start,
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        torch_threads=args.torch_threads,
        patience=args.patience,
        allow_small=args.allow_small,
        cadence=args.cadence,
        catalogue=args.catalogue,
        gae_time=args.gae_time,
    )
    from life_model_gym.guards import network_disabled

    def say(message: str) -> None:
        sys.stdout.write(message + "\n")
        sys.stdout.flush()

    with network_disabled():
        result = train(config, name=args.name, say=say)
    sys.stdout.write(result["report"])
    sys.stdout.write(f"model: {result['directory']}\nreport: {result['report_path']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
