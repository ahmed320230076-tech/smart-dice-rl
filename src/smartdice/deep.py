"""DQN, A2C and PPO from Stable-Baselines3 with the course notebook's settings.

torch is imported inside the functions, so the rest of the package works without it. A budget is
counted in moves, summed over all parallel environments, and is met exactly: the on-policy
methods would otherwise finish their last batch and play more, so their last batch is shortened.
"""

import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .board import GAMMA

NET = dict(net_arch=[64, 64])
REWARD_SCALE = 0.05  # networks see reward / 20: the same optimal policy, smaller targets

# name -> (parallel environments, settings)
CONFIG = {
    "DQN": (
        1,
        dict(
            learning_rate=1e-3,
            buffer_size=20_000,
            learning_starts=500,
            batch_size=64,
            train_freq=4,
            target_update_interval=250,
            exploration_fraction=0.5,
            exploration_final_eps=0.05,
        ),
    ),
    "A2C": (
        8,
        dict(
            learning_rate=1e-3,
            n_steps=16,
            ent_coef=0.05,
            gae_lambda=0.95,
            use_rms_prop=False,
        ),
    ),
    "PPO": (
        8,
        dict(learning_rate=1e-3, n_steps=128, batch_size=128, n_epochs=8, ent_coef=0.05),
    ),
}


class ScaleReward(gym.RewardWrapper):
    def reward(self, reward):
        return reward * REWARD_SCALE


def greedy_actions(model, observations) -> np.ndarray:
    """The network's most likely action for each observation."""
    return np.asarray(model.predict(observations, deterministic=True)[0], int)


@dataclass
class DeepRun:
    model: object
    moves: int  # moves played in training
    seconds: float
    checkpoints: list  # (moves, greedy actions for ``observations``)
    parameters: int  # weights of the network that picks the move


def _parameters(model, name) -> int:
    policy = model.policy
    if name == "DQN":
        parts = [policy.q_net]
    else:  # the actor only; the critic is not needed to play
        parts = [policy.mlp_extractor.policy_net, policy.action_net]
    return sum(p.numel() for part in parts for p in part.parameters())


def train_drl(name, make_env, moves, *, seed=0, checkpoints=(), observations=None) -> DeepRun:
    """Train for exactly ``moves`` moves. At each of ``checkpoints`` (and only there) the greedy
    actions for ``observations`` are recorded; watching a run does not change it."""
    import torch
    from stable_baselines3 import A2C, DQN, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    torch.set_num_threads(1)  # small networks: one thread is the fastest
    n_envs, settings = CONFIG[name]
    if moves % n_envs:
        raise ValueError(f"{name} plays {n_envs} games at once: moves must be a multiple of that")
    due = sorted(c for c in set(checkpoints) if c < moves)
    seen = []

    class Watch(BaseCallback):
        def _on_step(self):
            while due and self.num_timesteps >= due[0]:
                seen.append((due.pop(0), greedy_actions(self.model, observations)))
            return True

    env = make_vec_env(lambda: ScaleReward(make_env()), n_envs=n_envs, seed=seed)
    cls = {"DQN": DQN, "A2C": A2C, "PPO": PPO}[name]
    rollout = settings["n_steps"] * n_envs if name != "DQN" else 1
    rest = moves % rollout
    options = dict(settings)
    if moves < rollout:
        options["n_steps"] = moves // n_envs
    model = cls(
        "MlpPolicy",
        env,
        gamma=GAMMA,
        policy_kwargs=NET,
        seed=seed,
        device="cpu",
        **options,
    )
    start = time.perf_counter()
    if moves < rollout:
        model.learn(moves, callback=Watch())
    else:
        model.learn(moves - rest, callback=Watch())
        if rest:  # one shorter batch, so that exactly the budget is played and learned from
            model.n_steps = rest // n_envs
            model.rollout_buffer = model.rollout_buffer_class(
                model.n_steps,
                model.observation_space,
                model.action_space,
                device=model.device,
                gamma=model.gamma,
                gae_lambda=model.gae_lambda,
                n_envs=n_envs,
                **model.rollout_buffer_kwargs,
            )
            model.learn(rest, callback=Watch(), reset_num_timesteps=False)
    seconds = time.perf_counter() - start
    if moves in set(checkpoints):  # after the last update
        seen.append((moves, greedy_actions(model, observations)))
    env.close()
    return DeepRun(model, int(model.num_timesteps), seconds, seen, _parameters(model, name))
