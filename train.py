"""
Part E: DQN training loop + greedy evaluation
"""

import copy
import csv
import os
import random
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from dqn_core import compute_double_targets, compute_targets, dqn_loss, hard_update
from gridworld import GridWorld6
from networks import QNetwork, linear_epsilon, select_action
from replay_buffer import ReplayBuffer

DEFAULT_CONFIG: dict[str, Any] = {
    "total_steps": 100_000,
    "gamma": 0.99,
    "hidden": (128, 128),
    "lr": 1e-4,
    "buffer_size": 50_000,
    "batch_size": 64,
    "learning_starts": 1_000,
    "train_freq": 1,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_steps": 20_000,
    "target_sync_every": 500,  # C: hard target sync every C steps
    "max_grad_norm": 10.0,
    "eval_every": 5_000,
    "eval_episodes": 10,
    # Part F switches: each ablation is just a config change
    "done_includes_truncated": False,  # F1
    "use_target_net": True,  # F2
    "double_dqn": False,  # F4
    "use_replay": True,  # F5
    "log_path": None,
}


def make_env(env_id):
    return GridWorld6() if env_id == "GridWorld6" else gym.make(env_id)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def collect_probe_states(env_id, n=500, seed=12345):
    """
    Fixed set of states from a random policy (same seed -> same states for every run)
    """
    env, rng = make_env(env_id), np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    states = list()

    while len(states) < n:
        states.append(obs)
        obs, _, term, trunc, _ = env.step(int(rng.integers(env.action_space.n)))
        if term or trunc:
            obs, _ = env.reset()

    return torch.as_tensor(np.array(states), dtype=torch.float32)


def evaluate(q_net, env_id, n_episodes, seed):
    """
    Greedy (eps = 0): no updates seperate env instasnce. Return mean undiscounted return
    """
    env = make_env(env_id)
    returns = list()
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                q = q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))

            obs, r, term, trunc, _ = env.step(int(q.argmax(dim=1).item()))
            total += float(r)
            done = term or trunc
        returns.append(total)
    return float(np.mean(returns))


def train_dqn(env_id, config, seed):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    set_seed(seed)
    env = make_env(env_id)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n

    online = QNetwork(obs_dim, n_actions, cfg["hidden"])
    target = copy.deepcopy(online)  # theta_minus <- theta
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"])
    buffer = ReplayBuffer(cfg["buffer_size"], obs_dim, seed=seed)
    rng = np.random.default_rng(seed)
    probe = collect_probe_states(env_id)

    log, recent_losses, episode_returns = [], [], []

    def log_row(step, eps):
        with torch.no_grad():
            mean_max_q = online(probe).max(dim=1).values.mean().item()
        row = {
            "step": step,
            "eval_return": evaluate(online, env_id, cfg["eval_episodes"], seed=10_000 + 100 * seed),
            "mean_max_q": mean_max_q,
            "epsilon": eps,
            "loss": float(np.mean(recent_losses)) if recent_losses else float("nan"),
            "train_return": float(np.mean(episode_returns[-10:])) if episode_returns else float("nan"),
        }
        log.append(row)
        recent_losses.clear()
        print(f"[{env_id} seed {seed}]   step: {step:>6} |  eval: {row['eval_return']:7.1f} |  maxQ: {mean_max_q:10.2f} |  eps: {eps:4.2f}", flush=True)

    obs, _ = env.reset(seed=seed)
    ep_return = 0.0
    log_row(0, cfg["eps_start"])

    for step in range(1, cfg["total_steps"] + 1):
        # 1-2. observe s, choose a (random during warm-up, then eps-greedy)
        eps = linear_epsilon(step, cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"])
        if step <= cfg["learning_starts"]:
            action = int(rng.integers(n_actions))
        else:
            action = select_action(online, obs, eps, rng)

        # 3. step the environment
        next_obs, reward, terminated, truncated, _ = env.step(action)

        # 4. store the transition: done = terminated ONLY (F1 deliberately breaks this)
        done_flag = (terminated or truncated) if cfg["done_includes_truncated"] else terminated
        buffer.add(obs, action, reward, next_obs, done_flag)

        # 7. s <- s', reset when the episode stops for EITHER reason
        ep_return += reward
        obs = next_obs
        if terminated or truncated:
            episode_returns.append(ep_return)
            ep_return = 0.0
            obs, _ = env.reset()

        # 5-6. learn: sample, target, loss, one clipped gradient step
        if step >= cfg["learning_starts"] and step % cfg["train_freq"] == 0:
            batch = buffer.sample(cfg["batch_size"]) if cfg["use_replay"] else buffer.latest()
            boot_net = target if cfg["use_target_net"] else online  # F2: theta_minus = theta
            if cfg["double_dqn"]:
                y = compute_double_targets(batch["r"], batch["s_next"], batch["done"], online, boot_net, cfg["gamma"])
            else:
                y = compute_targets(batch["r"], batch["s_next"], batch["done"], boot_net, cfg["gamma"])
            loss = dqn_loss(online, batch, y)

            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm_(online.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            recent_losses.append(loss.item())

        # 6b. hard sync every C steps
        if cfg["use_target_net"] and step >= cfg["learning_starts"] and step % cfg["target_sync_every"] == 0:
            hard_update(target, online)

        if step % cfg["eval_every"] == 0:
            log_row(step, eps)

    if cfg["log_path"]:
        os.makedirs(os.path.dirname(cfg["log_path"]) or ".", exist_ok=True)
        with open(cfg["log_path"], "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log[0].keys()))
            writer.writeheader()
            writer.writerows(log)
    return online, log


if __name__ == "__main__":
    # quick single run: uv run python train.py
    train_dqn("CartPole-v1", {"log_path": "results/baseline_seed0.csv"}, seed=0)
