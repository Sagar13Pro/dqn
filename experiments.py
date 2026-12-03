"""Part F: seeds, ablations and plots.
Run from the project root:
  uv run python experiments.py gridworld
  uv run python experiments.py run --variants baseline --seeds 0 1 2 3 4
  uv run python experiments.py run --variants F1_truncation_bug F2_no_target F3_sync_10 F4_double F5_no_replay --seeds 0 1 2
  uv run python experiments.py plot
"""

import argparse
import csv
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

RESULTS = "results"
ENV_ID = "CartPole-v1"

VARIANTS = {
    "baseline": {},
    "F1_truncation_bug": {"done_includes_truncated": True},
    "F2_no_target": {"use_target_net": False},
    "F3_sync_10": {"target_sync_every": 10},
    "F4_double": {"double_dqn": True},
    "F5_no_replay": {"use_replay": False},  # F5 own choice: no replay buffer (train on the latest transition only)
}

GRIDWORLD_CONFIG = {
    "total_steps": 5_000,
    "gamma": 0.9,
    "hidden": (16, 16),
    "lr": 1e-3,
    "buffer_size": 5_000,
    "batch_size": 32,
    "learning_starts": 200,
    "eps_decay_steps": 2_000,
    "target_sync_every": 100,
    "eval_every": 500,
    "eval_episodes": 1,
}


def run_one(variant, seed):
    torch.set_num_threads(1)  # one core per run, so several runs go in parallel
    from train import train_dqn

    cfg = dict(VARIANTS[variant], log_path=os.path.join(RESULTS, f"{variant}_seed{seed}.csv"))
    _, log = train_dqn(ENV_ID, cfg, seed)
    return variant, seed, log[-1]["eval_return"]


def run(variants, seeds, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, v, s) for v in variants for s in seeds]
        for f in futures:
            v, s, final = f.result()
            print(f"DONE {v} seed {s}: final greedy return {final:.1f}", flush=True)


def gridworld_check():
    from gridworld import NON_TERMINAL, START, GridWorld6, one_hot, transition, value_iteration
    from train import train_dqn

    q_net, _ = train_dqn("GridWorld6", GRIDWORLD_CONFIG, seed=0)
    np.set_printoptions(precision=2, suppress=True)
    with torch.no_grad():
        print("Q* from value iteration:\n", value_iteration(GridWorld6()))
        print("Q learned by DQN:\n", q_net(torch.eye(6)[NON_TERMINAL]).numpy())
        acts = ["Up", "Down", "Left", "Right"]
        s, path, G, disc = START, [], 0.0, 1.0
        for _ in range(20):
            a = int(q_net(torch.as_tensor(one_hot(s))).argmax())
            s, r, term = transition(s, a)
            path.append(acts[a])
            G += disc * r
            disc *= 0.9
            if term:
                break
    print("Greedy path from S4:", " -> ".join(path), f"| discounted return = {G:.2f}")


def load(variant):
    """All CSV logs of one variant; an empty list if none exist yet."""
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS, f"{variant}_seed*.csv"))):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        runs.append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    return runs


def plot_band(ax, runs, key, label):
    n = min(len(r[key]) for r in runs)
    data = np.stack([r[key][:n] for r in runs])
    steps = runs[0]["step"][:n]
    (line,) = ax.plot(steps, data.mean(0), label=f"{label} (n={len(runs)})")
    ax.fill_between(steps, data.min(0), data.max(0), alpha=0.2, color=line.get_color())


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Part E: baseline, 5 seeds
    base = load("baseline")
    if not base:
        print("\n\n[INFO] No baseline CSV files found in the 'results' folder. Run the baseline first, then run plot again.")
        sys.exit(1)
    fig, ax = plt.subplots(figsize=(7, 4))
    plot_band(ax, base, "eval_return", "baseline")
    ax.axhline(400, ls="--", c="grey", lw=1)
    ax.set(xlabel="environment step", ylabel="mean greedy eval return", title="DQN on CartPole-v1 (mean, min-max band)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "partE_baseline.png"), dpi=150)
    finals = [r["eval_return"][-1] for r in base]
    print("Baseline final returns:", finals, "| seeds >= 400:", sum(f >= 400 for f in finals))

    # Part F: all variants on seeds 0-2 (baseline's first 3 seeds for a fair comparison)
    summary = []
    for key, ylabel, fname in [("eval_return", "mean greedy eval return", "partF_returns.png"), ("mean_max_q", "avg max Q on 500 fixed states", "partF_max_q.png")]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for v in VARIANTS:
            runs = load(v)[:3]
            if not runs:
                continue
            plot_band(ax, runs, key, v)
            if key == "eval_return":
                summary.append((v, np.mean([r["eval_return"][-1] for r in runs]), np.mean([r["mean_max_q"][-1] for r in runs])))
        if key == "mean_max_q":
            ax.axhline(100, ls="--", c="grey", lw=1, label="1/(1-gamma) = 100")
            ax.set_yscale("symlog", linthresh=100)
        ax.set(xlabel="environment step", ylabel=ylabel)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, fname), dpi=150)

    print(f"\n{'variant':<20}{'final return':>14}{'final max-Q':>14}")
    for v, ret, q in summary:
        print(f"{v:<20}{ret:>14.1f}{q:>14.2f}")


def run_all(workers):
    ABLATIONS = ["F1_truncation_bug", "F2_no_target", "F3_sync_10", "F4_double", "F5_no_replay"]
    """
    Everything in order: Part A check -> Part E baseline -> Part F ablations -> plots.
    """
    print("=" * 60 + "Part A: GridWorld check" + "=" * 60)
    gridworld_check()

    print()
    print("=" * 60 + "Part E: baseline, 5 seeds" + "=" * 60)
    run(["baseline"], [0, 1, 2, 3, 4], workers)

    print()
    print("=" * 60 + "Part F: ablations, 3 seeds each" + "=" * 60)
    run(ABLATIONS, [0, 1, 2], workers)

    print()
    print("=" * 60 + "Plots" + "=" * 60)
    plot()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gridworld")
    r = sub.add_parser("run")
    r.add_argument("--variants", nargs="+", default=["baseline"])
    r.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    sub.add_parser("plot")

    a = sub.add_parser("all")
    a.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    if args.cmd == "gridworld":
        gridworld_check()
    elif args.cmd == "run":
        run(args.variants, args.seeds, args.workers)
    elif args.cmd == "all":
        run_all(args.workers)
    else:
        plot()
