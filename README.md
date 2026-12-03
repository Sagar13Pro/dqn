# DQN from Scratch: GridWorld-6 and CartPole

CSDP 746 assignment: a Deep Q-Network built with PyTorch and Gymnasium (no RL libraries).

## 1. Install uv (first time only)

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart the terminal, then check it with `uv --version`.

## 2. Set up the project

From the project folder:

```bash
uv sync
```

This creates `.venv` with Python 3.12+ and installs all dependencies (torch, gymnasium, numpy, matplotlib, pytest).

## 3. Run

### Main way: interactive menu

```bash
uv run python main.py
```

1. It asks whether to run the tests first (`y` = yes; anything else skips them).
2. It shows a numbered menu. Type the option number:

| No. | Option | What it does |
|---|---|---|
| 1 | `gridworld_check` | Part A: DQN on GridWorld-6, compared with Q* from value iteration |
| 2 | `baseline_with_5_seeds` | Part E: baseline on CartPole-v1, seeds 0–4 |
| 3 | `ablations` | Part F: F1–F5, seeds 0–2 |
| 4 | `plot` | makes the plots from the CSVs in `results/` (needs option 2 first) |
| 5 | `all` | options 1 → 2 → 3 → 4 in order (about 15–30 minutes) |

Output is shown on screen and also saved to `logs/` (`test.log`, `dqn_<option>.log`).

### Optional: run commands directly

| Task | Command |
|---|---|
| Tests (Parts A–D) | `uv run pytest -v` |
| Everything | `uv run python experiments.py all` |
| GridWorld check (Part A) | `uv run python experiments.py gridworld` |
| Baseline, 5 seeds (Part E) | `uv run python experiments.py run --variants baseline --seeds 0 1 2 3 4` |
| Ablations, 3 seeds (Part F) | `uv run python experiments.py run --variants F1_truncation_bug F2_no_target F3_sync_10 F4_double F5_no_replay --seeds 0 1 2` |
| Plots only | `uv run python experiments.py plot` |

Seeds run in parallel, one per CPU core. Results (CSVs and plots) go to `results/`.

## Project structure

```
gridworld.py       Part A: GridWorld-6 environment + value iteration
replay_buffer.py   Part B: circular replay buffer
networks.py        Part C: Q-network, epsilon schedule, epsilon-greedy
dqn_core.py        Part D: targets, Double DQN targets, Huber loss, hard/soft update
train.py           Part E: training loop + greedy evaluation (DEFAULT_CONFIG)
experiments.py     Part F: seeds, ablations, plots
main.py            interactive menu: runs tests/experiments and saves logs to logs/
tests/test_dqn.py  unit tests
results/           CSV logs (one per variant and seed) and plots
```

## Notes

- Hyperparameters are in `DEFAULT_CONFIG` in `train.py`. Tuned from the suggested config:
  `lr` 5e-4 → 1e-4 and target sync `C` 1000 → 500 (2/5 → 3/5 seeds reach a final return ≥ 400).
- F5 ablation chosen: no replay buffer (each update uses only the latest transition).
- Seeds are fixed (`random`, `numpy`, `torch`, `env.reset(seed=...)`), so runs are reproducible on the same machine.
