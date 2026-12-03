"""
Small Menu to run the test or teh DQN experiments
Usage: uv run python run.py
"""

import os
import subprocess
import sys

DEFAULT_DQN_CMD = ["uv", "run", "python", "experiments.py"]

DQN_OPTIONS = {
    "gridworld_check": DEFAULT_DQN_CMD + ["gridworld"],
    "baseline_with_5_seeds": DEFAULT_DQN_CMD + ["run", "--variants", "baseline", "--seeds", "0", "1", "2", "3", "4"],
    "ablations": DEFAULT_DQN_CMD + ["run", "--variants", "F1_truncation_bug", "F2_no_target", "F3_sync_10", "F4_double", "F5_no_replay", "--seeds", "0", "1", "2"],
    "plot": DEFAULT_DQN_CMD + ["plot"],
    "all": DEFAULT_DQN_CMD + ["all"],
}

LOG_FOLDER = "logs"
os.makedirs(LOG_FOLDER, exist_ok=True)


def runtime_logging(cmd, log_file="logger"):
    """Run cmd, show its output live AND save it to log_path. Works on every OS."""
    log_path = f"{LOG_FOLDER}/{log_file}.log"
    print(f"[RUN] {' '.join(cmd)} |  (log: {log_path})")

    with open(log_path, "w", encoding="utf-8") as logger:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", bufsize=1)

        for line in proc.stdout:
            print(line, end="")
            logger.write(line)
            logger.flush()

        return proc.wait()


def run_test():
    cmd = ["uv", "run", "python", "-u", "-m", "pytest", "-v"]
    sys.exit(runtime_logging(cmd, "test"))


def run_dqn(cmd: list[str], name: str = ""):
    sys.exit(runtime_logging(cmd, f"DQN_{name}"))


# TEST Input
pytest_run = input("[INPUT] Would like to run `test` (y/N)?").strip().lower()
if pytest_run != "y":
    print("[INFO] {Skipping Tests}. If you wish to run type 'y' or 'Y' only other option will be considered as NO")

print()

# DQNS Experiment
dqns = list(DQN_OPTIONS)

print("[INFO] What DQNs you would like to run?")
for idx, dqn in enumerate(dqns):
    print(f" {idx + 1}. {dqn.capitalize()}")
dqn_choice = input("[INPUT] Choice DQNs: ")

if not dqn_choice.isdigit() or int(dqn_choice) - 1 >= len(dqns):
    print(f"[ERROR] Please enter a number from 0 to {len(dqns) - 1}.")
    sys.exit(1)


print("=" * 60)
if pytest_run == "y":
    run_test()


print("=" * 60)
dqn_name = dqns[int(dqn_choice) - 1]
run_dqn(DQN_OPTIONS[dqn_name], name=dqn_name)
