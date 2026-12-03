"""
Part A: GridWorld-6 envirnoment + value iteration
"""

import numpy as np
from gymnasium import spaces

# Design Layout for grid 6
##  row 0: S1=0 S2=1 S3=2 (Goal +10)
##  row 1: S4=3 S5=0 S4=5 (Pit -10)
N_ROWS, N_COLS = 2, 3
N_STATES, N_ACTIONS = 6, 4
START, GOAL, PIT = 3, 2, 5
NON_TERMINAL: list[int] = [0, 1, 3, 4]  # S1, S2, S3, S4, S5 = the rows of the Q* table

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3  # encoding
MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}  # (d_row, d_col); row 0 is the top


def transition(state, action):
    """
    The rules of the world: (s,a) -> (s', r, terminal).
    stape() and value_iteration() both use this
    """
    row, col = state // N_COLS, state % N_COLS
    d_row, d_col = MOVES[action]
    new_row, new_col = row + d_row, col + d_col

    if not (0 <= new_row < N_ROWS and 0 <= new_col < N_COLS):
        return state, -1.0, False  # hit wall, reward -1

    next_state = new_row * N_COLS + new_col

    if next_state == GOAL:
        return next_state, 10.0, True

    if next_state == PIT:
        return next_state, -10.0, True

    return next_state, -1.0, False  # each step


def one_hot(state):
    """Turning a cell into network input"""
    obs = np.zeros(N_STATES, dtype=np.float32)
    obs[state] = 1.0
    return obs


def value_iteration(env, gamma: float = 0.9, tol=1e-8):
    Q = np.zeros((N_STATES, N_ACTIONS))
    while True:
        Q_new = np.zeros_like(Q)
        for s in NON_TERMINAL:
            for a in range(N_ACTIONS):
                s_nxt, r, term = env.transition(s, a)
                future = 0.0 if term else Q[s_nxt].max()
                Q_new[s, a] = r + gamma * future

        delta = np.abs(Q_new - Q).max()
        Q = Q_new
        if delta < tol:
            return Q[NON_TERMINAL]


class GridWorld6:
    """
    Gymnasium-style API: reset() -> (obs, info); step(a) -> (obs, r, terminated, turncated, info)
    """

    def __init__(self, max_steps: int = 20):
        self.max_steps = max_steps
        self.observation_space = spaces.Box(0.0, 1.0, shape=(N_STATES,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.state = None
        self.steps = 0

    def transition(self, state, action):
        return transition(state, action)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.action_space.seed(seed)
        self.state = START
        self.steps = 0
        return one_hot(self.state), {}

    def step(self, action):
        assert self.state is not None and self.state not in (GOAL, PIT), "call reset() first."
        self.state, reward, terminated = transition(self.state, int(action))
        self.steps += 1
        truncated = self.steps >= self.max_steps
        return one_hot(self.state), reward, terminated, truncated, {}
