"""
Part B: Circular experience replay buffer
"""

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, seed=None) -> None:
        self.capacity = capacity
        # Pre-allocated arrays, one row per transition (faster and smaller than a list of tuples)\
        self.s = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s_next = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)  # stores TERMINATED only
        self.ptr = 0  # where the next write goes
        self.size = 0  # how many slots are filled
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s_next, terminated):
        i = self.ptr
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.s_next[i], self.done[i] = s_next, float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity  # overwrite the old one - FIFO
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def _to_batch(self, idx):
        # r, done are (B,1) to match gather() output and avoid (B,)+(B,1) -> (B,B) broadcasting bugs
        return {
            "s": torch.from_numpy(self.s[idx]),
            "a": torch.from_numpy(self.a[idx]).unsqueeze(1),  # (B,1) int64 for gather
            "r": torch.from_numpy(self.r[idx]).unsqueeze(1),
            "s_next": torch.from_numpy(self.s_next[idx]),
            "done": torch.from_numpy(self.done[idx]).unsqueeze(1),
        }

    def sample(self, batch_size):
        # uniform, without replacement within one batch: breaks correlation between consecutive steps
        idx = self.rng.choice(self.size, size=batch_size, replace=False)
        return self._to_batch(idx)

    def latest(self):
        """Batch of one: the most recent transition (used only by the 'no replay' ablation)."""
        return self._to_batch(np.array([(self.ptr - 1) % self.capacity]))
