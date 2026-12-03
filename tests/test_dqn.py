import numpy as np
import pytest
import torch
import torch.nn as nn

from dqn_core import compute_double_targets, compute_targets, dqn_loss, hard_update, soft_update
from gridworld import DOWN, GOAL, LEFT, RIGHT, START, UP, GridWorld6, value_iteration
from networks import QNetwork, linear_epsilon, select_action
from replay_buffer import ReplayBuffer

GAMMA = 0.9


class FixedQ(nn.Module):
    """Stub network: ignores its input, returns a fixed (B, n_actions) table we control."""

    def __init__(self, values):
        super().__init__()
        self.register_buffer("values", torch.tensor(values, dtype=torch.float32))
        self.n_actions = self.values.shape[1]

    def forward(self, x):
        return self.values.clone()


# ---------- Part A ----------
Q_STAR = np.array(
    [  # rows S1, S2, S4, S5; cols Up, Down, Left, Right (slide 5)
        [6.20, 4.58, 6.20, 8.00],
        [8.00, 6.20, 6.20, 10.00],
        [6.20, 4.58, 4.58, 6.20],
        [8.00, 6.20, 4.58, -10.00],
    ]
)


def test_value_iteration_matches_lecture():
    Q = value_iteration(GridWorld6(), gamma=0.9)
    assert Q.shape == (4, 4)
    np.testing.assert_allclose(Q, Q_STAR, atol=5e-3)


def test_gridworld_rules():
    env = GridWorld6()
    obs, _ = env.reset(seed=0)
    assert obs.tolist() == [0, 0, 0, 1, 0, 0]  # start in S4
    obs, r, term, trunc, _ = env.step(DOWN)  # wall
    assert obs.argmax() == START and r == -1 and not term
    env.step(UP)
    env.step(RIGHT)  # S1 -> S2
    obs, r, term, _, _ = env.step(RIGHT)  # S2 -> Goal
    assert obs.argmax() == GOAL and r == 10 and term


def test_gridworld_pit_and_truncation():
    env = GridWorld6()
    env.reset()
    env.step(RIGHT)
    _, r, term, _, _ = env.step(RIGHT)  # S5 -> Pit
    assert r == -10 and term
    env.reset()
    for _ in range(20):
        _, _, term, trunc, _ = env.step(LEFT)  # bump the wall 20 times
    assert trunc and not term  # clock stopped, task did not end


# ---------- Part B ----------
def test_buffer_overwrites_oldest():
    buf = ReplayBuffer(capacity=8, obs_dim=6, seed=0)
    for i in range(10):
        buf.add(np.zeros(6), 0, float(i), np.zeros(6), False)  # reward = transition id
    assert len(buf) == 8
    assert set(buf.r.tolist()) == set(range(2, 10))  # transitions 0 and 1 are gone


def test_buffer_sample_shapes():
    buf = ReplayBuffer(100, 4, seed=0)
    for i in range(50):
        buf.add(np.full(4, i), i % 2, 1.0, np.ones(4), i == 49)
    b = buf.sample(32)
    assert b["s"].shape == (32, 4) and b["s_next"].shape == (32, 4)
    assert b["a"].shape == (32, 1) and b["a"].dtype == torch.int64
    assert b["r"].shape == (32, 1) and b["done"].shape == (32, 1)
    assert len(set(b["s"][:, 0].tolist())) == 32  # no duplicates within a batch


# ---------- Part C ----------
def test_qnetwork_has_452_params():
    net = QNetwork(6, 4, hidden_layer=(16, 16))
    assert sum(p.numel() for p in net.parameters()) == 452


def test_linear_epsilon():
    assert linear_epsilon(0) == pytest.approx(1.0)
    assert linear_epsilon(4000) == pytest.approx(0.62)
    assert linear_epsilon(15000) == pytest.approx(0.05)


def test_select_action_greedy_rate():
    net = FixedQ([[2.0, 1.0, 0.5, 1.5]])  # greedy action = Up (0)
    rng = np.random.default_rng(0)
    picks = np.array([select_action(net, np.zeros(6, np.float32), 0.1, rng) for _ in range(10_000)])
    assert abs((picks == 0).mean() - 0.925) < 0.01  # 0.9 + 0.1/4


# ---------- Part D: lecture checks ----------
def activity2(buggy=False):
    """Rows (a)-(d) of Activity 2 (slide 30)."""
    r = torch.tensor([[-1.0], [10.0], [-10.0], [-1.0]])
    terminated = torch.tensor([[0.0], [1.0], [1.0], [0.0]])
    truncated = torch.tensor([[0.0], [0.0], [0.0], [1.0]])
    done = torch.clamp(terminated + truncated, max=1.0) if buggy else terminated
    target = FixedQ(
        [
            [1.0, -2.0, 2.5, 8.0],
            [999.0] * 4,  # terminal rows: junk values that MUST be masked out
            [999.0] * 4,
            [4.0, 2.5, 2.0, 3.0],
        ]
    )
    return r, torch.zeros(4, 6), done, target


def test_activity2_targets():
    r, s_next, done, target = activity2()
    y = compute_targets(r, s_next, done, target, GAMMA)
    assert y.shape == (4, 1) and not y.requires_grad
    torch.testing.assert_close(y, torch.tensor([[6.2], [10.0], [-10.0], [2.6]]), atol=1e-6, rtol=0)


def test_activity2_truncation_bug():
    r, s_next, done, target = activity2(buggy=True)
    y = compute_targets(r, s_next, done, target, GAMMA)
    assert y[3].item() == pytest.approx(-1.0, abs=1e-6)  # buggy: 2.6 becomes -1


def test_double_targets_online_chooses_target_scores():
    online = FixedQ([[0.0, 0.0, 5.0, 0.0]])  # online prefers Left (2)
    target = FixedQ([[1.0, -2.0, 2.5, 8.0]])  # target alone would pick Right (8.0)
    y = compute_double_targets(torch.tensor([[-1.0]]), torch.zeros(1, 6), torch.tensor([[0.0]]), online, target, GAMMA)
    assert y.item() == pytest.approx(-1 + 0.9 * 2.5, abs=1e-6)


def test_huber_minibatch_loss():
    online = FixedQ(
        [
            [2.0, 1.0, 0.5, 1.5],  # S4, took Up    -> Q = 2.0
            [1.5, -1.0, 2.0, 7.0],
        ]
    )  # S2, took Right -> Q = 7.0
    batch = {"s": torch.zeros(2, 6), "a": torch.tensor([[UP], [RIGHT]])}
    loss = dqn_loss(online, batch, torch.tensor([[3.5], [10.0]]))
    assert loss.item() == pytest.approx(1.75, abs=1e-6)  # (1.0 + 2.5) / 2


def test_gradient_isolation():
    torch.manual_seed(0)
    online, target = QNetwork(6, 4, (16, 16)), QNetwork(6, 4, (16, 16))
    hard_update(target, online)
    batch = {"s": torch.eye(6)[[3]], "a": torch.tensor([[UP]]), "r": torch.tensor([[-1.0]]), "s_next": torch.eye(6)[[0]], "done": torch.tensor([[0.0]])}
    y = compute_targets(batch["r"], batch["s_next"], batch["done"], target, GAMMA)
    dqn_loss(online, batch, y).backward()
    assert all(p.grad is None for p in target.parameters())  # nothing flows into theta_minus
    out = online.net[-1]  # output layer: row i = action i
    others = [i for i in range(4) if i != UP]
    assert out.bias.grad[UP] != 0
    assert torch.all(out.bias.grad[others] == 0)
    assert torch.all(out.weight.grad[others] == 0)


def test_hard_and_soft_update():
    a, b = QNetwork(6, 4, (16, 16)), QNetwork(6, 4, (16, 16))
    hard_update(a, b)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    target, online = QNetwork(6, 4, (16, 16)), QNetwork(6, 4, (16, 16))
    before = [p.detach().clone() for p in target.parameters()]
    soft_update(target, online, tau=0.1)
    for t, t0, o in zip(target.parameters(), before, online.parameters()):
        torch.testing.assert_close(t.detach(), 0.1 * o.detach() + 0.9 * t0)
