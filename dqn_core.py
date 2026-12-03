"""
Part D: targets, loss and target-network updates
"""

import torch
import torch.nn.functional as F


def compute_targets(r, s_next, done, target_net, gamma):
    """
    y = r + gamma  * (1 - done) * max_a' Q(s', a'; theta_minus)
    Must not carry gradients. Returns shape (B,1)
    """

    with torch.no_grad():  # y is fixed label: gradients must not flow into it
        q_next = target_net(s_next).max(dim=1, keepdim=True).values  # (B,1); keepdim avoids (B,), shape
        y = r.reshape(-1, 1) + gamma * (1.0 - done.reshape(-1, 1)) * q_next

    return y


def compute_double_targets(r, s_next, done, online_net, target_net, gamma):
    """
    Double DQN: online net picks a*, target net scores it
    """
    with torch.no_grad():
        a_star = online_net(s_next).argmax(dim=1, keepdim=True)  # online CHOOSES
        q_next = target_net(s_next).gather(1, a_star)  # target SCORES
        y = r.reshape(-1, 1) + gamma * (1.0 - done.reshape(-1, 1)) * q_next

    return y


def _taken_q(online_net, batch):
    # gather(1,a) keeps only Q(s, a_taken): the other outputs get zero gradient
    return online_net(batch["s"]).gather(1, batch["a"])


def dqn_loss(online_net, batch, y):
    """
    Huber loss (kappa = 1) on Q(s,a; theta) of the TAKEN action only,
    averaged over the batch. Use gather(1,a)
    """

    q = _taken_q(online_net, batch)
    assert q.shape == y.shape, f"[ERROR] Shape mismatch: {q.shape} vs {y.shape}"
    return F.smooth_l1_loss(q, y)  # smooth_l1 with beta=1 == Huber with kappa=1


def hard_update(target_net, online_net):
    """
    theta_minus <= theta: copy everything
    """
    target_net.load_state_dict(online_net.state_dict())


def soft_update(target_net, online_net, tau):
    """
    Polyak: theta_minus <= tau * theta + (1 - tau) * theta_minus
    """

    with torch.no_grad():
        for t, o in zip(target_net.parameters(), online_net.parameters()):
            t.mul_(1.0 - tau).add_(o, alpha=tau)
