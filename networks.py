"""
Part C: Q_network and epsilon greedy exploration
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    MLP: state -> one Q-value per action. Linear output,
    NO softmax:Q-values are expected returns (any scale, can be negative), not probabilities.
    """

    def __init__(self, obs_dim, n_actions, hidden_layer=(64, 64)):
        super().__init__()

        h1, h2 = hidden_layer
        self.n_actions = n_actions
        self.net = nn.Sequential(
            nn.Linear(obs_dim, h1),  # input layer 6 -> 16
            nn.ReLU(),  # Activation function
            nn.Linear(h1, h2),  # Hidden 1 Layer 16 -> 16
            nn.ReLU(),  # Activation Function
            nn.Linear(h2, n_actions),  # Output layer 16 -> 4
        )

    def forward(self, x):
        return self.net(x)


def linear_epsilon(step, start=1.0, end=0.05, decay_steps=10_000):
    """
    Straight line from start to end over decay_steps, then hold at end.
    """
    frac = min(step / decay_steps, 1.0)
    return start + frac * (end - start)


def select_action(q_net, obs, epsilon, rng):
    """
    With prob. epsilon a random action, otherwise argmax_a Q(s,a)
    """
    if rng.random() < epsilon:
        return int(rng.integers(q_net.n_actions))

    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return int(q_net(obs_t).argmax(dim=1).item())
