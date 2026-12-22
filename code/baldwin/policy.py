# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Shared MLP policy for all predators (parameter sharing across the team).

The full parameter vector doubles as the evolutionary "genome": evolution
mutates/selects it, lifetime learning temporarily perturbs a copy of it via
gradient steps during fitness evaluation. Non-Lamarckian inheritance is
enforced by the caller (baldwin/train.py), not by this class: this class only
knows how to get/set its flat parameter vector.
"""

import torch
import torch.nn as nn


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim=2, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )
        # log-std of a diagonal Gaussian action distribution; evolved/learned
        # jointly with the mean network, same as the rest of the genome.
        self.log_std = nn.Parameter(torch.zeros(act_dim) - 0.5)

    def forward(self, obs):
        return self.net(obs)

    def act(self, obs, deterministic=False):
        """Returns (clamped_action, logp_of_raw_sample, raw_sample). `raw` is
        needed by PPO to recompute log-probs of the SAME sample under an
        updated policy during minibatch epochs (evaluate_actions)."""
        mean = self.forward(obs)
        if deterministic:
            action = torch.clamp(mean, -1.0, 1.0)
            return action, None, mean
        std = self.log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        raw = dist.rsample()
        logp = dist.log_prob(raw).sum(-1)
        action = torch.clamp(raw, -1.0, 1.0)
        return action, logp, raw

    def evaluate_actions(self, obs, raw_actions):
        """Log-prob and entropy of previously-sampled raw actions under the
        CURRENT policy parameters -- used by the PPO ratio and entropy bonus."""
        mean = self.forward(obs)
        std = self.log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        logp = dist.log_prob(raw_actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        return logp, entropy

    def get_flat_params(self):
        return torch.cat([p.data.view(-1) for p in self.parameters()]).clone()

    def set_flat_params(self, flat):
        if not torch.is_tensor(flat):
            flat = torch.as_tensor(flat, dtype=torch.float32)
        idx = 0
        for p in self.parameters():
            n = p.numel()
            p.data.copy_(flat[idx : idx + n].view_as(p))
            idx += n

    def num_params(self):
        return sum(p.numel() for p in self.parameters())
