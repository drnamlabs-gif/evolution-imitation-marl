# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Social/imitation learning as an auxiliary loss inside the SAME PPO
update -- not a separate weight-blending mechanism (which was this file's
original, theoretically-wrong implementation).

Grounding (literature_review.md Section 2.6):
  - Heyes (2012, 2018, 2019): social and individual learning in animals use
    the SAME domain-general associative learning mechanism; "social" is an
    attentional/motivational bias in the INPUT, not a different algorithm.
  - The dominant modern pattern in AI imitation learning (GAIL 2016, DQfD
    2018, Self-Imitation Learning 2018, DAPG 2018, RLHF) is exactly this:
    the demonstration/imitation signal enters as an additional term in the
    SAME RL loss (substituted reward, or an auxiliary supervised term added
    to the same gradient update), not a separate training phase.

This module implements the DQfD/DAPG-style version: a negative-log-likelihood
"clone the demonstrator's action" term, added to the standard PPO loss in
ppo.py, not applied as a standalone weight interpolation.
"""

import torch


def imitation_loss(policy, demonstrator, obs_batch):
    """Auxiliary imitation loss: negative log-likelihood of the
    demonstrator's deterministic (mean) action at `obs_batch`, under the
    CURRENT policy's own Gaussian distribution. Meant to be added to the
    standard PPO policy loss (see ppo.ppo_update), not optimized separately
    -- same mechanism as individual lifetime learning, socially-biased
    additional input."""
    with torch.no_grad():
        _, _, demo_target = demonstrator.act(obs_batch, deterministic=True)
    mean = policy.forward(obs_batch)
    std = policy.log_std.exp()
    dist = torch.distributions.Normal(mean, std)
    return -dist.log_prob(demo_target).sum(-1).mean()
