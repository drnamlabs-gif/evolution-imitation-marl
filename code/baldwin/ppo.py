# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""PPO-lite within-lifetime learning: a small critic (value network) + GAE
advantages + clipped surrogate objective, updated over a few minibatch
epochs per lifetime. Chosen over vanilla REINFORCE (lifetime_learning.py)
because a short lifetime (few episodes per genome) has very little data, and
PPO's multi-epoch reuse of the same rollout extracts more signal per sample
than a single REINFORCE gradient step per episode. Chosen over SAC because
SAC's replay-buffer/off-policy machinery assumes long-lived, continuously
interacting agents, which doesn't fit a genome that is evaluated once for a
short lifetime and then discarded.

As with the REINFORCE variant, the resulting (adapted) weights are never
written back into the evolutionary genome -- non-Lamarckian inheritance is
enforced entirely by the caller (train.py).
"""

import torch
import torch.nn as nn

from policy import MLPPolicy
from social_learning import imitation_loss
from lifetime_learning import segment_rewards_by_shift


class ValueNet(nn.Module):
    def __init__(self, obs_dim, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def compute_gae(rewards, values, gamma, lam):
    """rewards: (T,), values: (T+1,) including a bootstrap value at the end.
    Returns (advantages, returns), each (T,)."""
    T = rewards.shape[0]
    advantages = torch.zeros(T)
    last_gae = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        last_gae = delta + gamma * lam * last_gae
        advantages[t] = last_gae
    returns = advantages + values[:-1]
    return advantages, returns


def collect_one_episode(env, policy, value_net, gamma, gae_lambda, seed=None):
    """Collect a single episode of on-policy data (all predators, shared
    policy) into flat batch tensors, plus that episode's team reward and
    regime-segment breakdown."""
    obs_buf, raw_buf, logp_buf, adv_buf, ret_buf = [], [], [], [], []

    obs, infos = env.reset(seed=seed)
    agents = list(env.possible_agents)
    ep_obs = {a: [] for a in agents}
    ep_raw = {a: [] for a in agents}
    ep_logp = {a: [] for a in agents}
    ep_val = {a: [] for a in agents}
    ep_rew = {a: [] for a in agents}
    step_regimes, step_team_rewards = [], []

    while True:
        active = list(env.agents)
        actions = {}
        cache = {}
        for a in active:
            o = torch.as_tensor(obs[a], dtype=torch.float32)
            with torch.no_grad():
                action, logp, raw = policy.act(o)
                value = value_net(o)
            actions[a] = action.numpy()
            cache[a] = (o, raw, logp, value)
        obs, rewards, terms, truncs, infos = env.step(actions)
        for a in active:
            o, raw, logp, value = cache[a]
            ep_obs[a].append(o)
            ep_raw[a].append(raw)
            ep_logp[a].append(logp)
            ep_val[a].append(value)
            ep_rew[a].append(rewards[a])
        step_regimes.append(infos[active[0]]["regime"])
        step_team_rewards.append(sum(rewards[a] for a in active))
        if len(env.agents) == 0:
            break

    for a in agents:
        # episode always ends by truncation (time limit), not a true
        # terminal state, so bootstrap with the value net's own estimate of
        # "one more step" (approximated here by repeating the last observed
        # value) rather than 0 -- standard practice for fixed-horizon
        # truncation without a true absorbing state.
        values_t = torch.stack(ep_val[a] + [ep_val[a][-1]])
        rewards_t = torch.tensor(ep_rew[a], dtype=torch.float32)
        advantages, returns = compute_gae(rewards_t, values_t, gamma, gae_lambda)
        obs_buf.extend(ep_obs[a])
        raw_buf.extend(ep_raw[a])
        logp_buf.extend(ep_logp[a])
        adv_buf.append(advantages)
        ret_buf.append(returns)

    batch = {
        "obs": torch.stack(obs_buf),
        "raw": torch.stack(raw_buf),
        "old_logp": torch.stack(logp_buf),
        "adv": torch.cat(adv_buf),
        "ret": torch.cat(ret_buf),
    }
    total_reward = sum(sum(v) for v in ep_rew.values())
    segments = segment_rewards_by_shift(step_regimes, step_team_rewards)
    return batch, total_reward, segments


def ppo_update(policy, value_net, policy_opt, value_opt, batch, cfg, demonstrator=None):
    """Standard PPO update. When `demonstrator` is given (baldwin_social
    only), an auxiliary imitation loss (see social_learning.imitation_loss)
    is added directly into the SAME policy loss/gradient step -- DQfD/SIL/
    DAPG-style -- rather than applied as a separate weight-blend operation."""
    n = batch["obs"].shape[0]
    adv = batch["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8) if adv.numel() > 1 else adv

    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, cfg.ppo_minibatch):
            idx = perm[start : start + cfg.ppo_minibatch]
            obs_mb = batch["obs"][idx]
            raw_mb = batch["raw"][idx]
            old_logp_mb = batch["old_logp"][idx]
            adv_mb = adv[idx]
            ret_mb = batch["ret"][idx]

            new_logp, entropy = policy.evaluate_actions(obs_mb, raw_mb)
            ratio = torch.exp(new_logp - old_logp_mb)
            surr1 = ratio * adv_mb
            surr2 = torch.clamp(ratio, 1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * adv_mb
            policy_loss = -torch.min(surr1, surr2).mean() - cfg.ppo_entropy_coef * entropy.mean()

            if demonstrator is not None:
                policy_loss = policy_loss + cfg.social_coef * imitation_loss(policy, demonstrator, obs_mb)

            policy_opt.zero_grad()
            policy_loss.backward()
            policy_opt.step()

            value_pred = value_net(obs_mb)
            value_loss = cfg.ppo_vf_coef * ((value_pred - ret_mb) ** 2).mean()

            value_opt.zero_grad()
            value_loss.backward()
            value_opt.step()


def make_ppo_state(policy, cfg):
    """Create a fresh critic + optimizers. Call ONCE and reuse (pass via
    `ppo_state=`) for a persistent lineage (pure_rl); let lifetime_adapt_ppo
    create a new one per call for a disposable, within-lifetime individual
    (baldwin/baldwin_social), where a fresh critic each genome evaluation is
    intentional, not a bug."""
    obs_dim = policy.net[0].in_features
    value_net = ValueNet(obs_dim, hidden=cfg.hidden)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=cfg.lifetime_lr)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=cfg.lifetime_lr)
    return value_net, policy_opt, value_opt


def lifetime_adapt_ppo(policy, env, cfg, n_episodes, social_target=None, rng=None, ppo_state=None):
    """Drop-in replacement for lifetime_learning.lifetime_adapt: returns
    (final_episode_reward, all_episode_rewards, last_episode_segments).

    One collect-then-update PPO cycle per episode (rather than batching all
    n_episodes into a single end-of-lifetime update), so that later episodes'
    rewards reflect the policy *after* earlier episodes' updates -- matching
    the REINFORCE variant's semantics where the returned fitness is
    post-learning performance, not pre-learning performance.

    By default (`ppo_state=None`) a fresh critic + optimizers are created for
    this call -- correct for baldwin/baldwin_social, where each genome is a
    disposable individual and its critic/optimizer state should NOT persist
    across genomes. For a persistent single lineage (pure_rl), the caller
    must build one `ppo_state = make_ppo_state(policy, cfg)` ONCE outside the
    training loop and pass the SAME state into every call -- otherwise the
    critic and Adam momentum are silently reset every episode, which starves
    the lineage of any usable value estimate or optimizer momentum and was
    the actual cause of pure_rl's apparent performance collapse (not a
    fundamental RL limitation, not an exploration problem -- a state-reset
    bug introduced when pure_rl was refactored to loop per-episode).

    `social_target`, if given (baldwin_social only), is the best genome from
    the previous generation. It is loaded into a frozen `demonstrator` policy
    used only to supply the auxiliary imitation-loss target inside the SAME
    PPO update (see ppo_update) -- not to blend/overwrite any weights. `rng`
    is accepted for call-signature compatibility with the REINFORCE variant
    but is unused (the imitation loss is a continuous auxiliary term, not a
    stochastic event)."""
    if ppo_state is None:
        ppo_state = make_ppo_state(policy, cfg)
    value_net, policy_opt, value_opt = ppo_state

    demonstrator = None
    if social_target is not None:
        demonstrator = MLPPolicy(policy.net[0].in_features, act_dim=2, hidden=cfg.hidden)
        demonstrator.set_flat_params(social_target)
        for p in demonstrator.parameters():
            p.requires_grad_(False)

    episode_rewards = []
    last_segments = None

    for ep in range(n_episodes):
        batch, total_reward, segments = collect_one_episode(env, policy, value_net, cfg.gamma, cfg.gae_lambda)
        ppo_update(policy, value_net, policy_opt, value_opt, batch, cfg, demonstrator=demonstrator)

        episode_rewards.append(total_reward)
        last_segments = segments

    return episode_rewards[-1], episode_rewards, last_segments
