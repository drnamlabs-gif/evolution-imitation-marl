# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Within-lifetime learning, REINFORCE variant (kept as an ablation baseline
-- see ppo.py for the primary PPO-based lifetime learning used in the
reported results). Plain REINFORCE with a scalar moving-average baseline,
run on the shared predator policy for one episode at a time against the base
predator-prey env (whose prey strategy is exogenously regime-shifted).
"""

import torch

from policy import MLPPolicy
from social_learning import imitation_loss


def run_episode(env, policy, gamma=0.99, seed=None):
    obs, infos = env.reset(seed=seed)
    agents = list(env.possible_agents)
    obss = {a: [] for a in agents}
    logps = {a: [] for a in agents}
    rews = {a: [] for a in agents}
    step_regimes = []
    step_team_rewards = []

    while True:
        active = list(env.agents)
        current_logps = {}
        actions = {}
        for a in active:
            o = torch.as_tensor(obs[a], dtype=torch.float32)
            action, logp, _raw = policy.act(o)
            actions[a] = action.detach().numpy()
            current_logps[a] = logp
            obss[a].append(o)
        obs, rewards, terms, truncs, infos = env.step(actions)
        for a in active:
            logps[a].append(current_logps[a])
            rews[a].append(rewards[a])
        step_regimes.append(infos[active[0]]["regime"])
        step_team_rewards.append(sum(rewards[a] for a in active))
        if len(env.agents) == 0:
            break

    all_obs, all_logps, all_returns = [], [], []
    for a in agents:
        R = 0.0
        returns = []
        for r in reversed(rews[a]):
            R = r + gamma * R
            returns.insert(0, R)
        all_obs.extend(obss[a])
        all_logps.extend(logps[a])
        all_returns.extend(returns)

    total_reward = sum(sum(v) for v in rews.values())
    return all_obs, all_logps, all_returns, total_reward, step_regimes, step_team_rewards


def segment_rewards_by_shift(step_regimes, step_team_rewards):
    """Bucket per-step team reward by contiguous regime segment (i.e. by
    shift index, 0-based), returning a list of (regime_name, segment_sum)."""
    segments = []
    current_regime = None
    current_sum = 0.0
    for regime, r in zip(step_regimes, step_team_rewards):
        if regime != current_regime:
            if current_regime is not None:
                segments.append((current_regime, current_sum))
            current_regime = regime
            current_sum = 0.0
        current_sum += r
    if current_regime is not None:
        segments.append((current_regime, current_sum))
    return segments


def reinforce_update(policy, optimizer, all_obs, all_logps, all_returns, baseline, demonstrator=None, social_coef=0.0):
    returns_t = torch.tensor(all_returns, dtype=torch.float32)
    advantage = returns_t - baseline
    if advantage.numel() > 1 and advantage.std() > 1e-6:
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
    logps_t = torch.stack(all_logps)
    loss = -(logps_t * advantage).mean()
    if demonstrator is not None:
        obs_t = torch.stack(all_obs)
        loss = loss + social_coef * imitation_loss(policy, demonstrator, obs_t)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def make_reinforce_state(policy, cfg):
    """Create a fresh optimizer. Call ONCE and reuse (pass via `optimizer=`)
    for a persistent lineage (pure_rl); let lifetime_adapt create a new one
    per call for a disposable individual (baldwin/baldwin_social) -- see the
    identical rationale in ppo.make_ppo_state."""
    return torch.optim.Adam(policy.parameters(), lr=cfg.lifetime_lr)


def lifetime_adapt(policy, env, cfg, n_episodes, social_target=None, rng=None, optimizer=None):
    """Run `n_episodes` of within-lifetime REINFORCE updates starting from
    the policy's current (evolved) weights. Returns (final_episode_reward,
    all_episode_rewards, last_episode_segments). Caller is responsible for
    not writing the resulting (adapted) weights back into the evolutionary
    genome. `last_episode_segments` is the (regime, reward) breakdown of the
    final (most-adapted) episode, for post-shift recovery analysis.

    `social_target`, if given (baldwin_social only), loads a frozen
    `demonstrator` policy used solely as the auxiliary imitation-loss target
    inside the SAME REINFORCE update (see reinforce_update) -- same
    same-mechanism-different-input design as the PPO variant in ppo.py.
    `rng` is accepted for signature compatibility but unused. By default a
    fresh Adam optimizer is created per call (correct for a disposable
    genome); for a persistent lineage (pure_rl), pass a single optimizer
    created once via `make_reinforce_state` so momentum isn't reset every
    episode -- see ppo.lifetime_adapt_ppo's docstring for why this matters."""
    if optimizer is None:
        optimizer = make_reinforce_state(policy, cfg)
    baseline = 0.0
    episode_rewards = []
    last_segments = None

    demonstrator = None
    if social_target is not None:
        obs_dim = policy.net[0].in_features
        demonstrator = MLPPolicy(obs_dim, act_dim=2, hidden=cfg.hidden)
        demonstrator.set_flat_params(social_target)
        for p in demonstrator.parameters():
            p.requires_grad_(False)

    for ep in range(n_episodes):
        obss, logps, returns, total_reward, step_regimes, step_team_rewards = run_episode(env, policy)
        mean_return = sum(returns) / len(returns)
        baseline = mean_return if ep == 0 else 0.9 * baseline + 0.1 * mean_return
        reinforce_update(policy, optimizer, obss, logps, returns, baseline,
                          demonstrator=demonstrator, social_coef=cfg.social_coef)
        episode_rewards.append(total_reward)
        last_segments = segment_rewards_by_shift(step_regimes, step_team_rewards)

    return episode_rewards[-1], episode_rewards, last_segments


def evaluate_fixed(policy, env, n_episodes, seed_offset=0):
    """Evaluate a policy with NO lifetime learning (fixed weights) -- used
    for the pure_ec condition. Returns (mean_reward, last_episode_segments)."""
    total = 0.0
    last_segments = None
    for ep in range(n_episodes):
        with torch.no_grad():
            _, _, _, reward, step_regimes, step_team_rewards = run_episode(env, policy, seed=seed_offset + ep)
        total += reward
        last_segments = segment_rewards_by_shift(step_regimes, step_team_rewards)
    return total / n_episodes, last_segments
