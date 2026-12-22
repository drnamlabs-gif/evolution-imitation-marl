# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Lifetime adaptation driven ENTIRELY by an imitation reward -- the
RL-community rendering of Heyes' "same mechanism, socially-biased input"
account (literature_review.md Section 2.6), not naive behavioral cloning.

Earlier draft of this file replaced the PPO objective with a bare
demonstrator-cloning NLL loss and no value function at all -- that is
naive/BC-style imitation (a genuinely DIFFERENT mechanism from RL, no
own-reward gradient whatsoever), which contradicts the Heyes-grounded
design used everywhere else in this project (../baldwin/social_learning.py:
imitation as an auxiliary term ADDED to the SAME PPO loss, not a
replacement for it). That version's results are archived in
results_naive_bc_archive/ -- worth keeping as a genuine "naive imitation"
contrast point, but it should never have been the default reading of
"imitation-only".

This version keeps the FULL RL mechanism intact -- value function, GAE,
clipped PPO surrogate, the exact same ppo.ppo_update used everywhere else
-- and changes ONLY the reward that mechanism optimizes: instead of the
environment's task reward (capture bonus), each step's reward is the
log-probability the DEMONSTRATOR (frozen, fixed std) would have assigned
to the action the policy actually just sampled at that observation --
i.e. a per-step "reward model" built directly from the demonstrator,
closely related to (but, being action- rather than mean-conditioned,
not identical to) the pointwise term inside social_learning.imitation_loss.
This is the simplified, non-adversarial analogue of
GAIL/AIRL-style reward substitution: legitimate here because the
demonstrator is a known, queryable policy (the best genome from the
previous generation), not a fixed offline dataset needing a learned
discriminator.

The environment's own task reward is still recorded and reported as the
genome's fitness (for comparability with every other condition's units),
but it never enters the GAE/PPO update in this condition -- the agent is
optimized purely to match the demonstrator, and whatever task performance
results is incidental."""

import torch

from policy import MLPPolicy  # from ../baldwin (see sys.path in train_evo_imitation_only.py)
from ppo import ValueNet, compute_gae, ppo_update  # from ../baldwin
from lifetime_learning import segment_rewards_by_shift  # from ../baldwin


def collect_one_episode_imitation(env, policy, demonstrator, value_net, gamma, gae_lambda):
    """Same structure/return shape as ppo.collect_one_episode, but the
    reward driving GAE at each step is the imitation reward (see module
    docstring), not the environment's task reward. `total_task_reward` (the
    environment's own reward, summed over the episode) is returned
    separately, purely for fitness reporting."""
    obs_buf, raw_buf, logp_buf, adv_buf, ret_buf = [], [], [], [], []

    obs, infos = env.reset(seed=None)
    agents = list(env.possible_agents)
    ep_obs = {a: [] for a in agents}
    ep_raw = {a: [] for a in agents}
    ep_logp = {a: [] for a in agents}
    ep_val = {a: [] for a in agents}
    ep_imit_rew = {a: [] for a in agents}
    ep_task_rew = {a: [] for a in agents}
    step_regimes, step_team_task_rewards = [], []

    while True:
        active = list(env.agents)
        actions = {}
        cache = {}
        for a in active:
            o = torch.as_tensor(obs[a], dtype=torch.float32)
            with torch.no_grad():
                action, logp, raw = policy.act(o)
                value = value_net(o)
                # Reward = how likely the DEMONSTRATOR (frozen, fixed std)
                # would have been to take the action the policy actually
                # just sampled -- a per-step, action-dependent "reward
                # model from the demonstrator" (SQIL/AIRL-flavored, minus
                # the adversarial discriminator, since the demonstrator is
                # a known queryable policy, not an offline dataset). Using
                # the demonstrator's OWN (fixed) std rather than the
                # policy's own (still-training) std keeps this reward's
                # scale stable across the lifetime.
                demo_mean = demonstrator.forward(o)
                demo_std = demonstrator.log_std.exp()
                imit_logp = torch.distributions.Normal(demo_mean, demo_std).log_prob(raw).sum(-1)
            actions[a] = action.numpy()
            cache[a] = (o, raw, logp, value, imit_logp)
        obs, task_rewards, terms, truncs, infos = env.step(actions)
        for a in active:
            o, raw, logp, value, imit_logp = cache[a]
            ep_obs[a].append(o)
            ep_raw[a].append(raw)
            ep_logp[a].append(logp)
            ep_val[a].append(value)
            ep_imit_rew[a].append(imit_logp)
            ep_task_rew[a].append(task_rewards[a])
        step_regimes.append(infos[active[0]]["regime"])
        step_team_task_rewards.append(sum(task_rewards[a] for a in active))
        if len(env.agents) == 0:
            break

    for a in agents:
        values_t = torch.stack(ep_val[a] + [ep_val[a][-1]])
        imit_rewards_t = torch.stack(ep_imit_rew[a])
        advantages, returns = compute_gae(imit_rewards_t, values_t, gamma, gae_lambda)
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
    total_task_reward = sum(sum(v) for v in ep_task_rew.values())
    segments = segment_rewards_by_shift(step_regimes, step_team_task_rewards)
    return batch, total_task_reward, segments


def lifetime_imitation_only(policy, env, cfg, n_episodes, social_target, value_net=None):
    """Returns (final_episode_task_reward, all_episode_task_rewards_or_None,
    last_episode_segments) -- same shape as ppo.lifetime_adapt_ppo, so
    train_evo_imitation_only.py's bookkeeping needs no special-casing.

    If `social_target` is None (generation 0: no previous-generation best
    exists yet), there is no demonstrator to imitate -- the genome is
    evaluated with its fixed (evolved-only) weights and no update happens,
    identically to pure_ec's evaluate_fixed. From generation 1 onward, a
    FRESH value net + optimizers are created for this call (disposable per
    genome, same non-Lamarckian convention as ppo.lifetime_adapt_ppo's
    default for baldwin/baldwin_social -- there is no persistent lineage
    here, evolution's selection operator is what carries anything forward)."""
    obs_dim = policy.net[0].in_features

    if social_target is None:
        if value_net is None:
            value_net = ValueNet(obs_dim, hidden=cfg.hidden)
        total = 0.0
        last_segments = None
        for ep in range(n_episodes):
            with torch.no_grad():
                obs, infos = env.reset(seed=None)
                agents = list(env.possible_agents)
                step_regimes, step_team_rewards = [], []
                while True:
                    active = list(env.agents)
                    actions = {}
                    for a in active:
                        o = torch.as_tensor(obs[a], dtype=torch.float32)
                        action, _, _ = policy.act(o, deterministic=False)
                        actions[a] = action.numpy()
                    obs, rewards, terms, truncs, infos = env.step(actions)
                    step_regimes.append(infos[active[0]]["regime"])
                    step_team_rewards.append(sum(rewards[a] for a in active))
                    if len(env.agents) == 0:
                        break
            total += sum(step_team_rewards)
            last_segments = segment_rewards_by_shift(step_regimes, step_team_rewards)
        return total / n_episodes, None, last_segments

    demonstrator = MLPPolicy(obs_dim, act_dim=2, hidden=cfg.hidden)
    demonstrator.set_flat_params(social_target)
    for p in demonstrator.parameters():
        p.requires_grad_(False)

    value_net = ValueNet(obs_dim, hidden=cfg.hidden)
    policy_opt = torch.optim.Adam(policy.parameters(), lr=cfg.lifetime_lr)
    value_opt = torch.optim.Adam(value_net.parameters(), lr=cfg.lifetime_lr)

    episode_task_rewards = []
    last_segments = None

    for ep in range(n_episodes):
        batch, total_task_reward, segments = collect_one_episode_imitation(
            env, policy, demonstrator, value_net, cfg.gamma, cfg.gae_lambda
        )
        ppo_update(policy, value_net, policy_opt, value_opt, batch, cfg, demonstrator=None)
        episode_task_rewards.append(total_task_reward)
        last_segments = segments

    return episode_task_rewards[-1], episode_task_rewards, last_segments
