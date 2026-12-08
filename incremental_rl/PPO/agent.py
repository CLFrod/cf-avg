"""Clipped PPO for one continuous-control environment."""
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from incremental_rl.SAC.mlp_policies import Critic, mlp_hidden_layers, orthogonal_weight_init


def advantages(rewards, values, next_values, terminated, ended, gamma, gae_lambda):
    """Bootstrap on time limits and rollout boundaries. Stop the trace at either episode boundary."""
    deltas = rewards + gamma * (~terminated) * next_values - values
    advantage = np.empty_like(deltas)
    carry = 0.0
    for i in reversed(range(len(deltas))):
        carry = deltas[i] + gamma * gae_lambda * (not ended[i]) * carry
        advantage[i] = carry
    return advantage


class Policy(nn.Module):
    def __init__(self, obs_dim, action_dim, widths, activation):
        super().__init__()
        self.mean = nn.Sequential(*mlp_hidden_layers(obs_dim, widths, activation),
                                  nn.Linear(widths[-1], action_dim))
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.apply(orthogonal_weight_init)
        nn.init.orthogonal_(self.mean[-1].weight, gain=0.01)

    def forward(self, obs):
        return Normal(self.mean(obs), self.log_std.exp(), validate_args=False)


class PPO:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.actor = Policy(args.obs_dim, args.action_dim, args.actor_hidden_sizes,
                            args.nn_activation).to(self.device)
        self.critic = Critic(args.obs_dim, {'mlp': {'hidden_sizes': args.critic_hidden_sizes,
                                                   'activation': args.nn_activation}}, self.device)
        self.optimizer = torch.optim.Adam([{'params': self.actor.parameters(), 'lr': args.actor_lr},
                                           {'params': self.critic.parameters(), 'lr': args.critic_lr}],
                                          betas=(args.beta1, 0.999))
        self.num_updates = 0

    def tensor(self, data):
        return torch.as_tensor(data, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def compute_action(self, obs):
        dist = self.actor(self.tensor(obs))
        latent = dist.sample()
        action = latent.tanh()
        return action, (latent.cpu().numpy(), dist.log_prob(latent).sum().item())

    def update(self, rollout):
        obs, latent, old_logp, reward, next_obs, terminated, ended = map(np.asarray, zip(*rollout))
        args = self.args
        obs, latent, old_logp = map(self.tensor, (obs, latent, old_logp))
        with torch.no_grad():
            values = self.critic(obs).cpu().numpy()
            next_values = self.critic(self.tensor(next_obs)).cpu().numpy()
            adv = advantages(reward, values, next_values, terminated, ended, args.gamma, args.gae_lambda)
            targets = self.tensor(adv + values)
            adv = self.tensor(adv)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8) if len(adv) > 1 else adv

        totals = torch.zeros(5, device=self.device)
        for _ in range(args.update_epochs):
            order = torch.randperm(len(obs), device=self.device)
            for idx in order.split(args.batch_size):
                dist = self.actor(obs[idx])
                # Tanh is bijective. Its fixed log-Jacobian cancels from the likelihood ratio.
                log_ratio = dist.log_prob(latent[idx]).sum(-1) - old_logp[idx]
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1 - args.clip_ratio, 1 + args.clip_ratio)
                policy_loss = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
                value_loss = 0.5 * (self.critic(obs[idx]) - targets[idx]).square().mean()
                entropy = dist.entropy().sum(-1).mean()  # diagonal Gaussian, before tanh
                loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), args.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), args.max_grad_norm)
                self.optimizer.step()
                with torch.no_grad():
                    kl = (ratio - 1 - log_ratio).mean()
                    clipfrac = ((ratio - 1).abs() > args.clip_ratio).float().mean()
                    totals += len(idx) * torch.stack([policy_loss, value_loss, entropy, kl, clipfrac])
                self.num_updates += 1
        keys = ('actor_loss', 'critic_loss', 'entropy', 'approx_kl', 'clip_fraction')
        return dict(zip(keys, (totals / (len(obs) * args.update_epochs)).tolist()))

    def entropy(self):
        return (self.actor.log_std.detach() + 0.5 * math.log(2 * math.pi * math.e)).sum().item()

    def state(self):
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    optimizer=self.optimizer.state_dict(), num_updates=self.num_updates)

    def restore(self, state):
        self.actor.load_state_dict(state['actor'])
        self.critic.load_state_dict(state['critic'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.num_updates = state['num_updates']
