import random
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from icl.selection import FEATURE_EXTRA, STATE_SIZE


class Policy(nn.Module):
    def __init__(self, label_count, hidden, dropout):
        super().__init__()
        self.state_encoder = nn.Sequential(nn.Linear(STATE_SIZE, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        self.candidate_encoder = nn.Sequential(
            nn.Linear(label_count + FEATURE_EXTRA, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
        )
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.scale = hidden ** -0.5

    def forward(self, state, features, mask=None):
        projected = self.state_encoder(state)
        actions = self.candidate_encoder(features)
        logits = (actions * projected.unsqueeze(-2)).sum(-1) * self.scale
        if mask is not None:
            logits = logits.masked_fill(~mask, -torch.inf)
        return logits, self.critic(projected).squeeze(-1)


@dataclass
class Transition:
    state: torch.Tensor
    features: torch.Tensor
    action: torch.Tensor
    old_log_prob: torch.Tensor
    value: float
    reward: float
    advantage: float = 0.0
    target: float = 0.0


def assign_advantages(items, gamma, gae_lambda, method):
    next_value = 0.0
    running = 0.0
    for item in reversed(items):
        if method == "gae":
            delta = item.reward + gamma * next_value - item.value
            running = delta + gamma * gae_lambda * running
            item.advantage = running
            item.target = running + item.value
        else:
            running = item.reward + gamma * running
            item.advantage = running - item.value
            item.target = running
        next_value = item.value


@torch.no_grad()
def rollout(agent, search, gold):
    agent.eval()
    path = ()
    transitions = []
    for _ in range(search.k):
        cand = search.prepare([path])[0]
        logits, value = agent(cand.state, cand.features)
        distribution = torch.distributions.Categorical(logits=logits)
        action = distribution.sample()
        selected = path + (cand.indices[int(action.item())],)
        reward = search.reward(path, selected, gold)
        transitions.append(Transition(cand.state, cand.features, action, distribution.log_prob(action),
                                      float(value.item()), reward))
        path = selected
    return transitions


def update(agent, optimizer, transitions, cfg):
    agent.train()
    device = transitions[0].state.device
    advantages = torch.tensor([item.advantage for item in transitions], dtype=torch.float32, device=device)
    if len(advantages) > 1:
        std = advantages.std(unbiased=False)
        if std.item() > 1e-6:
            advantages = (advantages - advantages.mean()) / std
    metrics = []
    first_ratio_error = None
    for _ in range(cfg.update_epochs):
        shuffled = torch.randperm(len(transitions)).tolist()
        for start in range(0, len(shuffled), cfg.minibatch_size):
            ids = shuffled[start:start + cfg.minibatch_size]
            batch = [transitions[index] for index in ids]
            states = torch.stack([item.state for item in batch])
            features = pad_sequence([item.features for item in batch], batch_first=True)
            lengths = torch.tensor([len(item.features) for item in batch], device=device)
            mask = torch.arange(features.shape[1], device=device)[None, :] < lengths[:, None]
            logits, values = agent(states, features, mask)
            distribution = torch.distributions.Categorical(logits=logits)
            action = torch.stack([item.action for item in batch])
            log_prob = distribution.log_prob(action)
            ratio = (log_prob - torch.stack([item.old_log_prob for item in batch])).exp()
            if first_ratio_error is None:
                first_ratio_error = float((ratio - 1).detach().abs().max().item())
            advantage = advantages[ids]
            returns = torch.tensor([item.target for item in batch], dtype=torch.float32, device=device)
            policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
            value_loss = F.mse_loss(values, returns)
            loss = policy_loss + 0.5 * value_loss - 0.01 * distribution.entropy().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            optimizer.step()
            metrics.append(float(loss.detach().item()))
    agent.eval()
    return {"loss": sum(metrics) / len(metrics), "first_ratio_error": first_ratio_error}


def stratified_visits(records, rng):
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[record.label].append(index)
    while True:
        queues = list(groups.values())
        for queue in queues:
            rng.shuffle(queue)
        for offset in range(max(map(len, queues))):
            group_order = queues.copy()
            rng.shuffle(group_order)
            for queue in group_order:
                if offset < len(queue):
                    yield queue[offset]


def train(agent, cfg, records, make_search, validate=None):
    if not records:
        raise ValueError("No training queries available for PPO")
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.learning_rate)
    visits = stratified_visits(records, random.Random(cfg.seed))
    buffer = []
    logs = []
    best = None
    best_value = -float("inf")
    updates = 0
    fit_ids = set()
    for episode in range(1, cfg.rl_episodes + 1):
        example = records[next(visits)]
        search = make_search(example, episode)
        path = rollout(agent, search, example.label)
        fit_ids.add(example.id)
        assign_advantages(path, cfg.gamma, cfg.gae_lambda, cfg.advantage)
        buffer.extend(path)
        row = {"episode": episode, "sample_id": example.id, "reward": sum(item.reward for item in path),
               "search_score_requests": search.reward_count, "eval_score_requests": search.eval_count}
        if episode % cfg.update_every_episodes == 0 or episode == cfg.rl_episodes:
            row.update(update(agent, optimizer, buffer, cfg))
            buffer.clear()
            updates += 1
            periodic = cfg.validate_every_updates and updates % cfg.validate_every_updates == 0
            if validate and (periodic or episode == cfg.rl_episodes):
                metrics = validate(agent)
                row["dev"] = metrics
                # Use accuracy first, then NLL to break ties.
                value = (metrics["accuracy"], -metrics["nll"])
                if best is None or value > best_value:
                    best_value = value
                    best = {name: tensor.detach().cpu().clone() for name, tensor in agent.state_dict().items()}
        logs.append(row)
    if best is not None:
        agent.load_state_dict(best)
    return logs, sorted(fit_ids)
