from dataclasses import dataclass
from math import log

import numpy as np
import torch

from icl.config import PPO_MODES
from icl.records import render_prompt


STATE_SIZE = 8
FEATURE_EXTRA = 10


@dataclass
class Candidates:
    indices: list[int]
    state: torch.Tensor
    features: torch.Tensor
    quality: list[float]


class Search:
    def __init__(self, cfg, index, target, scorer, evaluator, seed=None):
        self.cfg = cfg
        self.index = index
        self.target = target
        self.scorer = scorer
        self.evaluator = evaluator
        self.reward_count = 0
        self.eval_count = 0
        self.k = cfg.effective_k
        self.pool, self.similarity = index.rank(
            target, cfg.max_candidates, cfg.sample_seed if seed is None else seed,
            cfg.disable_semantic_retrieval or cfg.selection_mode == "random", frozenset({target.key}),
        )
        if self.k > len(self.pool):
            raise ValueError(f"{target.id}: requested {self.k} shots; only {len(self.pool)} eligible candidates")
        self.memo = {}
        self.completions = {}

    def prompt(self, selected):
        return render_prompt(self.index.source, selected, self.target)

    def scores(self, selections):
        self.reward_count += len(selections)
        missing = list(dict.fromkeys(path for path in selections if path not in self.memo))
        values = self.scorer.score([self.prompt(path) for path in missing])
        self.memo.update(zip(missing, values))
        return [self.memo[path] for path in selections]

    def prepare(self, prefixes):
        pools = [[i for i in self.pool if i not in prefix] for prefix in prefixes]
        paths = [prefix + (i,) for prefix, indices in zip(prefixes, pools) for i in indices]
        results = iter(self.scores([(), *prefixes, *paths]))
        base = next(results)
        current = [next(results) for _ in prefixes]
        prepared = []
        for prefix, indices, stats in zip(prefixes, pools, current):
            fraction = len(prefix) / self.k
            state = [
                fraction, 1 - fraction, stats.max_prob, stats.margin, stats.entropy,
                stats.consensus, stats.max_prob - base.max_prob, stats.margin - base.margin,
            ]
            rows, quality = [], []
            for candidate, novelty in zip(indices, self.index.novelties(prefix, indices)):
                prediction = next(results)
                cost = self.scorer.token_count(self.index.source[candidate].prompt) / self.scorer.max_length
                rows.append([
                    *prediction.probabilities, prediction.margin, prediction.entropy, prediction.consensus,
                    prediction.max_prob - stats.max_prob, prediction.margin - stats.margin,
                    prediction.entropy - stats.entropy, prediction.quality - stats.quality,
                    self.similarity.get(candidate, 0.0), novelty, cost,
                ])
                quality.append(prediction.quality)
            prepared.append(Candidates(indices, torch.tensor(state, device=self.scorer.device, dtype=torch.float32),
                                       torch.tensor(rows, device=self.scorer.device, dtype=torch.float32), quality))
        return prepared

    def evaluate(self, selections):
        self.eval_count += len(selections)
        return self.evaluator.score([self.prompt(path) for path in selections])

    @torch.no_grad()
    def beam(self, policy=None, greedy=False, prefix=()):
        width = 1 if greedy else self.cfg.beam_size
        branch_factor = 1 if greedy else self.cfg.branch_factor
        beam = [(prefix, 0.0)]
        for _ in range(len(prefix), self.k):
            prepared = self.prepare([path for path, _ in beam])
            expanded = []
            for (path, path_value), cand in zip(beam, prepared):
                reward_values = np.asarray(cand.quality)
                if policy is None:
                    priority = reward_values
                    values = reward_values
                else:
                    logits, _ = policy(cand.state, cand.features)
                    policy_log_probs = logits.log_softmax(-1).cpu().numpy()
                    priority = policy_log_probs
                    values = policy_log_probs + 0.2 * reward_values
                order = np.argsort(-priority, kind="stable")[:branch_factor]
                expanded.extend((path + (cand.indices[j],), path_value + float(values[j])) for j in order)
            beam = sorted(expanded, key=lambda item: -item[1])[:width]
        return [path for path, _ in beam]

    def select(self, policy=None):
        mode = self.cfg.selection_mode
        if self.k == 0:
            choices = [()]
        elif mode in {"tfidf_topk", "retrieval_topk", "random", "in_task"}:
            choices = [self.pool[:self.k]]
        else:
            greedy = self.k == 1 or mode in {"ppo_greedy", "greedy_reward"}
            choices = self.beam(policy if mode in PPO_MODES else None, greedy)
        if len(choices) > 1 and mode in {"rl", "reward_beam"} and self.cfg.rerank_candidates:
            stats = self.scores(choices)
            ranked = sorted(zip(choices, stats), key=lambda item: -item[1].quality)
            shortlist = [path for path, _ in ranked[:self.cfg.rerank_candidates]]
            predictions = self.evaluate(shortlist)
            selected = max(range(len(shortlist)), key=lambda i: predictions[i].quality)
            return shortlist[selected], predictions[selected]
        return choices[0], self.evaluate(choices[:1])[0]

    def potential(self, selected, gold):
        strategy = self.cfg.reward_strategy
        if strategy == "completion" and len(selected) < self.k:
            if selected not in self.completions:
                options = self.beam(prefix=selected)
                self.completions[selected] = max(s.quality for s in self.scores(options))
            return self.completions[selected]
        score = self.scores([selected])[0]
        if strategy == "gold" and gold is not None:
            return self.cfg.gold_weight * log(max(score.probabilities[self.scorer.labels.index(gold)], 1e-12))
        return score.quality

    def reward(self, previous, selected, gold):
        add = selected[-1]
        main = self.potential(selected, gold) - self.potential(previous, gold)
        novelty = self.index.novelty(previous, add) if previous else 0.0
        extra_tokens = self.scorer.token_count(self.prompt(selected)) - self.scorer.token_count(self.prompt(previous))
        reward = main + self.cfg.diversity_weight * novelty - self.cfg.token_cost_weight * extra_tokens / self.scorer.max_length
        if gold is not None and len(selected) == self.k and self.cfg.terminal_weight:
            reward += self.cfg.terminal_weight * float(self.evaluate([selected])[0].label == gold)
        return reward
