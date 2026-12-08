from dataclasses import dataclass
from functools import lru_cache
from math import log

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: tuple[float, ...]
    max_prob: float
    margin: float
    entropy: float
    quality: float
    consensus: float
    input_tokens: int
    truncated: bool


class LabelScorer:
    """Score fixed label continuations with length-normalized token log likelihood."""

    def __init__(self, model, tokenizer, labels, cfg, layer_count=1, label_cache_size=8192):
        self.model = model
        self.tokenizer = tokenizer
        self.labels = tuple(labels)
        self.device = next(model.parameters()).device
        self.head = model.get_output_embeddings()
        if not isinstance(self.head, nn.Linear) or model.base_model is model:
            raise TypeError("Label scoring requires a causal backbone with a linear vocabulary head, such as Llama")
        self.max_length = min(cfg.max_input_length, getattr(model.config, "max_position_embeddings", cfg.max_input_length))
        self.batch_size = cfg.scoring_batch_size
        self.batch_tokens = cfg.scoring_token_budget
        self.layers = max(1, layer_count)
        self.label_ids = [tuple(tokenizer.encode(" " + label, add_special_tokens=False)) for label in self.labels]
        if any(not ids for ids in self.label_ids) or len(set(self.label_ids)) != len(self.label_ids):
            raise ValueError("Label continuations must have distinct nonempty tokenizations")
        if self.max_length < max(map(len, self.label_ids)) + 1:
            raise ValueError("Model context cannot fit the longest label")
        self.label_cache_size = label_cache_size
        self.memo = {}
        self.forward_calls = 0
        self.scored_prompts = 0
        self.encoded = lru_cache(maxsize=2048)(self._encode)

    def _encode(self, prompt):
        return tuple(self.tokenizer.encode(prompt, add_special_tokens=True))

    def token_count(self, prompt):
        return len(self.encoded(prompt))

    def _batches(self, entries):
        ordered = sorted(entries, key=lambda row: len(row[1]))
        batch = []
        for row in ordered:
            if batch and (len(batch) >= self.batch_size or (len(batch) + 1) * len(row[1]) > self.batch_tokens):
                yield batch
                batch = []
            batch.append(row)
        if batch:
            yield batch

    def _hidden(self, batch, rows, positions):
        length = max(len(row[1]) for row in batch)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            raise ValueError("Tokenizer needs a padding token")
        ids = torch.tensor([list(row[1]) + [pad] * (length - len(row[1])) for row in batch], device=self.device)
        mask = torch.tensor([[1] * len(row[1]) + [0] * (length - len(row[1])) for row in batch], device=self.device)
        rows = torch.as_tensor(rows, device=self.device)
        positions = torch.as_tensor(positions, device=self.device)
        backbone = self.model.base_model
        layers = []
        handles = []
        if self.layers > 1:
            if not hasattr(backbone, "layers") or not hasattr(backbone, "norm"):
                raise TypeError("Logit Lens requires decoder layers and a final normalization layer")
            def capture(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                layers.append(hidden[rows, positions])
            for block in backbone.layers[:-1][-(self.layers - 1):]:
                handles.append(block.register_forward_hook(capture))
        try:
            self.forward_calls += 1
            output = backbone(input_ids=ids, attention_mask=mask, use_cache=False, return_dict=True)
        finally:
            for handle in handles:
                handle.remove()
        normalized = [backbone.norm(hidden) for hidden in layers]
        return torch.stack([*normalized, output.last_hidden_state[rows, positions]])

    def _single_tokens(self, entries):
        label_ids = torch.tensor([ids[0] for ids in self.label_ids], device=self.device)
        bias = self.head.bias[label_ids] if self.head.bias is not None else None
        weight = self.head.weight.index_select(0, label_ids)
        for batch in self._batches(entries):
            positions = [len(row[1]) - 1 for row in batch]
            hidden = self._hidden(batch, list(range(len(batch))), positions)
            values = F.linear(hidden, weight, bias).float().cpu()
            for index, row in enumerate(batch):
                yield row[0], values[:, index, :]

    def _multiple_tokens(self, entries):
        expanded = []
        for index, prompt_ids in entries:
            for label, continuation in enumerate(self.label_ids):
                expanded.append(((index, label), prompt_ids + continuation[:-1], len(prompt_ids), continuation))
        scores = {}
        for batch in self._batches(expanded):
            row_indices = []
            token_positions = []
            token_ids = []
            for row, (_, _, start, continuation) in enumerate(batch):
                row_indices.extend([row] * len(continuation))
                token_positions.extend(range(start - 1, start - 1 + len(continuation)))
                token_ids.extend(continuation)
            states = self._hidden(batch, row_indices, token_positions)
            targets = torch.tensor(token_ids, device=self.device)
            token_scores = []
            for part in range(0, len(token_ids), 32):
                logits = self.head(states[:, part:part + 32]).float()
                selected = targets[part:part + 32][None, :, None].expand(logits.shape[0], -1, 1)
                token_scores.append(logits.gather(-1, selected).squeeze(-1) - logits.logsumexp(dim=-1))
            values = torch.cat(token_scores, dim=1).cpu()
            cursor = 0
            for (index, label), _, _, continuation in batch:
                length = len(continuation)
                scores.setdefault(index, {})[label] = values[:, cursor:cursor + length].mean(1)
                cursor += length
        for index, _ in entries:
            yield index, torch.stack([scores[index][label] for label in range(len(self.labels))], dim=-1)

    @torch.inference_mode()
    def score(self, prompts):
        # Keep this call's own results even if it exceeds the persistent cache.
        resolved = {prompt: self.memo[prompt] for prompt in prompts if prompt in self.memo}
        unique = [prompt for prompt in dict.fromkeys(prompts) if prompt not in resolved]
        budget = self.max_length - max(map(len, self.label_ids)) + 1
        encoded = [self.encoded(prompt) for prompt in unique]
        if any(not ids for ids in encoded):
            raise ValueError("Cannot score a prompt with no tokens")
        entries = [(i, ids[-budget:]) for i, ids in enumerate(encoded)]
        use_single = all(len(ids) == 1 for ids in self.label_ids)
        score = self._single_tokens if use_single else self._multiple_tokens
        for index, layer_scores in score(entries):
            layer_probs = F.softmax(layer_scores, dim=-1)
            weights = torch.arange(1, len(layer_probs) + 1, dtype=layer_probs.dtype)
            probs = (layer_probs * (weights / weights.sum()).unsqueeze(1)).sum(0).tolist()
            order = sorted(range(len(probs)), key=lambda i: -probs[i])
            maximum, second = (probs[i] for i in order[:2])
            entropy = -sum(p * log(max(p, 1e-12)) for p in probs)
            consensus = float((layer_probs.argmax(1) == order[0]).float().mean())
            margin = maximum - second
            result = Prediction(
                label=self.labels[order[0]], probabilities=tuple(probs), max_prob=maximum,
                margin=margin, entropy=entropy, quality=maximum + margin - 0.25 * entropy + 0.1 * (consensus - 1),
                consensus=consensus, input_tokens=len(entries[index][1]), truncated=len(encoded[index]) > budget,
            )
            resolved[unique[index]] = result
            self.memo[unique[index]] = result
        self.scored_prompts += len(unique)
        while len(self.memo) > self.label_cache_size:
            self.memo.pop(next(iter(self.memo)))
        return [resolved[prompt] for prompt in prompts]
