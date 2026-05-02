import argparse
import hashlib
import json
import os
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data import Prompt, get_instruction
from prepro_nosave import (
    _build_arc_challenge,
    _build_arc_easy,
    _build_commonsense_qa,
    _build_financial,
    _build_medmcqa,
    _build_qqp,
    _build_race,
    _build_sciq,
    _build_social_iqa,
    _build_sst2,
    deterministic_balanced_sample,
)
from offline_utils import (
    apply_offline_env,
    get_summary_dir,
    get_summary_file_path,
    load_local_causal_lm,
    sanitize_model_name,
)


DEFAULT_MAX_INPUT_LENGTH = 2048
DEFAULT_SCORING_BATCH_SIZE = 16
DEFAULT_MAX_NEW_TOKENS = 20
DEFAULT_MAX_CANDIDATES = 100
DEFAULT_TARGET_POOL_SIZE = 64
DEFAULT_SOURCE_POOL_SIZE_PER_DATASET = 1024
DEFAULT_REWARD_MODEL_NAME = '/home/hyq/models/llama-3.2-1b'
DEFAULT_SOCIAL_RACE_CONTEXT_WORDS = 120
DEFAULT_EVAL_LABEL_RERANK_TOPN = 1
DEFAULT_LOGIT_LENS_LAYER_COUNT = 6

DEFAULT_ACCURACY_REWARD_CORRECT = 1.0
DEFAULT_ACCURACY_REWARD_INCORRECT = 0.0
DEFAULT_SET_REWARD_BEAM_SIZE = 4
DEFAULT_SET_REWARD_BRANCH_FACTOR = 4
DEFAULT_SET_REWARD_AGG_TOPK = 3
DEFAULT_LOGIT_LENS_CONSENSUS_WEIGHT = 0.10
DEFAULT_EVAL_COMPLETED_SET_RERANK_CANDIDATES = 3
DEFAULT_AGENT_COMPLETED_SET_BEAM_SIZE = 4
DEFAULT_AGENT_COMPLETED_SET_BRANCH_FACTOR = 4
DEFAULT_AGENT_COMPLETED_SET_REWARD_WEIGHT = 0.20

DEFAULT_SOURCE_DATASET_POOL = (
    'qqp',
    'commonsense_qa',
    'ARC-Easy',
    'race',
    'sst2',
)

DEFAULT_TARGET_DATASET = 'financial_phrasebank'

TARGET_LABEL_SPACES = {
    'financial_phrasebank': ['negative', 'neutral', 'positive'],
    'medmcqa': ['A', 'B', 'C', 'D'],
    'sciq': ['A', 'B', 'C', 'D'],
    'ARC-Challenge': ['A', 'B', 'C', 'D'],
    'social_i_qa': ['A', 'B', 'C'],
}

SOURCE_BUILDERS = {
    'qqp': _build_qqp,
    'commonsense_qa': _build_commonsense_qa,
    'ARC-Easy': _build_arc_easy,
    'race': _build_race,
    'sst2': _build_sst2,
}


def normalize_prediction_text(output: Any) -> str:
    if isinstance(output, list):
        output = output[0] if output else ''
    output = str(output).replace('Label:', '').replace('Answer:', '')
    output = output.strip(' .[]"\':')
    output = output.split('\n')[0]
    output = output.split(',')[0]
    output = output.split(':')[0]
    output = output.strip()
    if len(output) == 2 and output[1] == '.':
        output = output[0]
    return output.lower().strip()


def ensure_label_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def prediction_matches_gold(prediction: str, gold_value: Any) -> bool:
    pred_norm = normalize_prediction_text(prediction)
    gold_norms = [normalize_prediction_text(v) for v in ensure_label_list(gold_value)]
    return pred_norm in gold_norms


@torch.no_grad()
def call_model(
    prompt: str,
    model,
    tokenizer,
    device,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    model_max_length: int = DEFAULT_MAX_INPUT_LENGTH,
):
    max_input_tokens = tokenizer.model_max_length if model_max_length is None else model_max_length
    original_truncation_side = getattr(tokenizer, 'truncation_side', 'right')
    tokenizer.truncation_side = 'left'
    inputs = tokenizer(
        prompt,
        return_tensors='pt',
        truncation=True,
        max_length=max_input_tokens - max_new_tokens,
    ).to(device)
    generation = model.generate(
        input_ids=inputs.input_ids[:, -(max_input_tokens - max_new_tokens):],
        attention_mask=inputs.attention_mask[:, -(max_input_tokens - max_new_tokens):],
        pad_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        do_sample=False,
    )
    text = tokenizer.decode(generation[0], skip_special_tokens=True)
    actual_prompt = tokenizer.decode(
        inputs.input_ids[0, -(max_input_tokens - max_new_tokens):],
        skip_special_tokens=True,
    )
    tokenizer.truncation_side = original_truncation_side
    pred = text[len(actual_prompt):]
    if pred.startswith('\n\n'):
        pred = pred[2:]
    pred = pred.split('\n')[0]
    return pred, text


def make_prompt(source_prompts, source_instruction, target_prompt, target_instruction, k, task_demo='', demo=False):
    demonstration_part = ''
    if demo and source_prompts[:k]:
        if source_instruction:
            demonstration_part = 'Definition: ' + source_instruction + '\n' + '\n'.join(source_prompts[:k]) + '\n\n'
        else:
            demonstration_part = '\n\n'.join(source_prompts[:k]) + '\n\n'
    input_part = 'Definition: ' + target_instruction + '\n' + task_demo + target_prompt
    return demonstration_part + input_part


def extract_cuda_id(device: str) -> str:
    if ':' in device:
        return device.split(':')[-1]
    return '0'


def get_target_label_space(dataset_name: str) -> List[str]:
    if dataset_name not in TARGET_LABEL_SPACES:
        raise ValueError(f'Unsupported target label space for RL selection: {dataset_name}')
    return [normalize_prediction_text(x) for x in TARGET_LABEL_SPACES[dataset_name]]


def canonicalize_source_label(label: Any, source_dataset_name: str, target_dataset_name: str) -> Optional[str]:
    norm = normalize_prediction_text(label)
    if target_dataset_name in {'medmcqa', 'sciq', 'ARC-Challenge'}:
        return norm.upper() if norm in {'a', 'b', 'c', 'd'} else None
    if target_dataset_name == 'social_i_qa':
        return norm.upper() if norm in {'a', 'b', 'c'} else None
    if target_dataset_name == 'financial_phrasebank':
        return norm if norm in {'negative', 'neutral', 'positive'} else None
    return None


def record_has_context(record: dict, prompt_id: str) -> bool:
    if prompt_id == '003':
        return True
    value = record.get('context', None)
    return value is not None and str(value).strip() != ''


def truncate_text_by_words(text: str, max_words: int) -> str:
    words = str(text).split()
    return str(text) if len(words) <= max_words else ' '.join(words[:max_words])


def maybe_shorten_source_context(source_dataset_name: str, target_dataset_name: str, source_dataset: Sequence[dict]) -> List[dict]:
    if not (source_dataset_name == 'race' and target_dataset_name == 'social_i_qa'):
        return [dict(rec) for rec in source_dataset]
    shortened = []
    for rec in source_dataset:
        new_rec = dict(rec)
        if 'context' in new_rec:
            new_rec['context'] = truncate_text_by_words(new_rec['context'], DEFAULT_SOCIAL_RACE_CONTEXT_WORDS)
        shortened.append(new_rec)
    return shortened


def is_structurally_consistent_source(source_record: dict, source_prompt_id: str, target_prompt_id: str) -> bool:
    source_has_context = record_has_context(source_record, source_prompt_id)
    target_has_context = (target_prompt_id == '003')
    return not (source_has_context and not target_has_context)


def filter_and_canonicalize_source_dataset(
    source_dataset_name: str,
    target_dataset_name: str,
    source_dataset: Sequence[dict],
    source_prompt_id: str,
    target_prompt_id: str,
    allow_empty: bool = False,
) -> Tuple[List[dict], Dict[str, Any]]:
    filtered_by_label: List[dict] = []
    dropped_label_counts: Dict[str, int] = {}

    for rec in source_dataset:
        canonical = canonicalize_source_label(rec.get('label', ''), source_dataset_name, target_dataset_name)
        if canonical is None:
            raw_label = str(rec.get('label', ''))
            dropped_label_counts[raw_label] = dropped_label_counts.get(raw_label, 0) + 1
            continue
        new_rec = dict(rec)
        new_rec['label'] = canonical
        filtered_by_label.append(new_rec)

    structurally_filtered: List[dict] = []
    structure_filtered_count = 0
    for rec in filtered_by_label:
        if is_structurally_consistent_source(rec, source_prompt_id, target_prompt_id):
            structurally_filtered.append(rec)
        else:
            structure_filtered_count += 1

    shortened = maybe_shorten_source_context(source_dataset_name, target_dataset_name, structurally_filtered) if structurally_filtered else []

    info = {
        'enabled': True,
        'source_dataset_name': source_dataset_name,
        'target_dataset_name': target_dataset_name,
        'before': len(source_dataset),
        'after_label_filter': len(filtered_by_label),
        'after_structure_filter': len(structurally_filtered),
        'after': len(shortened),
        'dropped_label_counts': dropped_label_counts,
        'structure_filtered_count': structure_filtered_count,
        'structure_rule': 'drop source examples with context when target prompt has no context',
        'source_prompt_id': source_prompt_id,
        'target_prompt_id': target_prompt_id,
        'context_shortening': bool(source_dataset_name == 'race' and target_dataset_name == 'social_i_qa'),
        'context_word_limit': DEFAULT_SOCIAL_RACE_CONTEXT_WORDS if source_dataset_name == 'race' and target_dataset_name == 'social_i_qa' else None,
        'label_projection': None,
        'skipped_for_target': len(shortened) == 0,
    }

    if not shortened and not allow_empty:
        raise ValueError(f'No source examples remain after filtering: source={source_dataset_name}, target={target_dataset_name}')
    return shortened, info


def load_single_source_dataset(dataset_name: str):
    rows, prompt_temp_id = SOURCE_BUILDERS[dataset_name]()
    return {'prompt_temp_id': prompt_temp_id, 'data': rows, 'set': 'source'}


def load_target_dataset_without_embeddings(benchmark: str, dataset_name: str, target_pool_size: int = DEFAULT_TARGET_POOL_SIZE):
    benchmark = str(benchmark).lower()
    is_train_split = benchmark in {'unlabeled', 'train'}

    if dataset_name == 'financial_phrasebank':
        split_name = 'train' if is_train_split else 'test'
        rows, prompt_temp_id = _build_financial(split_name)
    elif dataset_name == 'medmcqa':
        split_name = 'train' if is_train_split else 'validation'
        rows, prompt_temp_id = _build_medmcqa(split_name)
    elif dataset_name == 'sciq':
        split_name = 'train' if is_train_split else 'test'
        rows, prompt_temp_id = _build_sciq(split_name, seed=42)
    elif dataset_name == 'ARC-Challenge':
        split_name = 'train' if is_train_split else 'test'
        rows, prompt_temp_id = _build_arc_challenge(split_name)
    elif dataset_name == 'social_i_qa':
        split_name = 'train' if is_train_split else 'validation'
        rows, prompt_temp_id = _build_social_iqa(split_name)
    else:
        raise ValueError(f'Unsupported target dataset without embeddings: {dataset_name}')

    sampled = deterministic_balanced_sample(rows, n=target_pool_size, seed=42)
    labels = sorted({str(r['label']) for r in rows})
    return {'prompt_temp_id': prompt_temp_id, 'data': sampled, 'labels': labels, 'set': benchmark}


def strip_labels_for_selection(records: Sequence[dict]) -> List[dict]:
    return [{k: v for k, v in rec.items() if k != 'label'} for rec in records]


def build_prompt_from_indices(
    source_prompts: Sequence[str],
    selected_indices: Sequence[int],
    target_item: dict,
    target_prompt_id: str,
    target_instruction: str,
    prompter: Prompt,
) -> str:
    target_prompt = prompter.get_input_data_without_def(target_item, target_prompt_id)
    selected_prompt_texts = [source_prompts[int(i)] for i in selected_indices]
    return make_prompt(
        selected_prompt_texts,
        '',
        target_prompt,
        target_instruction,
        len(selected_prompt_texts),
        task_demo='',
        demo=len(selected_prompt_texts) > 0,
    )


def build_target_retrieval_text(
    target_item: dict,
    target_prompt_id: str,
    target_instruction: str,
    prompter: Prompt,
) -> str:
    return 'Definition: ' + target_instruction + '\n' + prompter.get_input_data_without_def(target_item, target_prompt_id)


class SemanticCandidateRetriever:
    def __init__(
        self,
        source_texts: Sequence[str],
        target_texts: Sequence[str],
    ):
        self.source_texts = [str(x) for x in source_texts]
        self.target_texts = [str(x) for x in target_texts]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            token_pattern=r'(?u)\b\w+\b',
        )
        self.source_matrix = self.vectorizer.fit_transform(self.source_texts)
        self.target_matrix = self.vectorizer.transform(self.target_texts)
        self.target_rankings = self._build_target_rankings()

    def _build_target_rankings(self) -> List[np.ndarray]:
        rankings: List[np.ndarray] = []
        similarity_matrix = self.target_matrix @ self.source_matrix.T
        for row_idx in range(similarity_matrix.shape[0]):
            row = similarity_matrix.getrow(row_idx)
            sims = row.toarray().ravel()
            ranking = np.argsort(-sims, kind='stable')
            rankings.append(ranking.astype(np.int64, copy=False))
        return rankings

    def get_ranked_indices(self, target_idx: int) -> np.ndarray:
        if not self.target_rankings:
            return np.empty(0, dtype=np.int64)
        return self.target_rankings[int(target_idx)]


class LabelSpaceReranker:
    def __init__(self, model, tokenizer, device, label_space: Sequence[str], max_input_length: int = DEFAULT_MAX_INPUT_LENGTH):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.label_space = [normalize_prediction_text(x) for x in label_space]
        self.max_input_length = max_input_length
        self.label_token_map = self._build_label_token_map(self.label_space)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.truncation_side = 'left'

    def _candidate_token_ids(self, label: str) -> List[int]:
        raw = str(label).strip()
        variants = [raw, ' ' + raw]
        norm = normalize_prediction_text(raw)
        if norm and norm != raw:
            variants.extend([norm, ' ' + norm])
        if raw.isalpha():
            variants.extend([raw.lower(), ' ' + raw.lower(), raw.upper(), ' ' + raw.upper()])
        if len(raw) == 1 and raw.isalpha():
            variants.extend([raw + '.', ' ' + raw + '.'])
        token_ids: List[int] = []
        seen = set()
        for variant in variants:
            ids = self.tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                token_id = int(ids[0])
                if token_id not in seen:
                    token_ids.append(token_id)
                    seen.add(token_id)
        return token_ids

    def _build_label_token_map(self, label_space: Sequence[str]) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for label in label_space:
            ids = self._candidate_token_ids(label)
            if not ids:
                raise ValueError(f'Could not build rerank token ids for label={label}')
            out[label] = ids
        return out

    @torch.no_grad()
    def score_prompt(self, prompt: str) -> Dict[str, Any]:
        encoded = self.tokenizer(
            [prompt],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_input_length,
        ).to(self.device)
        outputs = self.model(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            use_cache=False,
            return_dict=True,
        )
        logits = outputs.logits
        last_pos = encoded.attention_mask.sum(dim=1) - 1
        answer_logits = logits[0, int(last_pos[0].item()), :]

        label_scores = [answer_logits[self.label_token_map[label]].mean() for label in self.label_space]
        label_scores_t = torch.stack(label_scores, dim=0)
        probs = torch.softmax(label_scores_t, dim=-1)
        sorted_idx = torch.argsort(probs, descending=True)
        ranked_labels = [self.label_space[int(i.item())] for i in sorted_idx]
        ranked_probs = [float(probs[int(i)].item()) for i in sorted_idx]
        max_prob = ranked_probs[0]
        second_prob = ranked_probs[1] if len(ranked_probs) > 1 else 0.0
        entropy = float((-probs * probs.clamp_min(1e-12).log()).sum().item())
        quality = float(max_prob + (max_prob - second_prob) - 0.25 * entropy)
        return {
            'pred_label': ranked_labels[0],
            'ranked_labels': ranked_labels,
            'ranked_probs': ranked_probs,
            'max_prob': max_prob,
            'margin': max_prob - second_prob,
            'entropy': entropy,
            'quality': quality,
        }

    @torch.no_grad()
    def predict(self, prompt: str, topn: int = DEFAULT_EVAL_LABEL_RERANK_TOPN) -> Dict[str, Any]:
        stats = self.score_prompt(prompt)
        topn = max(1, min(int(topn), len(stats['ranked_labels'])))
        return {
            'pred_label': stats['ranked_labels'][0],
            'ranked_labels': stats['ranked_labels'][:topn],
            'ranked_probs': stats['ranked_probs'][:topn],
            'max_prob': stats['max_prob'],
            'margin': stats['margin'],
            'entropy': stats['entropy'],
            'quality': stats['quality'],
        }


def build_source_prompt_pool(
    target_dataset_name: str,
    target_prompt_id: str,
    prompter: Prompt,
    source_dataset_pool: Sequence[str],
    source_pool_size_per_dataset: int = DEFAULT_SOURCE_POOL_SIZE_PER_DATASET,
) -> Tuple[List[str], Dict[str, Any], Dict[str, Dict[str, Any]]]:
    source_prompts: List[str] = []
    source_pool_summary: Dict[str, Any] = {}
    source_filter_info: Dict[str, Dict[str, Any]] = {}

    for source_dataset_name in source_dataset_pool:
        source_data = load_single_source_dataset(source_dataset_name)
        source_id = source_data['prompt_temp_id']
        raw_source_dataset = source_data['data']
        filtered_source_dataset, filter_info = filter_and_canonicalize_source_dataset(
            source_dataset_name=source_dataset_name,
            target_dataset_name=target_dataset_name,
            source_dataset=raw_source_dataset,
            source_prompt_id=source_id,
            target_prompt_id=target_prompt_id,
            allow_empty=True,
        )
        source_filter_info[source_dataset_name] = filter_info

        if not filtered_source_dataset:
            source_pool_summary[source_dataset_name] = {
                'used': False,
                'count': 0,
                'sampled_count': 0,
                'pool_limit': source_pool_size_per_dataset,
            }
            continue

        sampled_source_dataset = deterministic_balanced_sample(
            filtered_source_dataset,
            n=min(source_pool_size_per_dataset, len(filtered_source_dataset)),
            seed=42,
        )

        source_inst = get_instruction(source_dataset_name)
        dataset_prompts: List[str] = []
        for d in sampled_source_dataset:
            source_input_text = prompter.get_input_data_without_def(d, source_id)
            dataset_prompts.append('Definition: ' + source_inst + '\n' + source_input_text + ' ' + str(d['label']))

        source_prompts.extend(dataset_prompts)
        source_pool_summary[source_dataset_name] = {
            'used': True,
            'count': len(filtered_source_dataset),
            'sampled_count': len(sampled_source_dataset),
            'pool_limit': source_pool_size_per_dataset,
        }

    if not source_prompts:
        raise ValueError(f'No compatible source examples found for target={target_dataset_name}')

    source_pool_summary['total_examples'] = len(source_prompts)
    source_pool_summary['source_dataset_pool'] = list(source_dataset_pool)
    source_pool_summary['budget_rule'] = 'fixed per-source cap after structure filtering'
    return source_prompts, source_pool_summary, source_filter_info


class LayerwiseLogitLensScorer:
    def __init__(
        self,
        model,
        tokenizer,
        device,
        label_space: Sequence[str],
        max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
        layer_count: int = DEFAULT_LOGIT_LENS_LAYER_COUNT,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.label_space = [normalize_prediction_text(x) for x in label_space]
        self.max_input_length = max_input_length
        self.layer_count = max(1, int(layer_count))
        self.label_token_map = self._build_label_token_map(self.label_space)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.truncation_side = 'left'
        self.selected_layer_indices = self._infer_selected_layer_indices()

    def _candidate_token_ids(self, label: str) -> List[int]:
        raw = str(label).strip()
        variants = [raw, ' ' + raw]
        norm = normalize_prediction_text(raw)
        if norm and norm != raw:
            variants.extend([norm, ' ' + norm])
        if raw.isalpha():
            variants.extend([raw.lower(), ' ' + raw.lower(), raw.upper(), ' ' + raw.upper()])
        if len(raw) == 1 and raw.isalpha():
            variants.extend([raw + '.', ' ' + raw + '.'])
        token_ids: List[int] = []
        seen = set()
        for variant in variants:
            ids = self.tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                token_id = int(ids[0])
                if token_id not in seen:
                    token_ids.append(token_id)
                    seen.add(token_id)
        return token_ids

    def _build_label_token_map(self, label_space: Sequence[str]) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for label in label_space:
            ids = self._candidate_token_ids(label)
            if not ids:
                raise ValueError(f'Could not build lens token ids for label={label}')
            out[label] = ids
        return out

    def _infer_selected_layer_indices(self) -> List[int]:
        num_hidden_layers = getattr(self.model.config, 'num_hidden_layers', None)
        if num_hidden_layers is None:
            return list(range(1, 1 + self.layer_count))
        hidden_state_count = num_hidden_layers + 1
        start = max(1, hidden_state_count - self.layer_count)
        return list(range(start, hidden_state_count + 1))[: self.layer_count]

    def _apply_final_norm(self, hidden_state: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'norm') and self.model.model.norm is not None:
            return self.model.model.norm(hidden_state)
        if hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'ln_f') and self.model.transformer.ln_f is not None:
            return self.model.transformer.ln_f(hidden_state)
        return hidden_state

    @torch.no_grad()
    def score_prompts(self, prompts: List[str]) -> List[Dict[str, Any]]:
        if not prompts:
            return []
        encoded = self.tokenizer(
            prompts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_input_length,
        ).to(self.device)
        outputs = self.model(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError('Layer-wise logit lens requires output_hidden_states=True.')
        last_pos = encoded.attention_mask.sum(dim=1) - 1
        results: List[Dict[str, Any]] = []
        layer_ids = [idx for idx in self.selected_layer_indices if 0 <= idx < len(hidden_states)]
        if not layer_ids:
            layer_ids = [len(hidden_states) - 1]
        weights = torch.linspace(1.0, float(len(layer_ids)), steps=len(layer_ids), device=self.device)
        weights = weights / weights.sum().clamp_min(1e-12)

        for batch_i in range(encoded.input_ids.shape[0]):
            layer_stats = []
            per_layer_pred_labels: List[str] = []
            for li, layer_idx in enumerate(layer_ids):
                hidden = hidden_states[layer_idx][batch_i, int(last_pos[batch_i].item()), :]
                hidden = self._apply_final_norm(hidden)
                logits = self.model.lm_head(hidden)
                label_logits = torch.stack([logits[self.label_token_map[label]].mean() for label in self.label_space], dim=0)
                probs = torch.softmax(label_logits, dim=-1)
                top_probs, top_indices = torch.topk(probs, k=min(2, probs.shape[0]), dim=-1)
                max_prob = float(top_probs[0].item())
                second_prob = float(top_probs[1].item()) if top_probs.shape[0] > 1 else 0.0
                entropy = float((-probs * probs.clamp_min(1e-12).log()).sum().item())
                pred_label = self.label_space[int(top_indices[0].item())]
                layer_stats.append(
                    {
                        'layer_index': int(layer_idx),
                        'pred_label': pred_label,
                        'max_prob': max_prob,
                        'margin': max_prob - second_prob,
                        'entropy': entropy,
                        'weight': float(weights[li].item()),
                    }
                )
                per_layer_pred_labels.append(pred_label)

            weighted_max_prob = float(sum(stat['weight'] * stat['max_prob'] for stat in layer_stats))
            weighted_margin = float(sum(stat['weight'] * stat['margin'] for stat in layer_stats))
            weighted_entropy = float(sum(stat['weight'] * stat['entropy'] for stat in layer_stats))
            last_layer_pred = layer_stats[-1]['pred_label']
            consensus = float(sum(1.0 for p in per_layer_pred_labels if p == last_layer_pred) / max(len(per_layer_pred_labels), 1))
            quality = float(
                weighted_max_prob
                + weighted_margin
                - 0.25 * weighted_entropy
                + DEFAULT_LOGIT_LENS_CONSENSUS_WEIGHT * consensus
            )
            results.append(
                {
                    'pred_label': last_layer_pred,
                    'max_prob': weighted_max_prob,
                    'margin': weighted_margin,
                    'entropy': weighted_entropy,
                    'consensus': consensus,
                    'quality': quality,
                    'layer_stats': layer_stats,
                }
            )
        return results


@dataclass
class RolloutTransition:
    state: torch.Tensor
    candidate_features: torch.Tensor
    action: int
    old_log_prob: float
    reward: float
    return_: float = 0.0


@dataclass
class SampledPath:
    selected_indices: List[int]
    transitions: List[RolloutTransition]
    episode_reward: float


class RewardModelScorer:
    def __init__(
        self,
        model,
        tokenizer,
        device,
        source_instruction: str,
        target_instruction: str,
        source_prompts: List[str],
        target_dataset: List[dict],
        target_prompt_id: str,
        label_space: List[str],
        max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
        scoring_batch_size: int = DEFAULT_SCORING_BATCH_SIZE,
        use_logit_lens_for_k_gt_1: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.source_instruction = source_instruction
        self.target_instruction = target_instruction
        self.source_prompts = source_prompts
        self.target_dataset = target_dataset
        self.target_prompt_id = target_prompt_id
        self.max_input_length = max_input_length
        self.scoring_batch_size = max(1, int(scoring_batch_size))
        self.prompter = Prompt()
        self.label_space = [normalize_prediction_text(x) for x in label_space]
        self.label_token_map = self._build_label_token_map(self.label_space)
        self.score_cache: Dict[Tuple[int, Tuple[int, ...]], Dict[str, float]] = {}
        self.extension_cache: Dict[Tuple[int, Tuple[int, ...], int], Dict[str, float]] = {}
        self.zero_shot_cache: Dict[int, Dict[str, float]] = {}
        self.use_logit_lens_for_k_gt_1 = bool(use_logit_lens_for_k_gt_1)
        self.logit_lens_scorer = LayerwiseLogitLensScorer(
            model=model,
            tokenizer=tokenizer,
            device=device,
            label_space=self.label_space,
            max_input_length=max_input_length,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.truncation_side = 'left'

    def _candidate_token_ids(self, label: str) -> List[int]:
        raw = str(label).strip()
        variants = [raw, ' ' + raw]
        norm = normalize_prediction_text(raw)
        if norm and norm != raw:
            variants.extend([norm, ' ' + norm])
        if raw.isalpha():
            variants.extend([raw.lower(), ' ' + raw.lower(), raw.upper(), ' ' + raw.upper()])
        if len(raw) == 1 and raw.isalpha():
            variants.extend([raw + '.', ' ' + raw + '.'])
        token_ids: List[int] = []
        seen = set()
        for variant in variants:
            ids = self.tokenizer.encode(variant, add_special_tokens=False)
            if ids:
                token_id = int(ids[0])
                if token_id not in seen:
                    token_ids.append(token_id)
                    seen.add(token_id)
        return token_ids

    def _build_label_token_map(self, label_space: Sequence[str]) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for raw_label in label_space:
            norm_label = normalize_prediction_text(raw_label)
            if not norm_label:
                continue
            token_ids = self._candidate_token_ids(raw_label)
            if not token_ids:
                raise ValueError(f'Could not build token ids for label: {raw_label}')
            out[norm_label] = token_ids
        return out

    def _build_prompt(self, target_idx: int, selected_indices: Sequence[int]) -> str:
        target_item = self.target_dataset[target_idx]
        target_prompt = self.prompter.get_input_data_without_def(target_item, self.target_prompt_id)
        selected_prompts = [self.source_prompts[int(i)] for i in selected_indices]
        return make_prompt(
            selected_prompts,
            self.source_instruction,
            target_prompt,
            self.target_instruction,
            len(selected_prompts),
            task_demo='',
            demo=len(selected_prompts) > 0,
        )

    @torch.no_grad()
    def _score_prompts_final_layer(self, prompts: List[str]) -> List[Dict[str, float]]:
        if not prompts:
            return []
        encoded = self.tokenizer(
            prompts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_input_length,
        ).to(self.device)
        outputs = self.model(
            input_ids=encoded.input_ids,
            attention_mask=encoded.attention_mask,
            use_cache=False,
            return_dict=True,
        )
        logits = outputs.logits
        last_pos = encoded.attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(logits.shape[0], device=logits.device)
        answer_logits = logits[batch_idx, last_pos, :]

        label_logits = [answer_logits[:, self.label_token_map[label]].mean(dim=1) for label in self.label_space]
        label_logits = torch.stack(label_logits, dim=1)
        probs = torch.softmax(label_logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, k=min(2, probs.shape[1]), dim=-1)

        results = []
        for i in range(probs.shape[0]):
            max_prob = float(top_probs[i, 0].item())
            second_prob = float(top_probs[i, 1].item()) if top_probs.shape[1] > 1 else 0.0
            entropy = float((-probs[i] * probs[i].clamp_min(1e-12).log()).sum().item())
            pred_label = self.label_space[int(top_indices[i, 0].item())]
            quality = float(max_prob + (max_prob - second_prob) - 0.25 * entropy)
            results.append(
                {
                    'pred_label': pred_label,
                    'max_prob': max_prob,
                    'margin': max_prob - second_prob,
                    'entropy': entropy,
                    'consensus': 1.0,
                    'quality': quality,
                }
            )
        return results

    @torch.no_grad()
    def _score_prompts(self, prompts: List[str]) -> List[Dict[str, float]]:
        if self.use_logit_lens_for_k_gt_1:
            return self.logit_lens_scorer.score_prompts(prompts)
        return self._score_prompts_final_layer(prompts)

    @torch.no_grad()
    def score_selection(self, target_idx: int, selected_indices: Sequence[int]) -> Dict[str, float]:
        key = (int(target_idx), tuple(int(i) for i in selected_indices))
        if key in self.score_cache:
            return self.score_cache[key]
        stats = self._score_prompts([self._build_prompt(target_idx, selected_indices)])[0]
        self.score_cache[key] = stats
        return stats

    def zero_shot_stats(self, target_idx: int) -> Dict[str, float]:
        if int(target_idx) not in self.zero_shot_cache:
            self.zero_shot_cache[int(target_idx)] = self.score_selection(target_idx, [])
        return self.zero_shot_cache[int(target_idx)]

    @torch.no_grad()
    def score_candidate_extensions(
        self,
        target_idx: int,
        selected_indices: Sequence[int],
        candidate_indices: Sequence[int],
    ) -> Dict[int, Dict[str, float]]:
        selected_key = tuple(int(i) for i in selected_indices)
        results: Dict[int, Dict[str, float]] = {}
        missing: List[int] = []
        prompts: List[str] = []
        for cand in candidate_indices:
            cache_key = (int(target_idx), selected_key, int(cand))
            if cache_key in self.extension_cache:
                results[int(cand)] = self.extension_cache[cache_key]
            else:
                missing.append(int(cand))
                prompts.append(self._build_prompt(target_idx, list(selected_indices) + [int(cand)]))
        if missing:
            batch_outputs: List[Dict[str, float]] = []
            for start in range(0, len(prompts), self.scoring_batch_size):
                batch_outputs.extend(self._score_prompts(prompts[start:start + self.scoring_batch_size]))
            for cand, stats in zip(missing, batch_outputs):
                self.extension_cache[(int(target_idx), selected_key, int(cand))] = stats
                results[int(cand)] = stats
        return results


class RetrievalEnvironment:
    def __init__(
        self,
        source_prompts: List[str],
        target_dataset: List[dict],
        scorer: RewardModelScorer,
        k: int = 4,
        max_candidates: int = DEFAULT_MAX_CANDIDATES,
        deterministic_candidate_pool: bool = True,
        use_logit_lens_for_k_gt_1: bool = False,
        semantic_candidate_retriever: Optional[SemanticCandidateRetriever] = None,
        target_dataset_name: Optional[str] = None,
        eval_reranker: Optional[LabelSpaceReranker] = None,
        target_prompt_id: Optional[str] = None,
        target_instruction: str = '',
        prompter: Optional[Prompt] = None,
    ):
        self.source_prompts = source_prompts
        self.target_dataset = target_dataset
        self.scorer = scorer
        self.k = k
        self.max_candidates = max_candidates
        self.deterministic_candidate_pool = bool(deterministic_candidate_pool)
        self.device = next(self.scorer.model.parameters()).device
        self.current_target_idx = 0
        self.selected_indices: List[int] = []
        self.use_logit_lens_for_k_gt_1 = bool(use_logit_lens_for_k_gt_1)
        self.semantic_candidate_retriever = semantic_candidate_retriever
        self.target_dataset_name = target_dataset_name
        self.eval_reranker = eval_reranker
        self.target_prompt_id = target_prompt_id
        self.target_instruction = target_instruction
        self.prompter = prompter if prompter is not None else Prompt()
        self.state_dim = 8
        self.candidate_feature_dim = len(self.scorer.label_space) + 12
        self.episode_reward = 0.0
        self.set_value_cache: Dict[Tuple[int, Tuple[int, ...]], float] = {}

    def reset(self, target_idx: Optional[int] = None):
        if target_idx is None:
            target_idx = random.randint(0, len(self.target_dataset) - 1)
        self.current_target_idx = int(target_idx)
        self.selected_indices = []
        self.episode_reward = 0.0
        return self.get_state()

    def _state_stats(self, target_idx: int, selected_indices: List[int]) -> Dict[str, float]:
        stats = self.scorer.score_selection(target_idx, selected_indices)
        base = self.scorer.zero_shot_stats(target_idx)
        return {
            'max_prob': float(stats['max_prob']),
            'margin': float(stats['margin']),
            'entropy': float(stats['entropy']),
            'consensus': float(stats.get('consensus', 1.0)),
            'delta_max_prob': float(stats['max_prob'] - base['max_prob']),
            'delta_margin': float(stats['margin'] - base['margin']),
            'delta_consensus': float(stats.get('consensus', 1.0) - base.get('consensus', 1.0)),
        }

    def build_state(self, target_idx: int, selected_indices: List[int]) -> torch.Tensor:
        stats = self._state_stats(target_idx, selected_indices)
        return torch.tensor(
            [
                float(len(selected_indices) / max(self.k, 1)),
                float(max(self.k - len(selected_indices), 0) / max(self.k, 1)),
                float(stats['max_prob']),
                float(stats['margin']),
                float(stats['entropy']),
                float(stats['consensus']),
                float(stats['delta_max_prob']),
                float(stats['delta_margin']),
            ],
            dtype=torch.float32,
            device=self.device,
        )

    def get_state(self):
        return self.build_state(self.current_target_idx, self.selected_indices)

    def _get_ranked_candidate_list(self, target_idx: int, selected_indices: List[int]) -> List[int]:
        if self.semantic_candidate_retriever is not None:
            ranked_indices = self.semantic_candidate_retriever.get_ranked_indices(int(target_idx)).tolist()
        else:
            ranked_indices = list(range(len(self.source_prompts)))
            if self.max_candidates and self.max_candidates > 0 and len(ranked_indices) > self.max_candidates:
                if self.deterministic_candidate_pool:
                    state_key = '|'.join(str(x) for x in [int(target_idx)] + [int(v) for v in selected_indices])
                    hashed_ranked = []
                    for cand in ranked_indices:
                        digest = hashlib.md5(f'{state_key}|{int(cand)}'.encode('utf-8')).hexdigest()
                        hashed_ranked.append((digest, cand))
                    hashed_ranked.sort(key=lambda x: x[0])
                    ranked_indices = [cand for _, cand in hashed_ranked]
                else:
                    ranked_indices = random.sample(ranked_indices, len(ranked_indices))

        if selected_indices:
            chosen = set(int(x) for x in selected_indices)
            ranked_indices = [i for i in ranked_indices if int(i) not in chosen]

        if self.max_candidates and self.max_candidates > 0:
            ranked_indices = ranked_indices[: self.max_candidates]
        return [int(x) for x in ranked_indices]

    def get_candidate_indices(self, target_idx: int, selected_indices: List[int]) -> torch.Tensor:
        ranked_indices = self._get_ranked_candidate_list(target_idx, selected_indices)
        if not ranked_indices:
            return torch.empty(0, dtype=torch.long, device=self.device)
        return torch.tensor(ranked_indices, dtype=torch.long, device=self.device)

    def _count_selected_pred_labels(self, target_idx: int, selected_indices: List[int]) -> Dict[str, int]:
        counts = {label: 0 for label in self.scorer.label_space}
        prefix: List[int] = []
        for idx in selected_indices:
            ext_stats = self.scorer.score_selection(target_idx, prefix + [int(idx)])
            counts[ext_stats['pred_label']] = counts.get(ext_stats['pred_label'], 0) + 1
            prefix.append(int(idx))
        return counts

    def _build_candidate_feature_tensor(self, target_idx: int, selected_indices: List[int], candidate_indices: Sequence[int]) -> torch.Tensor:
        candidate_stats = self.scorer.score_candidate_extensions(target_idx, selected_indices, candidate_indices)
        current_stats = self.scorer.score_selection(target_idx, selected_indices)
        selected_label_counts = self._count_selected_pred_labels(target_idx, selected_indices)
        rows = []
        for cand in candidate_indices:
            stats = candidate_stats[int(cand)]
            pred_idx = self.scorer.label_space.index(stats['pred_label'])
            one_hot = [0.0] * len(self.scorer.label_space)
            one_hot[pred_idx] = 1.0
            same_label_count = float(selected_label_counts.get(stats['pred_label'], 0))
            label_hist = [v for v in selected_label_counts.values() if v > 0] if selected_indices else []
            hist_std = float(np.std(label_hist)) if label_hist else 0.0
            rows.append(
                one_hot
                + [
                    float(stats['max_prob']),
                    float(stats['margin']),
                    float(stats['entropy']),
                    float(stats.get('consensus', 1.0)),
                    float(stats['max_prob'] - current_stats['max_prob']),
                    float(stats['margin'] - current_stats['margin']),
                    float(stats['entropy'] - current_stats['entropy']),
                    float(stats.get('consensus', 1.0) - current_stats.get('consensus', 1.0)),
                    1.0 if stats['pred_label'] == current_stats['pred_label'] else 0.0,
                    float((len(selected_indices) + 1) / max(self.k, 1)),
                    float(same_label_count / max(len(selected_indices), 1)),
                    float(hist_std / max(len(selected_indices), 1)),
                ]
            )
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def get_candidate_features(self) -> Tuple[torch.Tensor, torch.Tensor]:
        cand_idx = self.get_candidate_indices(self.current_target_idx, self.selected_indices)
        if cand_idx.numel() == 0:
            return torch.empty(1, 0, self.candidate_feature_dim, device=self.device), cand_idx
        cand_feat = self._build_candidate_feature_tensor(
            self.current_target_idx,
            self.selected_indices,
            [int(x) for x in cand_idx.tolist()],
        )
        return cand_feat.unsqueeze(0), cand_idx

    def _build_completed_set_candidates(self, target_idx: int, selected_indices: Sequence[int]) -> Tuple[List[List[int]], List[float]]:
        selected = [int(i) for i in selected_indices]
        current_quality = float(self.scorer.score_selection(target_idx, selected)['quality'])

        if len(selected) >= self.k or not self.use_logit_lens_for_k_gt_1:
            return [list(selected)], [current_quality]

        beam: List[Tuple[List[int], float]] = [(list(selected), current_quality)]
        remaining_steps = max(self.k - len(selected), 0)

        for _ in range(remaining_steps):
            expanded: List[Tuple[List[int], float]] = []
            for partial_indices, partial_quality in beam:
                branch_candidates = self._get_ranked_candidate_list(target_idx, partial_indices)[: max(1, DEFAULT_SET_REWARD_BRANCH_FACTOR)]
                if not branch_candidates:
                    expanded.append((list(partial_indices), float(partial_quality)))
                    continue

                ext_stats = self.scorer.score_candidate_extensions(
                    target_idx=target_idx,
                    selected_indices=partial_indices,
                    candidate_indices=branch_candidates,
                )
                for cand in branch_candidates:
                    new_partial = list(partial_indices) + [int(cand)]
                    score = float(ext_stats[int(cand)]['quality'])
                    expanded.append((new_partial, score))

            if not expanded:
                break

            best_by_key: Dict[Tuple[int, ...], float] = {}
            for partial_indices, score in expanded:
                partial_key = tuple(int(x) for x in partial_indices)
                if partial_key not in best_by_key or float(score) > best_by_key[partial_key]:
                    best_by_key[partial_key] = float(score)

            ranked_beam = sorted(best_by_key.items(), key=lambda x: x[1], reverse=True)
            beam = [(list(partial_key), float(score)) for partial_key, score in ranked_beam[: max(1, DEFAULT_SET_REWARD_BEAM_SIZE)]]

        candidate_sets: List[List[int]] = []
        reward_scores: List[float] = []
        for partial_indices, score in beam:
            candidate_sets.append(list(partial_indices))
            reward_scores.append(float(score))
        return candidate_sets, reward_scores

    def _eval_rerank_completed_sets(
        self,
        target_idx: int,
        candidate_sets: Sequence[Sequence[int]],
        reward_scores: Sequence[float],
    ) -> Tuple[List[int], float]:
        if not candidate_sets:
            return [], float('-inf')

        ranked_items = sorted(
            [(list(candidate_sets[i]), float(reward_scores[i])) for i in range(len(candidate_sets))],
            key=lambda x: x[1],
            reverse=True,
        )
        top_items = ranked_items[: max(1, min(DEFAULT_EVAL_COMPLETED_SET_RERANK_CANDIDATES, len(ranked_items)))]

        if self.eval_reranker is None or self.target_prompt_id is None:
            return list(top_items[0][0]), float(top_items[0][1])

        best_set = list(top_items[0][0])
        best_score = float('-inf')
        for selected_indices, reward_score in top_items:
            prompt = build_prompt_from_indices(
                self.source_prompts,
                selected_indices,
                self.target_dataset[int(target_idx)],
                self.target_prompt_id,
                self.target_instruction,
                self.prompter,
            )
            eval_quality = float(self.eval_reranker.score_prompt(prompt)['quality'])
            final_score = eval_quality
            if final_score > best_score:
                best_score = final_score
                best_set = list(selected_indices)
        return best_set, float(best_score)

    def _estimate_set_value(self, target_idx: int, selected_indices: Sequence[int]) -> float:
        key = (int(target_idx), tuple(int(i) for i in selected_indices))
        if key in self.set_value_cache:
            return float(self.set_value_cache[key])

        selected = [int(i) for i in selected_indices]
        current_quality = float(self.scorer.score_selection(target_idx, selected)['quality'])

        if len(selected) >= self.k or not self.use_logit_lens_for_k_gt_1:
            value = current_quality
            self.set_value_cache[key] = float(value)
            return float(value)

        candidate_sets, reward_scores = self._build_completed_set_candidates(target_idx, selected)
        if not candidate_sets:
            value = current_quality
        else:
            _, value = self._eval_rerank_completed_sets(target_idx, candidate_sets, reward_scores)

        self.set_value_cache[key] = float(value)
        return float(value)

    def _set_level_reward(self, prev_selected: Sequence[int], new_selected: Sequence[int]) -> float:
        prev_value = self._estimate_set_value(self.current_target_idx, prev_selected)
        new_value = self._estimate_set_value(self.current_target_idx, new_selected)
        return float(new_value - prev_value)

    def step(
        self,
        action_source_idx: int,
        apply_terminal_reward: bool = True,
        terminal_reward_fn: Optional[Callable] = None,
    ):
        action_source_idx = int(action_source_idx)
        if action_source_idx in self.selected_indices:
            reward = -0.1
            done = len(self.selected_indices) >= self.k
            next_state = None if done else self.get_state()
            self.episode_reward += reward
            return next_state, reward, done

        prev_selected = list(self.selected_indices)
        self.selected_indices.append(action_source_idx)

        reward = self._set_level_reward(prev_selected, self.selected_indices) if self.k > 1 and self.use_logit_lens_for_k_gt_1 else 0.0
        done = len(self.selected_indices) >= self.k
        if done:
            if apply_terminal_reward and terminal_reward_fn is not None:
                reward += float(terminal_reward_fn(self.current_target_idx, self.selected_indices))
            next_state = None
        else:
            next_state = self.get_state()

        self.episode_reward += float(reward)
        return next_state, float(reward), done


class ImprovedRLAgent(nn.Module):
    def __init__(self, state_dim: int, candidate_dim: int, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.state_proj = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.candidate_proj = nn.Sequential(
            nn.Linear(candidate_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor, candidate_features: torch.Tensor, return_value: bool = False):
        state_h = self.state_proj(state)
        cand_h = self.candidate_proj(candidate_features)
        logits = torch.einsum('bd,bnd->bn', state_h, cand_h)
        probs = F.softmax(logits, dim=-1)
        if return_value:
            return probs, self.value_head(state_h)
        return probs


class SimplePPO:
    def __init__(self, agent: ImprovedRLAgent, learning_rate: float = 3e-4, gamma: float = 0.99, epsilon: float = 0.2):
        self.agent = agent
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.value_coef = 0.5
        self.entropy_coef = 0.01
        self.max_grad_norm = 1.0

    def discounted_returns(self, rewards: List[float]) -> List[float]:
        returns: List[float] = []
        running = 0.0
        for reward in reversed(rewards):
            running = reward + self.gamma * running
            returns.append(running)
        returns.reverse()
        return returns

    def update(self, rollout: List[RolloutTransition], update_epochs: int = 4, mini_batch_size: int = 64):
        if not rollout:
            return None
        device = rollout[0].state.device
        losses = []
        for _ in range(update_epochs):
            indices = np.random.permutation(len(rollout))
            for start in range(0, len(indices), mini_batch_size):
                mb_idx = indices[start:start + mini_batch_size]
                new_log_probs, old_log_probs, entropies, values, returns = [], [], [], [], []
                for idx in mb_idx:
                    tr = rollout[int(idx)]
                    probs, value = self.agent(
                        tr.state.unsqueeze(0),
                        tr.candidate_features.unsqueeze(0),
                        return_value=True,
                    )
                    probs = probs.squeeze(0)
                    dist = torch.distributions.Categorical(probs=probs)
                    action_t = torch.tensor(tr.action, dtype=torch.long, device=device)
                    new_log_probs.append(dist.log_prob(action_t))
                    old_log_probs.append(torch.tensor(tr.old_log_prob, dtype=torch.float32, device=device))
                    entropies.append(dist.entropy())
                    values.append(value.squeeze(0).squeeze(-1))
                    returns.append(torch.tensor(tr.return_, dtype=torch.float32, device=device))
                new_log_probs = torch.stack(new_log_probs)
                old_log_probs = torch.stack(old_log_probs)
                entropies = torch.stack(entropies)
                values = torch.stack(values)
                returns = torch.stack(returns)
                advantages = returns - values.detach()
                advantages = (advantages - advantages.mean()) / advantages.std().clamp_min(1e-6)
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = F.mse_loss(values, returns) * self.value_coef
                entropy_loss = -entropies.mean() * self.entropy_coef
                loss = actor_loss + critic_loss + entropy_loss
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm)
                self.optimizer.step()
                losses.append(float(loss.item()))
        return {'total_loss': float(np.mean(losses))} if losses else None


class RLTrainingMonitor:
    def __init__(self, log_dir: Optional[str] = None, enabled: bool = False):
        self.enabled = bool(enabled)
        self.log_dir = log_dir
        self.episode_rewards: List[float] = []
        self.losses: List[dict] = []
        if self.enabled and self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)

    def record_episode(self, reward: float, loss_info):
        if not self.enabled:
            return
        self.episode_rewards.append(float(reward))
        if loss_info is not None:
            self.losses.append(loss_info)

    def save_metrics(self):
        if not self.enabled or self.log_dir is None:
            return
        pd.DataFrame({'episode': np.arange(len(self.episode_rewards)), 'reward': self.episode_rewards}).to_csv(
            os.path.join(self.log_dir, 'training_metrics.csv'),
            index=False,
        )
        if self.losses:
            pd.DataFrame(self.losses).to_csv(
                os.path.join(self.log_dir, 'ppo_losses.csv'),
                index=False,
            )


def compute_eval_terminal_reward(
    target_idx: int,
    selected_indices: Sequence[int],
    target_dataset: Sequence[dict],
    target_prompt_id: str,
    target_instruction: str,
    source_prompts: Sequence[str],
    prompter: Prompt,
    eval_reranker: LabelSpaceReranker,
) -> float:
    target_item = target_dataset[int(target_idx)]
    if 'label' not in target_item:
        raise ValueError('Eval terminal reward requires gold labels in the training target dataset.')
    prompt = build_prompt_from_indices(
        source_prompts,
        selected_indices,
        target_item,
        target_prompt_id,
        target_instruction,
        prompter,
    )
    pred_payload = eval_reranker.predict(prompt, topn=1)
    return float(
        DEFAULT_ACCURACY_REWARD_CORRECT
        if prediction_matches_gold(pred_payload['pred_label'], target_item['label'])
        else DEFAULT_ACCURACY_REWARD_INCORRECT
    )


def sample_rollout_path(
    agent: ImprovedRLAgent,
    env: RetrievalEnvironment,
    target_idx: int,
    stochastic: bool = True,
    terminal_reward_fn: Optional[Callable] = None,
    apply_terminal_reward: bool = True,
) -> SampledPath:
    state = env.reset(target_idx=target_idx)
    done = False
    episode_transitions: List[RolloutTransition] = []
    while not done:
        cand_feat, cand_idx = env.get_candidate_features()
        if cand_idx.numel() == 0:
            break
        probs = agent(state.unsqueeze(0), cand_feat).squeeze(0)
        dist = torch.distributions.Categorical(probs=probs)
        action_in_cand = int(dist.sample().item()) if stochastic else int(torch.argmax(probs).item())
        old_log_prob = float(dist.log_prob(torch.tensor(action_in_cand, device=state.device)).item())
        action_source = int(cand_idx[action_in_cand].item())
        next_state, reward, done = env.step(
            action_source,
            apply_terminal_reward=apply_terminal_reward,
            terminal_reward_fn=terminal_reward_fn,
        )
        episode_transitions.append(
            RolloutTransition(
                state=state.detach(),
                candidate_features=cand_feat.squeeze(0).detach(),
                action=action_in_cand,
                old_log_prob=old_log_prob,
                reward=float(reward),
            )
        )
        state = next_state if next_state is not None else state
    episode_reward = float(sum(tr.reward for tr in episode_transitions))
    return SampledPath(
        selected_indices=list(env.selected_indices),
        transitions=episode_transitions,
        episode_reward=episode_reward,
    )


def train_improved_rl_agent(
    agent,
    env,
    monitor,
    terminal_reward_fn,
    num_episodes=200,
    batch_size=64,
    learning_rate=3e-4,
    update_epochs=4,
    update_every_episodes=8,
    verbose=True,
):
    ppo = SimplePPO(agent, learning_rate=learning_rate)
    rollout_buffer: List[RolloutTransition] = []
    agent.train()
    iterator = tqdm(range(num_episodes), desc='RL training', disable=not verbose)

    for ep in iterator:
        target_idx = random.randint(0, len(env.target_dataset) - 1)
        chosen_path = sample_rollout_path(
            agent,
            env,
            target_idx,
            stochastic=True,
            terminal_reward_fn=terminal_reward_fn,
            apply_terminal_reward=True,
        )
        episode_transitions = chosen_path.transitions
        episode_reward = float(chosen_path.episode_reward)

        returns = ppo.discounted_returns([tr.reward for tr in episode_transitions])
        for transition, ret in zip(episode_transitions, returns):
            transition.return_ = float(ret)
            rollout_buffer.append(transition)

        loss_info = None
        if len(rollout_buffer) >= batch_size or (rollout_buffer and (ep + 1) % update_every_episodes == 0):
            loss_info = ppo.update(
                rollout_buffer,
                update_epochs=update_epochs,
                mini_batch_size=min(batch_size, len(rollout_buffer)),
            )
            rollout_buffer = []

        monitor.record_episode(episode_reward, loss_info)

    if rollout_buffer:
        loss_info = ppo.update(
            rollout_buffer,
            update_epochs=update_epochs,
            mini_batch_size=min(batch_size, len(rollout_buffer)),
        )
        if loss_info is not None and monitor.enabled:
            monitor.losses.append(loss_info)

    monitor.save_metrics()
    return agent


def build_rl_log_dir(target_dataset_name: str, eval_model_name: str, reward_model_name: str, k: int) -> str:
    base = get_summary_dir('rl_accuracy_reward_final_answer_logs')
    eval_tag = sanitize_model_name(eval_model_name)
    reward_tag = sanitize_model_name(reward_model_name)
    out = os.path.join(
        base,
        f'dataset_name={target_dataset_name}',
        f'eval_model={eval_tag}',
        f'reward_model={reward_tag}',
        'source_pool=all_compatible_tasks',
        f'k={k}',
    )
    os.makedirs(out, exist_ok=True)
    return out


@torch.no_grad()
def generate_completed_sets_with_agent(
    agent: ImprovedRLAgent,
    env: RetrievalEnvironment,
    target_idx: int,
    k: int,
) -> Tuple[List[List[int]], List[float]]:
    beam: List[Tuple[List[int], float]] = [([], 0.0)]
    for _ in range(k):
        expanded: List[Tuple[List[int], float]] = []
        for selected, path_score in beam:
            cand_idx = env.get_candidate_indices(target_idx, selected)
            if cand_idx.numel() == 0:
                expanded.append((list(selected), float(path_score)))
                continue
            cand_feat = env._build_candidate_feature_tensor(
                target_idx,
                selected,
                [int(x) for x in cand_idx.tolist()],
            ).unsqueeze(0)
            state = env.build_state(target_idx, selected).unsqueeze(0)
            probs = agent(state, cand_feat).squeeze(0)
            topk = min(DEFAULT_AGENT_COMPLETED_SET_BRANCH_FACTOR, int(probs.shape[0]))
            top_probs, top_pos = torch.topk(probs, k=topk, dim=-1)

            for local_prob, local_pos in zip(top_probs.tolist(), top_pos.tolist()):
                source_idx = int(cand_idx[int(local_pos)].item())
                new_selected = list(selected) + [source_idx]
                reward_score = float(env.scorer.score_selection(target_idx, new_selected)['quality'])
                combined_score = float(path_score + np.log(max(float(local_prob), 1e-12)) + DEFAULT_AGENT_COMPLETED_SET_REWARD_WEIGHT * reward_score)
                expanded.append((new_selected, combined_score))

        if not expanded:
            break

        best_by_key: Dict[Tuple[int, ...], float] = {}
        for selected, score in expanded:
            key = tuple(int(x) for x in selected)
            if key not in best_by_key or float(score) > best_by_key[key]:
                best_by_key[key] = float(score)

        ranked = sorted(best_by_key.items(), key=lambda x: x[1], reverse=True)
        beam = [(list(key), float(score)) for key, score in ranked[: max(1, DEFAULT_AGENT_COMPLETED_SET_BEAM_SIZE)]]

    candidate_sets: List[List[int]] = []
    reward_scores: List[float] = []
    for selected, _ in beam:
        candidate_sets.append(list(selected))
        reward_scores.append(float(env.scorer.score_selection(target_idx, selected)['quality']))
    return candidate_sets, reward_scores


@torch.no_grad()
def select_exemplars_with_agent(agent: ImprovedRLAgent, env: RetrievalEnvironment, target_idx: int, k: int) -> List[int]:
    if k <= 1:
        selected: List[int] = []
        for _ in range(k):
            cand_idx = env.get_candidate_indices(target_idx, selected)
            if cand_idx.numel() == 0:
                break
            cand_feat = env._build_candidate_feature_tensor(
                target_idx,
                selected,
                [int(x) for x in cand_idx.tolist()],
            ).unsqueeze(0)
            state = env.build_state(target_idx, selected).unsqueeze(0)
            probs = agent(state, cand_feat).squeeze(0)
            action_idx = int(torch.argmax(probs).item())
            selected.append(int(cand_idx[action_idx].item()))
        return selected

    candidate_sets, reward_scores = generate_completed_sets_with_agent(agent, env, target_idx, k)
    best_set, _ = env._eval_rerank_completed_sets(target_idx, candidate_sets, reward_scores)
    return best_set


def maybe_save_task_outputs(
    output_mode: str,
    target_dataset_name: str,
    eval_model_name: str,
    reward_model_name: str,
    k: int,
    preds: List[str],
    trues: List[str],
    ids: List[str],
    selected_exemplars: List[List[int]],
    cfg: Dict[str, Any],
):
    if output_mode == 'none':
        return None, None

    result_csv = get_summary_file_path(
        exp_name='rl_accuracy_reward_final_answer',
        dataset_name=target_dataset_name,
        model_name=eval_model_name,
        filename=f'source_pool=all_compatible_tasks-k={k}.csv',
    )
    pd.DataFrame(
        {
            'id': ids,
            'pred': preds,
            'true_label': trues,
            'selected_exemplars': [json.dumps(x, ensure_ascii=False) for x in selected_exemplars],
            'reward_model': [reward_model_name] * len(ids),
            'eval_model': [eval_model_name] * len(ids),
        }
    ).to_csv(result_csv, index=False)

    cfg_path = get_summary_file_path(
        exp_name='rl_accuracy_reward_final_answer',
        dataset_name=target_dataset_name,
        model_name=eval_model_name,
        filename=f'source_pool=all_compatible_tasks-k={k}-config.json',
    )
    with open(cfg_path, 'w', encoding='utf-8') as handle:
        json.dump(cfg, handle, indent=2, ensure_ascii=False)

    return result_csv, cfg_path


def rl_based_selection(
    target_dataset_name: str,
    model_name: str,
    reward_model_name: str,
    device: str,
    k: int = 4,
    rl_episodes: int = 40,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    hidden_dim: int = 256,
    dropout: float = 0.1,
    update_epochs: int = 4,
    update_every_episodes: int = 8,
    output_mode: str = 'full',
    verbose: bool = True,
    target_pool_size: int = DEFAULT_TARGET_POOL_SIZE,
    source_pool_size_per_dataset: int = DEFAULT_SOURCE_POOL_SIZE_PER_DATASET,
    save_training_artifacts: bool = False,
    deterministic_train_candidate_pool: bool = False,
    eval_label_rerank_topn: int = DEFAULT_EVAL_LABEL_RERANK_TOPN,
):
    apply_offline_env(extract_cuda_id(device))
    reward_model, reward_tokenizer = load_local_causal_lm(reward_model_name, device=device)
    reward_device = next(reward_model.parameters()).device
    eval_model, eval_tokenizer = load_local_causal_lm(model_name, device=device)
    eval_device = next(eval_model.parameters()).device

    prompter = Prompt()
    label_space = get_target_label_space(target_dataset_name)

    train_target_data = load_target_dataset_without_embeddings('train', target_dataset_name, target_pool_size=target_pool_size)
    train_target_id = train_target_data['prompt_temp_id']
    train_target_dataset = train_target_data['data']
    train_target_dataset_unlabeled = strip_labels_for_selection(train_target_dataset)
    target_inst = get_instruction(target_dataset_name)

    test_target_data = load_target_dataset_without_embeddings('target', target_dataset_name, target_pool_size=target_pool_size)
    test_target_id = test_target_data['prompt_temp_id']
    test_target_dataset = test_target_data['data']
    eval_target_dataset = strip_labels_for_selection(test_target_dataset)

    eval_reranker = LabelSpaceReranker(eval_model, eval_tokenizer, eval_device, label_space)

    source_prompts, source_pool_summary, source_filter_info = build_source_prompt_pool(
        target_dataset_name=target_dataset_name,
        target_prompt_id=train_target_id,
        prompter=prompter,
        source_dataset_pool=list(DEFAULT_SOURCE_DATASET_POOL),
        source_pool_size_per_dataset=source_pool_size_per_dataset,
    )

    train_target_retrieval_texts = [
        build_target_retrieval_text(item, train_target_id, target_inst, prompter)
        for item in train_target_dataset_unlabeled
    ]
    eval_target_retrieval_texts = [
        build_target_retrieval_text(item, test_target_id, target_inst, prompter)
        for item in eval_target_dataset
    ]
    train_semantic_candidate_retriever = SemanticCandidateRetriever(source_prompts, train_target_retrieval_texts)
    eval_semantic_candidate_retriever = SemanticCandidateRetriever(source_prompts, eval_target_retrieval_texts)

    use_logit_lens_for_k_gt_1 = bool(k > 1)
    train_scorer = RewardModelScorer(
        reward_model,
        reward_tokenizer,
        reward_device,
        '',
        target_inst,
        source_prompts,
        train_target_dataset,
        train_target_id,
        label_space,
        use_logit_lens_for_k_gt_1=use_logit_lens_for_k_gt_1,
    )
    eval_scorer = RewardModelScorer(
        reward_model,
        reward_tokenizer,
        reward_device,
        '',
        target_inst,
        source_prompts,
        eval_target_dataset,
        test_target_id,
        label_space,
        use_logit_lens_for_k_gt_1=use_logit_lens_for_k_gt_1,
    )

    train_env = RetrievalEnvironment(
        source_prompts,
        train_target_dataset,
        train_scorer,
        k=k,
        max_candidates=max_candidates,
        deterministic_candidate_pool=deterministic_train_candidate_pool,
        use_logit_lens_for_k_gt_1=use_logit_lens_for_k_gt_1,
        semantic_candidate_retriever=train_semantic_candidate_retriever,
        target_dataset_name=target_dataset_name,
        eval_reranker=eval_reranker,
        target_prompt_id=train_target_id,
        target_instruction=target_inst,
        prompter=prompter,
    )
    eval_env = RetrievalEnvironment(
        source_prompts,
        eval_target_dataset,
        eval_scorer,
        k=k,
        max_candidates=max_candidates,
        deterministic_candidate_pool=True,
        use_logit_lens_for_k_gt_1=use_logit_lens_for_k_gt_1,
        semantic_candidate_retriever=eval_semantic_candidate_retriever,
        target_dataset_name=target_dataset_name,
        eval_reranker=eval_reranker,
        target_prompt_id=test_target_id,
        target_instruction=target_inst,
        prompter=prompter,
    )

    agent = ImprovedRLAgent(
        state_dim=train_env.state_dim,
        candidate_dim=train_env.candidate_feature_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(reward_device)

    rl_log_dir = None
    if save_training_artifacts:
        rl_log_dir = build_rl_log_dir(target_dataset_name, model_name, reward_model_name, k)
    monitor = RLTrainingMonitor(log_dir=rl_log_dir, enabled=save_training_artifacts)

    train_terminal_reward_fn = lambda target_idx, selected_indices: compute_eval_terminal_reward(
        target_idx=target_idx,
        selected_indices=selected_indices,
        target_dataset=train_target_dataset,
        target_prompt_id=train_target_id,
        target_instruction=target_inst,
        source_prompts=source_prompts,
        prompter=prompter,
        eval_reranker=eval_reranker,
    )

    if rl_episodes > 0:
        agent = train_improved_rl_agent(
            agent=agent,
            env=train_env,
            monitor=monitor,
            terminal_reward_fn=train_terminal_reward_fn,
            num_episodes=min(int(rl_episodes), 400),
            batch_size=64,
            learning_rate=3e-4,
            update_epochs=update_epochs,
            update_every_episodes=update_every_episodes,
            verbose=verbose,
        )
        if save_training_artifacts and rl_log_dir is not None:
            torch.save(agent.state_dict(), os.path.join(rl_log_dir, 'final_model.pt'))

    agent.eval()
    preds: List[str] = []
    trues: List[str] = []
    ids: List[str] = []
    selected_exemplars_all: List[List[int]] = []
    iterator = tqdm(list(enumerate(test_target_dataset)), desc='Evaluating', disable=not verbose)

    correct = 0
    for i, target_data in iterator:
        selected = select_exemplars_with_agent(agent, eval_env, i, k)

        selected_exemplars_all.append(selected)
        few_shot_prompt = build_prompt_from_indices(
            source_prompts,
            selected,
            target_data,
            test_target_id,
            target_inst,
            prompter,
        )
        rerank_payload = eval_reranker.predict(few_shot_prompt, topn=eval_label_rerank_topn)
        pred = rerank_payload['pred_label']

        preds.append(pred)
        trues.append(str(target_data['label']))
        ids.append(str(target_data.get('id', i)))

        if prediction_matches_gold(pred, target_data['label']):
            correct += 1

    acc = float(correct / max(len(test_target_dataset), 1) * 100)

    cfg = {
        'source_pool_mode': 'all_compatible_source_tasks',
        'source_dataset_pool': list(DEFAULT_SOURCE_DATASET_POOL),
        'target_dataset': target_dataset_name,
        'eval_model_name': model_name,
        'reward_model_name': reward_model_name,
        'k': k,
        'rl_episodes': rl_episodes,
        'max_candidates': max_candidates,
        'hidden_dim': hidden_dim,
        'dropout': dropout,
        'update_epochs': update_epochs,
        'update_every_episodes': update_every_episodes,
        'accuracy': acc,
        'target_pool_size': target_pool_size,
        'source_pool_size_per_dataset': source_pool_size_per_dataset,
        'scoring_batch_size': DEFAULT_SCORING_BATCH_SIZE,
        'save_training_artifacts': save_training_artifacts,
        'train_target_split': 'train split deterministically balanced by label; gold labels retained for terminal reward computation',
        'eval_target_split': 'eval split deterministically balanced by label; labels stripped inside eval environment only for exemplar selection',
        'reward_definition': {
            'k_eq_1_terminal': '1.0 if eval_model reranked label matches gold else 0.0',
            'k_gt_1_dense': {
                'signal': 'reward_model set-level completion value estimated by layer-wise logit lens',
                'beam_size': DEFAULT_SET_REWARD_BEAM_SIZE,
                'branch_factor': DEFAULT_SET_REWARD_BRANCH_FACTOR,
                'aggregate_topk': DEFAULT_SET_REWARD_AGG_TOPK,
                'layer_count': DEFAULT_LOGIT_LENS_LAYER_COUNT,
                'eval_completed_set_rerank_candidates': DEFAULT_EVAL_COMPLETED_SET_RERANK_CANDIDATES,
            },
            'terminal_reward_model': 'eval_model inference result',
            'final_accuracy_model': 'eval_model',
        },
        'selection_pipeline': {
            'step1': 'reward_model builds state and candidate features',
            'step2': 'PPO selects exemplars from the semantic-similarity top-max_candidates candidate pool',
            'step3': 'for k>1, each partial set receives a set-level reward from reward-model scored completed k-shot candidate sets, then the top few completed sets are reranked by the eval model',
            'step4': 'eval_model reranks only the allowed target labels on the chosen final prompt',
            'step5': 'terminal reward and final accuracy both use eval_model outputs against gold labels',
        },
        'optimization_note': 'k>1 no longer uses local delta reward. Instead, each partial set is assigned a set-level completion value by expanding it into several completed k-shot candidate sets inside the top-max_candidates semantic candidate pool and scoring those completed sets with the reward model layer-wise logit lens. The reward-model top completed sets are then reranked by the eval model to reduce reward/eval mismatch. Terminal reward still uses eval-model correctness. Left truncation remains enabled so long prompts keep the target query.',
        'uses_sentence_embeddings': False,
        'uses_target_gold_in_training': True,
        'uses_target_gold_in_selection': False,
        'uses_target_gold_in_reward': True,
        'test_label_leakage_removed': True,
        'train_candidate_pool_is_deterministic': deterministic_train_candidate_pool,
        'eval_candidate_pool_is_deterministic': True,
        'candidate_pool_selection': 'top-max_candidates semantic similarity from source_pool for each target item',
        'candidate_pool_similarity_model': 'TF-IDF unigram+bigram cosine similarity',
        'eval_label_rerank_topn': eval_label_rerank_topn,
        'source_pool_summary': source_pool_summary,
        'source_label_filter': source_filter_info,
        'target_label_space': label_space,
    }

    result_csv, cfg_path = maybe_save_task_outputs(
        output_mode,
        target_dataset_name,
        model_name,
        reward_model_name,
        k,
        preds,
        trues,
        ids,
        selected_exemplars_all,
        cfg,
    )

    if verbose:
        print(f'[RESULT] Accuracy = {acc:.4f}')
        print(f'[RESULT] Reward model = {reward_model_name}')
        print(f'[RESULT] Eval model = {model_name}')
        if output_mode != 'none':
            print(f'[RESULT] Saved predictions to: {result_csv}')
            print(f'[RESULT] Saved config to: {cfg_path}')
    return acc


def main():
    parser = argparse.ArgumentParser(
        description='RL-based few-shot exemplar selection with semantic top-max_candidates candidate pool, set-level dense reward for k>1, and eval-model terminal reward.'
    )
    parser.add_argument(
        '--target_dataset_name',
        type=str,
        default=DEFAULT_TARGET_DATASET,
        choices=['ARC-Challenge', 'financial_phrasebank', 'medmcqa', 'sciq', 'social_i_qa'],
        help=f'只跑一个指定 test 集；不传时默认 {DEFAULT_TARGET_DATASET}',
    )
    parser.add_argument('--model_name', type=str, default='meta-llama/Llama-2-7b-hf', help='最终评测时调用的命令行模型')
    parser.add_argument('--reward_model_name', type=str, default=DEFAULT_REWARD_MODEL_NAME, help='RL dense reward 与选择阶段模型，默认 /home/hyq/models/llama-3.2-1b')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--k', type=int, default=4)
    parser.add_argument('--rl_episodes', type=int, default=40)
    parser.add_argument('--max_candidates', type=int, default=DEFAULT_MAX_CANDIDATES)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--update_epochs', type=int, default=4)
    parser.add_argument('--update_every_episodes', type=int, default=8)
    parser.add_argument('--output_mode', type=str, default='full', choices=['full', 'none'])
    parser.add_argument('--target_pool_size', type=int, default=DEFAULT_TARGET_POOL_SIZE)
    parser.add_argument('--source_pool_size_per_dataset', type=int, default=DEFAULT_SOURCE_POOL_SIZE_PER_DATASET)
    parser.add_argument('--eval_label_rerank_topn', type=int, default=DEFAULT_EVAL_LABEL_RERANK_TOPN)
    parser.add_argument('--save_training_artifacts', action='store_true', default=False)
    parser.add_argument('--deterministic_train_candidate_pool', action='store_true', default=False)
    parser.add_argument('--quiet', action='store_true', default=False)
    args = parser.parse_args()

    rl_based_selection(
        target_dataset_name=args.target_dataset_name,
        model_name=args.model_name,
        reward_model_name=args.reward_model_name,
        device=args.device,
        k=args.k,
        rl_episodes=args.rl_episodes,
        max_candidates=args.max_candidates,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        update_epochs=args.update_epochs,
        update_every_episodes=args.update_every_episodes,
        output_mode=args.output_mode,
        verbose=not args.quiet,
        target_pool_size=args.target_pool_size,
        source_pool_size_per_dataset=args.source_pool_size_per_dataset,
        save_training_artifacts=args.save_training_artifacts,
        deterministic_train_candidate_pool=args.deterministic_train_candidate_pool,
        eval_label_rerank_topn=args.eval_label_rerank_topn,
    )


if __name__ == '__main__':
    main()