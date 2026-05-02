import hashlib
import random
from collections import defaultdict
from typing import List

import numpy as np

from offline_utils import (
    get_financial_phrasebank_split,
    load_dataset_offline,
    normalize_financial_phrasebank_label,
)


def _stable_record_hash(record: dict) -> int:
    items = sorted((str(k), str(v)) for k, v in record.items())
    text = '||'.join(f'{k}={v}' for k, v in items)
    digest = hashlib.md5(text.encode('utf-8')).hexdigest()
    return int(digest, 16)


def deterministic_balanced_sample(records: List[dict], n: int, seed: int, label_key: str = 'label') -> List[dict]:
    if n <= 0 or len(records) <= n:
        return list(records)

    groups = defaultdict(list)
    for rec in records:
        groups[str(rec[label_key])].append(rec)

    ordered_labels = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    for label in ordered_labels:
        groups[label] = sorted(groups[label], key=lambda r: (_stable_record_hash(r), str(r.get('id', ''))))
        perm = rng.permutation(len(groups[label]))
        groups[label] = [groups[label][int(i)] for i in perm]

    sampled: List[dict] = []
    label_cursor = {label: 0 for label in ordered_labels}
    while len(sampled) < n:
        progressed = False
        for label in ordered_labels:
            cursor = label_cursor[label]
            if cursor < len(groups[label]) and len(sampled) < n:
                sampled.append(groups[label][cursor])
                label_cursor[label] += 1
                progressed = True
        if not progressed:
            break
    return sampled


def _random_sample(records: List[dict], n: int, seed: int) -> List[dict]:
    return deterministic_balanced_sample(records, n=n, seed=seed)


def _build_qqp():
    dataset = load_dataset_offline('glue', 'qqp')['train']
    label_map = {0: 'not duplicate', 1: 'duplicate'}
    rows = []
    for row in dataset:
        rows.append(
            {
                'id': row['idx'],
                'label': label_map[int(row['label'])],
                'sentence1': row['question1'],
                'sentence2': row['question2'],
            }
        )
    return rows, '002'


def _build_commonsense_qa():
    dataset = load_dataset_offline('commonsense_qa')['validation']
    rows = []
    for row in dataset:
        question = row['question']
        for label, choice in zip(row['choices']['label'], row['choices']['text']):
            question += f'\n{label}. {choice}'
        rows.append(
            {
                'id': row['id'],
                'label': row['answerKey'],
                'sentence': question,
            }
        )
    return rows, '005'


def _build_arc_easy():
    dataset = load_dataset_offline('ai2_arc', 'ARC-Easy')['train']
    label_map = {'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D', '1': 'A', '2': 'B', '3': 'C', '4': 'D'}
    rows = []
    for row in dataset:
        if len(row['choices']['text']) != 4:
            continue
        question = (
            row['question']
            + f"\nA. {row['choices']['text'][0]}"
            + f"\nB. {row['choices']['text'][1]}"
            + f"\nC. {row['choices']['text'][2]}"
            + f"\nD. {row['choices']['text'][3]}"
        )
        rows.append(
            {
                'id': row['id'],
                'label': label_map[str(row['answerKey'])],
                'sentence': question,
            }
        )
    return rows, '005'


def _build_race():
    dataset = load_dataset_offline('race')['train']
    rows = []
    for row in dataset:
        if len(row['options']) != 4:
            continue
        question = (
            row['question']
            + f" \nA. {row['options'][0]}"
            + f" \nB. {row['options'][1]}"
            + f" \nC. {row['options'][2]}"
            + f" \nD. {row['options'][3]}"
        )
        rows.append(
            {
                'id': row['example_id'],
                'label': row['answer'],
                'sentence': question,
                'context': row['article'],
            }
        )
    return rows, '003'


def _build_sst2():
    dataset = load_dataset_offline('glue', 'sst2')['train']
    label_map = {0: 'negative', 1: 'positive'}
    rows = []
    for row in dataset:
        rows.append(
            {
                'id': row['idx'],
                'label': label_map[int(row['label'])],
                'sentence': row['sentence'],
            }
        )
    return rows, '004'


def _build_medmcqa(split_name: str):
    dataset = load_dataset_offline('medmcqa')[split_name]
    label_map = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
    rows = []
    for row in dataset:
        question = (
            row['question']
            + f" \nA. {row['opa']}"
            + f" \nB. {row['opb']}"
            + f" \nC. {row['opc']}"
            + f" \nD. {row['opd']}"
        )
        rows.append(
            {
                'id': row['id'],
                'label': label_map[int(row['cop'])],
                'sentence': question,
            }
        )
    return rows, '005'


def _build_sciq(split_name: str, seed: int = 42):
    dataset = load_dataset_offline('sciq')[split_name]
    source_map = {'A': 'distractor3', 'B': 'distractor1', 'C': 'distractor2', 'D': 'correct_answer'}
    rows = []
    for idx, row in enumerate(dataset, start=1):
        rng = random.Random(seed + idx)
        src_labels = ['A', 'B', 'C', 'D']
        dst_labels = ['A', 'B', 'C', 'D']
        rng.shuffle(src_labels)

        question = row['question']
        answer = None
        for src_label, dst_label in zip(src_labels, dst_labels):
            field = source_map[src_label]
            question += f'\n{dst_label}. {row[field]}'
            if field == 'correct_answer':
                answer = dst_label

        rows.append(
            {
                'id': idx,
                'label': answer,
                'sentence': question,
            }
        )
    return rows, '005'


def _build_arc_challenge(split_name: str):
    dataset = load_dataset_offline('ai2_arc', 'ARC-Challenge')[split_name]
    label_map = {'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D', '1': 'A', '2': 'B', '3': 'C', '4': 'D'}
    rows = []
    for row in dataset:
        if len(row['choices']['text']) != 4:
            continue
        question = (
            row['question']
            + f"\nA. {row['choices']['text'][0]}"
            + f"\nB. {row['choices']['text'][1]}"
            + f"\nC. {row['choices']['text'][2]}"
            + f"\nD. {row['choices']['text'][3]}"
        )
        rows.append(
            {
                'id': row['id'],
                'label': label_map[str(row['answerKey'])],
                'sentence': question,
            }
        )
    return rows, '005'


def _build_social_iqa(split_name: str):
    dataset = load_dataset_offline('social_i_qa')[split_name]
    rows = []
    for idx, row in enumerate(dataset, start=1):
        label = row.get('label')
        if label is None:
            continue
        question = (
            row['question']
            + f" \nA. {row['answerA']}"
            + f" \nB. {row['answerB']}"
            + f" \nC. {row['answerC']}"
        )
        rows.append(
            {
                'id': row.get('id', idx),
                'label': str(label).upper(),
                'sentence': question,
                'context': row['context'],
            }
        )
    return rows, '003'


def _build_financial(split_name: str):
    dataset = get_financial_phrasebank_split(seed=42)[split_name]
    rows = []
    for row in dataset:
        rows.append(
            {
                'id': int(row['id']),
                'label': normalize_financial_phrasebank_label(row['label']),
                'sentence': str(row['sentence']).strip(),
            }
        )
    return rows, '004'