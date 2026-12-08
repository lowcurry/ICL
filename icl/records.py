import hashlib
import random
import re
from dataclasses import dataclass
from functools import lru_cache

from data import Prompt, get_instruction
from prepro_nosave import (
    _build_arc_challenge, _build_arc_easy, _build_commonsense_qa, _build_financial,
    _build_medmcqa, _build_qqp, _build_race, _build_sciq, _build_social_iqa,
    _build_sst2, deterministic_balanced_sample,
)
import offline_utils


TARGETS = {
    "ARC-Challenge": (_build_arc_challenge, "test", ("A", "B", "C", "D")),
    "financial_phrasebank": (_build_financial, "test", ("negative", "neutral", "positive")),
    "medmcqa": (_build_medmcqa, "validation", ("A", "B", "C", "D")),
    "sciq": (_build_sciq, "test", ("A", "B", "C", "D")),
    "social_i_qa": (_build_social_iqa, "validation", ("A", "B", "C")),
}
SOURCES = {
    "qqp": _build_qqp, "commonsense_qa": _build_commonsense_qa,
    "ARC-Easy": _build_arc_easy, "race": _build_race, "sst2": _build_sst2,
}
PROMPTER = Prompt()


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    prompt: str
    label: str | None
    dataset: str
    key: str


def instance_key(row):
    text = row.get("sentence", row.get("sentence1", ""))
    question = re.split(r"\n\s*A\. ", text, maxsplit=1)[0]
    parts = [row.get("context", ""), question, row.get("sentence2", "")]
    return " ".join(" ".join(parts).casefold().split())


def make_example(dataset, split, row, template, include_label=True):
    raw = PROMPTER.get_input_data_without_def(row, template)
    key = instance_key(row)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return Example(
        f"{dataset}/{split}/{row['id']}/{digest}", raw,
        f"Definition: {get_instruction(dataset)}\n{raw}",
        str(row["label"]) if include_label else None, dataset, key,
    )


@lru_cache(maxsize=16)
def _target_rows(data_root, name, split):
    return TARGETS[name][0](split)


@lru_cache(maxsize=8)
def _source_rows(data_root, name):
    return SOURCES[name]()


def target_splits(cfg):
    _, test_split, labels = TARGETS[cfg.target_dataset_name]
    root = offline_utils.LOCAL_DATASETS_ROOT
    test, test_template = _target_rows(root, cfg.target_dataset_name, test_split)
    if not test:
        raise ValueError(f"Empty evaluation split: {cfg.target_dataset_name}/{test_split}")
    held_out = {instance_key(row) for row in test}
    if cfg.eval_sampling == "balanced":
        eval_rows = deterministic_balanced_sample(test, cfg.target_pool_size, cfg.sample_seed)
    else:
        eval_rows = stable_sample(test, cfg.target_pool_size, cfg.sample_seed)
    evaluation = [make_example(cfg.target_dataset_name, test_split, row, test_template) for row in eval_rows]
    if len({item.id for item in evaluation}) != len(evaluation):
        raise ValueError("Duplicate evaluation IDs")

    train, train_template = _target_rows(root, cfg.target_dataset_name, "train")
    distinct_train = {}
    for row in train:
        key = instance_key(row)
        if key not in held_out:
            distinct_train.setdefault(key, row)
    available = list(distinct_train.values())
    if cfg.target_label_budget:
        chosen = stable_sample(available, cfg.target_label_budget, cfg.sample_seed)
        if len(chosen) != cfg.target_label_budget:
            raise ValueError(f"Only {len(chosen)} disjoint training rows for a budget of {cfg.target_label_budget}")
        dev_size = min(cfg.dev_size, len(chosen) // 4)
        dev_rows, train_rows = chosen[:dev_size], chosen[dev_size:]
    else:
        train_rows = stable_sample(available, cfg.unlabeled_pool_size, cfg.sample_seed)
        dev_rows = []

    training = [make_example(cfg.target_dataset_name, "train", row, train_template,
                             include_label=bool(cfg.target_label_budget)) for row in train_rows]
    dev = [make_example(cfg.target_dataset_name, "train", row, train_template) for row in dev_rows]
    return training, dev, evaluation, held_out, train_template, labels


def stable_sample(rows, count, seed):
    if not count or count >= len(rows):
        return list(rows)
    return random.Random(seed).sample(list(rows), count)


@lru_cache(maxsize=12)
def source_pool(data_root, target, target_template, budget, disable_filter, sample_seed, held_out):
    labels = TARGETS[target][2]
    result = []
    counts = {}
    seen = set(held_out)
    for dataset in SOURCES:
        rows, template = _source_rows(data_root, dataset)
        eligible = []
        for row in rows:
            key = instance_key(row)
            if key in seen:
                continue
            label = str(row["label"])
            if not disable_filter and (label not in labels or (template == "003" and target_template != "003")):
                continue
            seen.add(key)
            if dataset == "race" and target == "social_i_qa" and not disable_filter:
                row = dict(row, context=" ".join(row["context"].split()[:120]))
            eligible.append(row)
        selected = deterministic_balanced_sample(eligible, budget, sample_seed)
        split = "validation" if dataset == "commonsense_qa" else "train"
        result.extend(make_example(dataset, split, row, template) for row in selected)
        counts[dataset] = {"available": len(rows), "eligible": len(eligible), "sampled": len(selected)}
    return result, counts


def render_prompt(sources, selected, target):
    parts = [f"{sources[i].prompt} {sources[i].label}" for i in selected]
    return "\n\n".join([*parts, target.prompt])
