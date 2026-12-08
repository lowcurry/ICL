import csv
import hashlib
import json
import os
import platform
import random
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from icl.config import PPO_MODES, SEARCH_MODES
from icl.metrics import apply_temperature, fit_temperature, summarize
from icl.ppo import Policy, train
from icl.records import source_pool, target_splits
from icl.retrieval import DenseEncoder, RetrievalIndex
from icl.scoring import LabelScorer
from icl.selection import Search
import offline_utils as paths


class Resources:
    def __init__(self):
        self.models = {}
        self.index_key = None
        self.index = None
        self.encoder = None
        self.encoder_key = None

    def models_for(self, cfg, device, use_reward):
        eval_path = paths.resolve_llama_model_path(cfg.model_name)
        reward_path = paths.resolve_llama_model_path(cfg.reward_model_name)
        wanted = {(eval_path, device), (reward_path, device)}
        for key in tuple(self.models):
            if key not in wanted:
                self.models.pop(key)
        to_load = (eval_path, reward_path) if use_reward else (eval_path,)
        for path in to_load:
            key = (path, device)
            if key not in self.models:
                self.models[key] = paths.load_local_causal_lm(path, device)
        return (self.models[(eval_path, device)], self.models.get((reward_path, device)))

    def index_for(self, source, cfg, device):
        method = "tfidf" if cfg.disable_semantic_retrieval or cfg.selection_mode == "tfidf_topk" else cfg.retrieval
        encoder_key = (str(paths.resolve_project_path(cfg.embedding_model)), device) if method in {"dense", "hybrid", "hybrid_mmr"} else None
        if encoder_key and encoder_key != self.encoder_key:
            self.encoder = DenseEncoder(*encoder_key)
            self.encoder_key = encoder_key
        key = (tuple(item.id for item in source), method, encoder_key)
        if key != self.index_key:
            self.index = RetrievalIndex(source, method, self.encoder if encoder_key else None)
            self.index_key = key
        return self.index


def set_seed(seed, deterministic):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)


def _label_counts(examples):
    return dict(Counter(item.label for item in examples if item.label is not None))


def _manifest_id():
    manifest = Path(paths.LOCAL_DATASETS_ROOT) / "huggingface-manifest.json"
    return hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None


def prepare_data(cfg):
    paths.configure_data_root(cfg.dataset_root)
    training, development, evaluation, held_out, template, labels = target_splits(cfg)
    if cfg.selection_mode == "in_task":
        if cfg.effective_k > len(training) or any(row.label is None for row in training):
            raise ValueError("in_task needs at least k annotated training queries after reserving validation")
        source, counts = training, {cfg.target_dataset_name: {"sampled": len(training)}}
    elif cfg.effective_k:
        source, counts = source_pool(paths.LOCAL_DATASETS_ROOT, cfg.target_dataset_name, template,
                                     cfg.source_pool_size_per_dataset, cfg.disable_source_filter, cfg.sample_seed,
                                     frozenset(held_out))
        if len(source) < cfg.effective_k:
            raise ValueError(f"Only {len(source)} source examples left for {cfg.k} shots")
    else:
        source, counts = [], {}
    audit = {
        "dataset_root": paths.LOCAL_DATASETS_ROOT, "dataset_manifest_sha256": _manifest_id(),
        "training_ids": [item.id for item in training], "dev_ids": [item.id for item in development],
        "evaluation_ids": [item.id for item in evaluation], "source_ids": [item.id for item in source],
        "annotated_training": sum(item.label is not None for item in training),
        "annotated_dev": len(development), "training_label_counts": _label_counts(training),
        "dev_label_counts": _label_counts(development), "evaluation_label_counts": _label_counts(evaluation),
        "source": counts, "closed_set_labels": labels,
    }
    return (training, development, evaluation, source, labels), audit


def evaluate(records, cfg, index, reward, evaluator, policy):
    rows = []
    for example in records:
        start = perf_counter()
        r_before = reward.forward_calls if reward else 0
        e_before = evaluator.forward_calls
        if cfg.effective_k:
            search = Search(cfg, index, replace(example, label=None), reward, evaluator)
            selection, prediction = search.select(policy)
            ids = [index.source[i].id for i in selection]
            reward_queries, eval_queries = search.reward_count, search.eval_count
            redundancy = index.redundancy(selection)
        else:
            prediction = evaluator.score([example.prompt])[0]
            ids, reward_queries, eval_queries, redundancy = [], 0, 1, 0.0
        ranked = sorted(zip(evaluator.labels, prediction.probabilities), key=lambda p: -p[1])
        rows.append({
            "id": example.id, "true_label": example.label, "pred": prediction.label,
            "correct": prediction.label == example.label, "selected_exemplars": ids,
            "probabilities": dict(zip(evaluator.labels, prediction.probabilities)),
            "top_labels": [label for label, _ in ranked[:cfg.eval_label_rerank_topn]],
            "max_prob": prediction.max_prob, "margin": prediction.margin, "entropy": prediction.entropy,
            "input_tokens": prediction.input_tokens, "truncated_prompt": prediction.truncated,
            "exemplar_cosine": redundancy, "latency_ms": 1000 * (perf_counter() - start),
            "reward_score_requests": reward_queries, "eval_score_requests": eval_queries,
            "reward_forward_calls": reward.forward_calls - r_before if reward else 0,
            "eval_forward_calls": evaluator.forward_calls - e_before,
        })
    return rows, summarize(rows, list(evaluator.labels))


def checkpoint_info(cfg, labels, audit):
    return {
        "target": cfg.target_dataset_name, "shots": cfg.k, "labels": list(labels),
        "hidden_dim": cfg.hidden_dim, "label_budget": cfg.target_label_budget,
        "data_manifest_sha256": audit["dataset_manifest_sha256"],
        "train_ids_sha256": hashlib.sha256(json.dumps(audit["training_ids"]).encode()).hexdigest(),
    }


def run_experiment(cfg, resources=None, directory=None, data_only=False):
    cfg.validate()
    if cfg.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_seed(cfg.seed, cfg.deterministic)
    (training, development, evaluation, source, labels), audit = prepare_data(cfg)
    if data_only:
        return {"config": asdict(cfg), "audit": audit}
    if not cfg.quiet:
        print(f"{cfg.target_dataset_name} | {cfg.selection_mode}/{cfg.retrieval} | {cfg.effective_k}-shot | seed {cfg.seed}", flush=True)

    resources = resources or Resources()
    device = paths.resolve_device(cfg.device)
    use_reward = bool(cfg.effective_k and cfg.selection_mode in SEARCH_MODES)
    (model, tokenizer), reward_pack = resources.models_for(cfg, device, use_reward)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    evaluator = LabelScorer(model, tokenizer, labels, cfg)
    reward = LabelScorer(*reward_pack, labels, cfg, layer_count=cfg.lens_layers if cfg.effective_k > 1 else 1) if use_reward else None
    index = resources.index_for(source, cfg, device) if source else None
    policy, logs, fit_ids = None, [], []
    training_seconds = 0.0
    if cfg.effective_k and cfg.selection_mode in PPO_MODES:
        started = perf_counter()
        policy = Policy(len(labels), cfg.hidden_dim, cfg.dropout).to(device)
        expected = checkpoint_info(cfg, labels, audit)
        if cfg.checkpoint:
            checkpoint = torch.load(paths.resolve_project_path(cfg.checkpoint), map_location=device, weights_only=True)
            if checkpoint["metadata"] != expected:
                raise ValueError("Checkpoint target, label budget, training split, or architecture does not match")
            policy.load_state_dict(checkpoint["policy"])
            fit_ids = checkpoint.get("fit_ids", [])
        if cfg.rl_episodes:
            def make_search(example, episode):
                seed = None if cfg.deterministic_train_candidate_pool else cfg.seed + episode
                return Search(cfg, index, replace(example, label=None), reward, evaluator, seed=seed)

            def validate(agent):
                return evaluate(development, cfg, index, reward, evaluator, agent)[1]

            logs, new_fit_ids = train(policy, cfg, training, make_search, validate if development else None)
            fit_ids = sorted(set(fit_ids) | set(new_fit_ids))
        policy.eval()
        training_seconds = perf_counter() - started
    calibration = {"requested": cfg.calibrate, "temperature": None, "dev_examples": 0}
    if cfg.calibrate and development:
        dev_predictions, _ = evaluate(development, cfg, index, reward, evaluator, policy)
        calibration.update(temperature=fit_temperature(dev_predictions, labels), dev_examples=len(development))
    rows, metrics = evaluate(evaluation, cfg, index, reward, evaluator, policy)
    if calibration["temperature"] is not None:
        calibration["raw"] = {field: metrics[field] for field in ("ece", "nll", "brier")}
        rows = apply_temperature(rows, labels, calibration["temperature"])
        metrics = summarize(rows, list(labels))
    metrics["training_seconds"] = training_seconds
    if device.startswith("cuda"):
        metrics["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
    for name in ("reward_score_requests", "eval_score_requests", "reward_forward_calls", "eval_forward_calls"):
        metrics[name] = sum(row[name] for row in rows)
    resolved = {"device": device, "eval_model": paths.resolve_llama_model_path(cfg.model_name),
                "reward_model": paths.resolve_llama_model_path(cfg.reward_model_name) if use_reward else None,
                "python": platform.python_version(),
                "packages": {name: version(name) for name in ("torch", "transformers", "datasets", "numpy", "scikit-learn")}}
    summary = {"config": asdict(cfg), "resolved": resolved, "audit": audit, "metrics": metrics, "fit_ids": fit_ids,
               "calibration": calibration}
    if cfg.output_mode == "full":
        directory = Path(directory) if directory else paths.resolve_project_path(cfg.results_dir) / new_run_id()
        directory.mkdir(parents=True, exist_ok=True)
        save_results(directory, summary, rows)
        if policy is not None and cfg.save_training_artifacts:
            torch.save({"policy": policy.state_dict(), "metadata": expected, "fit_ids": fit_ids}, directory / "policy.pt")
            write_json(directory / "training.json", logs)
        summary["directory"] = str(directory)
    if not cfg.quiet:
        print(f"[RESULT] Accuracy = {100 * metrics['accuracy']:.4f}", flush=True)
        if "directory" in summary:
            print(f"[RESULT] Saved to {summary['directory']}", flush=True)
    return summary | {"predictions": rows}


def new_run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]


def write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_results(directory, summary, rows):
    temporary = directory / "predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})
    temporary.replace(directory / "predictions.csv")
    write_json(directory / "summary.json", summary)
