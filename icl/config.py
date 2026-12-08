import argparse
from dataclasses import dataclass, fields, replace
from pathlib import Path

import yaml

from icl.records import TARGETS

MODES = ("rl", "tfidf_topk", "retrieval_topk", "zero_shot", "random", "greedy_reward",
         "reward_beam", "ppo_greedy", "ppo_beam", "in_task")
PPO_MODES = {"rl", "ppo_greedy", "ppo_beam"}
SEARCH_MODES = PPO_MODES | {"reward_beam", "greedy_reward"}
RETRIEVERS = ("tfidf", "bm25", "dense", "hybrid", "hybrid_mmr", "graph")


@dataclass(frozen=True)
class Config:
    target_dataset_name: str = "financial_phrasebank"
    model_name: str = "models/llama-2-7b"
    reward_model_name: str = "models/llama-3.2-1b"
    embedding_model: str = "models/all-MiniLM-L6-v2"
    dataset_root: str = "datasets"
    results_dir: str = "summary"
    device: str = "auto"
    seed: int = 42
    sample_seed: int = 42
    k: int = 4
    target_pool_size: int = 256
    target_label_budget: int = 64
    unlabeled_pool_size: int = 64
    dev_size: int = 16
    source_pool_size_per_dataset: int = 1024
    max_candidates: int = 100
    retrieval: str = "tfidf"
    selection_mode: str = "rl"
    eval_sampling: str = "natural"
    disable_source_filter: bool = False
    disable_semantic_retrieval: bool = False
    deterministic_train_candidate_pool: bool = True
    beam_size: int = 4
    branch_factor: int = 4
    rerank_candidates: int = 3
    eval_label_rerank_topn: int = 1
    max_input_length: int = 2048
    scoring_batch_size: int = 16
    scoring_token_budget: int = 8192
    lens_layers: int = 6
    reward_strategy: str = "gold"
    gold_weight: float = 1.0
    diversity_weight: float = 0.15
    token_cost_weight: float = 0.1
    terminal_weight: float = 1.0
    rl_episodes: int = 100
    hidden_dim: int = 256
    dropout: float = 0.0
    update_epochs: int = 4
    update_every_episodes: int = 8
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    advantage: str = "gae"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    validate_every_updates: int = 5
    checkpoint: str = ""
    save_training_artifacts: bool = False
    calibrate: bool = False
    deterministic: bool = False
    output_mode: str = "full"
    quiet: bool = False

    def validate(self):
        choices = {
            "target_dataset_name": TARGETS, "retrieval": RETRIEVERS, "selection_mode": MODES,
            "eval_sampling": ("natural", "balanced"), "reward_strategy": ("gold", "confidence", "completion"),
            "advantage": ("gae", "returns"), "output_mode": ("full", "none"),
        }
        for name, options in choices.items():
            if getattr(self, name) not in options:
                raise ValueError(f"{name} must be one of {', '.join(options)}")
        for name in ("k", "target_pool_size", "target_label_budget", "dev_size", "seed", "sample_seed",
                     "rl_episodes", "rerank_candidates", "lens_layers", "validate_every_updates"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("source_pool_size_per_dataset", "max_candidates", "unlabeled_pool_size", "beam_size",
                     "branch_factor", "eval_label_rerank_topn", "max_input_length", "scoring_batch_size",
                     "scoring_token_budget", "hidden_dim", "update_epochs", "update_every_episodes",
                     "minibatch_size", "learning_rate"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.dropout < 1 or not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid dropout, gamma, or GAE lambda")
        if min(self.gold_weight, self.diversity_weight, self.token_cost_weight, self.terminal_weight) < 0:
            raise ValueError("Reward weights must be nonnegative")
        if self.k > self.max_candidates and self.selection_mode != "zero_shot":
            raise ValueError("k exceeds max_candidates")
        if (self.k and self.selection_mode in PPO_MODES and not self.rl_episodes and not self.checkpoint):
            raise ValueError("PPO requires training episodes or a checkpoint. Select a non-PPO mode for an ablation.")
        return self

    @property
    def effective_k(self):
        return 0 if self.selection_mode == "zero_shot" else self.k


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    return config


def add_arguments(parser: argparse.ArgumentParser):
    aliases = {
        "model_name": ("--model", "-m"), "reward_model_name": ("--reward-model",),
        "target_dataset_name": ("--target",), "k": ("-k",), "rl_episodes": ("-rl_episodes",),
    }
    for field in fields(Config):
        name = field.name
        spelling = tuple(dict.fromkeys(("--" + name.replace("_", "-"), "--" + name, *aliases.get(name, ()))))
        if field.type is bool:
            parser.add_argument(*spelling, dest=name, default=argparse.SUPPRESS, action=argparse.BooleanOptionalAction)
        else:
            parser.add_argument(*spelling, dest=name, default=argparse.SUPPRESS, type=field.type)
    parser.add_argument("-d", dest="cuda_id", help="CUDA device index, or cpu/mps/auto")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-only", action="store_true", help="Validate dataset splits without model weights")


def config_from_args(args, **defaults):
    raw = vars(args).copy()
    path = raw.pop("config", None)
    suite = read_config(path) if path else {}
    raw.pop("data_only", None)
    raw.pop("suite", None)
    cuda_id = raw.pop("cuda_id", None)
    if cuda_id is not None:
        raw["device"] = f"cuda:{cuda_id}" if cuda_id.isdecimal() else cuda_id
    if "defaults" in suite or "experiments" in suite:
        suite = suite.get("defaults", {})
    return replace(Config(), **(defaults | suite | raw))
