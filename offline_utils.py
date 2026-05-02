# offline_utils.py
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from sklearn.model_selection import train_test_split

import torch
from datasets import Dataset, DatasetDict, load_dataset as hf_load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


ICLTEST_ROOT = "/home/hyq/Icltest111"
DATA_ROOT = os.path.join(ICLTEST_ROOT, "data")
SUMMARY_ROOT = os.path.join(ICLTEST_ROOT, "summary")

LOCAL_DATASETS_ROOT = "/home/hyq/datasets"
LOCAL_LLAMA_7B = "/home/hyq/models/llama-2-7b"
LOCAL_LLAMA_13B = "/home/hyq/models/llama-2-13b"

for _path in [DATA_ROOT, SUMMARY_ROOT]:
    os.makedirs(_path, exist_ok=True)


FINANCIAL_PHRASEBANK_TEST_SIZE = 0.2
FINANCIAL_PHRASEBANK_SPLIT_SEED = 42


def set_offline_env(cuda_visible_devices: str = "0") -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"


def apply_offline_env(cuda_visible_devices: str = "0") -> None:
    set_offline_env(cuda_visible_devices)


set_offline_env("0")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def get_summary_dir(exp_name: Optional[str] = None) -> str:
    base = ensure_dir(SUMMARY_ROOT)
    if exp_name is None:
        return base
    return ensure_dir(os.path.join(base, exp_name))


def sanitize_model_name(model_name: str) -> str:
    return str(model_name).replace("/", "_")


def get_summary_file_path(
    exp_name: str,
    dataset_name: Optional[str] = None,
    model_name: Optional[str] = None,
    filename: str = "results.json",
) -> str:
    base = get_summary_dir(exp_name)
    if dataset_name is not None:
        base = ensure_dir(os.path.join(base, f"dataset_name={dataset_name}"))
    if model_name is not None:
        base = ensure_dir(os.path.join(base, f"model={sanitize_model_name(model_name)}"))
    return os.path.join(base, filename)


def resolve_llama_model_path(model_name: Optional[str]) -> str:
    if model_name is None:
        return LOCAL_LLAMA_7B

    aliases_7b = {
        "meta-llama/Llama-2-7b-hf",
        "meta-llama/Llama-7b-hf",
        "llama-2-7b",
        "llama2-7b",
        "Llama-2-7b-hf",
        "Llama-7b-hf",
        LOCAL_LLAMA_7B,
    }
    aliases_13b = {
        "meta-llama/Llama-2-13b-hf",
        "meta-llama/Llama-13b-hf",
        "llama-2-13b",
        "llama2-13b",
        "Llama-2-13b-hf",
        "Llama-13b-hf",
        LOCAL_LLAMA_13B,
    }

    if model_name in aliases_7b:
        return LOCAL_LLAMA_7B
    if model_name in aliases_13b:
        return LOCAL_LLAMA_13B
    return str(model_name)


def load_local_causal_lm(
    model_name: str,
    device: str = "cuda:0",
    torch_dtype=torch.float16,
):
    local_model = resolve_llama_model_path(model_name)

    if not os.path.exists(local_model):
        raise FileNotFoundError(
            f"Local model path not found: {local_model}. Original model_name={model_name}"
        )

    tokenizer = AutoTokenizer.from_pretrained(local_model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        local_model,
        dtype=torch_dtype,
        trust_remote_code=False,
        device_map=device,
        local_files_only=True,
    ).eval()
    return model, tokenizer


def _load_parquet_dataset_from_files(files_by_split: Dict[str, Path]) -> DatasetDict:
    normalized = {k: str(v) for k, v in files_by_split.items() if Path(v).exists()}
    if not normalized:
        raise FileNotFoundError(f"No parquet files found from: {files_by_split}")
    return hf_load_dataset("parquet", data_files=normalized)


def _load_simple_parquet_dir(dir_name: str) -> DatasetDict:
    base = Path(LOCAL_DATASETS_ROOT) / dir_name
    mapping: Dict[str, Path] = {}
    for split in ["train", "validation", "test"]:
        candidate = base / f"{split}-00000-of-00001.parquet"
        if candidate.exists():
            mapping[split] = candidate
    return _load_parquet_dataset_from_files(mapping)


def _load_glue_local(config_name: str) -> DatasetDict:
    base = Path(LOCAL_DATASETS_ROOT) / "glue" / config_name
    mapping = {
        "qqp": {
            "train": base / "train-00000-of-00001.parquet",
            "validation": base / "validation-00000-of-00001.parquet",
            "test": base / "test-00000-of-00001.parquet",
        },
        "sst2": {
            "train": base / "train-00000-of-00001.parquet",
            "validation": base / "validation-00000-of-00001.parquet",
            "test": base / "test-00000-of-00001.parquet",
        },
    }
    if config_name not in mapping:
        raise ValueError(f"Unsupported local glue config: {config_name}")
    return _load_parquet_dataset_from_files(mapping[config_name])


def _load_ai2_arc_local(config_name: str) -> DatasetDict:
    base = Path(LOCAL_DATASETS_ROOT) / "ai2_arc" / config_name
    mapping = {
        "train": base / "train-00000-of-00001.parquet",
        "validation": base / "validation-00000-of-00001.parquet",
        "test": base / "test-00000-of-00001.parquet",
    }
    return _load_parquet_dataset_from_files(mapping)


def normalize_financial_phrasebank_label(label_value: Any) -> str:
    if isinstance(label_value, str):
        low = label_value.strip().lower()
        if low in {"negative", "neutral", "positive"}:
            return low

    mapping = {
        0: "negative",
        1: "neutral",
        2: "positive",
        "0": "negative",
        "1": "neutral",
        "2": "positive",
    }
    if label_value in mapping:
        return mapping[label_value]
    return str(label_value).strip().lower()


def _reindex_financial_phrasebank_rows(rows: List[dict]) -> List[dict]:
    normalized_rows = []
    for idx, row in enumerate(rows, start=1):
        normalized_rows.append(
            {
                "id": idx,
                "sentence": str(row["sentence"]).strip(),
                "label": normalize_financial_phrasebank_label(row["label"]),
            }
        )
    return normalized_rows


def _parse_financial_phrasebank_local() -> DatasetDict:
    path = (
        Path(LOCAL_DATASETS_ROOT)
        / "financial_phrasebank"
        / "sentences_allagree"
        / "Sentences_AllAgree.txt"
    )
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            if "@" in line:
                sentence, label = line.rsplit("@", 1)
            else:
                parts = line.rsplit("\t", 1)
                if len(parts) != 2:
                    continue
                sentence, label = parts

            sentence = str(sentence).strip().lstrip("\ufeff")
            label = normalize_financial_phrasebank_label(label)

            if not sentence:
                continue
            if label not in {"negative", "neutral", "positive"}:
                continue

            rows.append(
                {
                    "id": len(rows) + 1,
                    "sentence": sentence,
                    "label": label,
                }
            )

    dataset = Dataset.from_list(rows)
    return DatasetDict({"train": dataset})


def get_financial_phrasebank_allagree() -> Dataset:
    return _parse_financial_phrasebank_local()["train"]


def get_financial_phrasebank_split(
    seed: int = FINANCIAL_PHRASEBANK_SPLIT_SEED,
    test_size: float = FINANCIAL_PHRASEBANK_TEST_SIZE,
) -> DatasetDict:
    full_dataset = get_financial_phrasebank_allagree()
    rows = []
    for row in full_dataset:
        rows.append(
            {
                "sentence": str(row["sentence"]).strip(),
                "label": normalize_financial_phrasebank_label(row["label"]),
            }
        )

    if not rows:
        raise ValueError("Financial PhraseBank AllAgree split is empty.")

    labels = [row["label"] for row in rows]
    train_rows, test_rows = train_test_split(
        rows,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
        shuffle=True,
    )

    train_rows = _reindex_financial_phrasebank_rows(train_rows)
    test_rows = _reindex_financial_phrasebank_rows(test_rows)
    return DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "test": Dataset.from_list(test_rows),
        }
    )


def _read_jsonl(path: Path) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _normalize_social_iqa_label(raw: Any, record: dict) -> Optional[str]:
    if raw is None:
        return None

    direct = {
        "1": "A",
        "2": "B",
        "3": "C",
        1: "A",
        2: "B",
        3: "C",
        "A": "A",
        "B": "B",
        "C": "C",
        "a": "A",
        "b": "B",
        "c": "C",
        "0": "A",
        0: "A",
    }
    if raw in direct:
        return direct[raw]

    value = str(raw).strip()
    if value in {"1", "2", "3"}:
        return {"1": "A", "2": "B", "3": "C"}[value]
    if value == "0":
        return "A"
    if value.upper() in {"A", "B", "C"}:
        return value.upper()

    for option_key, label in [("answerA", "A"), ("answerB", "B"), ("answerC", "C")]:
        if option_key in record and str(record[option_key]).strip() == value:
            return label

    return None


def _extract_social_iqa_label(record: dict) -> Optional[str]:
    candidate_keys = [
        "label",
        "correct",
        "correct_answer",
        "gold",
        "gold_label",
        "answer",
        "answerKey",
        "target",
        "label_letter",
        "label_ix",
        "label_idx",
        "answer_idx",
        "correct_idx",
        "gold_idx",
    ]
    raw = None
    for key in candidate_keys:
        if key in record and record[key] is not None:
            raw = record[key]
            break
    return _normalize_social_iqa_label(raw, record)


def _load_social_iqa_local() -> DatasetDict:
    base = Path(LOCAL_DATASETS_ROOT) / "social_i_qa"
    files = {
        "train": [
            base / "socialIQa_v1.4_trn.jsonl",
            base / "socialIWa_v1.4_trn_wDims.jsonl",
        ],
        "validation": [
            base / "socialIQa_v1.4_dev.jsonl",
            base / "socialIWa_v1.4_dev_wDims.jsonl",
        ],
        "test": [
            base / "socialIQa_v1.4_tst.jsonl",
            base / "socialIWa_v1.4_tst_wDims.jsonl",
        ],
    }

    out: Dict[str, Dataset] = {}
    for split, candidates in files.items():
        chosen = None
        for path in candidates:
            if path.exists():
                chosen = path
                break
        if chosen is None:
            continue

        raw_rows = _read_jsonl(chosen)
        normalized_rows = []
        for idx, row in enumerate(raw_rows, start=1):
            record = dict(row)
            if "id" not in record:
                record["id"] = idx
            record["label"] = _extract_social_iqa_label(record)
            normalized_rows.append(record)

        out[split] = Dataset.from_list(normalized_rows)

    if not out:
        raise FileNotFoundError(f"No social_i_qa jsonl found under {base}")

    return DatasetDict(out)


def load_dataset_offline(
    path_or_name: str,
    name: Optional[str] = None,
    cache_dir: str = LOCAL_DATASETS_ROOT,
    **kwargs,
):
    clean_kwargs = dict(kwargs)
    clean_kwargs.pop("trust_remote_code", None)

    if path_or_name == "glue":
        return _load_glue_local(str(name))

    if path_or_name == "ai2_arc":
        return _load_ai2_arc_local(str(name))

    if path_or_name in {
        "commonsense_qa",
        "medmcqa",
        "race",
        "sciq",
    }:
        return _load_simple_parquet_dir(path_or_name)

    if path_or_name == "financial_phrasebank":
        return _parse_financial_phrasebank_local()

    if path_or_name == "social_i_qa":
        return _load_social_iqa_local()

    direct_path = Path(path_or_name)
    if direct_path.exists():
        return hf_load_dataset(str(direct_path), **clean_kwargs)

    local_path = Path(cache_dir) / path_or_name
    if local_path.exists():
        return hf_load_dataset(str(local_path), **clean_kwargs)

    raise RuntimeError(
        f"Failed to load local dataset path_or_name={path_or_name}, "
        f"name={name}, cache_dir={cache_dir}. Local structured dataset was not found."
    )


load_dataset = load_dataset_offline