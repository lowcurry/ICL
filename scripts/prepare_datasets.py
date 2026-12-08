"""Prepare the pinned Hugging Face datasets used by the ICL experiments."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "configs" / "datasets-manifest.json"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_entry(entry, root, cache):
    target = root / entry["file"]
    if target.exists():
        if sha256(target) != entry["sha256"]:
            raise ValueError(f"Existing dataset differs from the manifest: {target}")
        return

    source = Path(hf_hub_download(
        repo_id=entry["repository"], filename=entry["path"], revision=entry["revision"],
        repo_type="dataset", token=False, cache_dir=cache,
    ))
    if sha256(source) != entry["download_sha256"]:
        raise ValueError(f"Downloaded file failed SHA-256 verification: {entry['repository']}/{entry['path']}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp_dir:
        pending = Path(temp_dir) / target.name
        if entry["repository"] == "takala/financial_phrasebank":
            with zipfile.ZipFile(source) as archive:
                text = archive.read("FinancialPhraseBank-v1.0/Sentences_AllAgree.txt").decode("iso-8859-1")
            pending.write_text(text, encoding="utf-8", newline="\n")
        elif entry["repository"] == "allenai/social_i_qa":
            with pending.open("w", encoding="utf-8", newline="\n") as stream:
                for batch in pq.ParquetFile(source).iter_batches():
                    for row in batch.to_pylist():
                        print(json.dumps(row, ensure_ascii=False), file=stream)
        else:
            shutil.copyfile(source, pending)
        if sha256(pending) != entry["sha256"]:
            raise ValueError(f"Prepared file failed SHA-256 verification: {target}")
        pending.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "datasets")
    root = parser.parse_args().output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    with tempfile.TemporaryDirectory(prefix=".downloads-", dir=root) as temp_dir:
        for entry in entries:
            prepare_entry(entry, root, temp_dir)
            print(f"Verified {entry['file']}", flush=True)
    manifest_target = root / "huggingface-manifest.json"
    if not manifest_target.exists() or manifest_target.read_bytes() != MANIFEST.read_bytes():
        shutil.copyfile(MANIFEST, manifest_target)


if __name__ == "__main__":
    main()
