import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from offline_utils import resolve_project_path


class DenseEncoder:
    def __init__(self, path, device):
        directory = resolve_project_path(path)
        if not Path(directory).is_dir():
            raise FileNotFoundError(f"Embedding model directory missing: {directory}. Set --embedding-model.")
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, texts, batch_size=32):
        batches = []
        for start in range(0, len(texts), batch_size):
            inputs = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                    max_length=256, return_tensors="pt").to(self.device)
            hidden = self.model(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            batches.append(normalize(pooled, dim=1).cpu().numpy())
        return np.concatenate(batches)


class RetrievalIndex:
    def __init__(self, source, method, encoder=None):
        self.source = source
        self.method = method
        self.encoder = encoder
        texts = [example.text for example in source]
        self.vectorizer = CountVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        self.counts = self.vectorizer.fit_transform(texts)
        self.transformer = TfidfTransformer()
        self.tfidf = self.transformer.fit_transform(self.counts)
        self.bm25 = self._bm25_weights() if method == "bm25" else None
        self.embeddings = encoder.encode(texts) if encoder else None
        self.graph = self._graph_weights() if method == "graph" else None
        self._rank_cache = lru_cache(maxsize=4096)(self._rank)

    def _bm25_weights(self):
        counts = self.counts.tocoo()
        lengths = np.asarray(self.counts.sum(axis=1)).ravel()
        document_frequency = np.bincount(counts.col, minlength=counts.shape[1])
        idf = np.log1p((counts.shape[0] - document_frequency + 0.5) / (document_frequency + 0.5))
        k1, b = 1.5, 0.75
        saturation = k1 * (1 - b + b * lengths[counts.row] / max(1.0, lengths.mean()))
        values = idf[counts.col] * counts.data * (k1 + 1) / (counts.data + saturation)
        return sparse.csr_matrix((values, (counts.row, counts.col)), shape=counts.shape)

    def _graph_weights(self):
        source_rows, neighbors, values = [], [], []
        for start in range(0, len(self.source), 128):
            block = (self.tfidf[start:start + 128] @ self.tfidf.T).tocsr()
            for offset in range(block.shape[0]):
                row = block.getrow(offset)
                indices = np.lexsort((row.indices, -row.data))
                indices = [i for i in indices if row.indices[i] != start + offset][:8]
                if indices:
                    weights = row.data[indices]
                    values.extend(weights / weights.sum())
                    source_rows.extend([start + offset] * len(indices))
                    neighbors.extend(row.indices[indices])
        return sparse.csr_matrix((values, (source_rows, neighbors)), shape=(len(self.source), len(self.source)))

    def rank(self, target, limit, seed=42, disabled=False, excluded=frozenset()):
        return self._rank_cache(target.id, target.text, limit, seed, disabled, excluded)

    def _rank(self, target_id, text, limit, seed, disabled, excluded):
        eligible = np.array([i for i, item in enumerate(self.source) if item.key not in excluded], dtype=int)
        if disabled:
            hashed = lambda i: hashlib.sha256(f"{seed}:{target_id}:{self.source[i].id}".encode()).digest()
            return tuple(sorted(eligible.tolist(), key=hashed)[:limit]), {}
        query = self.vectorizer.transform([text])
        lexical = (self.transformer.transform(query) @ self.tfidf.T).toarray().ravel()
        if self.method == "bm25":
            scores = (query.sign() @ self.bm25.T).toarray().ravel()
        elif self.method == "graph":
            scores = 0.75 * lexical + 0.25 * np.asarray(lexical @ self.graph).ravel()
        elif self.method in {"dense", "hybrid", "hybrid_mmr"}:
            dense = self.embeddings @ self.encoder.encode([text])[0]
            scores = dense if self.method == "dense" else reciprocal_rank(lexical) + reciprocal_rank(dense)
        else:
            scores = lexical
        ranked = eligible[np.lexsort((eligible, -scores[eligible]))]
        if self.method == "hybrid_mmr":
            ranked = self._mmr(ranked[:max(limit * 4, limit)], scores, limit)
        subset = ranked[:limit].tolist()
        return tuple(subset), {i: float(scores[i]) for i in subset}

    def _mmr(self, pool, scores, limit):
        if not len(pool):
            return pool
        embeddings = self.embeddings[pool]
        relevance = scores[pool]
        relevance = (relevance - relevance.min()) / max(float(np.ptp(relevance)), 1e-12)
        penalty = np.zeros(len(pool))
        chosen = []
        for _ in range(min(limit, len(pool))):
            index = int(np.argmax(0.7 * relevance - 0.3 * penalty))
            chosen.append(pool[index])
            relevance[index] = -np.inf
            penalty = np.maximum(penalty, embeddings @ embeddings[index])
        return np.array(chosen)

    def redundancy(self, selection):
        if len(selection) < 2:
            return 0.0
        selection = list(selection)
        matrix = self.tfidf[selection]
        pairs = (matrix @ matrix.T).toarray()[np.triu_indices(len(selection), 1)]
        return float(pairs.mean())

    def novelties(self, selection, candidates):
        if not selection:
            return np.ones(len(candidates))
        pairwise = (self.tfidf[list(selection)] @ self.tfidf[list(candidates)].T).toarray()
        return 1.0 - pairwise.max(axis=0)

    def novelty(self, selection, candidate):
        return float(self.novelties(selection, [candidate])[0])


def reciprocal_rank(scores):
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(len(scores))
    return 1.0 / (61 + ranks)
