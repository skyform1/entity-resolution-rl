"""Candidate generation ("blocking"): the retrieval step that keeps pairwise comparison tractable.

Comparing every record with every other is O(n^2). Hybrid retrieval returns the top-k likely duplicates per
record; only those go to the model. Reported metrics: recall@k (did the true match survive?) and
reduction ratio (how much work was saved). Same playbook as RAG retrieval evals.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(s: str) -> list[str]:
    return TOKEN.findall(s.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = sum(map(len, self.toks)) / max(len(self.toks), 1)
        df = Counter(t for doc in self.toks for t in set(doc))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.inv: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(self.toks):
            for t, tf in Counter(doc).items():
                self.inv[t].append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.toks))
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.inv[t]:
                dl = len(self.toks[i])
                s[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


class HybridBlocker:
    """BM25 + optional dense embeddings, fused with reciprocal rank fusion (RRF)."""

    def __init__(self, docs: list[str], embedder=None, rrf_k: int = 60):
        self.docs = docs
        self.bm25 = BM25(docs)
        self.rrf_k = rrf_k
        self.embedder = embedder  # any callable list[str] -> np.ndarray (e.g. sentence-transformers .encode)
        self.emb = None
        if embedder is not None:
            e = np.asarray(embedder(docs), dtype=np.float32)
            self.emb = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)

    def _rrf(self, rankings: list[np.ndarray]) -> np.ndarray:
        fused = np.zeros(len(self.docs))
        for order in rankings:
            for rank, idx in enumerate(order):
                fused[idx] += 1.0 / (self.rrf_k + rank + 1)
        return fused

    def query(self, text: str, k: int = 10, exclude: int | None = None) -> list[int]:
        rankings = [np.argsort(-self.bm25.scores(text))]
        if self.emb is not None:
            q = np.asarray(self.embedder([text]), dtype=np.float32)[0]
            q /= np.linalg.norm(q) + 1e-9
            rankings.append(np.argsort(-(self.emb @ q)))
        fused = self._rrf(rankings)
        if exclude is not None:
            fused[exclude] = -1
        return [int(i) for i in np.argsort(-fused)[:k]]


def recall_at_k(blocker: HybridBlocker, queries: list[str], gold: list[int], k: int) -> float:
    hits = sum(g in blocker.query(q, k) for q, g in zip(queries, gold))
    return hits / max(len(queries), 1)


def reduction_ratio(n_left: int, n_right: int, k: int) -> float:
    return 1 - (n_left * k) / max(n_left * n_right, 1)
