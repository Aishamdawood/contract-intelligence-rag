"""Search indexes: BM25 (lexical), LSA (latent semantic) and hybrid (reciprocal rank fusion).

Statistics (document frequencies, the LSA basis) are computed over the chunks the user may read,
so even index statistics cannot leak the existence or content of restricted documents.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .textproc import tokenize

K1, B, RRF_K, LSA_DIMS = 1.5, 0.75, 60, 24


@dataclass(frozen=True)
class Hit:
    chunk: dict
    score: float
    rank: int


class View:
    """An index over one set of readable chunks."""

    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self.tokens = [tokenize(c["title"] + " " + c["text"]) for c in chunks]
        self.n = len(chunks)
        df: Counter = Counter()
        for toks in self.tokens:
            df.update(set(toks))
        self.vocab = {w: i for i, w in enumerate(sorted(df))}
        self.df = df
        self.idf = {w: math.log(1 + (self.n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.lengths = np.array([len(t) for t in self.tokens], dtype=float)
        self.avgdl = float(self.lengths.mean()) if self.n else 0.0
        self.tf = [Counter(t) for t in self.tokens]
        # LSA: sublinear tf-idf, row-normalised, truncated SVD
        x = np.zeros((self.n, len(self.vocab)))
        for i, tf in enumerate(self.tf):
            for w, c in tf.items():
                x[i, self.vocab[w]] = (1 + math.log(c)) * self.idf[w]
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.where(norms == 0, 1, norms)
        k = min(LSA_DIMS, min(x.shape) - 1) if min(x.shape) > 1 else 1
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        self.basis = vt[:k].T  # vocab x k
        self.docvecs = x @ self.basis

    def coverage(self, query: str) -> float:
        terms = tokenize(query)
        return sum(t in self.vocab for t in terms) / len(terms) if terms else 0.0

    def bm25(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n)
        for term in set(tokenize(query)):
            if term not in self.idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if f:
                    scores[i] += (
                        self.idf[term]
                        * f
                        * (K1 + 1)
                        / (f + K1 * (1 - B + B * self.lengths[i] / self.avgdl))
                    )
        return scores

    def lsa(self, query: str) -> np.ndarray:
        q = np.zeros(len(self.vocab))
        for term, c in Counter(tokenize(query)).items():
            if term in self.vocab:
                q[self.vocab[term]] = (1 + math.log(c)) * self.idf[term]
        if not q.any():
            return np.zeros(self.n)
        qv = q @ self.basis
        denom = np.linalg.norm(self.docvecs, axis=1) * np.linalg.norm(qv)
        return np.divide(self.docvecs @ qv, denom, out=np.zeros(self.n), where=denom > 0)

    def search(self, query: str, method: str = "hybrid", k: int = 10) -> list[Hit]:
        if method == "bm25":
            scores = self.bm25(query)
        elif method == "lsa":
            scores = self.lsa(query)
        elif method == "hybrid":
            scores = np.zeros(self.n)
            for part in (self.bm25(query), self.lsa(query)):
                if part.any():
                    for rank, i in enumerate(np.argsort(-part, kind="stable")):
                        scores[i] += 1 / (RRF_K + rank + 1)
        else:
            raise ValueError(f"unknown method '{method}'")
        order = [i for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:k]
        return [Hit(self.chunks[i], float(scores[i]), r + 1) for r, i in enumerate(order)]


class Index:
    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        self._views: dict[tuple[str, ...], View] = {}

    def view(self, allowed: list[dict]) -> View:
        key = tuple(sorted(c["id"] for c in allowed))
        if key not in self._views:
            self._views[key] = View(sorted(allowed, key=lambda c: c["id"]))
        return self._views[key]
