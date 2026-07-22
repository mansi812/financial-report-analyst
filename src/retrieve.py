"""Hybrid retrieval + reranking.

Why hybrid for finance?
  * **Vector search** captures meaning ("profitability", "top line").
  * **BM25 keyword search** nails exact terms that vectors often miss —
    tickers, line-item names ("deferred revenue"), and specific figures.
We merge both with Reciprocal Rank Fusion, then a **cross-encoder reranker**
re-scores the merged candidates for precision before they reach the LLM.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from . import config
from .index import VectorIndex, load_chunks


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, vector_index: VectorIndex | None = None):
        self.vindex = vector_index or VectorIndex()
        self.chunks = load_chunks()
        self._by_id = {c["id"]: c for c in self.chunks}
        self._bm25 = BM25Okapi([_tokenize(c["text"]) for c in self.chunks]) \
            if self.chunks else None
        self._reranker = CrossEncoder(config.RERANK_MODEL)

    # -- individual retrievers --------------------------------------------
    def _bm25_hits(self, question: str, k: int) -> list[str]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(_tokenize(question))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.chunks[i]["id"] for i in ranked[:k]]

    def _vector_hits(self, question: str, k: int) -> list[str]:
        return [h["id"] for h in self.vindex.query(question, k)]

    # -- fusion + rerank ---------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None) -> list[dict]:
        top_k = top_k or config.TOP_K
        cand_k = config.CANDIDATES_K

        vector_ids = self._vector_hits(question, cand_k)
        bm25_ids = self._bm25_hits(question, cand_k)

        # Reciprocal Rank Fusion.
        fused: dict[str, float] = {}
        for ids in (vector_ids, bm25_ids):
            for rank, _id in enumerate(ids):
                fused[_id] = fused.get(_id, 0.0) + 1.0 / (config.RRF_K + rank + 1)
        candidate_ids = sorted(fused, key=fused.get, reverse=True)[:cand_k]
        candidates = [self._by_id[i] for i in candidate_ids if i in self._by_id]
        if not candidates:
            return []

        # Cross-encoder rerank for final precision.
        pairs = [(question, c["text"]) for c in candidates]
        rerank_scores = self._reranker.predict(pairs)
        for c, s in zip(candidates, rerank_scores):
            c["rerank_score"] = float(s)
        reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
        return reranked[:top_k]

    def retrieve_multi(self, subqueries: list[str],
                       top_k: int | None = None) -> list[dict]:
        """Retrieve for several sub-queries and merge, guaranteeing each is
        represented. Used for comparative/multi-part questions so evidence for
        every entity makes it into the context."""
        top_k = top_k or config.TOP_K
        if len(subqueries) <= 1:
            return self.retrieve(subqueries[0], top_k=top_k)

        per = max(2, -(-top_k // len(subqueries)))  # ceil division
        merged: dict[str, dict] = {}
        for sq in subqueries:
            for hit in self.retrieve(sq, top_k=per):
                # keep the best rerank score seen for a given chunk
                if hit["id"] not in merged or \
                        hit["rerank_score"] > merged[hit["id"]]["rerank_score"]:
                    merged[hit["id"]] = hit
        return sorted(merged.values(), key=lambda c: c["rerank_score"], reverse=True)
