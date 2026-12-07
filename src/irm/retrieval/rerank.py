"""Cross-encoder reranking (Week 3 - mandatory component of the proposal).

Bi-encoders (dense) and BM25 score query and passage independently; a cross-encoder reads the
(query, passage) pair together and is far more precise, but too slow to run on the whole corpus.
So: hybrid retrieval proposes the top-N fused candidates (default 50), the cross-encoder re-scores
only those, and the best k go to the answer model.

Models (sentence-transformers CrossEncoder, CPU is enough for 50 pairs per query):
  ms-marco  cross-encoder/ms-marco-MiniLM-L-6-v2   22M params, fast - default
  bge       BAAI/bge-reranker-base                  278M params, slower, multilingual
"""
from __future__ import annotations

import os
from functools import lru_cache

RERANKERS = {"ms-marco": "cross-encoder/ms-marco-MiniLM-L-6-v2", "bge": "BAAI/bge-reranker-base"}
DEFAULT_RERANKER = os.getenv("RERANKER_MODEL", "ms-marco")


@lru_cache(maxsize=2)
def _model(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKERS.get(name, name), max_length=512)


class CrossEncoderReranker:
    """Re-score (query, chunk text) pairs and return chunk ids best-first."""

    def __init__(self, name: str = DEFAULT_RERANKER):
        self.name = name
        self.model_id = RERANKERS.get(name, name)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in _model(self.name).predict([(query, t) for t in texts], batch_size=32)]

    def rerank(self, query: str, ids: list[str], texts: list[str]) -> list[tuple[str, float]]:
        return sorted(zip(ids, self.scores(query, texts)), key=lambda x: -x[1])
