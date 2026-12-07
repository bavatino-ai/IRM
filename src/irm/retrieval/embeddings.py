"""Embedding providers behind one interface.

gemini  Gemini API embeddings (baseline in the proposal)            - needs GEMINI_API_KEY
bge     open-source BAAI/bge-small-en-v1.5 via sentence-transformers - needs Hugging Face download once
lsa     TF-IDF + truncated SVD, fitted locally                         - offline fallback used to build
        and verify the index pipeline when no API key / model download is available. It is a
        lexical-semantic baseline, not a candidate for the final system.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import joblib
import numpy as np

from .. import config


class Embedder(ABC):
    name = "base"
    dim = 0

    def fit(self, texts: list[str]) -> "Embedder":
        return self

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray: ...


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n == 0, 1, n)


class LSAEmbedder(Embedder):
    name = "lsa"

    def __init__(self, dim: int = 256, path=config.INDEX_DIR / "lsa.joblib"):
        self.dim, self.path, self.pipe = dim, path, None

    def fit(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        self.pipe = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, token_pattern=r"[A-Za-z0-9#.+]+"),
            TruncatedSVD(n_components=self.dim, random_state=config.SEED))
        self.pipe.fit(texts)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipe, self.path)
        return self

    def _ensure(self):
        if self.pipe is None:
            self.pipe = joblib.load(self.path)

    def embed_documents(self, texts):
        self._ensure()
        return _l2(self.pipe.transform(texts))

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class GeminiEmbedder(Embedder):
    """Gemini API embeddings with an on-disk cache.

    Free tier: every text in a batch counts as one request, max 100 per minute (plus a daily cap), so
    the 2,509-chunk corpus is embedded in paced batches of 90 and each vector is cached by text hash.
    An interrupted build (quota) resumes from the cache on the next run instead of starting over.
    """
    name = "gemini"

    def __init__(self, model: str = config.GEMINI_EMBED_MODEL, batch: int = 90, client=None,
                 cache_path=config.INDEX_DIR / "gemini_embedding_cache.joblib", per_minute: int = 90):
        self.model, self.batch, self._client = model, batch, client
        self.cache_path, self.per_minute = cache_path, per_minute
        self.cache: dict[str, list[float]] = joblib.load(cache_path) if cache_path.exists() else {}

    @property
    def client(self):
        if self._client is None:
            from ..llm.gemini_client import make_client
            self._client = make_client()
        return self._client

    def _key(self, text: str, task: str) -> str:
        import hashlib
        return hashlib.sha256(f"{self.model}|{task}|{text}".encode()).hexdigest()[:24]

    def _embed(self, texts, task):
        import time
        from google.genai import types
        from ..llm.gemini_client import QuotaExhausted, classify
        todo = [t for t in dict.fromkeys(texts) if self._key(t, task) not in self.cache]
        for i in range(0, len(todo), self.batch):
            part = todo[i:i + self.batch]
            t0 = time.monotonic()
            for attempt in range(4):
                try:
                    r = self.client.models.embed_content(model=self.model, contents=part,
                                                         config=types.EmbedContentConfig(task_type=task))
                    break
                except Exception as e:  # noqa: BLE001
                    action, wait = classify(e)
                    if action == "abort" or attempt == 3:
                        joblib.dump(self.cache, self.cache_path)       # keep progress for the next run
                        raise QuotaExhausted(f"embedding stopped with {len(self.cache)} cached: {e}"[:300]) from e
                    if action == "fail":
                        raise
                    time.sleep(wait)
            self.cache.update({self._key(t, task): e.values for t, e in zip(part, r.embeddings)})
            joblib.dump(self.cache, self.cache_path)
            if i + self.batch < len(todo):                           # stay under the per-minute limit
                time.sleep(max(0.0, 61.0 * len(part) / self.per_minute - (time.monotonic() - t0)))
        return _l2(np.asarray([self.cache[self._key(t, task)] for t in texts], dtype=np.float32))

    def embed_documents(self, texts):
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text):
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class BGEEmbedder(Embedder):
    name = "bge"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model: str = config.BGE_EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32)

    def embed_query(self, text):
        return self.model.encode([self.QUERY_PREFIX + text], normalize_embeddings=True)[0]


def get_embedder(name: str) -> Embedder:
    return {"lsa": LSAEmbedder, "gemini": GeminiEmbedder, "bge": BGEEmbedder}[name]()
