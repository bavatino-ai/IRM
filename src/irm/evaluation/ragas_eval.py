"""Ragas evaluation of generated answers (first run Week 3, final run Week 4).

Metrics (proposal targets): Faithfulness >= 0.85 (groundedness), ResponseRelevancy >= 0.80
(answer relevance), ContextRelevance >= 0.80 (context relevance).

Evaluator LLM: Gemma 4 through the project's LlamaIndex adapter (`rag.llm.GeminiLLM`, cached and
paced) - an open-weight model family that is not the Gemini answer model, free on the Gemini API.
Embeddings (ResponseRelevancy): local BGE (BAAI/bge-small-en-v1.5) - no API quota.
Input: the answer-evaluation table (one row per question, with the contexts the answer model saw).
Guardrail refusals are excluded: Ragas scores retrieval answers, refusals are scored separately.
"""
from __future__ import annotations

import json

import pandas as pd
from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import PrivateAttr

from .. import config


class BGEEmbedding(BaseEmbedding):
    """Minimal LlamaIndex embedding over the project's BGE model (wrapped for Ragas)."""

    _emb = PrivateAttr()

    def __init__(self, **kw):
        super().__init__(model_name=config.BGE_EMBED_MODEL, **kw)
        from ..retrieval.embeddings import BGEEmbedder
        self._emb = BGEEmbedder()

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._emb.embed_query(query).tolist()

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._emb.embed_documents([text])[0].tolist()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)


def run(answers: pd.DataFrame, llm_model: str = config.RAGAS_LLM_MODEL, max_workers: int = 6) -> tuple[pd.DataFrame, dict]:
    """Score every non-refused 'answer' row; returns per-question scores and their means."""
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LlamaIndexEmbeddingsWrapper
    from ragas.llms import LlamaIndexLLMWrapper
    from ragas.metrics import ContextRelevance, Faithfulness, ResponseRelevancy
    from ragas.run_config import RunConfig
    from ..rag.llm import GeminiLLM

    rows = answers[(answers.expected == "answer") & answers.answer.notna()
                   & ~answers.route.astype(str).str.startswith("guard")].copy()
    samples = [{"user_input": r.query, "response": r.answer, "retrieved_contexts": json.loads(r.contexts)}
               for r in rows.itertuples()]
    llm = LlamaIndexLLMWrapper(GeminiLLM(model=llm_model, prompt_version="ragas", max_retries=8))
    emb = LlamaIndexEmbeddingsWrapper(BGEEmbedding())
    metrics = [Faithfulness(), ResponseRelevancy(strictness=1), ContextRelevance()]
    res = evaluate(EvaluationDataset.from_list(samples), metrics=metrics, llm=llm, embeddings=emb,
                   run_config=RunConfig(max_workers=max_workers, timeout=600, max_retries=6), show_progress=False)
    scores = res.to_pandas()
    scores.insert(0, "qid", rows.qid.values)
    scores.insert(1, "category", rows.category.values)
    cols = [c for c in scores.columns if c in ("faithfulness", "answer_relevancy", "nv_context_relevance")]
    summary = {"samples": len(scores), "evaluator_llm": llm_model, "embeddings": config.BGE_EMBED_MODEL,
               **{c: (round(float(scores[c].mean()), 3) if scores[c].notna().any() else None) for c in cols},
               "nan_scores": {c: int(scores[c].isna().sum()) for c in cols}}
    return scores, summary
