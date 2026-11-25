"""Employee-level retrieval metrics: Hit@k, MRR@k, Recall@k (chunks are rolled up to employees).

Modes compared (Week 3-4):
  dense / sparse / hybrid             - Week 2 baselines
  dense_rerank / hybrid_rerank        - + cross-encoder reranking of the top-50 candidates
  routed                              - the final assistant: structured questions go to the SQL tool,
                                        everything else to hybrid + rerank
"""
from __future__ import annotations

import time

import pandas as pd

BASE_MODES = ("dense", "sparse", "hybrid")


def rollup(chunk_ids: list[str]) -> list[int]:
    """Chunk ids ('20003-skills-0-0') -> employee codes in first-seen order."""
    seen, out = set(), []
    for cid in chunk_ids:
        c = int(cid.split("-")[0])
        if c not in seen:
            seen.add(c); out.append(c)
    return out


def metrics(ranked_codes: list[int], relevant: set[int], k: int) -> dict:
    top = ranked_codes[:k]
    hit = any(c in relevant for c in top)
    rr = next((1.0 / i for i, c in enumerate(top, 1) if c in relevant), 0.0)
    # recall is capped by k so a query with 50 relevant employees can still reach 1.0
    recall = len(relevant & set(top)) / min(len(relevant), k) if relevant else 0.0
    return {f"hit@{k}": float(hit), f"mrr@{k}": rr, f"recall@{k}": recall}


def ranked_codes(retriever, mode: str, query: str, sql_tool=None) -> tuple[list[int], str]:
    """Employee ranking for one mode; returns (codes, route used)."""
    if mode == "routed":
        if sql_tool is not None and (res := sql_tool.run(query)) is not None:
            return res.codes, res.tool
        mode = "hybrid_rerank" if retriever.reranker is not None else "hybrid"
    return rollup(getattr(retriever, mode)(query, k=100)), mode


def evaluate(retriever, queries: list[dict], categories: list[str], k_hit: int = 5, k_rec: int = 10,
             modes: tuple[str, ...] = BASE_MODES, sql_tool=None) -> pd.DataFrame:
    rows = []
    for q in queries:
        if q["category"] not in categories or not q["relevant_codes"]:
            continue
        rel = set(q["relevant_codes"])
        for mode in modes:
            t0 = time.perf_counter()
            codes, route = ranked_codes(retriever, mode, q["query"], sql_tool)
            rows.append({"qid": q["qid"], "category": q["category"], "mode": mode, "route": route,
                         "gt_size": len(rel), f"hit@{k_hit}": metrics(codes, rel, k_hit)[f"hit@{k_hit}"],
                         **{k: v for k, v in metrics(codes, rel, k_rec).items() if not k.startswith("hit")},
                         "latency_s": round(time.perf_counter() - t0, 3)})
    return pd.DataFrame(rows)
