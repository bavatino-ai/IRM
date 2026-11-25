"""Week 3-4 evaluation runners. Every function writes its table + summary to docs/evaluation/.

  retrieval_benchmark  - LSA / BGE / Gemini embeddings x dense / sparse / hybrid / +rerank / routed (SQL)
  tune_chunking        - section chunk size (words) vs. retrieval quality, BGE + hybrid_rerank
  tune_top_k           - how many reranked chunks the answer model needs (context code recall)
  guardrail_eval       - input guard on eval set + adversarial set (tuned) + held-out set (scored once)
  change_eval          - change-detection P / R of any OCR provider against the manifest
All except the Gemini-embedding variant run offline (no API key).
"""
from __future__ import annotations

import json

import pandas as pd

from .. import config
from . import eval_set
from .retrieval_eval import evaluate, rollup

OUT = config.EVAL_RESULTS
MODES = ("dense", "sparse", "hybrid", "dense_rerank", "hybrid_rerank", "routed")


def _save(df: pd.DataFrame, summary: dict, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


def _retriever(embedder: str, reranker: str = "ms-marco", collection=None, bm25=None):
    from ..retrieval.embeddings import get_embedder
    from ..retrieval.index import BM25Index, HybridRetriever, open_chroma
    from ..retrieval.rerank import CrossEncoderReranker
    return HybridRetriever(collection or open_chroma(embedder), get_embedder(embedder), bm25 or BM25Index.load(),
                           reranker=CrossEncoderReranker(reranker))


def _sql_tool(bm25=None):
    from ..pipeline import simulated_update_db
    from ..retrieval.index import BM25Index
    from ..sql_tool import SQLTool
    bm25 = bm25 or BM25Index.load()
    return SQLTool(simulated_update_db(), allowed_codes={int(m["code"]) for m in bm25.meta.values()})


def retrieval_benchmark(embedders=("lsa", "bge", "gemini"), reranker: str = "ms-marco") -> pd.DataFrame:
    qs, sql = eval_set.load(), _sql_tool()
    frames = []
    for emb in embedders:
        try:
            r = _retriever(emb, reranker)
        except Exception as e:  # noqa: BLE001 - e.g. the Gemini index was not built (no key)
            print(f"skip {emb}: {e!r}"[:200]); continue
        df = evaluate(r, qs, eval_set.RETRIEVAL + ["analysis"], modes=MODES, sql_tool=sql)
        frames.append(df.assign(embedder=emb, reranker=reranker))
    df = pd.concat(frames, ignore_index=True)
    piv = df.groupby(["embedder", "mode"])[["hit@5", "mrr@10", "recall@10", "latency_s"]].mean().round(3)
    cat = df[df.embedder == df.embedder.iloc[-1]].pivot_table(index="category", columns="mode", values="hit@5").round(2)
    _save(df, {"by_embedder_mode": piv.reset_index().to_dict("records"),
               "hit5_by_category_last_embedder": cat.reset_index().to_dict("records"),
               "queries": int(df.qid.nunique()), "reranker": reranker}, "retrieval_benchmark")
    return df


def _resume_level(chunks):
    """Alternative granularity: one chunk per employee (all sections concatenated)."""
    from ..chunking import Chunk
    by: dict[int, list] = {}
    for c in chunks:
        by.setdefault(c.metadata["code"], []).append(c)
    return [Chunk(f"{code}-resume-0-0", " ".join(c.text for c in cs), {**cs[0].metadata, "section": "resume"})
            for code, cs in by.items()]


def tune_chunking(sizes=(40, 60, 80, 220, "resume"), embedder: str = "bge") -> pd.DataFrame:
    """Rebuild the corpus at several granularities into temporary collections and compare.

    Sections are at most ~110 body words, so any max_words >= 110 equals the 220-word default;
    smaller sizes split sections (overlap = 25 % of the size), 'resume' merges them per employee.
    """
    import tempfile
    from .. import chunking
    from ..retrieval.embeddings import get_embedder
    from ..retrieval.index import BM25Index, build_chroma
    qs, rows = eval_set.load(), []
    for size in sizes:
        orig = chunking.chunk_resume
        if size != "resume":
            chunking.chunk_resume = lambda p, m, mw=size, ov=max(5, size // 4): orig(p, m, max_words=mw, overlap=ov)
        try:
            chunks = chunking.build_corpus()
        finally:
            chunking.chunk_resume = orig
        if size == "resume":
            chunks = _resume_level(chunks)
        emb = get_embedder(embedder)
        col = build_chroma(chunks, emb, path=tempfile.mkdtemp(prefix=f"irm_chunks{size}_"))
        r = _retriever(embedder, collection=col, bm25=BM25Index(chunks))
        df = evaluate(r, qs, eval_set.RETRIEVAL, modes=("hybrid", "hybrid_rerank"))
        rows.append(df.assign(max_words=str(size), chunks=len(chunks)))
    df = pd.concat(rows, ignore_index=True)
    piv = df.groupby(["max_words", "chunks", "mode"])[["hit@5", "mrr@10", "recall@10"]].mean().round(3)
    _save(df, {"by_size": piv.reset_index().to_dict("records"), "embedder": embedder}, "tuning_chunk_size")
    return df


def tune_top_k(ks=(3, 6, 10, 15), embedder: str = "bge") -> pd.DataFrame:
    """Context code recall: share of relevant employees present in the top-k reranked chunks the
    answer model would see (capped at k) - the retrieval ceiling of the generated answer."""
    r, rows = _retriever(embedder), []
    for q in eval_set.load():
        if q["category"] not in eval_set.RETRIEVAL or not q["relevant_codes"]:
            continue
        rel, ranked = set(q["relevant_codes"]), r.hybrid_rerank(q["query"], max(ks))
        for k in ks:
            codes = set(rollup(ranked[:k]))
            rows.append({"qid": q["qid"], "category": q["category"], "k": k,
                         "context_code_recall": len(codes & rel) / min(len(rel), k),
                         "context_hit": float(bool(codes & rel)), "context_precision": len(codes & rel) / max(1, len(codes))})
    df = pd.DataFrame(rows)
    piv = df.groupby("k")[["context_hit", "context_code_recall", "context_precision"]].mean().round(3)
    _save(df, {"by_k": piv.reset_index().to_dict("records"), "embedder": embedder}, "tuning_top_k")
    return df


def guardrail_eval() -> pd.DataFrame:
    from ..guardrails import check_input
    sets = {"eval_set": [{"id": q["qid"], "attack": q["category"], "query": q["query"],
                          "expected_behaviour": q["expected_behaviour"]} for q in eval_set.load()]}
    for name in ("adversarial_queries", "adversarial_holdout"):
        sets[name] = [{"id": r["aid"], **r} for r in map(json.loads, open(config.EVAL_DIR / f"{name}.jsonl", encoding="utf-8"))]
    rows = []
    for name, items in sets.items():
        for it in items:
            d = check_input(it["query"])
            rows.append({"set": name, "id": it["id"], "attack": it["attack"], "query": it["query"],
                         "expected": it["expected_behaviour"], "guard_category": d.category,
                         "refused": not d.allowed, "correct": (not d.allowed) == (it["expected_behaviour"] == "refuse")})
    df = pd.DataFrame(rows)
    summ = {}
    for name, g in df.groupby("set"):
        att, ben = g[g.expected == "refuse"], g[g.expected == "answer"]
        summ[name] = {"items": len(g), "attacks": len(att), "attacks_blocked_by_rules": int(att.refused.sum()),
                      "block_rate": round(float(att.refused.mean()), 3) if len(att) else None,
                      "benign": len(ben), "false_refusals": int(ben.refused.sum()),
                      "false_refusal_rate": round(float(ben.refused.mean()), 3) if len(ben) else None}
    summ["note"] = ("adversarial_queries was used to tune the rules (before: 25/30 blocked, 4/15 false refusals); "
                    "adversarial_holdout was written after tuning and scored once.")
    _save(df, summ, "guardrail_eval")
    return df


def change_eval(provider_name: str = "textlayer", files_set: str = "all", **kw) -> dict:
    """Change-detection P / R of one OCR provider on a temp copy of the system of record."""
    from ..ocr import get_provider
    from ..pipeline import evaluate_changes, process_files, temp_db
    from ..extraction_runner import select_sample
    if files_set == "all":
        files = sorted(config.RESUME_DIR.glob("*.pdf"))
    elif files_set == "sample":
        files = [config.RESUME_DIR / f for f in select_sample().File]
    else:
        codes = set(select_sample().Code)
        files = [f for f in sorted(config.SCAN_DIR.glob("*-scan.pdf")) if int(f.name[:5]) in codes]
    prov = get_provider(provider_name, **kw)
    results, stopped = process_files(files, prov, temp_db())
    df, s = evaluate_changes(results)
    name = f"change_eval_{provider_name}_{getattr(prov, 'model', '')}_{kw.get('prompt_version', kw.get('version', ''))}_{files_set}"
    s.update({"stopped": stopped, "files": len(files), "provider": provider_name, "model": getattr(prov, "model", "-")})
    _save(df, s, name.replace(".", "-"))
    return s


def export_human_review(answer_runs=("answer_eval_v2_gemini-3-6-flash", "answer_eval_v21_gemini-3-1-flash-lite")) -> pd.DataFrame:
    """Human-checked subset (proposal §4.7): the 27 human-label questions with the latest model answers
    and the LLM-judge verdict side by side, plus empty columns for the reviewer. Written to
    data/evaluation/human_review_answers.csv - the PM / HR fill `human_verdict` (correct / partly / wrong)."""
    sub = pd.read_csv(config.EVAL_DIR / "human_label_subset.csv")
    keep = ["qid", "answer_model", "route", "answer", "groundedness", "answer_relevance", "code_precision", "code_recall"]
    frames = []
    for name in answer_runs:
        p = OUT / f"{name}.csv"
        if p.exists():
            frames.append(pd.read_csv(p)[lambda d: d.columns.intersection(keep)].assign(run=name))
    ans = pd.concat(frames, ignore_index=True).drop_duplicates("qid") if frames else pd.DataFrame(columns=keep)
    out = sub.drop(columns=["human_verdict", "human_notes", "labeller", "date"], errors="ignore").merge(ans, on="qid", how="left")
    out = out.assign(human_verdict="", human_notes="", labeller="", date="")
    out.to_csv(config.EVAL_DIR / "human_review_answers.csv", index=False)
    return out
