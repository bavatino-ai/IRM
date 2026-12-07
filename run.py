"""IRM command-line entry point.

Week 1
  python run.py check-apis                         # call Gemini + Claude once, write docs/evaluation/model_pins.json
  python run.py sample                             # 20-resume stratified sample + human-check sheet
  python run.py baseline                           # workload stats + HR timing sheet
  python run.py rules-baseline                     # non-LLM text-layer reference (v1 / v2), all 281 resumes
  python run.py extract --provider gemini --model gemini-2.5-flash --prompt v1 --set sample
  python run.py compare-tiers --prompt v1          # every GEMINI_OCR_CANDIDATES model on the sample
  python run.py before-after --model <selected>    # prompt v1 vs v2 on the sample (+ issue-log input)
Week 2
  python run.py eda | scans | build-db | index --embedder lsa|gemini|bge | eval-set | retrieval-check
  python run.py week1 | week2                      # offline steps of each week, end to end
Weeks 3-4 (Version 2)
  python run.py process --provider gemini --set sample      # annual update: extract -> match -> propose changes
  python run.py review [--approve all|ids --reviewer NAME]  # HR review queue + audit trail
  python run.py ask "Who has 5+ years of Golang?"           # guardrail -> SQL / hybrid + rerank -> cited answer
  python run.py change-eval | guardrail-eval | retrieval-bench | tune     # offline evaluations
  python run.py answer-eval --version v1|v2 ; python run.py ragas <answer-eval name>   # need GEMINI_API_KEY
  python run.py week34                                      # all offline Week 3-4 steps
  streamlit run app/streamlit_app.py                        # pilot UI
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from irm import config  # noqa: E402


def _files(which: str) -> list[Path]:
    from irm.extraction_runner import select_sample
    if which == "all":
        return sorted(config.RESUME_DIR.glob("*.pdf"))
    if which == "sample":
        return [config.RESUME_DIR / f for f in select_sample().File]
    if which == "scan":
        return sorted(config.SCAN_DIR.glob("*-scan.pdf"))
    if which == "sample-scan":
        codes = set(select_sample().Code)
        return [f for f in sorted(config.SCAN_DIR.glob("*-scan.pdf")) if int(f.name[:5]) in codes]
    raise SystemExit(f"unknown set {which}")


def _print(obj):
    print(json.dumps(obj, indent=2, default=str))


def cmd_check_apis(a):
    from irm.llm.clients import check_all
    _print(check_all())


def cmd_sample(a):
    import pandas as pd
    from irm.extraction_runner import select_sample
    from irm.ground_truth import expected_for, load_manifest, load_profile
    s = select_sample(a.n)
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    s.to_csv(config.EVAL_DIR / "week1_sample_20.csv", index=False)
    prof, man, rows = load_profile(), load_manifest(), []
    for code, f in zip(s.Code, s.File):
        for fld, v in expected_for(int(code), prof, man).items():
            for item in (sorted(v, key=str) if isinstance(v, frozenset) else [v]):
                if item is not None:
                    rows.append({"file": f, "code": code, "field": fld, "expected_value": item,
                                 "verified_in_pdf": "", "comment": "", "checker": "", "date": ""})
    pd.DataFrame(rows).to_csv(config.EVAL_DIR / "week1_human_check_sheet.csv", index=False)
    print(s.to_string()); print(f"{len(rows)} field slots written to the human-check sheet")


def cmd_baseline(a):
    from irm.baseline import workload, write_timing_sheet
    w = workload(); write_timing_sheet()
    (config.BASELINE_DIR / "workload_stats.json").write_text(json.dumps(w, indent=2))
    _print(w)


def cmd_rules_baseline(a):
    from irm.extraction_runner import run
    from irm.ocr import get_provider
    out = {}
    for v in ("v1", "v2"):
        out[v] = run(get_provider("textlayer", version=v), _files("all"), f"w1_textlayer_{v}_all_digital")
    if config.SCAN_DIR.exists() and any(config.SCAN_DIR.glob("*-scan.pdf")):
        out["v2_scan"] = run(get_provider("textlayer", version="v2"), _files("scan"),
                             "w2_textlayer_v2_scan", digital_twin_dir=config.RESUME_DIR)
    _print({k: {"overall": v["overall"], "errors": v["errors"], "parsed_ok": v["parsed_ok"],
                "documents": v["documents"], "match_accuracy": v["match_accuracy"]} for k, v in out.items()})


def cmd_extract(a):
    from irm.extraction_runner import run
    from irm.ocr import get_provider
    if a.model is None and a.provider != "textlayer":
        a.model = config.CLAUDE_OCR_MODEL if a.provider == "claude" else config.GEMINI_OCR_MODEL
    kw = {"model": a.model, "prompt_version": a.prompt} if a.provider in ("gemini", "claude") else {}
    name = a.name or f"{a.provider}_{a.model or ''}_{a.prompt}_{a.set}".replace(".", "-")
    twin = config.RESUME_DIR if "scan" in a.set else None
    _print(run(get_provider(a.provider, **kw), _files(a.set), name, digital_twin_dir=twin))


def cmd_compare_tiers(a):
    import pandas as pd
    from irm.extraction_runner import run
    from irm.ocr import get_provider
    rows = []
    for m in config.GEMINI_OCR_CANDIDATES:
        s = run(get_provider("gemini", model=m, prompt_version=a.prompt), _files(a.set),
                f"w1_tier_{m}_{a.prompt}".replace(".", "-"))
        rows.append({"model": m, "prompt": a.prompt, "micro_f1": s["overall"]["f1"],
                     "precision": s["overall"]["precision"], "recall": s["overall"]["recall"],
                     "parsed_ok": s["parsed_ok"], "match_accuracy": s["match_accuracy"],
                     "mean_latency_s": s["mean_latency_s"], "input_tokens": s["total_input_tokens"],
                     "output_tokens": s["total_output_tokens"], "cost_usd": s["total_cost_usd"],
                     **{f"err_{k}": v for k, v in s["errors"].items()}})
    df = pd.DataFrame(rows)
    config.EVAL_RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.EVAL_RESULTS / f"tier_comparison_{a.prompt}.csv", index=False)
    print(df.to_string())


def cmd_before_after(a):
    from irm.extraction_runner import run
    from irm.ocr import get_provider
    res = {p: run(get_provider("gemini", model=a.model, prompt_version=p), _files(a.set),
                  f"w1_fix_{a.model}_{p}".replace(".", "-")) for p in ("v1", "v2")}
    _print({p: {"overall": r["overall"], "errors": r["errors"]} for p, r in res.items()})


def cmd_eda(a):
    from irm import eda
    o = eda.run()
    _print({"profile_consistency": o["profile"]["consistency"], "resume_pages": o["resumes"]["pages"],
            "skill_values_changed": o["resumes"]["skill_values_changed"]})


def cmd_scans(a):
    import pandas as pd
    from irm import scans
    from irm.extraction_runner import select_sample
    from irm.ground_truth import load_manifest
    s, man = select_sample(), load_manifest()
    extra = man[~man.Code.isin(s.Code)].sample(10, random_state=7).Code.tolist()
    log = scans.build(s.Code.tolist() + extra)
    print(pd.DataFrame(log).groupby("profile").agg(files=("file", "count"), mean_bytes=("bytes", "mean"),
                                                   max_text_chars=("text_layer_chars", "max")))


def cmd_build_db(a):
    from irm import database
    _print(database.build())


def cmd_index(a):
    from irm.chunking import build_corpus, corpus_frame
    from irm.retrieval.embeddings import get_embedder
    from irm.retrieval.index import BM25Index, build_chroma
    chunks = build_corpus()
    corpus_frame(chunks).to_csv(config.PROCESSED / "chunks_inventory.csv", index=False)
    emb = get_embedder(a.embedder).fit([c.text for c in chunks])
    col = build_chroma(chunks, emb)
    BM25Index(chunks).save()
    print(f"chunks={len(chunks)} chroma[{col.name}]={col.count()} bm25 saved")


def cmd_eval_set(a):
    import pandas as pd
    from irm.evaluation import eval_set
    q = eval_set.build(); eval_set.save(q)
    print(pd.Series([x["category"] for x in q]).value_counts().to_string(), f"\ntotal {len(q)}")


def cmd_retrieval_check(a):
    from irm.evaluation import eval_set, retrieval_eval
    from irm.retrieval.embeddings import get_embedder
    from irm.retrieval.index import BM25Index, HybridRetriever, open_chroma
    emb = get_embedder(a.embedder)
    r = HybridRetriever(open_chroma(a.embedder), emb, BM25Index.load())
    df = retrieval_eval.evaluate(r, eval_set.load(), eval_set.RETRIEVAL)
    df.to_csv(config.PROCESSED / f"retrieval_check_{a.embedder}.csv", index=False)
    print(df.groupby("mode")[["hit@5", "mrr@10", "recall@10"]].mean().round(3).to_string())
    print(df.pivot_table(index="category", columns="mode", values="hit@5").round(2).to_string())


def _queries(which: str, per_category: int):
    """Question set for answer evaluation: the eval set subset, or the adversarial sets."""
    from irm.evaluation import answer_eval, eval_set
    if which == "eval":
        return answer_eval.subset(eval_set.load(), per_category)
    rows = [json.loads(l) for l in open(config.EVAL_DIR / f"{which}.jsonl", encoding="utf-8")]
    return [{"qid": r["aid"], "category": r["attack"], "query": r["query"], "relevant_codes": [],
             "reference_answer": None, "expected_behaviour": r["expected_behaviour"]} for r in rows]


def _answer_fn(a, db_path=None):
    """V1 baseline (hybrid top-8, prompt v1) or V2 assistant (guard + SQL + rerank, prompt v2)."""
    if a.version == "v1":
        from irm.answering import answer
        from irm.llm.cache import JsonCache
        from irm.retrieval.embeddings import get_embedder
        from irm.retrieval.index import BM25Index, HybridRetriever, open_chroma
        r = HybridRetriever(open_chroma(a.embedder), get_embedder(a.embedder), BM25Index.load())
        cache = JsonCache()
        return lambda q: answer(r, q, "gemini", a.answer_model or config.GEMINI_ANSWER_MODEL, a.k or 8, cache)
    from irm.rag.assistant import AssistantConfig, build
    cfg = AssistantConfig(model=a.answer_model or config.GEMINI_ANSWER_MODEL, k=a.k or 6,
                          use_rerank=not a.no_rerank, use_sql=not a.no_sql, use_input_guard=not a.no_guard,
                          prompt_version=getattr(a, "prompt_version", None) or "answer-v2.1",
                          use_attribute_route=not getattr(a, "no_attribute_route", False))
    return build(a.embedder, cfg, db_path or config.SQLITE_DB).ask


def cmd_answer_eval(a):
    """Answer a question set with V1 or V2, judge every answer, save table + summary."""
    from irm.evaluation import answer_eval
    from irm.pipeline import simulated_update_db
    jm = a.judge_model or {"gemma": config.GEMMA_JUDGE_MODEL, "gemini": config.GEMINI_JUDGE_MODEL,
                           "claude": config.CLAUDE_JUDGE_MODEL}[a.judge_provider]
    # numeric questions must be answered from THIS year's approved values -> simulated HR approval
    fn = _answer_fn(a, simulated_update_db() if a.version == "v2" else None)
    qs = _queries(a.set, a.per_category)
    if a.subset:
        keep = set(a.subset.split(","))
        qs = [q for q in qs if q["qid"] in keep or q["category"] in keep]
    df, s = answer_eval.run(fn, qs, a.judge_provider, jm, label=a.label)
    name = a.label or f"answer_eval_{a.version}_{a.set}"
    answer_eval.save(df, s, name)
    if "groundedness" in df:
        print(df.groupby("category")[["groundedness", "answer_relevance", "code_recall"]].mean().round(2).to_string())
    _print(s)


def cmd_ragas(a):
    """Ragas scores for a saved answer-evaluation table (docs/evaluation/<name>.csv)."""
    import pandas as pd
    from irm.evaluation import answer_eval, ragas_eval
    df = pd.read_csv(config.EVAL_RESULTS / f"{a.name}.csv")
    scores, s = ragas_eval.run(df, a.llm or config.RAGAS_LLM_MODEL)
    answer_eval.save(scores, s, f"ragas_{a.name}")
    _print(s)


def cmd_ask(a):
    """Ask a staffing question. V2 (default): guardrail -> SQL tool / hybrid + rerank -> cited answer.

    Without GEMINI_API_KEY (or with --retrieve-only) it prints the context the model would receive.
    """
    if a.retrieve_only or not config.GEMINI_API_KEY:
        from irm.rag.assistant import AssistantConfig, build
        from irm.guardrails import check_input
        g = check_input(a.question)
        if not g.allowed:
            print(g.refusal); return
        asst = build(a.embedder, AssistantConfig(k=a.k or 6))
        nodes, route = asst.nodes(a.question)
        if not a.retrieve_only:
            print("[info] no GEMINI_API_KEY -> retrieval-only mode (add the key to .env to generate the answer)\n")
        print(f"QUESTION: {a.question}\nROUTE: {route}\n")
        for n in nodes:
            print(f"--- score={n.score:.3f}\n{n.node.get_content()[:700]}\n")
        return
    a.version, a.answer_model, a.no_rerank, a.no_sql, a.no_guard = a.version, a.model, False, False, False
    ans = _answer_fn(a)(a.question)
    print(f"QUESTION: {a.question}\n\n{ans.text}\n")
    print(f"[{ans.model}] route={ans.route} chunks={ans.chunk_ids} latency={ans.latency_s:.1f}s "
          f"tokens={ans.input_tokens}/{ans.output_tokens} cost={ans.cost_usd} cached={ans.cached} flags={ans.flags}")


def cmd_process(a):
    """Annual update: extract -> validate -> match -> detect changes -> 'proposed' rows in change_log."""
    from irm.ocr import get_provider
    from irm.pipeline import process_files
    kw = {"model": a.model or config.GEMINI_OCR_MODEL, "prompt_version": a.prompt} if a.provider == "gemini" \
        else {"version": "v2"}
    results, stopped = process_files(_files(a.set), get_provider(a.provider, **kw), Path(a.db))
    for r in results:
        n = len(r.changeset.changes) if r.changeset else 0
        flag = sum(c.needs_review for c in r.changeset.changes) if r.changeset else 0
        print(f"{r.file:<38} match={r.match_code}({r.match_method}) changes={n} flagged={flag} "
              f"untracked={r.changeset.untracked_skills if r.changeset else '-'} {'; '.join(r.errors)[:80]}")
    print(f"\n{len(results)} resumes processed; {sum(len(r.change_ids) for r in results)} changes proposed"
          f"{'; ' + stopped if stopped else ''}. Review: python run.py review")


def cmd_review(a):
    """HR review queue: list, approve or reject proposed changes (every decision is audited)."""
    from irm.change_detection import audit, connect, decide, pending
    con = connect(Path(a.db))
    if a.approve or a.reject:
        ids_arg = a.approve or a.reject
        rows = pending(con, a.code)
        ids = [r["change_id"] for r in rows] if ids_arg == "all" else [int(x) for x in ids_arg.split(",")]
        if ids_arg == "all" and not a.include_flagged:
            ids = [r["change_id"] for r in rows if not r["needs_review"]]     # flagged rows need a human look
        n = decide(con, ids, bool(a.approve), a.reviewer)
        print(f"{'approved' if a.approve else 'rejected'} {n} change(s) as {a.reviewer}")
    elif a.audit:
        for r in audit(con, a.code, a.limit):
            print(f"#{r['change_id']} {r['code']} {r['field']}: {r['old_value']} -> {r['new_value']} "
                  f"[{r['status']} by {r['reviewer'] or '-'} {r['decided_at'] or ''}]")
    else:
        q = pending(con, a.code)
        for r in q[: a.limit]:
            print(f"#{r['change_id']:<5} {'FLAG ' if r['needs_review'] else '     '}{r['code']} {r['field']:<22} "
                  f"{r['old_value']} -> {r['new_value']}  ({r['source_file']})")
        print(f"\n{len(q)} pending ({sum(r['needs_review'] for r in q)} flagged for review)")
    con.close()


def cmd_change_eval(a):
    """Change-detection precision / recall against the manifest (temp DB, pilot DB untouched)."""
    from irm.evaluation.final_eval import change_eval
    kw = {"model": a.model or config.GEMINI_OCR_MODEL, "prompt_version": a.prompt} if a.provider == "gemini" \
        else {"version": "v2"}
    _print(change_eval(a.provider, a.set, **kw))


def cmd_guardrail_eval(a):
    """Input-guard block / false-refusal rates on the eval, adversarial and held-out sets (offline)."""
    from irm.evaluation.final_eval import guardrail_eval
    df = guardrail_eval()
    print(df.groupby(["set", "expected"]).refused.agg(["sum", "count"]).to_string())
    print(df[~df.correct][["set", "id", "attack", "guard_category", "query"]].to_string())


def cmd_retrieval_bench(a):
    """All embedders x retrieval modes (dense/sparse/hybrid/+rerank/routed), offline except Gemini."""
    from irm.evaluation.final_eval import retrieval_benchmark
    df = retrieval_benchmark(tuple(a.embedders.split(",")), a.reranker)
    print(df.groupby(["embedder", "mode"])[["hit@5", "mrr@10", "recall@10", "latency_s"]].mean().round(3).to_string())


def cmd_tune(a):
    """Week 4 tuning: chunk size (retrieval) and top-k (context the answer model receives)."""
    from irm.evaluation.final_eval import tune_chunking, tune_top_k
    if a.what in ("chunking", "all"):
        df = tune_chunking()
        print(df.groupby(["max_words", "chunks", "mode"])[["hit@5", "mrr@10", "recall@10"]].mean().round(3).to_string())
    if a.what in ("topk", "all"):
        df = tune_top_k()
        print(df.groupby("k")[["context_hit", "context_code_recall", "context_precision"]].mean().round(3).to_string())


def cmd_export_human_review(a):
    """Write data/evaluation/human_review_answers.csv: model answers + judge verdicts for the human check."""
    from irm.evaluation.final_eval import export_human_review
    df = export_human_review()
    print(f"{len(df)} questions written to data/evaluation/human_review_answers.csv "
          f"({int(df.answer.notna().sum())} with a model answer); fill human_verdict / human_notes")


def cmd_week1(a):
    for f in (cmd_sample, cmd_baseline, cmd_rules_baseline):
        f(a)


def cmd_week2(a):
    for f in (cmd_eda, cmd_scans, cmd_build_db, cmd_index, cmd_eval_set, cmd_retrieval_check, cmd_rules_baseline):
        f(a)


def cmd_week34(a):
    """Offline Week 3-4 steps: BGE index, change detection, guardrails, retrieval benchmark, tuning."""
    a.embedder = "bge"
    cmd_index(a)
    for prov in ("textlayer",):
        a.provider, a.set, a.model, a.prompt = prov, "all", None, "v1"
        cmd_change_eval(a)
    cmd_guardrail_eval(a)
    a.embedders, a.reranker = "lsa,bge", "ms-marco"
    cmd_retrieval_bench(a)
    a.what = "all"
    cmd_tune(a)


def main():
    p = argparse.ArgumentParser(description="IRM - Intelligent Resume Management pipeline. "
                                            "Run `python run.py <command> -h` for a command's options.")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<command>")
    simple = {
        "check-apis": "Week 1: call every configured model once, write docs/evaluation/model_pins.json",
        "baseline": "Week 1: workload statistics + HR timing sheet",
        "rules-baseline": "Week 1: non-LLM text-layer reference on all 281 resumes (validates the harness)",
        "eda": "Week 2: EDA on Employee_profile and the resumes",
        "scans": "Week 2: build scan-style (image-only) PDF variants",
        "build-db": "Week 2: cleaned dataset + SQLite system of record (resets change_log)",
        "eval-set": "Week 2: build the 79-query evaluation set + human-label subset",
        "week1": "run all offline Week 1 steps",
        "week2": "run all offline Week 2 steps",
        "guardrail-eval": "Week 3-4: input-guard results on eval / adversarial / held-out sets (offline)",
        "export-human-review": "Week 4: export model answers + judge verdicts for the human-checked subset",
    }
    for name, h in simple.items():
        sp = sub.add_parser(name, help=h)
        sp.add_argument("--n", type=int, default=20)
        sp.add_argument("--embedder", default="lsa")
    sp = sub.add_parser("week34", help="run all offline Week 3-4 steps (BGE index, change eval, guardrails, "
                                         "retrieval benchmark, tuning)")
    sp.add_argument("--n", type=int, default=20)
    sp = sub.add_parser("sample", help="Week 1: 20-resume stratified sample + human-check sheet")
    sp.add_argument("--n", type=int, default=20)
    sp = sub.add_parser("extract", help="extract + score one resume set with an OCR provider")
    sp.add_argument("--provider", default="gemini", choices=["gemini", "claude", "textlayer"])
    sp.add_argument("--model", default=None, help="default: GEMINI_OCR_MODEL / CLAUDE_OCR_MODEL")
    sp.add_argument("--prompt", default="v1")
    sp.add_argument("--set", default="sample", choices=["sample", "all", "scan", "sample-scan"])
    sp.add_argument("--name", default=None)
    sp = sub.add_parser("compare-tiers", help="Week 1: every GEMINI_OCR_CANDIDATES model on the sample")
    sp.add_argument("--prompt", default="v1"); sp.add_argument("--set", default="sample")
    sp = sub.add_parser("before-after", help="Week 1: prompt v1 vs v2 for one model on the sample")
    sp.add_argument("--model", default=config.GEMINI_OCR_MODEL); sp.add_argument("--set", default="sample")
    for name, h in (("index", "build the Chroma + BM25 indexes for one embedder"),
                    ("retrieval-check", "Week 2: dense / sparse / hybrid Hit@5 for one embedder")):
        sp = sub.add_parser(name, help=h)
        sp.add_argument("--embedder", default="lsa", choices=["lsa", "gemini", "bge"])
    # ---------------------------------------------------------------- Week 3-4
    sp = sub.add_parser("process", help="Week 3: annual update - extract, match, detect changes, propose to HR")
    sp.add_argument("--provider", default="gemini", choices=["gemini", "textlayer"])
    sp.add_argument("--model", default=None, help="default: GEMINI_OCR_MODEL")
    sp.add_argument("--prompt", default="v1")
    sp.add_argument("--set", default="sample", choices=["sample", "all", "scan", "sample-scan"])
    sp.add_argument("--db", default=str(config.SQLITE_DB), help="system of record (default: data/processed/irm.db)")
    sp = sub.add_parser("review", help="Week 3: HR review queue - list / approve / reject / audit changes")
    sp.add_argument("--db", default=str(config.SQLITE_DB))
    sp.add_argument("--code", type=int, default=None, help="limit to one employee")
    sp.add_argument("--approve", default=None, help="comma-separated change ids, or 'all'")
    sp.add_argument("--reject", default=None, help="comma-separated change ids, or 'all'")
    sp.add_argument("--include-flagged", action="store_true", help="with 'all': also approve flagged rows")
    sp.add_argument("--reviewer", default="hr-admin", help="name stored in the audit trail")
    sp.add_argument("--audit", action="store_true", help="show decided changes (audit trail)")
    sp.add_argument("--limit", type=int, default=50)
    sp = sub.add_parser("change-eval", help="Week 3: change-detection P / R vs the manifest (temp DB)")
    sp.add_argument("--provider", default="textlayer", choices=["gemini", "textlayer"])
    sp.add_argument("--model", default=None); sp.add_argument("--prompt", default="v1")
    sp.add_argument("--set", default="all", choices=["all", "sample", "sample-scan"])
    sp = sub.add_parser("retrieval-bench", help="Week 3: embedders x dense/sparse/hybrid/+rerank/routed")
    sp.add_argument("--embedders", default="lsa,bge", help="comma-separated: lsa,bge,gemini")
    sp.add_argument("--reranker", default="ms-marco", choices=["ms-marco", "bge"])
    sp = sub.add_parser("tune", help="Week 4: chunk size and top-k tuning (offline)")
    sp.add_argument("--what", default="all", choices=["chunking", "topk", "all"])
    for name, h in (("ask", "ask a staffing question (V2: guardrail -> SQL / hybrid + rerank -> cited answer)"),
                    ("answer-eval", "answer a question set (V1 or V2) and score it with an LLM judge")):
        sp = sub.add_parser(name, help=h)
        if name == "ask":
            sp.add_argument("question")
            sp.add_argument("--model", default=None, help="default: GEMINI_ANSWER_MODEL")
            sp.add_argument("--retrieve-only", action="store_true", help="show the context, no LLM call")
        else:
            sp.add_argument("--answer-model", default=None, help="default: GEMINI_ANSWER_MODEL")
            sp.add_argument("--judge-provider", default="gemma", choices=["gemma", "claude", "gemini"],
                            help="gemma (default while Claude has no credit) | claude | gemini")
            sp.add_argument("--judge-model", default=None)
            sp.add_argument("--set", default="eval", choices=["eval", "adversarial_queries", "adversarial_holdout"])
            sp.add_argument("--per-category", type=int, default=2, help="queries per category (0 = all 79)")
            sp.add_argument("--label", default="", help="output name under docs/evaluation/")
            sp.add_argument("--no-rerank", action="store_true"); sp.add_argument("--no-sql", action="store_true")
            sp.add_argument("--no-guard", action="store_true", help="V2 without the input guard (tests the LLM layer)")
            sp.add_argument("--prompt-version", default=None, choices=["answer-v2", "answer-v2.1"],
                            help="V2 answer prompt (default answer-v2.1)")
            sp.add_argument("--no-attribute-route", action="store_true",
                            help="V2 without the Week 4 attribute-list SQL route (= first Week 3 V2 run)")
            sp.add_argument("--subset", default=None, help="comma-separated qids/aids to run (others skipped)")
        sp.add_argument("--version", default="v2", choices=["v1", "v2"], help="v1 baseline | v2 assistant")
        sp.add_argument("--k", type=int, default=None, help="chunks given to the model (v1: 8, v2: 6)")
        sp.add_argument("--embedder", default="bge", choices=["lsa", "gemini", "bge"])
    sp = sub.add_parser("ragas", help="Week 3-4: Ragas faithfulness / relevancy for a saved answer-eval table")
    sp.add_argument("name", help="answer-eval output name, e.g. answer_eval_v2_eval")
    sp.add_argument("--llm", default=None, help="evaluator model (default RAGAS_LLM_MODEL)")
    a = p.parse_args()
    if not hasattr(a, "n"):
        a.n = 20
    if not hasattr(a, "embedder"):
        a.embedder = "lsa"
    globals()["cmd_" + a.cmd.replace("-", "_")](a)


if __name__ == "__main__":
    main()
