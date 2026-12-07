"""Result charts used in the reports and slides (reads saved run outputs; no recomputation).

Usage:  python scripts/make_report_figures.py      -> docs/figures/*.png
Charts whose input file is missing are skipped, so the script runs at any stage of the project.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from irm import config  # noqa: E402

config.FIGURES.mkdir(parents=True, exist_ok=True)

INK, ACCENT, LIGHT = "#1F3B5C", "#2E75B6", "#9DC3E6"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def rules_before_after():
    rows = {}
    for v in ("v1", "v2"):
        s = json.loads((config.EXTRACTION_DIR / f"w1_textlayer_{v}_all_digital" / "_summary.json").read_text())
        rows[v] = {g: m["f1"] for g, m in s["by_group"].items()}
    df = pd.DataFrame(rows).sort_values("v1")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = range(len(df))
    ax.barh([i + 0.2 for i in y], df.v1, height=0.4, color=LIGHT, label="rules v1")
    ax.barh([i - 0.2 for i in y], df.v2, height=0.4, color=ACCENT, label="rules v2 (after fix)")
    ax.set_yticks(list(y)); ax.set_yticklabels(df.index, fontsize=9); ax.set_xlim(0.8, 1.01)
    ax.set_xlabel("field-level F1 (281 digital resumes)")
    style(ax, "Non-LLM reference: F1 by field group, before / after fix"); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.tight_layout(); fig.savefig(config.FIGURES / "w1_rules_before_after.png", dpi=160); plt.close(fig)


def retrieval():
    df = pd.read_csv(config.PROCESSED / "retrieval_check_lsa.csv")
    p = df.pivot_table(index="category", columns="mode", values="hit@5")[["dense", "sparse", "hybrid"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    p.rename(columns={"sparse": "BM25", "dense": "dense (LSA)", "hybrid": "hybrid RRF"}).plot.bar(ax=ax, color=[LIGHT, "#A6A6A6", ACCENT], width=0.75)
    ax.set_ylabel("Hit@5"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=25)
    style(ax, "Preliminary retrieval check (offline LSA dense vs BM25 vs RRF hybrid)")
    ax.set_ylim(0, 1.18); ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.tight_layout(); fig.savefig(config.FIGURES / "w2_retrieval_check.png", dpi=160); plt.close(fig)


EV = config.EVAL_RESULTS


def _load(name):
    p = EV / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def retrieval_benchmark():
    """Week 3: Hit@5 / MRR@10 per retrieval mode (BGE + LSA) incl. reranking and SQL routing."""
    df = _load("retrieval_benchmark")
    if df is None:
        return
    order = ["dense", "sparse", "hybrid", "dense_rerank", "hybrid_rerank", "routed"]
    labels = ["dense", "BM25", "hybrid\n(RRF)", "dense\n+rerank", "hybrid\n+rerank", "routed\n(+SQL tool)"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, metric in zip(axes, ["hit@5", "mrr@10"]):
        p = df.groupby(["mode", "embedder"])[metric].mean().unstack().reindex(order)
        x = range(len(order))
        for i, (emb, col) in enumerate([("lsa", LIGHT), ("bge", ACCENT)]):
            if emb in p:
                bars = ax.bar([j + (i - 0.5) * 0.38 for j in x], p[emb], width=0.38, color=col, label=emb.upper())
                if emb == "bge":
                    ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0.5, 1.08)
        style(ax, f"{metric.upper()} - 70 queries, employee level")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(config.FIGURES / "w3_retrieval_benchmark.png", dpi=160); plt.close(fig)


def tuning():
    """Week 4: chunk size and top-k."""
    ch, tk = _load("tuning_chunk_size"), _load("tuning_top_k")
    if ch is None or tk is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ch = ch[ch["mode"] == "hybrid_rerank"].astype({"max_words": str})
    order = [s for s in ["40", "60", "80", "120", "220", "400", "resume"] if s in set(ch.max_words)]
    n = ch.groupby("max_words").chunks.first()
    p = ch.groupby("max_words")[["hit@5", "mrr@10", "recall@10"]].mean().reindex(order)
    p.index = [f"{s}\n({n[s]:,} chunks)" for s in order]
    p.plot(ax=axes[0], marker="o", color=[ACCENT, INK, LIGHT]); axes[0].set_xlabel("max words per section (220 = default)")
    axes[0].set_xticks(range(len(order))); axes[0].set_xticklabels(p.index, fontsize=7)
    axes[0].set_ylim(0.6, 1.02); style(axes[0], "Chunk size (BGE, hybrid + rerank)"); axes[0].legend(frameon=False)
    q = tk.groupby("k")[["context_hit", "context_code_recall", "context_precision"]].mean()
    q.plot(ax=axes[1], marker="o", color=[ACCENT, INK, LIGHT]); axes[1].set_xlabel("chunks given to the answer model (k)")
    axes[1].set_ylim(0, 1.05); style(axes[1], "Top-k context for the answer model"); axes[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(config.FIGURES / "w4_tuning.png", dpi=160); plt.close(fig)


def ocr_tiers():
    """Week 3: Gemini OCR tiers and the scan run (F1, latency, cost per resume)."""
    runs = [("3.5-flash-lite · v1 · digital", "w1_tier_gemini-3-5-flash-lite_v1"),
            ("3.1-flash-lite · v1 · digital", "w3_tier_gemini-3-1-flash-lite_v1"),
            ("2.5-flash · v1 · digital (thinking not logged)", "w1_tier_gemini-2-5-flash_v1"),
            ("2.5-flash · v2 · digital", "w3_fix_gemini-2-5-flash_v2"),
            ("3.5-flash-lite · v1 · SCANNED", "w3_scan_gemini-3-5-flash-lite_v1")]
    rows = []
    for label, run in runs:
        f = config.EXTRACTION_DIR / run / "_summary.json"
        if f.exists():
            s = json.loads(f.read_text())
            if s.get("documents"):
                d = pd.read_csv(config.EXTRACTION_DIR / run / "_per_document.csv")
                rows.append({"run": label, "F1": s["overall"]["f1"],
                             "tokens": (d.input_tokens + d.output_tokens)[d.ok.astype(bool)].mean()})
    if not rows:
        return
    df = pd.DataFrame(rows).set_index("run").iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    b = axes[0].barh(df.index, df.F1, color=[INK if "SCAN" in r else ACCENT for r in df.index])
    axes[0].bar_label(b, fmt="%.3f", fontsize=8); axes[0].set_xlim(0.8, 1.03); axes[0].axvline(0.9, ls="--", c="grey", lw=1)
    style(axes[0], "Micro-F1, 20 resumes (target 0.90)")
    b = axes[1].barh(df.index, df.tokens, color=LIGHT); axes[1].bar_label(b, fmt="%.0f", fontsize=8)
    axes[1].set_yticklabels([]); style(axes[1], "Tokens per resume (in + out incl. thinking)")
    fig.tight_layout(); fig.savefig(config.FIGURES / "w3_ocr_tiers.png", dpi=160); plt.close(fig)


def answer_quality():
    """Week 4: V1 baseline vs V2 assistant - judge scores and deterministic code recall."""
    rows = []
    for label, name in [("V1 baseline", "answer_eval_v1_gemini-3-1-flash-lite"), ("V2.1 final", "answer_eval_v21_gemini-3-1-flash-lite")]:
        f = EV / f"{name}_summary.json"
        if f.exists():
            s = json.loads(f.read_text())
            rows.append({"version": label, "groundedness": s.get("groundedness"), "answer relevance": s.get("answer_relevance"),
                         "context relevance": s.get("context_relevance"), "employee recall": s.get("code_recall"),
                         "employee precision": s.get("code_precision")})
    if not rows:
        return
    df = pd.DataFrame(rows).set_index("version").T.astype(float)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    df.plot.bar(ax=ax, color=[LIGHT, ACCENT][: df.shape[1]], width=0.7)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
    ax.set_ylim(0, 1.18); ax.tick_params(axis="x", rotation=0); ax.legend(frameon=False, ncol=2, loc="lower left")
    style(ax, "Ablation on gemini-3.1-flash-lite, 10 questions (Gemma-4 judge + deterministic employee check)")
    fig.tight_layout(); fig.savefig(config.FIGURES / "w4_answer_quality.png", dpi=160); plt.close(fig)


def architecture():
    """Version 2 architecture (report + slides)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(12, 5.2)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 5.2)

    def box(x, y, w, h, text, fc="#EAF2FA", ec=ACCENT, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2, color=INK,
                fontweight="bold" if bold else "normal", wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))

    ax.text(0.1, 4.95, "A · Annual resume update (write path)", fontsize=10, color=INK, fontweight="bold")
    steps = [("PDF resumes\n(digital / scanned)", 0.1), ("Gemini vision OCR\n3.5-flash-lite\n(provider interface)", 1.95),
             ("Pydantic schema +\ngrounding check", 3.8), ("Record matching\nCode → name → fuzzy", 5.65),
             ("Change detection\nvs. SQLite record", 7.5), ("HR review\napprove / reject", 9.35)]
    for t, x in steps:
        box(x, 3.6, 1.65, 1.0, t)
    for (_, x1), (_, x2) in zip(steps, steps[1:]):
        arrow(x1 + 1.65, 4.1, x2, 4.1)
    box(10.75, 2.55, 1.15, 0.95, "SQLite system\nof record +\nchange_log\n(audit)", fc="#FDEDEC", ec="#C0392B", bold=True)
    arrow(10.6, 3.6, 11.2, 3.5)
    ax.text(0.1, 2.95, "B · Staffing search & analysis (read path, LlamaIndex)", fontsize=10, color=INK, fontweight="bold")
    # (label, x, width) - laid out left to right without overlap
    q = [("Question", 0.1, 0.9), ("Input guardrail\n(sensitive / injection /\nout-of-scope → refuse)", 1.2, 1.7),
         ("Router", 3.1, 0.9), ("Hybrid retrieval\nChroma (BGE) + BM25\nRRF top-50", 4.2, 1.7),
         ("Cross-encoder\nrerank → top-6", 6.1, 1.5), ("Gemini 3.6 Flash\ncited answer\n(prompt v2)", 7.8, 1.6),
         ("Output guard\n(PII redact,\ncitation check)", 9.6, 1.0)]
    for t, x, w in q:
        box(x, 1.5, w, 1.0, t)
    for (_, x1, w1), (_, x2, _) in zip(q, q[1:]):
        arrow(x1 + w1, 2.0, x2, 2.0)
    box(2.6, 0.2, 2.2, 0.8, "SQL tool: numeric /\naggregate questions", fc="#FEF9E7", ec="#B7950B")
    arrow(3.55, 1.5, 3.55, 1.0)                     # router -> SQL tool
    arrow(4.8, 0.6, 8.3, 1.5)                       # SQL result -> answer model as [sql:...] context
    ax.plot([11.3, 11.3, 4.4], [2.55, 1.25, 1.25], color="#C0392B", lw=1, ls="--")   # approved values -> SQL tool
    arrow(4.4, 1.25, 4.4, 1.0)
    ax.text(10.9, 1.08, "approved values only", fontsize=7, color="#C0392B", ha="right")
    box(8.4, 0.2, 3.5, 0.75, "Evaluation: Ragas + Gemma-4 judge (Claude when funded)\n+ deterministic checks + human subset",
        fc="#F4F6F6", ec="#7F8C8D")
    fig.tight_layout(); fig.savefig(config.FIGURES / "w4_architecture.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    rules_before_after(); retrieval()
    retrieval_benchmark(); tuning(); ocr_tiers(); answer_quality(); architecture()
    print("figures written to", config.FIGURES)
