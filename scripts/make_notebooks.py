"""Builds the supporting notebooks (run from the repo root).

Usage:  python scripts/make_notebooks.py          # all notebooks
        python scripts/make_notebooks.py 03       # only the final (Weeks 3-4) notebook
Then open them in Jupyter and Restart & Run All (they read saved outputs under docs/ and data/).
"""
import sys

import nbformat as nbf


def nb(cells, path):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c) if k == "md" else nbf.v4.new_code_cell(c) for k, c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, path)


SETUP = ("import sys, json\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent / 'src'))\n"
         "import pandas as pd\nfrom irm import config")

ONLY = sys.argv[1:]

if not ONLY or "01" in ONLY:
    nb([("md", "# Week 1 – Extraction harness walkthrough\nSupporting notebook: schema mapping, rules reference run and "
               "error taxonomy. Production logic lives in `src/irm/`. Run `python run.py week1` first."),
        ("code", SETUP),
        ("code", "from irm.schema import FIELD_MAP\npd.DataFrame(FIELD_MAP, columns=['eval_field','source','column','comparison','notes'])"),
        ("code", "s1 = json.loads((config.EXTRACTION_DIR/'w1_textlayer_v1_all_digital'/'_summary.json').read_text())\n"
                 "s2 = json.loads((config.EXTRACTION_DIR/'w1_textlayer_v2_all_digital'/'_summary.json').read_text())\n"
                 "pd.DataFrame({'v1': {g: m['f1'] for g, m in s1['by_group'].items()}, 'v2': {g: m['f1'] for g, m in s2['by_group'].items()}})"),
        ("code", "slots = pd.read_csv(config.EXTRACTION_DIR/'w1_textlayer_v1_all_digital'/'_slots.csv')\n"
                 "slots[slots.error.notna()].head(9)"),
        ("md", "## Gemini runs\nAfter `python run.py compare-tiers --prompt v1`, load "
               "`docs/evaluation/tier_comparison_v1.csv` here."),
        ], "notebooks/01_week1_extraction_harness.ipynb")

if not ONLY or "02" in ONLY:
    nb([("md", "# Week 2 – EDA and retrieval check\nSupporting notebook over the outputs of `python run.py week2`."),
        ("code", SETUP),
        ("code", "eda = json.loads((config.PROCESSED/'eda_summary.json').read_text())\npd.Series(eda['profile']['consistency'])"),
        ("code", "pd.read_csv(config.PROCESSED/'resume_inventory.csv').describe()"),
        ("code", "import sqlite3\ncon = sqlite3.connect(config.SQLITE_DB)\n"
                 "pd.read_sql('SELECT skill, COUNT(*) n, ROUND(AVG(years),2) avg_years FROM employee_skill_years "
                 "GROUP BY skill ORDER BY n DESC', con)"),
        ("code", "r = pd.read_csv(config.PROCESSED/'retrieval_check_lsa.csv')\n"
                 "r.pivot_table(index='category', columns='mode', values='hit@5').round(2)"),
        ], "notebooks/02_week2_eda_retrieval.ipynb")

if not ONLY or "03" in ONLY:
    nb([("md", "# Final – End-to-end pipeline, RAG assistant and final evaluation\n"
               "Supporting notebook (production logic is in `src/irm/`). Offline: it reads the saved results in "
               "`docs/evaluation/` and runs the pipeline on one resume with the text-layer reference. "
               "Run `python run.py week34` first."),
        ("code", SETUP),
        ("md", "## 1 · Annual update on one resume: extract → match → detect changes → HR decision\n"
               "A temporary copy of the system of record is used, so the pilot database is not touched."),
        ("code", "from irm.ocr import get_provider\nfrom irm.pipeline import process_files, temp_db\n"
                 "from irm.change_detection import connect, pending, decide, current_record\n"
                 "db = temp_db()\nres, _ = process_files([config.RESUME_DIR/'20003-Ta_Long_Binh.pdf'], get_provider('textlayer'), db)\n"
                 "con = connect(db)\npd.DataFrame(pending(con))[['change_id','code','field','old_value','new_value','needs_review']]"),
        ("code", "ids = [r['change_id'] for r in pending(con)]\ndecide(con, ids, True, reviewer='notebook-demo')\n"
                 "current_record(con, 20003)['skills']"),
        ("md", "## 2 · Change detection, OCR tiers and scans (saved runs)"),
        ("code", "pd.DataFrame({p.stem.replace('_summary',''): json.loads(p.read_text()) for p in "
                 "config.EVAL_RESULTS.glob('change_eval_*_summary.json')}).T[['resumes','known_changes','precision','recall','match_accuracy']]"),
        ("code", "rows = []\nfor d in sorted(config.EXTRACTION_DIR.glob('w*_*gemini*')):\n"
                 "    f = d/'_summary.json'\n"
                 "    if f.exists():\n"
                 "        s = json.loads(f.read_text())\n"
                 "        rows.append({'run': d.name, 'docs': s.get('documents'), 'f1': s['overall']['f1'],\n"
                 "                     'parsed_ok': s.get('parsed_ok'), 'latency_s': s.get('mean_latency_s'), 'cost_usd': s.get('total_cost_usd')})\n"
                 "pd.DataFrame(rows)"),
        ("md", "## 3 · Retrieval: embedders × modes (dense / BM25 / hybrid / + cross-encoder / routed with the SQL tool)"),
        ("code", "rb = pd.read_csv(config.EVAL_RESULTS/'retrieval_benchmark.csv')\n"
                 "rb.groupby(['embedder','mode'])[['hit@5','mrr@10','recall@10','latency_s']].mean().round(3)"),
        ("code", "from IPython.display import Image\nImage(str(config.FIGURES/'w3_retrieval_benchmark.png'))"),
        ("md", "## 4 · Week 4 tuning: chunk size and top-k"),
        ("code", "pd.read_csv(config.EVAL_RESULTS/'tuning_top_k.csv').groupby('k')[['context_hit','context_code_recall','context_precision']].mean().round(3)"),
        ("code", "c = pd.read_csv(config.EVAL_RESULTS/'tuning_chunk_size.csv')\n"
                 "c.groupby(['max_words','chunks','mode'])[['hit@5','mrr@10','recall@10']].mean().round(3)"),
        ("md", "## 5 · Guardrails (input guard; the held-out set was scored once, after tuning)"),
        ("code", "json.loads((config.EVAL_RESULTS/'guardrail_eval_summary.json').read_text())"),
        ("md", "## 6 · Answer quality: V1 baseline vs V2 assistant (LLM judge + deterministic checks) and Ragas"),
        ("code", "pd.DataFrame({p.stem.replace('_summary',''): json.loads(p.read_text()) for p in "
                 "sorted(config.EVAL_RESULTS.glob('answer_eval_v*_summary.json'))}).T"),
        ("code", "pd.DataFrame({p.stem.replace('_summary',''): json.loads(p.read_text()) for p in "
                 "sorted(config.EVAL_RESULTS.glob('ragas_*_summary.json'))}).T"),
        ("md", "## 7 · V2 assistant offline: route and reranked context for one question (no API key needed)"),
        ("code", "from irm.rag.assistant import build, AssistantConfig\nasst = build('bge', AssistantConfig(k=6))\n"
                 "nodes, route = asst.nodes('Who has built an online marketplace or web shop?')\n"
                 "print(route)\n[(n.node.node_id, round(n.score, 3)) for n in nodes]"),
        ], "notebooks/03_final_pipeline_rag_eval.ipynb")

print("notebooks written")
