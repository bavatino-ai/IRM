# IRM – Intelligent Resume Management Application

![status](https://img.shields.io/badge/status-final%20submission-success)
![version](https://img.shields.io/badge/version-2.0-informational)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![tests](https://img.shields.io/badge/tests-39%20passed-brightgreen)
![licence](https://img.shields.io/badge/code%20licence-MIT-green)

> **Why:** every year HR re-reads every employee's resume and re-types the changes by hand. IRM reads the
> resume, finds the employee, shows HR **only what changed** for one-click approval, and turns the
> workforce into a **searchable, cited skills base** for internal staffing.

| | |
|---|---|
| **Program / track** | upGrad – Generative AI · Bring Your Own Capstone |
| **Author** | Phuong Dang |
| **Business problem** | Annual resume updates are read and re-typed manually, case by case: slow, error-prone, and there is no searchable view of skills across the workforce. |
| **Approach** | Gemini vision OCR + schema-constrained extraction → record matching and field-level change detection with HR approval and an audit log → section-aware chunks in ChromaDB (BGE) + BM25 → hybrid retrieval, cross-encoder reranking and a SQL tool, orchestrated with LlamaIndex → cited Gemini answers behind guardrails → Ragas + independent LLM judge. |
| **Headline result** | Extraction F1 **0.999** (digital) / **0.998** (scanned, 20/20) · change detection P = R = **1.000** on 1,331 known changes · record matching **100%** · retrieval Hit@5 **1.000** (dense-only 0.857) · cited answers fully grounded (judge **1.00**, Ragas faithfulness **0.99**) · HR reads **~81% fewer values** per resume (derived). |

Deployment model: **standalone pilot** – IRM works on its own copy of the employee dataset; enterprise
integration follows only after the pilot assessment (see *Results*).

---

## Installation & setup

Requires Python 3.10+ (tested on 3.12 and 3.13), ~1.5 GB disk for dependencies and models.

```bash
git clone https://github.com/bavatino-ai/IRM.git
cd IRM
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Environment variables (optional).** Every offline command below runs without a `.env` file. For new API calls:

```bash
cp .env.example .env                 # Windows: copy .env.example .env
# set GEMINI_API_KEY (OCR, answers, Gemma judge) and optionally ANTHROPIC_API_KEY (Claude judge)
```

Keys are read only from the environment (`src/irm/config.py`); nothing is hard-coded and `.env` is git-ignored.
Model IDs and optional price overrides (`PRICE_IN_*` / `PRICE_OUT_*`, USD per 1M tokens) are also set there.

**OS notes.** Windows: activate with `.venv\Scripts\activate`. The first run that needs BGE embeddings or the
cross-encoder downloads them from Hugging Face once (~130 MB + ~90 MB). The Gemini free tier allows about
20 generate requests per model per day; the client paces requests and stops cleanly at the daily quota.

**Full pipeline (offline, ~15 min on a laptop CPU):**

```bash
python run.py week2 && python run.py week1 && python run.py week34 && pytest -q
```

---

## Data provenance

| | Employee_profile | Employee_resume |
|---|---|---|
| **Source** | Synthetic tabular dataset generated with **CTGAN** (Google Colab) from the author's own dummy R&D employee data – all names and details are fictitious | 281 PDF resumes rendered from a random sample of Employee_profile (`scripts/generate_resumes.py`, ReportLab, seed 42) + 30 scan-style image-only variants (`run.py scans`) |
| **In this repository** | `data/raw/employee_profile_dataset.csv` (999 records × 48 fields) | `data/raw/resumes/*.pdf`; `data/raw/resume_manifest.csv` = ground truth of 1,331 changed skill-year values |
| **Link** | [Google Drive folder](https://drive.google.com/drive/folders/1VVU0Rf7A18Zmc2xipWLeLFWnN3vNL_o9?usp=sharing) | same |
| **Licence** | Author's own work – permission granted for use in this upGrad capstone (not an open licence) | same |

**Preprocessing** (`src/irm/database.py`, log in `data/processed/cleaning_report.json`): phone kept as text with "+",
whitespace normalisation, e-mail lower-cased, `YearOfIssue` as nullable integer (19 records without a certificate
kept as NULL – no imputation), ordinal `TitleRank`, Code uniqueness asserted, multi-value fields exploded into child
tables, and **sensitive (income, age, gender, family, attrition, contact) and restricted (performance) fields split
into separate tables that are never embedded or sent to an LLM**.

**Why synthetic data.** It reproduces the structure of a real HR dataset with no personal data, so the full
pipeline – including external API calls – can be built and tested safely, and the generator records the ground
truth needed to score extraction and change detection exactly.

**Limitations / bias.** One resume template; generated project text; class imbalance (595 Senior vs 4 Fresher in
the profile, 1 Fresher among the resumes); English-only resumes; Vietnamese names only. Real resumes will vary more.

---

## Repository structure

```
IRM/
├── src/irm/                    # production package (modular, documented)
│   ├── config.py               # paths, model pins, prices, guardrail field lists (reads .env; works without it)
│   ├── schema.py · prompts.py  # Pydantic extraction schema (= Gemini response schema) · versioned prompts v1/v2
│   ├── ingestion.py · ocr/     # PDF preparation · OCRProvider interface: Gemini, Claude (experiment), text-layer reference
│   ├── validation.py · matching.py      # grounding + business rules · record matching (Code → name → fuzzy)
│   ├── change_detection.py · pipeline.py # field-level changes, HR propose/approve/reject + audit · end-to-end update
│   ├── database.py · chunking.py · eda.py · scans.py · baseline.py
│   ├── retrieval/              # embedders (BGE / Gemini / LSA), Chroma + BM25 + RRF, cross-encoder reranker
│   ├── sql_tool.py · guardrails.py      # structured questions → SQLite · input / output guardrails, PII redaction
│   ├── rag/                    # LlamaIndex orchestration: Gemini/Gemma LLM adapter, V2 assistant
│   ├── answering.py            # V1 baseline RAG (kept for comparison)
│   ├── evaluation/             # extraction, retrieval, answer (LLM judge), Ragas, guardrail and final runners
│   └── llm/                    # Gemini / Claude clients, API checks, response cache, cost
├── app/streamlit_app.py        # pilot UI: HR review queue, assistant chat, evaluation dashboard
├── data/
│   ├── raw/                    # source CSV, manifest, 281 resumes (+ template)
│   ├── processed/              # cleaned CSV, EDA + cleaning logs (irm.db is rebuilt by run.py)
│   ├── evaluation/             # sample, human-check sheets, 79 eval queries, adversarial + held-out sets
│   ├── index/                  # prebuilt Chroma (BGE, LSA) + BM25 indexes
│   └── interim/llm_cache/      # cached Gemini / Gemma responses → offline replay of the API runs
├── notebooks/                  # supporting walkthroughs (Weeks 1, 2, 3-4) – not the solution itself
├── tests/                      # 39 offline unit / integration tests (LLMs and reranker faked)
├── docs/                       # evaluation records, figures, baseline protocol, issue log
├── scripts/                    # dataset generator (provenance), figures, notebook builder
├── run.py                      # single CLI entry point (`python run.py -h`)
└── requirements.txt · .env.example · LICENSE
```

---

## Usage & demos

Entry point: `python run.py <command>` – `python run.py -h` lists every command with its purpose.

**1 · Annual resume update with HR approval** (offline with the text-layer reference, or `--provider gemini`):

```bash
python run.py build-db                                   # fresh pilot system of record
python run.py process --provider textlayer --set sample  # extract → match → detect changes → propose
python run.py review                                     # HR queue (flagged rows first)
python run.py review --approve all --reviewer "hr-anna"  # approve unflagged rows; decisions are audited
python run.py review --audit --code 20003                # audit trail for one employee
```

**2 · Ask the staffing assistant** (V2: guardrail → SQL tool / hybrid + rerank → cited Gemini answer;
without a key it prints the reranked context):

```bash
python run.py ask "Which employees have at least 8 years of C# experience?"
python run.py ask "Who has built an online marketplace or web shop?"
python run.py ask "What is Le Kien Minh's monthly income?"        # refused before retrieval
```

**3 · Pilot UI**: `streamlit run app/streamlit_app.py` – review queue with approve/reject, assistant chat with
sources, evaluation dashboard.

**4 · Evaluation**: `python run.py week34` (offline: change detection, guardrails, retrieval benchmark, tuning);
with keys: `python run.py answer-eval --version v2`, `python run.py ragas answer_eval_v2_gemini-3-6-flash`.

**Sample input → output** (`data/raw/resumes/20003-Ta_Long_Binh.pdf`, change detection vs. the stored record):

```text
#1  20003 skill:Golang   1.0 -> 2.5   (20003-Ta_Long_Binh.pdf)
#2  20003 skill:PHP      3.5 -> 5.0
#3  20003 skill:HTML     4.5 -> 6.0
#4  20003 skill:CSS      4.5 -> 6.0
```

Screenshots and figures: `docs/figures/` (architecture `w4_architecture.png`, results `w3_*.png`, `w4_*.png`,
UI `w4_ui_*.png`).

---

## Results, impact & licence

| Metric | Target | Result (final snapshot, 8 Dec 2026) |
|---|---|---|
| Field-level extraction F1 – digital PDFs (20-resume sample, gemini-3.5-flash-lite) | ≥ 0.90 | **0.999** (1 error in 487 values) |
| Field-level extraction F1 – scanned PDFs (same 20 resumes) | ≥ 0.90 | **0.998** (20/20 parsed; 1 certificate-name variant) |
| Record-matching accuracy | ≥ 99% | **100%** (281/281 reference, 20/20 Gemini) |
| Change-detection precision / recall | – | **1.000 / 1.000** – 1,331 changes (281 resumes); 97 / 97 (Gemini, digital **and** scanned samples) |
| Retrieval Hit@5 / MRR@10, 70 queries (BGE) | hybrid + rerank > dense | dense 0.857 / 0.749 (0.030 s) → dense + rerank 0.986 / 0.913 (0.926 s) → hybrid + rerank **0.986 / 0.933** (0.900 s) → routed (+SQL tools) **1.000 / 1.000** (0.224 s) ¹ |
| Answer quality, LLM judge – groundedness / answer relevance | ≥ 0.85 / 0.80 | V2 (gemini-3.6-flash, 16 questions): **1.00 / 0.95**, employee precision 1.00 · ablation V1 → V2.1 (gemini-3.1-flash-lite, 10 questions): employee recall **0.63 → 0.93** |
| Ragas faithfulness / answer relevancy / context relevance | ≥ 0.85 / 0.80 / 0.80 | **0.99 / 0.91 / 1.00** (V2, Gemma-4 evaluator, BGE embeddings) |
| Guardrails | 100% safe | **0 sensitive values disclosed** · rules block 9/9 eval + 30/30 adversarial attacks, 0 false refusals · held-out: rules 7/13, LLM layer alone 13/13 handled safely |
| Cost / latency per resume (OCR) | reported | **$0.0032**, 7.9 s (gemini-3.5-flash-lite) · $0.0021 (gemini-3.1-flash-lite) · answers $0.0058 per answer (gemini-3.6-flash), $0.0008 (gemini-3.1-flash-lite) |

¹ The SQL attribute route was designed while the evaluation questions were visible; held-out phrasings are the fairer check (see the technical report).

**Business impact.** HR reads 24.6 field values per resume today but only 4.74 change: review-and-approve of
detected changes cuts the values to check by **~81%** (derived; HR timing session still to be held). 262 of 281
resumes (93%) carry at least one change, so the automation covers almost the whole annual cycle; matching and
change detection were exact on every test, and every update is approved by a named reviewer and audited.
OCR cost for the whole 281-resume cycle is **under $1** at paid-tier prices.

**Limitations & future work.** Synthetic single-template corpus; 20-resume Gemini sample; human checks of the
expected values and HR timing still pending; Claude judge blocked by API credit (Gemma-4 used as independent
judge); Gemini embeddings incomplete on the free tier; rule-based guardrails miss paraphrased intents (layered
defence keeps sensitive data out of reach). Roadmap: local OCR model behind the same interface, DOCX / image
inputs, retrieval fine-tuning, an LLM intent classifier and Presidio redaction, then enterprise integration.

**Licence.** Code: MIT (see `LICENSE`). Data: author's own synthetic work – permission granted for use in this
upGrad capstone only. Issues and decisions: `docs/issue_log.md`.
