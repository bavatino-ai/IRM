"""IRM pilot UI (Streamlit) - the HR review screen and the staffing assistant.

Run:  streamlit run app/streamlit_app.py
Tabs
  1. Annual update  - pick or upload a resume PDF -> extract (Gemini, or the offline text-layer
                      reference) -> matched employee + detected changes -> HR approves / rejects each
                      change (reviewer name is stored) -> audit trail.
  2. Ask IRM        - staffing questions answered by the V2 assistant (guardrail -> SQL tool /
                      hybrid + rerank -> cited Gemini answer). Without GEMINI_API_KEY it shows the
                      retrieved, reranked context only.
  3. Evaluation     - headline metrics from docs/evaluation/*.json (latest runs).
The UI works on the pilot's own SQLite copy (data/processed/irm.db); nothing is written elsewhere.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from irm import config  # noqa: E402
from irm.change_detection import audit, connect, decide, pending  # noqa: E402

st.set_page_config(page_title="IRM – Intelligent Resume Management", page_icon="🗂️", layout="wide")


@st.cache_resource(show_spinner="Loading indexes and the reranker…")
def assistant(embedder: str):
    from irm.rag.assistant import AssistantConfig, build
    return build(embedder, AssistantConfig())


@st.cache_resource
def provider(name: str, model: str, prompt: str):
    from irm.ocr import get_provider
    return get_provider("textlayer", version="v2") if name == "textlayer" else \
        get_provider("gemini", model=model, prompt_version=prompt)


def _db_ready() -> bool:
    if not config.SQLITE_DB.exists():
        st.error("System of record not found - run `python run.py build-db` first.")
        return False
    return True


# ------------------------------------------------------------------ sidebar
st.sidebar.title("IRM pilot")
st.sidebar.caption("Standalone pilot on its own copy of the employee dataset.")
reviewer = st.sidebar.text_input("Reviewer (audit trail)", value="hr-admin")
has_key = bool(config.GEMINI_API_KEY)
st.sidebar.markdown(f"Gemini API key: {'✅ set' if has_key else '❌ not set (offline mode)'}")
st.sidebar.markdown(f"OCR model: `{config.GEMINI_OCR_MODEL}`  \nAnswer model: `{config.GEMINI_ANSWER_MODEL}`")

tab_update, tab_ask, tab_eval = st.tabs(["① Annual update (HR review)", "② Ask IRM", "③ Evaluation"])

# ------------------------------------------------------------------ 1. annual update
with tab_update:
    st.subheader("Resume → extraction → matched employee → proposed changes → HR decision")
    if _db_ready():
        c1, c2, c3 = st.columns([2, 1, 1])
        files = sorted(config.RESUME_DIR.glob("*.pdf"))
        choice = c1.selectbox("Resume from local storage", files, format_func=lambda p: p.name)
        upload = c1.file_uploader("…or upload a PDF resume", type=["pdf"])
        prov_name = c2.radio("Extractor", ["gemini", "textlayer"] if has_key else ["textlayer"],
                             help="textlayer = deterministic offline reference (digital PDFs only)")
        prompt = c3.selectbox("Prompt", ["v1", "v2"], index=0, disabled=prov_name != "gemini")
        if st.button("Process resume", type="primary"):
            from irm.ground_truth import load_profile
            from irm.matching import RecordMatcher
            from irm.pipeline import process_file
            path = choice
            if upload is not None:
                path = config.INTERIM / "uploads" / upload.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(upload.getvalue())
            con = connect()
            with st.spinner(f"Extracting {path.name} with {prov_name}…"):
                r = process_file(path, provider(prov_name, config.GEMINI_OCR_MODEL, prompt),
                                 RecordMatcher(load_profile()), con)
            con.close()
            st.session_state["last"] = r
        r = st.session_state.get("last")
        if r is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Matched employee", r.match_code or "–", r.match_method)
            m2.metric("Changes proposed", len(r.changeset.changes) if r.changeset else 0)
            m3.metric("Flagged for review", sum(c.needs_review for c in r.changeset.changes) if r.changeset else 0)
            m4.metric("Latency", f"{r.latency_s:.1f}s", f"{r.input_tokens}/{r.output_tokens} tok")
            if r.errors:
                st.warning("; ".join(r.errors))
            if r.changeset and r.changeset.untracked_skills:
                st.info(f"Skills outside the 9 tracked columns (ignored): {', '.join(r.changeset.untracked_skills)}")

        st.markdown("#### Review queue")
        con = connect()
        q = pd.DataFrame(pending(con))
        if q.empty:
            st.success("No pending changes.")
        else:
            q["flag"] = q.needs_review.map({1: "⚠️ check", 0: ""})
            view = q[["change_id", "flag", "code", "field", "old_value", "new_value", "source_file", "extractor"]]
            sel = st.data_editor(view.assign(select=False), hide_index=True, use_container_width=True,
                                 disabled=list(view.columns), key="queue")
            ids = sel.loc[sel["select"].astype(bool), "change_id"].astype(int).tolist()   # ['select'], not .select()
            unflagged = q.loc[q.needs_review == 0, "change_id"].astype(int).tolist()
            b1, b2, b3, _ = st.columns([1, 1, 1.3, 2.7])
            if b1.button(f"Approve selected ({len(ids)})", disabled=not ids):
                st.toast(f"Approved {decide(con, ids, True, reviewer)} change(s)"); st.rerun()
            if b2.button(f"Reject selected ({len(ids)})", disabled=not ids):
                st.toast(f"Rejected {decide(con, ids, False, reviewer)} change(s)"); st.rerun()
            # flagged rows (not grounded / weak match) always need an explicit, row-by-row decision
            if b3.button(f"Approve all unflagged ({len(unflagged)})", disabled=not unflagged):
                st.toast(f"Approved {decide(con, unflagged, True, reviewer)} change(s)"); st.rerun()
        with st.expander("Audit trail (latest 100 decisions and proposals)"):
            st.dataframe(pd.DataFrame(audit(con, limit=100)), hide_index=True, use_container_width=True)
        con.close()

# ------------------------------------------------------------------ 2. ask
with tab_ask:
    st.subheader("Staffing search & analysis with cited answers")
    st.caption("Sensitive fields (pay, age, gender, family, attrition, contact data) are not in the index "
               "and such questions are refused before retrieval.")
    emb = st.radio("Embeddings", ["bge", "lsa"], horizontal=True)
    examples = ["Which employees have at least 8 years of C# experience?",
                "Who has built an online marketplace or web shop?",
                "In the Finance domain, which tracked skill has the fewest employees, and how many have it?",
                "What is Le Kien Minh's monthly income?"]
    q = st.selectbox("Example questions", [""] + examples)
    question = st.chat_input("Ask about skills, projects, certificates, languages…") or q
    if question:
        st.chat_message("user").write(question)
        a = assistant(emb)
        if has_key:
            with st.spinner("Retrieving, reranking and answering…"):
                ans = a.ask(question)
            msg = st.chat_message("assistant")
            msg.markdown(ans.text)
            msg.caption(f"route: {ans.route} · model: {ans.model} · {ans.latency_s:.1f}s · "
                        f"tokens {ans.input_tokens}/{ans.output_tokens} · cost {ans.cost_usd} · flags {ans.flags}")
            for i, ctx in zip(ans.chunk_ids, ans.contexts):
                with st.expander(f"source [{i}]"):
                    st.text(ctx)
        else:
            from irm.guardrails import check_input
            g = check_input(question)
            if not g.allowed:
                st.chat_message("assistant").write(g.refusal)
            else:
                nodes, route = a.nodes(question)
                st.chat_message("assistant").write(f"Offline mode - retrieved context (route `{route}`):")
                for n in nodes:
                    with st.expander(f"[{n.node.node_id}] score {n.score:.3f}"):
                        st.text(n.node.get_content())

# ------------------------------------------------------------------ 3. evaluation
with tab_eval:
    st.subheader("Latest evaluation results (docs/evaluation)")
    ev = config.EVAL_RESULTS
    for f in sorted(ev.glob("*_summary.json")):
        with st.expander(f.stem.replace("_summary", "")):
            st.json(json.loads(f.read_text(encoding="utf-8")))
    for img in sorted(config.FIGURES.glob("w3*.png")) + sorted(config.FIGURES.glob("w4*.png")):
        st.image(str(img), caption=img.stem)
