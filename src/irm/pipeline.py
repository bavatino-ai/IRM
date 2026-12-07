"""End-to-end resume update pipeline (Week 3 first draft).

    PDF -> OCR provider (Gemini / text layer) -> Pydantic + grounding validation
        -> record matching -> field-level change detection -> 'proposed' rows in change_log
        -> HR approves / rejects (change_detection.decide) -> system of record updated + audited

`process_files` is what the CLI (`run.py process`) and the Streamlit review screen call.
`evaluate_changes` scores the detected skill-year changes against the 1,331 changes the
resume generator recorded in the manifest (change-detection precision / recall).
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config
from .change_detection import ChangeSet, connect, detect, propose
from .ground_truth import changed_skills, load_manifest, load_profile
from .ingestion import load, text_layer
from .llm.gemini_client import QuotaExhausted
from .matching import RecordMatcher
from .ocr.base import OCRProvider
from .validation import validate


@dataclass
class ProcessResult:
    """Outcome of one resume: what was read, who it belongs to, what would change."""
    file: str
    sha256: str
    ok: bool
    match_code: int | None = None
    match_method: str = ""
    match_needs_review: bool = True
    review_fields: list[str] = field(default_factory=list)
    changeset: ChangeSet | None = None
    change_ids: list[int] = field(default_factory=list)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    errors: list[str] = field(default_factory=list)


def process_file(path: Path, provider: OCRProvider, matcher: RecordMatcher, con, write: bool = True) -> ProcessResult:
    """Run one resume through the pipeline. With write=True the changes are proposed in change_log."""
    doc = load(path, render=provider.name != "textlayer")
    res = provider.extract(doc)                       # may raise QuotaExhausted (handled by the caller)
    pr = ProcessResult(path.name, doc.sha256, res.ok, latency_s=res.latency_s, input_tokens=res.input_tokens,
                       output_tokens=res.output_tokens, cost_usd=res.cost_usd, errors=list(res.errors))
    if res.extraction is None:
        return pr
    # grounding needs an independent text layer; scanned PDFs fall back to sample-based human checks
    vrep = validate(res.extraction, text_layer(path) if doc.has_text_layer else "")
    m = matcher.match(res.extraction)
    pr.match_code, pr.match_method, pr.match_needs_review = m.code, m.method, m.needs_review
    pr.review_fields = vrep.review_fields
    if m.code is None:                                # unmatched: HR must pick the employee first
        pr.errors.append("unmatched: " + m.note)
        return pr
    pr.changeset = detect(res.extraction, m.code, con, vrep.review_fields, m.needs_review,
                          grounded_source=doc.has_text_layer)
    if write:
        pr.change_ids = propose(con, pr.changeset, path.name, doc.sha256, f"{res.provider}:{res.model}:{res.prompt_version}")
    return pr


def process_files(files: list[Path], provider: OCRProvider, db_path: Path = config.SQLITE_DB,
                  write: bool = True) -> tuple[list[ProcessResult], str | None]:
    """Process a batch; stops cleanly (keeping finished results) when the API quota runs out."""
    matcher, con, out, stopped = RecordMatcher(load_profile()), connect(db_path), [], None
    try:
        for f in files:
            try:
                out.append(process_file(f, provider, matcher, con, write))
            except QuotaExhausted as e:
                stopped = f"stopped after {len(out)} of {len(files)} files: {e}"
                break
    finally:
        con.close()
    return out, stopped


def temp_db() -> Path:
    """A FRESH system of record built from the source CSV in a temp folder. Evaluations and tests never
    touch the pilot database and never inherit changes HR already approved there (reproducible scores)."""
    from .database import build
    tmp = Path(tempfile.mkdtemp(prefix="irm_eval_")) / "irm.db"
    build(tmp, artifacts=False)
    return tmp


def simulated_update_db() -> Path:
    """Temp copy of the system of record AFTER this year's update: every change detected by the
    rules reference (P = R = 1.0 on all 281 resumes) is approved by a simulated reviewer.
    Used to evaluate the SQL tool on current (resume) values without touching the pilot DB."""
    from .change_detection import decide, pending
    from .ocr import get_provider
    db = temp_db()
    process_files(sorted(config.RESUME_DIR.glob("*.pdf")), get_provider("textlayer", version="v2"), db)
    con = connect(db)
    decide(con, [r["change_id"] for r in pending(con)], True, "simulated-hr")
    con.close()
    return db


def evaluate_changes(results: list[ProcessResult]) -> tuple[pd.DataFrame, dict]:
    """Change-detection P / R against the manifest.

    Ground truth: the generator changed skill-years only, so a detected skill change is a TP when its
    new value equals the manifest value; any other detected change (wrong value, a non-skill field)
    is a FP; a manifest change that was not detected is a FN.
    """
    man, rows = load_manifest(), []
    for r in results:
        if r.match_code is None or r.changeset is None:
            continue
        truth = changed_skills(r.match_code, man)             # skill -> (base, resume)
        got = {c.field: c for c in r.changeset.changes}
        for sk, (base, new) in truth.items():
            c = got.get(f"skill:{sk}")
            rows.append({"code": r.match_code, "field": f"skill:{sk}", "expected": new,
                         "detected": c.new_value if c else None,
                         "outcome": "TP" if c and abs(c.new_value - new) < 1e-9 else "FN",
                         "needs_review": bool(c and c.needs_review)})
            if c and abs(c.new_value - new) >= 1e-9:          # detected but wrong value -> also a FP
                rows.append({"code": r.match_code, "field": c.field, "expected": new, "detected": c.new_value,
                             "outcome": "FP", "needs_review": c.needs_review})
        for f, c in got.items():
            if f.startswith("skill:") and f.split(":", 1)[1] in truth:
                continue
            rows.append({"code": r.match_code, "field": f, "expected": None, "detected": str(c.new_value),
                         "outcome": "FP", "needs_review": c.needs_review})
    df = pd.DataFrame(rows, columns=["code", "field", "expected", "detected", "outcome", "needs_review"])
    tp, fp, fn = (int((df.outcome == o).sum()) for o in ("TP", "FP", "FN"))
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    fp_df = df[df.outcome == "FP"]
    summary = {"resumes": sum(r.changeset is not None for r in results), "known_changes": tp + fn,
               "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(rc, 4),
               "f1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0,
               "fp_flagged_for_review": int(fp_df.needs_review.sum()) if len(fp_df) else 0,
               "untracked_skills_ignored": sum(len(r.changeset.untracked_skills) for r in results if r.changeset),
               "match_accuracy": round(sum(r.match_code == int(r.file[:5]) for r in results) / len(results), 4)
               if results else 0.0}
    return df, summary
