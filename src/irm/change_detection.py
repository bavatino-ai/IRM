"""Field-level change detection and the HR review-and-approve step (Week 3).

Flow for one resume:
    extraction (ResumeExtraction) + matched employee code
      -> `detect()`   compares the extraction with the employee's CURRENT record in SQLite
      -> `propose()`  writes each change to `change_log` with status 'proposed' (nothing is applied yet)
      -> HR decides   `decide(..., approve=True)` applies the change to the system of record and
                      stamps reviewer + time; `approve=False` marks it 'rejected'. Every decision stays
                      in `change_log`, so the table is the audit trail.

Design choices
  * Values are compared, never increments assumed: capped skill-years give +0.5 / 0 deltas (IRM-W1-04).
  * Only the 9 tracked skill-year columns can change a skill row. Skills outside that list (e.g. Django)
    are reported as `untracked` and never written - this neutralises IRM-W1-12 at the data layer.
  * A field the validator flagged (not grounded in the PDF, implausible value) or a weak record match is
    proposed with `needs_review=1`, so the HR screen shows it first; nothing is ever applied silently.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .ground_truth import norm
from .schema import ResumeExtraction

# Extra columns added to the Week 2 change_log table (migrated in place if the DB is older).
_EXTRA_COLS = {"needs_review": "INTEGER DEFAULT 0", "note": "TEXT", "kind": "TEXT"}

# Resume spellings -> canonical skill column (Employee_profile names).
SKILL_ALIASES = {norm(s): s for s in config.YEAR_SKILLS}
SKILL_ALIASES.update({"go": "Golang", "react": "React.js", "reactjs": "React.js", "react js": "React.js",
                      "dotnet": ".NET", "asp.net": ".NET", "c sharp": "C#", "ts": "TypeScript"})

# Extraction field -> employees column for scalar fields that HR may need to update.
SCALAR_FIELDS = {"business_domain": "domain", "primary_stack": "primary_stack",
                 "education.degree_level": "education", "education.major": "major",
                 "education.school": "school", "education.graduation_year": "graduation"}


@dataclass
class Change:
    """One proposed field-level update for one employee."""
    code: int
    field: str                 # e.g. 'skill:Python', 'certificate', 'language', 'project', 'business_domain'
    old_value: object
    new_value: object
    kind: str                  # 'update' | 'add'
    needs_review: bool = False
    note: str = ""


@dataclass
class ChangeSet:
    code: int
    changes: list[Change] = field(default_factory=list)
    untracked_skills: list[str] = field(default_factory=list)   # extracted, but not a tracked column

    def by_field(self) -> dict[str, Change]:
        return {c.field: c for c in self.changes}


# ------------------------------------------------------------------ database helpers
def connect(db_path: Path = config.SQLITE_DB) -> sqlite3.Connection:
    """Open the system of record and make sure change_log has the Week 3 columns."""
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    have = {r["name"] for r in con.execute("PRAGMA table_info(change_log)")}
    for col, ddl in _EXTRA_COLS.items():
        if col not in have:
            con.execute(f"ALTER TABLE change_log ADD COLUMN {col} {ddl}")
    con.commit()
    return con


def current_record(con: sqlite3.Connection, code: int) -> dict:
    """The employee's current values in the comparable form used by `detect`."""
    emp = con.execute("SELECT * FROM employees WHERE code = ?", (code,)).fetchone()
    if emp is None:
        raise KeyError(f"employee {code} not in the system of record")
    skills = {r["skill"]: float(r["years"]) for r in
              con.execute("SELECT skill, years FROM employee_skill_years WHERE code = ?", (code,))}
    langs = {(norm(r["language"]), norm(r["level"])) for r in
             con.execute("SELECT language, level FROM employee_languages WHERE code = ?", (code,))}
    projects = {norm(r["project"]) for r in
                con.execute("SELECT project FROM employee_projects WHERE code = ?", (code,))}
    return {"employee": dict(emp), "skills": skills, "languages": langs, "projects": projects}


# ------------------------------------------------------------------ detection
def cert_key(name) -> str:
    """Comparable certificate name: 'PMP - Project Management Professional', 'PMP: Project Management
    Professional' and 'Project Management Professional' are the same certificate (seen in the Week 3 scan
    and tier runs). Drops a leading abbreviation ('PMP -', 'AWS:') and punctuation."""
    import re
    s = norm(name)
    s = re.sub(r"^[a-z0-9]{2,8}\s*[-:–]\s+", "", s)          # leading acronym + separator
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


def detect(x: ResumeExtraction, code: int, con: sqlite3.Connection,
           review_fields: list[str] | None = None, match_needs_review: bool = False,
           grounded_source: bool = True) -> ChangeSet:
    """Compare one extraction with the current record of employee `code`.

    Args:
        x: validated extraction of the resume.
        code: employee code chosen by the record matcher.
        con: connection to the system of record.
        review_fields: fields the validator could not ground (from `validation.validate`).
        match_needs_review: True when the match itself needs HR confirmation (name-only / fuzzy).
        grounded_source: False for scanned PDFs (no text layer to ground against): every non-skill change
            is then flagged for HR review, because it cannot be verified automatically.
    Returns:
        ChangeSet with every proposed change; unchanged fields produce nothing.
    """
    cur = current_record(con, code)
    flagged = set(review_fields or [])
    cs = ChangeSet(code)

    def add(fld, old, new, kind, flag_key=None, note=""):
        unverifiable = not grounded_source and not fld.startswith("skill:")
        cs.changes.append(Change(code, fld, old, new, kind,
                                 match_needs_review or unverifiable or (flag_key or fld) in flagged,
                                 note or ("scanned source: verify against the PDF" if unverifiable else "")))

    # skill-years: only tracked columns; value comparison (no assumed increment)
    for s in x.skills:
        col = SKILL_ALIASES.get(norm(s.name))
        if col is None:
            cs.untracked_skills.append(s.name)
            continue
        old = cur["skills"].get(col, 0.0)
        if abs(float(s.years) - old) > 1e-9:
            add(f"skill:{col}", old, float(s.years), "update" if old else "add", flag_key=f"skill:{s.name}")

    emp = cur["employee"]
    flat = {"business_domain": x.business_domain, "primary_stack": x.primary_stack,
            "education.degree_level": x.education.degree_level, "education.major": x.education.major,
            "education.school": x.education.school, "education.graduation_year": x.education.graduation_year}
    for fld, col in SCALAR_FIELDS.items():
        new = flat[fld]
        if new is None or norm(new) == norm(emp.get(col)):
            continue
        add(fld, emp.get(col), new, "update")

    # certificates: the profile holds one certificate (+ year); a new one is proposed for HR
    for c in x.certificates:
        if cert_key(c.name) != cert_key(emp.get("certificate")) or (c.year and c.year != emp.get("yearofissue")):
            add("certificate", {"name": emp.get("certificate"), "year": emp.get("yearofissue")},
                {"name": c.name, "year": c.year}, "update", flag_key="certificates")
    for lg in x.languages:
        if (norm(lg.language), norm(lg.level)) not in cur["languages"]:
            add("language", None, {"language": lg.language, "level": lg.level}, "add")
    for p in x.projects:
        if norm(p.name) not in cur["projects"]:
            add("project", None, {"project": p.name, "role": p.role,
                                  "technologies": ", ".join(p.technologies)}, "add")
    return cs


# ------------------------------------------------------------------ HR review: propose / decide
def propose(con: sqlite3.Connection, cs: ChangeSet, source_file: str = "", sha256: str = "",
            extractor: str = "") -> list[int]:
    """Insert the change set into change_log as 'proposed'. Re-processing the same file is idempotent."""
    ids = []
    for c in cs.changes:
        new_json = json.dumps(c.new_value, ensure_ascii=False)
        dup = con.execute("SELECT change_id FROM change_log WHERE code=? AND field=? AND new_value=? "
                          "AND source_sha256=? AND status IN ('proposed','approved')",
                          (c.code, c.field, new_json, sha256)).fetchone()
        if dup:
            ids.append(dup[0]); continue
        cur = con.execute(
            "INSERT INTO change_log (code, field, old_value, new_value, source_file, source_sha256, extractor, "
            "status, needs_review, note, kind) VALUES (?,?,?,?,?,?,?, 'proposed', ?,?,?)",
            (c.code, c.field, json.dumps(c.old_value, ensure_ascii=False), new_json, source_file, sha256,
             extractor, int(c.needs_review), c.note, c.kind))
        ids.append(cur.lastrowid)
    con.commit()
    return ids


def pending(con: sqlite3.Connection, code: int | None = None) -> list[dict]:
    """Proposed (undecided) changes, flagged ones first - the HR review queue."""
    sql = "SELECT * FROM change_log WHERE status='proposed'" + (" AND code=?" if code else "")
    rows = con.execute(sql + " ORDER BY needs_review DESC, code, change_id", (code,) if code else ())
    return [dict(r) for r in rows]


def _apply(con: sqlite3.Connection, row: sqlite3.Row) -> None:
    """Write one approved change to the system-of-record tables."""
    code, fld, new = row["code"], row["field"], json.loads(row["new_value"])
    if fld.startswith("skill:"):
        skill = fld.split(":", 1)[1]
        con.execute("DELETE FROM employee_skill_years WHERE code=? AND skill=?", (code, skill))
        con.execute("INSERT INTO employee_skill_years (code, skill, years) VALUES (?,?,?)", (code, skill, new))
    elif fld in SCALAR_FIELDS:
        con.execute(f"UPDATE employees SET {SCALAR_FIELDS[fld]}=? WHERE code=?", (new, code))
    elif fld == "certificate":
        con.execute("UPDATE employees SET certificate=?, yearofissue=? WHERE code=?", (new["name"], new["year"], code))
    elif fld == "language":
        con.execute("INSERT INTO employee_languages (code, language, level) VALUES (?,?,?)",
                    (code, new["language"], new["level"]))
    elif fld == "project":                       # newest project first: shift the ordinals
        con.execute("UPDATE employee_projects SET ordinal = ordinal + 1 WHERE code=?", (code,))
        con.execute("INSERT INTO employee_projects (code, ordinal, project, role, technologies) VALUES (?,1,?,?,?)",
                    (code, new["project"], new["role"], new["technologies"]))
    else:
        raise ValueError(f"no apply rule for field {fld}")


def decide(con: sqlite3.Connection, change_ids: list[int], approve: bool, reviewer: str) -> int:
    """Approve (apply + audit) or reject proposed changes. Returns the number of rows decided."""
    if not reviewer:
        raise ValueError("a reviewer name is required for the audit trail")
    now, n = datetime.now(timezone.utc).isoformat(timespec="seconds"), 0
    for cid in change_ids:
        row = con.execute("SELECT * FROM change_log WHERE change_id=? AND status='proposed'", (cid,)).fetchone()
        if row is None:
            continue                               # already decided or unknown: never re-apply
        if approve:
            _apply(con, row)
        con.execute("UPDATE change_log SET status=?, reviewer=?, decided_at=? WHERE change_id=?",
                    ("approved" if approve else "rejected", reviewer, now, cid))
        n += 1
    con.commit()
    return n


def audit(con: sqlite3.Connection, code: int | None = None, limit: int = 200) -> list[dict]:
    sql = "SELECT * FROM change_log" + (" WHERE code=?" if code else "") + " ORDER BY change_id DESC LIMIT ?"
    return [dict(r) for r in con.execute(sql, ((code, limit) if code else (limit,)))]


def to_dict(cs: ChangeSet) -> dict:
    return {"code": cs.code, "untracked_skills": cs.untracked_skills, "changes": [asdict(c) for c in cs.changes]}
