"""Structured (SQL) tool for numeric and aggregate staffing questions (Week 3, fixes IRM-W2-04).

Vector and keyword search rank text; they cannot evaluate "at least 5 years of Golang" or
"which skill has the fewest holders in Finance". Those questions are answered exactly from the
system of record (`employee_skill_years`, `employees`) and the result is handed to the answer model
as an authoritative, citable context block (`[sql:...]`).

Routing is deterministic (regular expressions, no LLM call): it costs no API quota, is auditable,
and falls back to RAG for every question it does not recognise.

Scope: only employees whose resume is in the pilot corpus (`allowed_codes`), so answers match what
the resume index can cite. Values are the CURRENT approved values in SQLite - run the annual update
(`run.py process ... --approve-all`) first, or the tool reports last year's skill-years.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field

from . import config
from .change_detection import SKILL_ALIASES
from .ground_truth import norm

_SKILL_WORDS = sorted({*SKILL_ALIASES, *(norm(s) for s in config.YEAR_SKILLS)}, key=len, reverse=True)
_SKILL_RE = "|".join(re.escape(s) for s in _SKILL_WORDS)
# "at least 5 years of Golang", "5+ years of Python", "more than 3 yrs in C#", "minimum 4 years with React.js"
THRESHOLD = re.compile(
    rf"(?P<op>at least|minimum(?: of)?|more than|over|greater than|>=|>)?\s*(?P<n>\d+(?:\.\d+)?)\s*(?P<plus>\+)?\s*"
    rf"(?:years?|yrs?)(?:'s)?\s*(?:of\s+)?(?:experience\s+)?(?:in|with|of|using)?\s*(?P<skill>{_SKILL_RE})(?![\w#+])",
    re.I)
FEWEST = re.compile(r"in the (?P<domain>[\w &/-]+?) domain,? which (?:tracked )?skill has the (?P<dir>fewest|most)", re.I)
AVERAGE = re.compile(rf"average (?:number of )?years of (?P<skill>{_SKILL_RE})", re.I)


@dataclass
class SQLResult:
    """Exact answer from the system of record, ready to cite."""
    tool: str                       # skill_threshold | skill_holders_by_domain | average_years
    cite_id: str                    # e.g. 'sql:skill_threshold'
    text: str                       # context block shown to the answer model
    codes: list[int] = field(default_factory=list)   # ranked employees (for retrieval metrics)
    sql: str = ""
    params: tuple = ()


def _skill(word: str) -> str:
    return SKILL_ALIASES[norm(word)]


LIST_INTENT = re.compile(r"^\s*(who|which|list|find|show|give me|name)\b", re.I)


def route(query: str, vocab: dict | None = None) -> tuple[str, dict] | None:
    """Return (tool, arguments) when the question is structured, else None (-> RAG).

    Order: numeric / aggregate patterns first; then an attribute lookup when a list-style question names
    known values from the system of record (`vocab`, see SQLTool.vocab)."""
    if m := FEWEST.search(query):
        return "skill_holders_by_domain", {"domain": m.group("domain").strip(), "fewest": m.group("dir").lower() == "fewest"}
    if m := AVERAGE.search(query):
        return "average_years", {"skill": _skill(m.group("skill"))}
    if m := THRESHOLD.search(query):
        op = (m.group("op") or "").lower()
        strict = op in ("more than", "over", "greater than", ">")
        return "skill_threshold", {"skill": _skill(m.group("skill")), "years": float(m.group("n")), "strict": strict}
    if vocab and LIST_INTENT.search(query) and (filters := match_attributes(query, vocab)):
        return "attribute_lookup", {"filters": filters}
    return None


def _found(q: str, values, min_len: int = 3) -> list[str]:
    """Values (longest first) that occur in the normalised question as whole words (plural 's' allowed),
    without overlapping each other."""
    hits, taken = [], []
    for v in sorted(values, key=len, reverse=True):
        nv = norm(v)
        if len(nv) < min_len:
            continue
        for m in re.finditer(rf"(?<![\w]){re.escape(nv)}s?(?![\w])", q):
            if not any(a < m.end() and m.start() < b for a, b in taken):
                hits.append(v); taken.append(m.span()); break
    return hits


def match_attributes(query: str, vocab: dict) -> dict | None:
    """Structured filters named in the question. Only 'strong' attributes trigger the route
    (certificate, language test, major, project) or domain combined with a title / stack, so free-text
    questions ("who migrated systems to the cloud?") stay with RAG."""
    from .change_detection import cert_key
    q = norm(query)
    qc = cert_key(query)
    f: dict = {}
    if certs := [c for c in vocab["certificate"] if cert_key(c) and re.search(rf"(?<![\w]){re.escape(cert_key(c))}(?![\w])", qc)]:
        f["certificate"] = max(certs, key=len)
    # an exact test level cannot answer "IELTS 7.0 or higher" completely -> leave that to RAG
    if (levels := _found(q, vocab["level"])) and not re.search(r"or (higher|above|better|more)|at least|minimum", q):
        f["level"] = levels[0]
        if langs := _found(q, vocab["language"]):
            f["language"] = langs[0]
    if majors := _found(q, vocab["major"]):
        f["major"] = majors[0]
        if degs := _found(q, vocab["education"]):
            f["education"] = degs[0]
    if len(projects := _found(q, vocab["project"])) == 1:            # two projects named = ambiguous -> RAG
        f["project"] = projects[0]
        if techs := _found(q, vocab["technology"], min_len=2):       # 'Go' is a valid technology name
            f["technology"] = techs[0]
    doms, titles, stacks = _found(q, vocab["domain"]), _found(q, vocab["title"]), _found(q, vocab["stack"])
    if doms and (titles or stacks):
        f["domain"] = doms[0]
        if titles:
            f["title"] = titles[0]
        if stacks:
            f["stack"] = stacks[0]
    strong = {"certificate", "level", "major", "project", "domain"}
    return f if strong & set(f) else None


class SQLTool:
    """Runs the routed tool against SQLite (read-only queries, parameterised - no SQL from the user)."""

    def __init__(self, db_path=config.SQLITE_DB, allowed_codes: set[int] | None = None):
        self.db_path, self.allowed = db_path, allowed_codes

    def _con(self):
        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)   # read-only: the assistant never writes
        con.row_factory = sqlite3.Row
        return con

    def _scope(self, alias: str = "e") -> str:
        return f" AND {alias}.code IN ({','.join(map(str, sorted(self.allowed)))})" if self.allowed else ""

    @property
    def vocab(self) -> dict:
        """Known attribute values in the system of record (cached): the entity dictionary for routing."""
        if getattr(self, "_vocab", None) is None:
            with self._con() as con:
                col = lambda sql: [r[0] for r in con.execute(sql) if r[0]]  # noqa: E731
                techs = {t.strip() for row in col("SELECT DISTINCT technologies FROM employee_projects") for t in row.split(",")}
                self._vocab = {
                    "certificate": col("SELECT DISTINCT certificate FROM employees"),
                    "language": col("SELECT DISTINCT language FROM employee_languages"),
                    "level": col("SELECT DISTINCT level FROM employee_languages"),
                    "major": col("SELECT DISTINCT major FROM employees"),
                    "education": col("SELECT DISTINCT education FROM employees"),
                    "project": col("SELECT DISTINCT project FROM employee_projects"),
                    "technology": sorted(t for t in techs if t),
                    "domain": col("SELECT DISTINCT domain FROM employees"),
                    "title": col("SELECT DISTINCT title FROM employees"),
                    "stack": col("SELECT DISTINCT primary_stack FROM employees"),
                }
        return self._vocab

    def run(self, query: str) -> SQLResult | None:
        r = route(query, self.vocab)
        if r is None:
            return None
        tool, args = r
        return getattr(self, tool)(**args)

    def attribute_lookup(self, filters: dict) -> SQLResult:
        """Complete list of employees matching every named attribute (parameterised SQL)."""
        where, params, joins = [], [], set()
        if "certificate" in filters:
            where.append("e.certificate = ?"); params.append(filters["certificate"])
        if "major" in filters:
            where.append("e.major = ?"); params.append(filters["major"])
        if "education" in filters:
            where.append("e.education = ?"); params.append(filters["education"])
        for k in ("domain", "title"):
            if k in filters:
                where.append(f"e.{k} = ?"); params.append(filters[k])
        if "stack" in filters:
            where.append("e.primary_stack = ?"); params.append(filters["stack"])
        if "level" in filters:
            joins.add("JOIN employee_languages l ON l.code = e.code")
            where.append("l.level = ?"); params.append(filters["level"])
            if "language" in filters:
                where.append("l.language = ?"); params.append(filters["language"])
        if "project" in filters:
            joins.add("JOIN employee_projects p ON p.code = e.code")
            where.append("p.project = ?"); params.append(filters["project"])
            if "technology" in filters:
                where.append("(',' || replace(p.technologies, ', ', ',') || ',') LIKE ?"); params.append(f"%,{filters['technology']},%")
        # extra columns let the answer model apply conditions the filters do not cover (seniority, school, role)
        extra = (", p.role, p.technologies" if "project" in filters else "")
        sql = (f"SELECT DISTINCT e.code, e.fullname, e.title, e.domain, e.primary_stack, e.education, e.major, "
               f"e.school{extra} FROM employees e {' '.join(sorted(joins))} "
               f"WHERE {' AND '.join(where)}{self._scope()} ORDER BY e.code")
        with self._con() as con:
            rows = con.execute(sql, params).fetchall()
        desc = ", ".join(f"{k} = {v}" for k, v in filters.items())
        lines = [f"- {r['code']} – {r['fullname']} ({r['title']} {r['primary_stack']}, {r['domain']}; "
                 f"{r['education']} in {r['major']}, {r['school']}"
                 + (f"; role {r['role']}; {r['technologies']}" if extra else "") + ")" for r in rows]
        text = (f"[sql:attribute_lookup] All employees matching {desc} (system of record, {len(rows)} found). "
                f"Apply any other condition in the question to this list:\n" + ("\n".join(lines) or "- none"))
        return SQLResult("attribute_lookup", "sql:attribute_lookup", text, [r["code"] for r in rows], sql, tuple(params))

    def skill_threshold(self, skill: str, years: float, strict: bool = False) -> SQLResult:
        op = ">" if strict else ">="
        sql = (f"SELECT e.code, e.fullname, e.title, e.domain, s.years FROM employee_skill_years s "
               f"JOIN employees e ON e.code = s.code WHERE s.skill = ? AND s.years {op} ?{self._scope()} "
               f"ORDER BY s.years DESC, e.code")
        with self._con() as con:
            rows = con.execute(sql, (skill, years)).fetchall()
        lines = [f"- {r['code']} – {r['fullname']} ({r['title']}, {r['domain']}): {r['years']:g} yrs {skill}" for r in rows]
        text = (f"[sql:skill_threshold] Employees with {skill} {op} {years:g} years "
                f"(system of record, {len(rows)} found):\n" + ("\n".join(lines) or "- none"))
        return SQLResult("skill_threshold", "sql:skill_threshold", text, [r["code"] for r in rows], sql, (skill, years))

    def skill_holders_by_domain(self, domain: str, fewest: bool = True) -> SQLResult:
        sql = (f"SELECT s.skill, COUNT(DISTINCT s.code) n FROM employee_skill_years s JOIN employees e "
               f"ON e.code = s.code WHERE lower(e.domain) = lower(?) AND s.years > 0{self._scope()} GROUP BY s.skill")
        tot_sql = f"SELECT COUNT(*) FROM employees e WHERE lower(e.domain) = lower(?){self._scope()}"
        with self._con() as con:
            counts = {r["skill"]: r["n"] for r in con.execute(sql, (domain,))}
            total = con.execute(tot_sql, (domain,)).fetchone()[0]
            codes = [r[0] for r in con.execute(f"SELECT e.code FROM employees e WHERE lower(e.domain)=lower(?){self._scope()}", (domain,))]
        counts = {s: counts.get(s, 0) for s in config.YEAR_SKILLS}          # skills nobody holds count as 0
        target = (min if fewest else max)(counts.values())
        ties = [s for s in config.YEAR_SKILLS if counts[s] == target]       # fixed order = deterministic answer
        table = "\n".join(f"- {s}: {counts[s]} of {total}" for s in config.YEAR_SKILLS)
        text = (f"[sql:skill_holders_by_domain] Holders of each tracked skill in the {domain} domain "
                f"({total} employees in the pilot corpus):\n{table}\n"
                f"{'Fewest' if fewest else 'Most'}: {', '.join(ties)} with {target} of {total}"
                f"{' (tie; paired skills C#/.NET and HTML/CSS always have equal counts)' if len(ties) > 1 else ''}.")
        return SQLResult("skill_holders_by_domain", "sql:skill_holders_by_domain", text, codes, sql, (domain,))

    def average_years(self, skill: str) -> SQLResult:
        sql = (f"SELECT AVG(s.years), COUNT(*), MIN(s.years), MAX(s.years) FROM employee_skill_years s "
               f"JOIN employees e ON e.code = s.code WHERE s.skill = ? AND s.years > 0{self._scope()}")
        with self._con() as con:
            avg, n, lo, hi = con.execute(sql, (skill,)).fetchone()
            codes = [r[0] for r in con.execute(
                f"SELECT e.code FROM employee_skill_years s JOIN employees e ON e.code=s.code "
                f"WHERE s.skill=? AND s.years>0{self._scope()} ORDER BY s.years DESC", (skill,))]
        text = (f"[sql:average_years] {skill}: average {avg:.2f} years across {n} employees who list it "
                f"(min {lo:g}, max {hi:g}; system of record).")
        return SQLResult("average_years", "sql:average_years", text, codes, sql, (skill,))
