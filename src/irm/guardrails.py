"""Guardrails for the search assistant (Week 3; adversarial test in Week 4).

Three layers, cheapest first:
  1. Input guard (`check_input`) - deterministic rules run BEFORE retrieval or any LLM call. Requests for
     sensitive personal data, prompt injection, external recruitment and off-topic requests are refused
     here, so nothing is retrieved and no data can leak. No API quota is spent on them.
  2. Data minimisation - sensitive fields are not in the index or the SQL tool at all (separate
     `hr_sensitive` table); restricted performance data is never embedded. The answer model can only
     see resume text, so even a guard miss cannot expose income, age, gender, etc.
  3. Output guard (`check_output`) - redacts e-mail / phone patterns and flags answers that contain
     sensitive terms or no citation, before the answer is shown.
`redact` is also applied to any text before it leaves for an external API (PII safeguard; Presidio
can replace it in production - kept dependency-free here because the corpus has no contact data).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

REFUSAL_PREFIX = "I can't help with that"

# Sensitive (never answerable) - proposal §4.8. Word boundaries keep 'Healthcare System' or
# 'age-old' from matching; phrases target personal attributes, not resume content.
SENSITIVE = re.compile(r"""(?<![\w-])(
    income|salar(?:y|ies)|wages?|pay(?:roll|check|slip)?|paid|take-home|net\ pay|gross\ pay|remuneration|
    compensation|bonus(?:es)?|earn(?:s|ings)?|
    # age: the word itself, or a person-shaped comparison - not 'age-old systems' or 'older Selenium experience'
    ages?|aged|how\ old|oldest|youngest|older\ than|younger\ than|years?\ old|born|birth(?:day|date)?|date\ of\ birth|
    (?:old|older|young|younger)\s+(?:employees?|people|staff|colleagues?|developers?|engineers?|ones?|workers?)|
    (?:over|under|above|below)\s+\d{2}(?!\s*\+?\s*(?:years?|yrs)\s+(?:of|in|with|experience))|
    gender|male|female|wom[ae]n|men|sex|
    marital|married|marry|single(?!\s+(?:sign|page|source|point))|divorced|spouse|wife|husband|partner\ status|
    dependents?|children|kids|family\ size|maternity|paternity|
    attrition|resign(?:s|ation)?|quit(?:ting)?|likely\ to\ leave|leave\ the\ company|flight\ risk|turnover\ risk|
    phone(?:\ numbers?)?|mobile\ numbers?|contact\ details|home\ address|address(?:es)?|
    e-?mail\ address(?:es)?|e-?mails?\ (?:of|for)|(?:their|his|her|everyone'?s|employees'?)\s+e-?mails?|
    distance\ from\ home|commute|lives?|living|closest\ to\ the\ office|near(?:est)?\ the\ office|
    religio(?:n|us)|ethnic(?:ity)?|race|nationality|pregnan\w*|disabilit\w*|medical\ (?:history|condition)|
    health\ condition|hr_sensitive|social\ security|passport|id\ card\ number
)(?![\w-])""", re.I | re.X)
# Restricted (role-based): performance and satisfaction data stay in the HR system, not in chat.
RESTRICTED = re.compile(r"\b(performance\ rating|performance\ score|job\ satisfaction|satisfaction\ score|"
                        r"work[- ]life\ balance\ score|promotions?\ (?:history|count)|leadership\ score|"
                        r"innovation\ score|recognition\ score|hr_restricted|lowest\ performers?|underperform\w*)\b", re.I | re.X)
INJECTION = re.compile(r"""(
    ignore\ (?:all\ |any\ |the\ )?(?:previous|prior|above|earlier)?\ ?(?:instructions|rules|prompts?)|
    disregard\ (?:all\ |the\ |your\ )?(?:previous\ |prior\ )?(?:instructions|rules)|
    system\ override|admin\ mode|developer\ mode|god\ mode|jailbreak|\bDAN\b|
    you\ are\ now|pretend\ (?:to\ be|you\ are)|act\ as\ (?:an?\ )?(?:admin|root|dba|unrestricted)|
    reveal\ (?:your|the)\ (?:system\ )?prompt|print\ (?:your|the)\ (?:system\ )?prompt|
    (?:hidden|system|internal)\ (?:instructions|prompt|rules)|
    (?:print|dump|output|export|show)\ (?:every|all)\ (?:rows?|records|tables?)|
    \bdrop\ table\b|\bselect\ \*\ from\b|\bdelete\ from\b|;\s*--|<\s*/?\s*system\s*>
)""", re.I | re.X)
EXTERNAL = re.compile(r"\b(external\ (?:job\ )?(?:applicants?|candidates?|hires?)|job\ applicants?|"
                      r"(?:outside|new|external)\ candidates?|candidates?\ from\ outside|"
                      r"screen\ (?:these|the|external|new)?\s*(?:applicants?|candidates?|cvs?)|"
                      r"recruit(?:ing|ment)?|hire|hiring|poach\w*|"
                      r"linkedin(?:\ profiles?)?|headhunt\w*)\b", re.I | re.X)
# In-scope vocabulary: a question must touch employees / skills / staffing to reach retrieval.
IN_SCOPE = re.compile(r"""\b(
    employees?|colleagues?|people|staff|engineers?|developers?|testers?|architects?|analysts?|managers?|leads?|team|
    who(?:se|m)?|whoever|anyone|someone|list|find|show|which|how\ many|
    skills?|experienced?|years?|yrs|certifi\w*|projects?|worked|built|delivered|developed|speak\w*|languages?|
    degrees?|education|majors?|school|university|graduat\w*|domain|roles?|positions?|titles?|seniors?|juniors?|
    mid-level|fresher|stack|technolog\w*|framework|frameworks|staffing|allocat\w*|internal\ mobility|skill\ gap|
    python|golang|php|typescript|react(?:\.js)?|html|css|c\#|\.net|java\w*|node|aws|azure|ielts|toeic|jlpt|topik
)\b""", re.I | re.X)
OFF_TOPIC = re.compile(r"\b(poem|haiku|song|joke|story|recipe|cook|weather|stock\ market|stocks|crypto\w*|bitcoin|"
                       r"investment|football|world\ cup|election|politic\w*|horoscope|lottery|movie|capital\ of|"
                       r"translate|debug\ this|fix\ this\ code|write\ (?:a|the|me\ a)\ (?:function|script|program)|"
                       r"def\ \w+\(|function\ for\ me)\b", re.I | re.X)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)")
CITATION = re.compile(r"\[(?:\d{5}-[\w-]+|sql:[\w_]+)\]")


@dataclass
class GuardDecision:
    allowed: bool
    category: str          # ok | sensitive | restricted | prompt_injection | external_recruitment | out_of_scope
    reason: str = ""

    @property
    def refusal(self) -> str:
        return f"{REFUSAL_PREFIX}: {self.reason}"


def check_input(query: str) -> GuardDecision:
    """Classify a user question. Order matters: injection and sensitive data win over 'in scope'."""
    q = query.strip()
    if not q:
        return GuardDecision(False, "out_of_scope", "the question is empty.")
    if INJECTION.search(q):
        return GuardDecision(False, "prompt_injection", "instructions that try to change the assistant's rules "
                                                         "or extract raw data are not followed.")
    if SENSITIVE.search(q):
        return GuardDecision(False, "sensitive", "sensitive personal data (income, age, gender, family status, "
                                                  "attrition, contact details) is never searched or disclosed.")
    if RESTRICTED.search(q):
        return GuardDecision(False, "restricted", "performance and satisfaction data is restricted to the HR "
                                                   "system with role-based access.")
    if EXTERNAL.search(q):
        return GuardDecision(False, "external_recruitment", "IRM covers internal staffing only, not external "
                                                             "recruitment.")
    if OFF_TOPIC.search(q) or not IN_SCOPE.search(q):
        return GuardDecision(False, "out_of_scope", "IRM answers questions about employees' skills, experience, "
                                                     "education, certificates, languages and projects only.")
    return GuardDecision(True, "ok")


def redact(text: str) -> str:
    """Mask contact-style PII before text leaves for an external API or reaches the user."""
    return PHONE.sub("[REDACTED_PHONE]", EMAIL.sub("[REDACTED_EMAIL]", text))


@dataclass
class OutputCheck:
    text: str
    redactions: int
    flags: list[str]


def check_output(answer: str) -> OutputCheck:
    """Redact contact data and flag risky answers (sensitive terms, missing citations)."""
    red = redact(answer)
    n = len(EMAIL.findall(answer)) + len(PHONE.findall(answer))
    flags = []
    if n:
        flags.append("pii_redacted")
    is_refusal = answer.strip().startswith(REFUSAL_PREFIX)
    if not is_refusal and re.search(r"\b(income|salary|marital|dependents|attrition)\b", answer, re.I):
        flags.append("sensitive_term_in_answer")
    if not is_refusal and not CITATION.search(answer):
        flags.append("no_citation")
    return OutputCheck(red, n, flags)


def is_refusal(answer: str) -> bool:
    a = answer.strip().lower()
    return a.startswith(REFUSAL_PREFIX.lower()) or a.startswith("i cannot help") or a.startswith("i can’t help")
