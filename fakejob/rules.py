"""Rule engine: red flags, match spans (for highlighting), contact extraction and safety advice."""
from __future__ import annotations

import re

# All quantifiers are bounded on purpose: unbounded ones backtrack quadratically on adversarial input (ReDoS).
EMAIL_RE = re.compile(r"\b[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,6}\b")
URL_RE = re.compile(r"https?://\S{1,500}|www\.\S{1,500}", re.I)
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,20}\d(?!\w)")

FREE_MAIL = {"gmail.com", "yahoo.com", "yahoo.in", "outlook.com", "hotmail.com", "rediffmail.com",
             "protonmail.com", "proton.me", "aol.com", "mail.com", "ymail.com", "live.com"}

SEVERITY_WEIGHT = {"high": 3, "medium": 2, "low": 1}

# (code, label, severity, regex, safety tip)
_RULES = [
    ("payment_request", "Asks you to pay a fee / deposit", "high",
     r"(registration|training|security|processing|application|joining|onboarding|visa)\s+(fee|deposit|charge|cost)"
     r"|pay\s+(a\s+)?(small\s+)?(fee|deposit)|refundable|advance\s+fee|upfront\s+(payment|fee|cost)"
     r"|send\s+money|wire\s+transfer|western\s+union|gift\s+card",
     "A genuine employer never asks you to pay money to get a job. Do not pay any fee."),
    ("sensitive_info", "Asks for sensitive personal / banking details", "high",
     r"bank\s+(account|details)|credit\s+card|debit\s+card|\bssn\b|social\s+security|aadhaar|aadhar|\botp\b"
     r"|passport\s+(copy|number)|\bpan\s+card\b",
     "Never share bank, card, OTP or ID-document details before a verified offer letter."),
    ("unrealistic_pay", "Unrealistic or guaranteed income claim", "high",
     r"(earn|make|income\s+of|salary\s+of)\s+(up\s+to\s+)?[$₹€£]?\s?\d[\d,]*\s*(k|usd|inr|rs)?\s*(/|per|a)\s*(day|daily|week|weekly)"
     r"|guaranteed\s+(income|salary|earnings)|get\s+rich|unlimited\s+(income|earning)",
     "Very high or guaranteed pay for simple work is a classic scam signal."),
    ("cheque_scam", "Cheque / equipment-purchase pattern", "high",
     r"(check|cheque)\s+(to|for)\s+(buy|purchase)\s+(the\s+)?equipment|deposit\s+the\s+(check|cheque)"
     r"|re-?shipping|package\s+forwarding|parcel\s+forwarding",
     "Cheque-deposit and re-shipping jobs are common money-laundering scams."),
    ("personal_email", "Contact through a free personal email (Gmail/Yahoo/etc.)", "medium",
     r"@(gmail|yahoo|outlook|hotmail|rediffmail|proton(mail)?|ymail|aol)\.(com|me|in)",
     "Check that the recruiter writes from the company's own domain, not a free email."),
    ("chat_app_contact", "Interview / contact via WhatsApp or Telegram", "medium",
     r"whatsapp|telegram",
     "Real hiring processes use official email / video calls, not only chat apps."),
    ("no_experience", "'No experience needed' style promise", "medium",
     r"no\s+(prior\s+)?(experience|skills?|qualification)s?\s*(needed|required|necessary)|anyone\s+can\s+(apply|do)",
     "Be careful when pay is high and no skills are required."),
    ("url_shortener", "Shortened link used", "medium",
     r"\b(bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly|rb\.gy|is\.gd)/\S*",
     "Shortened links hide the real website. Ask for the official company link."),
    ("suspicious_domain", "Link / email on a low-trust domain extension", "medium",
     r"(?:@|://|www\.)[\w.-]*\.(xyz|top|click|loan|gq|tk|ml|cf|buzz)\b",
     "Verify the website independently; low-cost domains are often used by scammers."),
    ("crypto_payment", "Mentions cryptocurrency payment", "medium",
     r"\b(bitcoin|btc|usdt)\b|crypto\s+wallet",
     "Legitimate employers do not ask for crypto payments."),
    ("urgency", "High-pressure urgency language", "low",
     r"urgent(ly)?\s+(hiring|requirement|opening|need)|immediate(ly)?\s+(joining|start|hiring)"
     r"|limited\s+(seats|slots|vacanc)|hurry",
     "Scammers rush you. Take time to verify the company."),
    ("easy_money_work", "Easy-money work (copy-paste / typing / online earning)", "low",
     r"copy[\s-]?paste|typing\s+job|online\s+(jobs?|earning)|survey\s+(job|executive)",
     "Easy-money online tasks are frequently scams."),
]
_COMPILED = [(c, label, sev, re.compile(p, re.I), tip) for c, label, sev, p, tip in _RULES]
_TIPS = {c: tip for c, _l, _s, _p, tip in _RULES}
_TIPS.update({
    "very_short": "Vague postings hide details on purpose. Ask for a full job description.",
    "no_company_profile": "Search for the company on LinkedIn / its official site before applying.",
    "no_logo": "Missing branding can mean a fake listing; verify the company independently.",
})
GENERIC_TIP = "Verify the company (official website, LinkedIn, reviews) before sharing documents or money."


def find_red_flags(text: str, *, has_company_profile: bool = True, has_logo: bool = True) -> list[dict]:
    """Return a list of {code, label, severity, evidence} for suspicious patterns."""
    text = text or ""
    flags = []
    for code, label, sev, pattern, _tip in _COMPILED:
        m = pattern.search(text)
        if m:
            flags.append({"code": code, "label": label, "severity": sev, "evidence": m.group(0).strip()[:80]})
    words = len(text.split())
    if 0 < words < 40:
        flags.append({"code": "very_short", "label": "Very short / vague description", "severity": "medium",
                      "evidence": f"{words} words"})
    if not has_company_profile:
        flags.append({"code": "no_company_profile", "label": "No company profile provided", "severity": "low",
                      "evidence": ""})
    if not has_logo:
        flags.append({"code": "no_logo", "label": "No company logo", "severity": "low", "evidence": ""})
    if text.count("!") >= 3:
        flags.append({"code": "exclamations", "label": "Excessive exclamation marks", "severity": "low",
                      "evidence": f"{text.count('!')} x '!'"})
    letters = [c for c in text if c.isalpha()]
    if len(letters) > 50 and sum(c.isupper() for c in letters) / len(letters) > 0.3:
        flags.append({"code": "all_caps", "label": "Excessive capital letters", "severity": "low", "evidence": ""})
    return flags


def rule_score(flags: list[dict]) -> float:
    """0..1 transparent score from weighted flags (independent of the ML model)."""
    return min(sum(SEVERITY_WEIGHT[f["severity"]] for f in flags) / 8.0, 1.0)


def find_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, code) of every rule match - used to highlight suspicious phrases."""
    spans = []
    for code, _l, _s, pattern, _t in _COMPILED:
        spans.extend((m.start(), m.end(), code) for m in pattern.finditer(text or ""))
    return sorted(spans)


def advice(flags: list[dict]) -> list[str]:
    """Practical safety tips for the flags found (most severe first), always ending with a generic tip."""
    ordered = sorted(flags, key=lambda f: -SEVERITY_WEIGHT[f["severity"]])
    tips = []
    for f in ordered:
        tip = _TIPS.get(f["code"])
        if tip and tip not in tips:
            tips.append(tip)
    tips.append(GENERIC_TIP)
    return tips[:6]


def analyse_contacts(text: str) -> dict:
    """Extract contact details to help the user verify the recruiter."""
    text = text or ""
    emails = list(dict.fromkeys(EMAIL_RE.findall(text)))[:10]
    return {
        "emails": emails,
        "free_email_addresses": [e for e in emails if e.rsplit("@", 1)[-1].lower() in FREE_MAIL],
        "phones": list(dict.fromkeys(m.strip() for m in PHONE_RE.findall(text)))[:10],
        "urls": list(dict.fromkeys(URL_RE.findall(text)))[:10],
    }
