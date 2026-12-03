"""Contact-detail helpers: e-mail / URL / phone extraction and the free-mail list.

User-facing scam evidence lives in patterns.py (single source of truth). These regexes are also used by the text
normaliser in preprocessing.py, so keep them unchanged unless you retrain the model.
"""
from __future__ import annotations

import re

# All quantifiers are bounded on purpose: unbounded ones backtrack quadratically on adversarial input (ReDoS).
EMAIL_RE = re.compile(r"\b[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,6}\b")
URL_RE = re.compile(r"https?://\S{1,500}|www\.\S{1,500}", re.I)
PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\s().-]{8,20}\d(?!\w)")

FREE_MAIL = {"gmail.com", "yahoo.com", "yahoo.in", "outlook.com", "hotmail.com", "rediffmail.com",
             "protonmail.com", "proton.me", "aol.com", "mail.com", "ymail.com", "live.com"}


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
