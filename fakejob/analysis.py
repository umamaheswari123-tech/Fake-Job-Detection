"""Multi-layer, evidence-based analysis: one consistent verdict from independent layers.

Layers (each independent, none can silently overrule the others):
  1. ML model score          - similarity to fraudulent postings in the training data (NOT a verified probability)
  2. Scam patterns           - context-aware rules with the exact evidence text (see patterns.py)
  3. Contact / domain checks - offline consistency checks of e-mails and links (no live website lookups)
  4. Information completeness- how much a candidate needs to know is present (says nothing about legitimacy)

Scoring (documented in docs/SCORING_METHOD.md):
  scam risk R = 1 - product(1 - p_i) over DISTINCT evidence families (noisy-OR; the strongest finding of a family
  counts once), p = 0.60 high / 0.25 medium / 0.07 low, plus one ML factor (0.10-0.60 depending on the model score).
  verdict: R >= 0.60 HIGH_RISK | R >= 0.24 SUSPICIOUS | completeness < 45 % INSUFFICIENT | else LIKELY_LEGITIMATE
Every number shown to the user comes from the ``factors`` list, so the score, the flags and the verdict always agree.
"""
from __future__ import annotations

import re
from urllib.parse import quote_plus, urlparse

from . import patterns
from .schema import Analysis
from .contacts import FREE_MAIL, analyse_contacts

HIGH_RISK_AT = 0.60
SUSPICIOUS_AT = 0.24
INSUFFICIENT_BELOW = 0.45

VERDICTS = {
    "HIGH_RISK": {"label": "HIGH RISK - likely fraudulent", "icon": "🔴", "risk_level": "High", "legacy": "Fraudulent"},
    "SUSPICIOUS": {"label": "SUSPICIOUS - verify before you proceed", "icon": "🟠", "risk_level": "Medium", "legacy": "Suspicious"},
    "INSUFFICIENT": {"label": "INSUFFICIENT INFORMATION - additional verification required", "icon": "⚪",
                     "risk_level": "Unknown", "legacy": "Insufficient information"},
    "LIKELY_LEGITIMATE": {"label": "LIKELY LEGITIMATE - no scam indicators found", "icon": "🟢", "risk_level": "Low",
                          "legacy": "Legitimate"},
}
SEV_ORDER = {"high": 0, "medium": 1, "low": 2}

LIMITATIONS = [
    "This is text analysis only. It does not look up the company's website, LinkedIn page or registration, so it cannot confirm that a company is real.",
    "The ML model was trained on 2012-2014 English postings (EMSCAD) that contain very few fee-type scams, so explicit evidence is weighed above the model score.",
    "A pattern match is evidence, not proof. Always verify the employer yourself before paying money or sharing documents.",
]

# --------------------------------------------------------------------------------- known brands (impersonation)
BRAND_DOMAINS = {
    "microsoft": {"microsoft.com", "microsoftonline.com", "office.com"}, "google": {"google.com", "google.co.in", "googlemail.com", "withgoogle.com"},
    "amazon": {"amazon.com", "amazon.in", "amazon.jobs", "amazon.co.uk", "amazonaws.com"}, "tcs": {"tcs.com", "tcsion.com"},
    "infosys": {"infosys.com"}, "wipro": {"wipro.com"}, "cognizant": {"cognizant.com"}, "accenture": {"accenture.com"},
    "ibm": {"ibm.com"}, "deloitte": {"deloitte.com", "deloitte.co.in"}, "capgemini": {"capgemini.com"},
    "hcl": {"hcl.com", "hcltech.com"}, "flipkart": {"flipkart.com"}, "paytm": {"paytm.com"}, "zomato": {"zomato.com"},
    "swiggy": {"swiggy.com", "swiggy.in"}, "linkedin": {"linkedin.com"}, "netflix": {"netflix.com"}, "adobe": {"adobe.com"},
}
_BRAND_RE = re.compile(r"\b(" + "|".join(sorted(BRAND_DOMAINS, key=len, reverse=True)) + r")\b", re.I)
_SLD = {"co", "com", "org", "net", "ac", "gov", "edu"}


def registered_domain(host: str) -> str:
    parts = [p for p in (host or "").lower().strip(".").split(".") if p]
    if len(parts) >= 3 and parts[-2] in _SLD and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else (host or "").lower()


def _url_host(url: str) -> str:
    try:
        u = url if "://" in url else "http://" + url
        return (urlparse(u).hostname or "").lower()
    except ValueError:
        return ""


def _label(domain: str) -> str:
    return domain.split(".")[0] if domain else ""


def _lookalike_brand(domain: str):
    lab = _label(domain)
    for brand, official in BRAND_DOMAINS.items():
        if domain in official or lab == brand:
            continue
        for seg in re.split(r"[-_0-9]+", lab):
            if seg == brand or (len(brand) >= 5 and brand in seg):
                return brand
    return None


# --------------------------------------------------------------------------------- layer 4: completeness
_RX = lambda p: re.compile(p, re.I)  # noqa: E731
_COMPLETENESS = [
    ("Job title", 1.0, lambda j, t, c: len((j.get("title") or "").strip()) >= 3),
    ("Company identity (name / profile / official email domain)", 2.0,
     lambda j, t, c: bool((j.get("company_name") or "").strip()) or len((j.get("company_profile") or "").strip()) >= 20
     or any(e.rsplit("@", 1)[-1].lower() not in FREE_MAIL for e in c["emails"])),
    ("Job responsibilities", 2.0, lambda j, t, c: len(t.split()) >= 60 or bool(_RX(
        r"responsibilit|you will|duties|day[-\s]to[-\s]day|will be (?:responsible|working)|role involves").search(t))),
    ("Skills / qualifications / experience", 1.5, lambda j, t, c: bool(_RX(
        r"\b(?:experience|degree|b\.?\s?tech|bachelor|master|diploma|graduate|skills?|knowledge of|proficien\w*|qualification|years)\b").search(t))),
    ("Salary / stipend information", 0.5, lambda j, t, c: bool(_RX(
        r"(?:salary|stipend|ctc|lpa|compensation|pay)\b.{0,40}\d|[\u20b9$]\s?\d|\bunpaid\b").search(t))),
    ("Location / work mode", 0.5, lambda j, t, c: bool(_RX(
        r"remote|hybrid|on-?site|work from (?:home|office)|location\s*:|based (?:in|at)|office (?:in|at)").search(t))
        or bool(re.search(r"\b[A-Z][a-z]+,\s*[A-Z][a-z]+\b", t))),
    ("Employment type", 0.5, lambda j, t, c: bool(_RX(
        r"full[-\s]?time|part[-\s]?time|contract|internship|\bintern\b|permanent|freelance|temporary").search(t))),
    ("How to apply", 1.0, lambda j, t, c: bool(_RX(
        r"\bapply\b|careers?\b|send (?:your )?(?:cv|resume)|submit (?:your )?(?:cv|resume)|application portal").search(t))),
    ("Official contact (email / website / phone)", 1.0, lambda j, t, c: bool(c["emails"] or c["urls"] or c["phones"])),
]


def completeness(job: dict, text: str, contacts: dict) -> dict:
    present, missing, got, total = [], [], 0.0, 0.0
    for name, weight, test in _COMPLETENESS:
        total += weight
        try:
            ok = bool(test(job, text, contacts))
        except Exception:
            ok = False
        (present if ok else missing).append(name)
        got += weight if ok else 0.0
    return {"score": round(got / total, 3), "percent": round(100 * got / total), "present": present, "missing": missing}


# --------------------------------------------------------------------------------- layer 3: contact & domain checks
def contact_checks(job: dict, text: str, contacts: dict, findings_codes: set) -> dict:
    flags, checks = [], []
    emails = contacts["emails"]
    email_domains = [registered_domain(e.rsplit("@", 1)[-1]) for e in emails]
    free = [e for e in emails if e.rsplit("@", 1)[-1].lower() in FREE_MAIL]
    hosts = [h for h in (_url_host(u) for u in contacts["urls"]) if h]
    url_domains = [registered_domain(h) for h in hosts]
    all_domains = list(dict.fromkeys(email_domains + url_domains))
    brands = sorted({m.lower() for m in _BRAND_RE.findall(text)})
    company = (job.get("company_name") or "").strip()

    # recruiter e-mail
    if not emails:
        checks.append({"name": "Recruiter e-mail", "result": "none found", "detail": "No e-mail address in the posting."})
    elif free:
        checks.append({"name": "Recruiter e-mail", "result": "free personal e-mail", "detail": ", ".join(free[:3])})
    else:
        checks.append({"name": "Recruiter e-mail", "result": "company-style domain", "detail": ", ".join(sorted(set(email_domains))[:3])})
    # link domains
    if hosts:
        bad = [c for c in ("url_shortener", "low_trust_domain") if c in findings_codes]
        checks.append({"name": "Links in the posting", "result": "suspicious link type" if bad else "no suspicious link type",
                       "detail": ", ".join(sorted(set(url_domains))[:4])})
    else:
        checks.append({"name": "Links in the posting", "result": "none found", "detail": ""})
    # look-alike domains
    lookalikes = [(d, _lookalike_brand(d)) for d in all_domains if _lookalike_brand(d)]
    for d, b in lookalikes:
        flags.append({
            "code": "impersonation_domain", "family": "impersonation", "category": "Company & contact verification",
            "scam_type": "Fake company impersonation", "label": f"Domain imitates {b.title()}", "severity": "high",
            "evidence": d, "sentence": "", "count": 1, "spans": [],
            "why": f"'{d}' contains '{b}' but is not one of {b.title()}'s known domains. Look-alike domains are used to impersonate real companies.",
            "action": f"Do not reply. Go to the real {b.title()} careers website by typing its address yourself."})
        checks.append({"name": "Look-alike domain", "result": f"imitates {b.title()}", "detail": d})
    # brand + free e-mail mismatch
    if brands and free and not lookalikes:
        flags.append({
            "code": "brand_free_email", "family": "email", "category": "Company & contact verification",
            "scam_type": "Fake company impersonation", "label": f"Mentions {brands[0].title()} but recruiter uses a free e-mail",
            "severity": "medium", "evidence": free[0], "sentence": "", "count": 1, "spans": [],
            "why": "Big companies recruit from their own e-mail domain, not Gmail/Yahoo.",
            "action": "Verify the recruiter on the company's official careers website."})
    # brand consistency
    for b in brands[:2]:
        official = BRAND_DOMAINS[b]
        used = [d for d in all_domains if d in official]
        if used:
            checks.append({"name": f"{b.title()} domain", "result": "official domain used", "detail": ", ".join(used)})
    # company name vs domain
    name_match = False
    if company and all_domains:
        tokens = [t for t in re.split(r"[^a-z0-9]+", company.lower()) if len(t) >= 4]
        name_match = any(t in _label(d) for t in tokens for d in all_domains if d)
        checks.append({"name": "Company name vs contact domain", "result": "consistent" if name_match else "does not obviously match",
                       "detail": f"{company} / {', '.join(all_domains[:3])}"})
    official_use = any(d in BRAND_DOMAINS.get(b, ()) for b in brands for d in all_domains)
    suspicious = bool(lookalikes or free or {"url_shortener", "low_trust_domain"} & findings_codes)
    non_free_domain = [d for d in email_domains if d and d not in FREE_MAIL] + url_domains
    consistent = bool(non_free_domain) and (name_match or official_use or (set(email_domains) & set(url_domains)))
    if suspicious:
        status = "Suspicious"
    elif consistent:
        status = "Partially verified (offline checks only)"
    else:
        status = "Unable to verify"
    checks.append({"name": "Website / LinkedIn / registry lookup", "result": "not performed",
                   "detail": "This app does not browse the internet for you. Use the links below."})
    links = []
    query_name = company or (_label(non_free_domain[0]) if non_free_domain else "")
    if query_name:
        q = quote_plus(f'"{query_name}"')
        links += [{"label": f"Search: {query_name} reviews / scam", "url": f"https://www.google.com/search?q={q}+reviews+scam"},
                  {"label": f"LinkedIn company search: {query_name}",
                   "url": f"https://www.linkedin.com/search/results/companies/?keywords={quote_plus(query_name)}"}]
    for d in non_free_domain[:1]:
        links.append({"label": f"Search the domain: {d}", "url": f"https://www.google.com/search?q={quote_plus(d)}+scam+OR+fake"})
    return {"status": status, "checks": checks, "links": links[:4], "flags": flags, "brands": brands,
            "note": "A website that opens, or a company page that exists, does not prove an employer is genuine; "
                    "a missing LinkedIn page does not prove it is fake."}


# --------------------------------------------------------------------------------- scoring
def _ml_factor(score: float, threshold: float):
    if score >= 0.90:
        return 0.60, "strong"
    if score >= max(threshold, 0.75):
        return 0.45, "strong"
    if score >= threshold:
        return 0.30, "moderate"
    if score >= 0.35:
        return 0.10, "weak"
    return 0.0, "none"


def _noisy_or(ps) -> float:
    r = 1.0
    for p in ps:
        r *= 1.0 - p
    return 1.0 - r


def analyse(job: dict, text: str, model_score: float, threshold: float, top_words: dict | None = None,
            warnings: list | None = None) -> Analysis:
    text = text or ""
    contacts = analyse_contacts(text)
    det = patterns.detect(text)
    findings = list(det["findings"])
    codes = {f["code"] for f in findings}
    cc = contact_checks(job, text, contacts, codes)
    findings.extend(cc["flags"])
    findings.sort(key=lambda f: SEV_ORDER[f["severity"]])
    comp = completeness(job, text, contacts)

    # distinct families: strongest finding of each family counts once
    best: dict[str, dict] = {}
    for f in findings:
        cur = best.get(f["family"])
        if cur is None or SEV_ORDER[f["severity"]] < SEV_ORDER[cur["severity"]]:
            best[f["family"]] = f
    factors = []
    for f in findings:
        counted = best[f["family"]] is f
        factors.append({"name": f["label"], "category": f["category"], "severity": f["severity"],
                        "probability": patterns.SEVERITY_P[f["severity"]] if counted else 0.0, "counted": counted,
                        "evidence": f["evidence"], "why": f["why"], "action": f["action"],
                        "note": "" if counted else "Same kind of evidence as a stronger finding, so it is not counted twice."})
    p_ml, ml_level = _ml_factor(model_score, threshold)
    if p_ml > 0.10 and len(text.split()) < 20:      # the model is unreliable on a few words, so it cannot raise an alarm alone
        p_ml, ml_level = 0.10, "weak (text too short for a reliable score)"
    if p_ml > 0:
        factors.append({"name": "ML model score", "category": "ML model", "severity": "model", "probability": p_ml, "counted": True,
                        "evidence": f"model score {model_score:.0%}", "why": "The text resembles fraudulent postings in the training data.",
                        "action": "Treat as a prompt to verify, not as proof.", "note": ""})
    risk = _noisy_or(f["probability"] for f in factors if f["counted"])

    if risk >= HIGH_RISK_AT:
        verdict = "HIGH_RISK"
    elif risk >= SUSPICIOUS_AT:
        verdict = "SUSPICIOUS"
    elif comp["score"] < INSUFFICIENT_BELOW:
        verdict = "INSUFFICIENT"
    else:
        verdict = "LIKELY_LEGITIMATE"

    evidence_findings = [f for f in findings]
    top = evidence_findings[0] if evidence_findings else None
    miss = [m.split(" (")[0] for m in comp["missing"]][:4]
    if verdict in ("HIGH_RISK", "SUSPICIOUS") and top:
        names = "; ".join(f"{f['label']}" for f in evidence_findings[:3])
        lead = (f"{top['label']}: \u201c{top['evidence']}\u201d. " if verdict == "HIGH_RISK" and top["severity"] == "high"
                else f"Warning signs found: {names}. ")
        tail = ("Do not pay money or share documents until you have verified this employer independently."
                if verdict == "HIGH_RISK" else "Verify the company before sharing documents or money.")
        headline = lead + tail
    elif verdict in ("HIGH_RISK", "SUSPICIOUS"):
        headline = (f"No single explicit red flag was found, but the text closely matches fraudulent postings the model learned from "
                    f"(model score {model_score:.0%}). Verify the company before going further.")
    elif verdict == "INSUFFICIENT":
        headline = (f"There is too little information to judge this posting (missing: {', '.join(miss) or 'key details'}). "
                    "This is NOT a safety confirmation. Ask for full job details and verify the company.")
    else:
        headline = ("No scam indicators were found and the key job details are present. "
                    "This does not prove the company is real, so still verify it yourself.")

    reasons = [f"{f['label']} (\u201c{f['evidence']}\u201d)" if f["evidence"] else f["label"] for f in findings if f["severity"] != "low" or verdict != "LIKELY_LEGITIMATE"]
    if p_ml > 0:
        reasons.append(f"ML model score {model_score:.0%} ({ml_level} alert)")
    if verdict == "INSUFFICIENT":
        reasons.append(f"Information completeness only {comp['percent']}%")
    if model_score < threshold and any(f["severity"] == "high" for f in findings):
        reasons.append("The model scored this low, but it has seen very few fee-type scams, so the explicit evidence is trusted more.")

    # categories for the breakdown table
    cats = ["Payment requests", "Sensitive data requests", "Contact methods", "Suspicious links", "Salary & offer claims",
            "Recruitment process", "Company & contact verification"]
    breakdown = []
    for cat in cats:
        items = [f for f in findings if f["category"] == cat]
        breakdown.append({"category": cat, "status": "found" if items else "none found",
                          "items": [{"label": f["label"], "severity": f["severity"], "evidence": f["evidence"]} for f in items]})
    breakdown.append({"category": "Job description quality",
                      "status": f"{comp['percent']}% complete", "items": [{"label": f"Missing: {m}", "severity": "info", "evidence": ""} for m in comp["missing"]]})
    breakdown.append({"category": "ML model", "status": ml_level if p_ml else "no alert",
                      "items": [{"label": f"Model score {model_score:.0%}", "severity": "model", "evidence": ""}]})

    scam_types = []
    for f in findings:
        if f["scam_type"] not in [s["type"] for s in scam_types]:
            scam_types.append({"type": f["scam_type"], "evidence": f["evidence"], "severity": f["severity"]})

    steps = []
    for f in findings:
        if f["action"] not in steps:
            steps.append(f["action"])
    if verdict == "INSUFFICIENT":
        steps.insert(0, "Ask the recruiter for: " + ", ".join(m.lower() for m in miss) + ".")
    if verdict in ("HIGH_RISK", "SUSPICIOUS"):
        steps.append("Find the company's real website yourself (do not use links from the posting) and apply only through its careers page.")
    if verdict == "LIKELY_LEGITIMATE":
        steps.append("Still confirm the company on its official website and never pay money to get a job or internship.")
    steps.append("Never share OTPs, bank details or ID documents before a verified offer letter.")
    steps = list(dict.fromkeys(steps))[:7]

    return {
        "verdict": verdict, "verdict_label": VERDICTS[verdict]["label"], "icon": VERDICTS[verdict]["icon"],
        "risk_level": VERDICTS[verdict]["risk_level"], "legacy_label": VERDICTS[verdict]["legacy"],
        "headline": headline, "reasons": reasons,
        "scam_risk": {"score": round(risk, 3), "percent": round(100 * risk),
                      "method": "Noisy-OR of distinct evidence families + one ML factor (see docs/SCORING_METHOD.md)",
                      "factors": factors},
        "model": {"score": round(model_score, 4), "percent": round(100 * model_score), "threshold": round(threshold, 3),
                  "alert": ml_level, "note": "A model score, not a verified probability: it measures similarity to fraudulent "
                  "postings in the (2012-2014) training data.", "top_words": top_words or {"fake": [], "legit": []}},
        "completeness": comp, "company_check": {k: cc[k] for k in ("status", "checks", "links", "note", "brands")},
        "findings": findings, "ignored": det["ignored"], "scam_types": scam_types, "breakdown": breakdown,
        "next_steps": steps, "contacts": contacts, "text": text,
        "spans": [list(s) for s in det["spans"]], "warnings": list(warnings or []), "limitations": LIMITATIONS,
    }
