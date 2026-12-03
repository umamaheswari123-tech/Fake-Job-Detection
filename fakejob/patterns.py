"""Context-aware scam-pattern detection.

Unlike plain keyword lists, every match is checked in its sentence:
  * negated phrases are ignored   ("we NEVER ask for a registration fee")
  * scam warnings are ignored     ("beware of fake agencies that charge fees")
  * sensitive-data / chat-app mentions only count when they look like a request or a contact method
Ignored matches are returned too (``ignored``) so the user can see why something was not counted.
All regex quantifiers are bounded to avoid catastrophic backtracking on hostile input.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

from .schema import DetectResult

MAX_MATCHES_PER_PATTERN = 25   # distinct matches kept per pattern
MAX_EXAMINED_PER_PATTERN = 80  # matches examined per pattern (counted or ignored): hard cap on work
_FLAGS = re.I

# ----------------------------------------------------------------------------- context helpers
_NEG_WORD = re.compile(
    r"\b(?:no|not|never|without|neither|nor|none|zero|cannot|can't|cant|don't|dont|doesn't|doesnt|didn't|"
    r"won't|wont|isn't|aren't|wasn't|nothing|nobody)\b", _FLAGS)
_CLAUSE_BREAK = re.compile(r"[,;:()\u2013\u2014]|\b(?:but|however|except|though|although|once|if|and\s+then)\b", _FLAGS)
_EMPLOYER_PAYS = re.compile(
    r"\b(?:we|company|employer|client)\s{1,3}(?:will\s{1,3})?(?:cover|covers|pay|pays|reimburse|reimburses|sponsor|sponsors|bear|bears|provide|provides)\b", _FLAGS)
_PAID_BY_US_AFTER = re.compile(
    r"^\W{0,3}(?:(?:is|are|will\s{1,3}be|shall\s{1,3}be|being)\s{1,3})?(?:covered|reimbursed|paid|borne|sponsored|waived|provided|taken\s{1,3}care)\b", _FLAGS)
_NEG_AFTER = re.compile(
    r"^\W{0,3}(?:(?:is|are|will\s{1,3}be|shall\s{1,3}be|would\s{1,3}be|being)\s{1,3})?(?:not|never)\s{1,3}"
    r"(?:be\s{1,3})?(?:required|needed|charged|collected|asked|applicable|payable|necessary|demanded|taken|levied)"
    r"|^\W{0,3}(?:(?:is|are)\s{1,3})?(?:free|waived|zero|nil)\b"
    r"|^.{0,25}?(?:free\s{1,3}of\s{1,3}charge|at\s{1,3}no\s{1,3}(?:extra\s{1,3})?cost|no\s{1,3}(?:charge|cost)s?\b)",
    _FLAGS | re.S)
_ADVISORY = re.compile(
    r"\b(?:beware|be\s{1,3}aware|be\s{1,3}careful|caution|warning|alert|phishing|stay\s{1,3}safe|protect\s{1,3}yourself|"
    r"scam(?:s|mers?)?|fraud(?:ulent|sters?)?|fake|impersonat\w{0,8}|"
    r"do\s{1,3}not\s{1,3}(?:pay|share|send)|don't\s{1,3}(?:pay|share|send)|never\s{1,3}(?:pay|share|send|ask|charge)|"
    r"(?:will|does|do)\s{1,3}not\s{1,3}(?:ask|charge|request)|won't\s{1,3}(?:ask|charge))\b", _FLAGS)
_DEMAND = re.compile(
    r"\b(?:must|mandatory|compulsory|need\s{1,3}to|needs\s{1,3}to|have\s{1,3}to|has\s{1,3}to|required\s{1,3}to|"
    r"is\s{1,3}required|are\s{1,3}required|will\s{1,3}be\s{1,3}(?:asked|required)|asked\s{1,3}to)\b", _FLAGS)
_REQUEST_VERB = re.compile(
    r"\b(?:shar(?:e|ed|ing)|send(?:ing)?|sent|provid(?:e|ed|ing)|submit(?:ted|ting)?|giv(?:e|en|ing)|upload(?:ed|ing)?|"
    r"forward(?:ed|ing)?|e-?mail(?:ed|ing)?|mail(?:ed|ing)?|whatsapp(?:ed|ing)?|collect(?:ed|ing)?|attach(?:ed|ing)?|"
    r"tell|fill(?:ed|ing)?|enter(?:ed|ing)?|verif(?:y|ied|ication)|confirm)\b", _FLAGS)
_CONTACT_CONTEXT = re.compile(
    r"\b(?:contact|message|msg|text|ping|reach|join|chat|interview|apply|send|call|dm|connect|number|group|channel|"
    r"only|via|through|hr|recruit\w{0,6}|manager)\b", _FLAGS)


@dataclass(frozen=True)
class Pattern:
    code: str
    family: str          # patterns of one family are scored once (strongest wins) so they never double count
    category: str        # shown in the risk breakdown
    scam_type: str
    label: str
    severity: str        # high | medium | low
    regex: re.Pattern
    why: str
    action: str
    negatable: bool = True
    needs_request: bool = False   # only counts if a "send / share / provide ..." verb is nearby
    needs_contact: bool = False   # only counts if it looks like a contact / interview channel


def _p(code, family, category, scam_type, label, severity, rx, why, action, **kw) -> Pattern:
    return Pattern(code, family, category, scam_type, label, severity, re.compile(rx, _FLAGS), why, action, **kw)


PAY = "Payment requests"
SENS = "Sensitive data requests"
CONTACT = "Contact methods"
LINKS = "Suspicious links"
SALARY = "Salary & offer claims"
PROCESS = "Recruitment process"

PATTERNS: list[Pattern] = [
    # --- fees (priority order: most specific first) ---------------------------------------------------------
    _p("internship_fee", "fee", PAY, "Fake internship / training-fee scam", "Asks you to pay for an internship / training / certificate", "high",
       r"\b(?:internship|intern|training|course|certification|certificate|placement|bootcamp|programme|program|workshop|kit)"
       r"\s{1,3}(?:program(?:me)?\s{1,3}|registration\s{1,3})?(?:fee|fees|charges?|cost|costs|amount|deposit)\b"
       r"|\b(?:pay|payable)\s{1,3}(?:for|towards)\s{1,3}(?:the\s{1,3}|an\s{1,3}|your\s{1,3})?"
       r"(?:internship|training|certificate|certification|placement|course)\b"
       r"|\b(?:fee|fees|charges?)\s{1,3}(?:of\s{1,3})?(?:rs\.?|inr|\u20b9|\$)?\s{0,2}\d[\d,]{2,8}\s{0,3}(?:/-)?\s{0,3}"
       r"(?:for|towards|to\s{1,3}join|to\s{1,3}enrol(?:l)?)\s{1,3}(?:the\s{1,3})?"
       r"(?:internship|training|course|certificate|program(?:me)?)\b",
       "The posting asks candidates to pay money for an internship, training or certificate. Genuine employers do not "
       "charge to give you a job or internship. (Paid courses can be legitimate, but then it is a course, not a job.)",
       "Do not pay. Check the company on its official website and ask in writing what exactly the fee is for."),
    _p("security_deposit", "fee", PAY, "Registration / advance-fee scam", "Asks for a security deposit", "high",
       r"\bsecurity\s{1,3}(?:deposit|money|amount)\b|\bcaution\s{1,3}(?:money|deposit)\b|\brefundable\s{1,3}(?:deposit|security)\b",
       "Deposits before you have a job are a classic advance-fee scam pattern.",
       "Do not pay any deposit before a verified offer letter on the company's official letterhead."),
    _p("advance_fee", "fee", PAY, "Registration / advance-fee scam", "Asks you to pay a fee or deposit", "high",
       r"\b(?:registration|processing|application|joining|onboarding|verification|document(?:ation)?|admin(?:istration)?|"
       r"enrol(?:l)?ment|interview|medical|background[\s-]check|visa)\s{1,3}(?:fee|fees|deposit|charge|charges|cost|costs|amount)\b"
       r"|\b(?:pay|deposit|submit)\s{1,3}(?:a\s{1,3}|an\s{1,3}|the\s{1,3}|some\s{1,3}|small\s{1,3}|nominal\s{1,3}|"
       r"minimal\s{1,3}|initial\s{1,3})?(?:fee|fees|deposit|charges?|amount)\b"
       r"|\b(?:you|candidates?|applicants?)\s{1,3}(?:must|need\s{1,3}to|have\s{1,3}to|will\s{1,3}(?:need|have)\s{1,3}to|"
       r"are\s{1,3}required\s{1,3}to|should)\s{1,3}pay\b"
       r"|\badvance\s{1,3}fee\b|\bupfront\s{1,3}(?:fee|payment)\b|\bsend\s{1,3}(?:us|me)\s{1,3}(?:the\s{1,3})?money\b"
       r"|\brefundable\s{1,3}(?:registration\s{1,3}|joining\s{1,3}|processing\s{1,3})?(?:fee|fees|amount|payment)\b",
       "Asking candidates for money is the most common job-scam signal. Real employers pay you; they do not charge you.",
       "Do not pay. Verify the employer independently before sharing money or documents."),
    _p("payment_channel", "fee", PAY, "Registration / advance-fee scam", "Payment by wire transfer / Western Union / gift card", "high",
       r"\b(?:pay|send|transfer|deposit|purchase|buy)\b[^.!?\n]{0,40}\b(?:wire\s{1,3}transfer|western\s{1,3}union|gift\s{1,3}cards?|moneygram)\b",
       "Wire transfers, Western Union and gift cards are untraceable payment methods favoured by scammers.",
       "Never pay an employer by wire transfer, Western Union or gift card."),
    _p("equipment_purchase", "purchase", PAY, "Equipment-purchase / cheque scam", "Equipment-purchase, cheque or re-shipping pattern", "high",
       r"\b(?:buy|purchase|order)\s{1,3}(?:the\s{1,3}|your\s{1,3})?(?:laptop|equipment|kit|software|device|phone|tablet|materials)"
       r"\s{1,3}(?:from|through|via|using)\s{1,3}(?:our|the|a|your)\s{1,3}(?:vendor|supplier|link|company|website|portal)\b"
       r"|\b(?:cheque|check)\s{1,3}(?:will\s{1,3}be\s{1,3}(?:sent|mailed|issued)|to\s{1,3}(?:buy|purchase))\b"
       r"|\bdeposit\s{1,3}(?:the\s{1,3})?(?:cheque|check)\b|\bre-?shipping\b|\bpackage\s{1,3}forwarding\b"
       r"|\bparcel\s{1,3}forwarding\b|\breimburse(?:d|ment)?\s{1,3}(?:you\s{1,3})?(?:later|after|once)\b",
       "Being asked to buy equipment first (to be 'reimbursed'), deposit a cheque or re-ship parcels are known scam methods.",
       "Never buy equipment or move money for an employer you have not verified."),
    # --- sensitive data --------------------------------------------------------------------------------------
    _p("credential_request", "sensitive", SENS, "Identity theft / bank-data collection", "Asks for OTP / PIN / card details", "high",
       r"\botp\b|\bone[-\s]time\s{1,3}password\b|\bcvv\b|\bupi\s{1,3}pin\b|\batm\s{1,3}pin\b|\bnet[-\s]?banking\b"
       r"|\b(?:card|debit\s{1,3}card|credit\s{1,3}card)\s{1,3}(?:number|details|info(?:rmation)?)\b",
       "OTPs, PINs and card details give direct access to your money. No employer needs them.",
       "Never share OTPs, PINs, CVV or card details with anyone.", needs_request=True),
    _p("bank_details_request", "sensitive", SENS, "Identity theft / bank-data collection", "Asks for bank account details", "high",
       r"\bbank\s{1,3}(?:account|details|login|statement|passbook|credentials)\b|\baccount\s{1,3}(?:number|details)\b|\bifsc\b|\bpassbook\b",
       "A job advertisement should not collect bank details. Genuine employers ask only after a verified offer and joining.",
       "Do not share bank details before you have a verified offer letter and have met the employer.", needs_request=True),
    _p("id_document_request", "sensitive", SENS, "Identity theft / bank-data collection", "Asks for ID documents", "medium",
       r"\baadhaa?r\b|\bpan\s{1,3}(?:card|number)\b|\bpassport\s{1,3}(?:copy|number|scan)\b|\bssn\b|\bsocial\s{1,3}security\b"
       r"|\bvoter\s{1,3}id\b",
       "Identity documents can be misused. Genuine employers collect them only at joining, through official channels.",
       "Share ID documents only after a verified offer, and never by WhatsApp or personal email.", needs_request=True),
    # --- process / promises ----------------------------------------------------------------------------------
    _p("guaranteed_job", "guarantee", PROCESS, "Guaranteed placement scam", "Guaranteed job / no interview", "medium",
       r"\b(?:100\s?%|guaranteed|assured)\s{1,3}(?:job|jobs|placement|selection|employment|offer|hiring|internship|joining)\b"
       r"|\bno\s{1,3}interview\s{1,3}(?:is\s{1,3}|are\s{1,3})?(?:required|needed|necessary)\b|\bwithout\s{1,3}(?:any\s{1,3})?interview\b"
       r"|\bdirect\s{1,3}(?:joining|selection|offer)\b|\binstant\s{1,3}(?:offer|selection|joining|hiring)\b"
       r"|\b(?:selected|hired)\s{1,3}(?:directly|instantly)\b|\bjob\s{1,3}guarantee\b",
       "Real hiring involves screening or an interview. Guaranteed selection is a common scam promise.",
       "Be careful with 'guaranteed' offers. Ask what the selection process is and who conducts it."),
    _p("overseas_offer", "overseas", PROCESS, "Fake overseas job / visa scam", "Free visa / ticket / permit promise", "low",
       r"\b(?:free|guaranteed|assured)\s{1,3}(?:visa|work\s{1,3}permit|air\s{1,3}ticket|ticket|flight|accommodation)\b",
       "Free visas and guaranteed work permits are typical of fake overseas-job offers.",
       "Check the agency on your government's official recruiter list before paying or travelling."),
    _p("govt_job_scam", "govt", PROCESS, "Fake government job scam", "'Guaranteed / direct' government job", "medium",
       r"\b(?:guaranteed|assured|direct|backdoor|back[\s-]door)\s{1,3}(?:government|govt\.?|sarkari|railway|railways|bank|psu)\s{1,3}"
       r"(?:job|jobs|appointment|posting|selection)\b",
       "Government jobs are filled through official exams and notifications, not through agents.",
       "Check the official recruitment notification on the department's own website."),
    _p("urgency", "pressure", PROCESS, "Pressure tactics", "High-pressure urgency", "low",
       r"\burgent(?:ly)?\s{1,3}(?:hiring|requirement|opening|need)\b|\blimited\s{1,3}(?:seats|slots|vacanc\w{1,6}|positions)\b"
       r"|\b(?:apply|register|pay|confirm)\s{1,3}(?:now|today|immediately)\s{1,3}(?:or|before|to\s{1,3}avoid)\b"
       r"|\blast\s{1,3}(?:date|chance)\s{1,3}(?:is\s{1,3})?(?:today|tomorrow)\b|\bhurry\b|\boffer\s{1,3}(?:expires|ends)\s{1,3}(?:today|soon|tonight)\b",
       "Scammers rush you so you do not check. One urgency phrase alone is weak evidence.",
       "Take your time. A real employer will wait while you verify them."),
    # --- salary / offer claims -------------------------------------------------------------------------------
    _p("guaranteed_income", "pay", SALARY, "Unrealistic-salary / work-from-home scam", "Guaranteed or unlimited income claim", "high",
       r"\bguaranteed\s{1,3}(?:income|earnings?|returns?|profit|payout)\b|\bget\s{1,3}rich\b"
       r"|\bearn\s{1,3}(?:lakhs?|thousands?|crores?)\s{1,3}(?:from\s{1,3}home|daily|weekly|per\s{1,3}(?:day|week))\b|\bdouble\s{1,3}your\s{1,3}(?:money|income)\b",
       "Guaranteed or unlimited income is not offered by real employers.",
       "Treat guaranteed-income promises as a scam signal until proven otherwise."),
    _p("unlimited_earning", "pay", SALARY, "Unrealistic-salary / work-from-home scam", "'Unlimited earning' claim", "low",
       r"\bunlimited\s{1,3}(?:income|earning|earnings)\b",
       "Common in genuine commission-based sales ads too, so this is weak evidence on its own.",
       "Ask how pay is calculated and what a typical person actually earns."),
    _p("unrealistic_pay", "pay", SALARY, "Unrealistic-salary / work-from-home scam", "Very high daily / weekly pay claim", "medium",
       r"\b(?:earn|make|income|salary|stipend|get|receive)\s{1,3}(?:of\s{1,3}|up\s{1,3}to\s{1,3}|upto\s{1,3}|around\s{1,3}|about\s{1,3})?"
       r"(?:rs\.?|inr|\u20b9|\$|usd)?\s{0,2}\d[\d,]{2,8}\s{0,3}(?:k|usd|inr|rs)?\s{0,3}(?:/|per\s{1,3}|a\s{1,3}|every\s{1,3}|each\s{1,3})\s{0,2}(?:day|daily|week|weekly)\b"
       r"|\bdaily\s{1,3}(?:payment|payout|income)\b|\bweekly\s{1,3}(?:payout|income)\b|\b(?:lakh|lac|crore)s?\s{1,3}(?:per|a|every)\s{1,3}(?:week|day)\b",
       "Large daily or weekly earnings for simple work are a typical scam hook.",
       "Compare the pay with the market rate for this role and be sceptical of unusually high offers."),
    _p("easy_money_work", "work", SALARY, "Unrealistic-salary / work-from-home scam", "Easy-money online task work", "low",
       r"\b(?:data\s{1,3}entry|typing|copy[\s-]?paste|form\s{1,3}filling|captcha|like\s{1,3}(?:and|&)\s{1,3}share|survey|ad\s{1,3}posting|"
       r"online\s{1,3}(?:earning|income))\s{1,3}(?:job|jobs|work|task|tasks|earning|income)\b",
       "Simple online tasks paid generously are often scams (real data-entry jobs exist, so this is weak evidence alone).",
       "Check what you would actually do and who pays you before investing time."),
    _p("no_experience", "noexp", SALARY, "Unrealistic-salary / work-from-home scam", "'No experience / skills needed' promise", "low",
       r"\bno\s{1,3}(?:prior\s{1,3})?(?:experience|skills?|qualification|investment)s?\s{1,3}(?:is\s{1,3}|are\s{1,3})?(?:needed|required|necessary)\b|\banyone\s{1,3}can\s{1,3}(?:apply|do)\b",
       "Fresher roles can truly need no experience, so this is weak alone, but it matters when pay is unusually high.",
       "Ask what the job involves and how pay is calculated."),
    # --- contact methods -------------------------------------------------------------------------------------
    _p("chat_app", "chat", CONTACT, "WhatsApp / Telegram recruitment scam", "Recruitment through WhatsApp / Telegram", "medium",
       r"\bwhats\s?app\b|\btelegram\b|\bwechat\b|\bsignal\s{1,3}app\b|\bwa\.me/|\bt\.me/|chat\.whatsapp\.com",
       "Genuine companies hire through official email, portals and video calls. Chat-app-only hiring is common in scams.",
       "Ask for an official company email and a video interview; do not continue only on a chat app.", needs_contact=True),
    _p("personal_email", "email", CONTACT, "Fake recruiter contact", "Recruiter uses a free personal email", "medium",
       r"[\w.+-]{1,64}@(?:gmail|googlemail|yahoo|ymail|outlook|hotmail|live|rediffmail|protonmail|proton|aol|icloud)\.(?:com|me|in|co\.in)\b",
       "Companies normally recruit from their own email domain. (Very small firms sometimes use free email, so verify.)",
       "Confirm the recruiter on the company's official website or LinkedIn before replying.", negatable=False),
    # --- links -----------------------------------------------------------------------------------------------
    _p("url_shortener", "link", LINKS, "Suspicious link", "Shortened link hides the real website", "medium",
       r"\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl|cutt\.ly|rb\.gy|is\.gd|shorturl\.at|ow\.ly|tiny\.cc|rebrand\.ly)/\S{0,100}",
       "Shortened links hide where you will land.",
       "Do not click. Ask for the official company link.", negatable=False),
    _p("low_trust_domain", "link", LINKS, "Suspicious link", "Link / email on a low-trust domain", "medium",
       r"(?:@|://|\bwww\.)[\w.-]{1,100}\.(?:xyz|top|click|loan|gq|tk|ml|cf|buzz|icu|cyou|monster|rest)\b",
       "Cheap domain endings are frequently used by scammers (not proof by themselves).",
       "Open the company's real website yourself (search for it) instead of using this link.", negatable=False),
    _p("form_link", "link", LINKS, "Data-collection form", "Application through an online form", "low",
       r"\bdocs\.google\.com/forms|\bforms\.gle/|\btypeform\.com|\bforms\.office\.com",
       "Many genuine teams use online forms, but scammers use them to collect personal data. Weak evidence alone.",
       "Do not put ID or bank details in a form unless you verified the employer.", negatable=False),
]
PATTERN_BY_CODE = {p.code: p for p in PATTERNS}
SEVERITY_P = {"high": 0.60, "medium": 0.25, "low": 0.07}   # evidence strength of one distinct finding


# ----------------------------------------------------------------------------- detection
def _sentences(text: str) -> tuple[list[tuple[int, int]], list[int]]:
    spans = [(m.start(), m.end()) for m in re.finditer(r"[^.!?\n]+[.!?\n]?", text)]
    return spans, [s for s, _ in spans]


def _context_check(pat: Pattern, text: str, s: int, e: int, sent_start: int, sent_end: int):
    """Return None if the match counts, else a short reason it is ignored."""
    # bounded windows: cost per match stays constant even for a 100 000-character "sentence" without punctuation
    sentence = text[max(sent_start, s - 250):min(sent_end, e + 250)]
    before_all = text[max(sent_start, s - 300):s]
    after = text[e:min(sent_end, e + 70)]
    if pat.negatable:
        clause = _CLAUSE_BREAK.split(before_all)[-1] if before_all else ""
        tail = " ".join(clause.split()[-7:])
        if _NEG_WORD.search(tail):
            return "the sentence says this is NOT the case"
        if _NEG_AFTER.search(after):
            return "the sentence says this is NOT required / free"
        if _EMPLOYER_PAYS.search(tail) or _PAID_BY_US_AFTER.search(after):
            return "the employer covers this cost"
        if _ADVISORY.search(sentence) and not _DEMAND.search(sentence):
            return "the sentence is a warning about scams"
    if pat.needs_request:
        window = text[max(sent_start, s - 70):s] + " " + after[:50]
        if not _REQUEST_VERB.search(window):
            return "mentioned, but not as a request"
    if pat.needs_contact and "/" not in text[s:e]:
        window = text[max(0, s - 50):s] + " " + text[e:e + 50]
        if not _CONTACT_CONTEXT.search(window):
            return "mentioned, but not as a contact / interview channel"
    return None


def detect(text: str) -> DetectResult:
    """Find scam patterns in ``text``. Returns {'findings': [...], 'ignored': [...], 'spans': [...]}."""
    text = text or ""
    sents, starts = _sentences(text)
    accepted: list[tuple[int, int, str]] = []            # spans (start, end, family)
    findings: dict[str, dict] = {}
    ignored: list[dict] = []
    for pat in PATTERNS:
        count = examined = 0
        for m in pat.regex.finditer(text):
            examined += 1
            if count >= MAX_MATCHES_PER_PATTERN or examined > MAX_EXAMINED_PER_PATTERN:
                break
            s, e = m.start(), m.end()
            if any(fam == pat.family and s < ae and as_ < e for as_, ae, fam in accepted):
                continue                                  # a more specific pattern of the same family already covers it
            i = max(bisect.bisect_right(starts, s) - 1, 0)
            ss, se = sents[i] if sents else (0, len(text))
            reason = _context_check(pat, text, s, e, ss, se)
            snippet = " ".join(text[s:e].split())[:90]
            if reason:
                if len(ignored) < 12:
                    ignored.append({"code": pat.code, "label": pat.label, "evidence": snippet,
                                    "sentence": " ".join(text[ss:min(se, ss + 600)].split())[:200], "reason": reason})
                continue
            count += 1
            accepted.append((s, e, pat.family))
            if pat.code not in findings:
                findings[pat.code] = {
                    "code": pat.code, "family": pat.family, "category": pat.category, "scam_type": pat.scam_type,
                    "label": pat.label, "severity": pat.severity, "evidence": snippet,
                    "sentence": " ".join(text[ss:min(se, ss + 600)].split())[:200], "why": pat.why, "action": pat.action,
                    "count": 1, "spans": [[s, e]]}
            else:
                findings[pat.code]["count"] += 1
                findings[pat.code]["spans"].append([s, e])
    spans = sorted((s, e, f["code"]) for f in findings.values() for s, e in f["spans"])
    return {"findings": list(findings.values()), "ignored": ignored, "spans": spans}
