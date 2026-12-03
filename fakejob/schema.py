"""Shapes of the dictionaries returned by the analysis engine (documentation + editor/type-checker support).

They are TypedDicts, so there is no runtime cost and the JSON output of the API is unchanged.
"""
from __future__ import annotations

from typing import TypedDict


class Finding(TypedDict, total=False):
    code: str          # e.g. "internship_fee"
    family: str        # findings of one family are scored once
    category: str      # row of the risk breakdown
    scam_type: str
    label: str
    severity: str      # high | medium | low
    evidence: str      # exact text from the posting
    sentence: str
    why: str
    action: str
    count: int
    spans: list[list[int]]


class Factor(TypedDict, total=False):
    name: str
    category: str
    severity: str      # high | medium | low | model
    probability: float  # contribution to the scam risk (0 if not counted)
    counted: bool
    evidence: str
    why: str
    action: str
    note: str


class DetectResult(TypedDict):
    findings: list[Finding]
    ignored: list[dict]   # matches that were NOT counted, with the reason (negated, warning, employer pays ...)
    spans: list[tuple[int, int, str]]


class Analysis(TypedDict, total=False):
    verdict: str                  # HIGH_RISK | SUSPICIOUS | INSUFFICIENT | LIKELY_LEGITIMATE
    verdict_label: str
    icon: str
    risk_level: str
    legacy_label: str
    headline: str
    reasons: list[str]
    scam_risk: dict               # {score, percent, method, factors: list[Factor]}
    model: dict                   # {score, percent, threshold, alert, note, top_words}
    completeness: dict            # {score, percent, present, missing}
    company_check: dict           # {status, checks, links, note, brands}
    findings: list[Finding]
    ignored: list[dict]
    scam_types: list[dict]
    breakdown: list[dict]
    next_steps: list[str]
    contacts: dict
    text: str
    spans: list[list[int]]
    warnings: list[str]
    limitations: list[str]
