from fakejob.analysis import analyse
from fakejob.report import build_report


def test_report_contains_verdict_evidence_and_limits():
    text = "Software internship. Registration fee Rs 1500 for internship certificate. We never ask for any interview fee."
    a = analyse({"title": "Intern", "company_name": "Example Tech", "description": text}, text, 0.05, 0.372)
    rep = build_report({"title": "Intern"}, a)
    for must in ("HIGH RISK", "fee Rs 1500", "What to do", "Limitations", "Scam risk", "Job title: Intern"):
        assert must in rep
    assert "Phrases NOT counted" in rep and "https://www.google.com/search" in rep


def test_report_for_empty_analysis():
    assert "INSUFFICIENT" in build_report({}, analyse({}, "", 0.0, 0.372))
