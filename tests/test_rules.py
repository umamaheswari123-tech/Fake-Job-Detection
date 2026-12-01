from fakejob.explain import highlight_html
from fakejob.rules import advice, analyse_contacts, find_red_flags, find_spans, rule_score

PAD = " word" * 50


def codes(text, **kw):
    return {f["code"] for f in find_red_flags(text, **kw)}


def test_payment_and_sensitive():
    assert {"payment_request", "sensitive_info"} <= codes("Pay a refundable registration fee, share bank details" + PAD)


def test_contact_flags():
    assert {"personal_email", "chat_app_contact"} <= codes("Mail jobs@gmail.com or WhatsApp us" + PAD)
    assert "url_shortener" in codes("Apply at bit.ly/abc123" + PAD)
    assert "suspicious_domain" in codes("Visit www.jobs-now.xyz" + PAD)
    assert "cheque_scam" in codes("We will send a cheque to buy equipment" + PAD)


def test_clean_posting_has_no_serious_flags():
    text = "We are hiring a backend engineer to build REST APIs. " * 8
    assert not {"payment_request", "sensitive_info", "unrealistic_pay"} & codes(text)


def test_structural_flags_and_score_bounds():
    assert {"very_short", "no_company_profile", "no_logo"} <= codes("Great job apply", has_company_profile=False, has_logo=False)
    assert rule_score([]) == 0.0
    assert rule_score(find_red_flags("Earn $5000 per week, pay registration fee, bank details WhatsApp")) <= 1.0


def test_contacts_and_advice():
    c = analyse_contacts("Write to hr@gmail.com or boss@acme.com, call +91 98765 43210, see https://acme.com")
    assert c["free_email_addresses"] == ["hr@gmail.com"] and c["urls"] and c["phones"]
    tips = advice(find_red_flags("Pay a registration fee" + PAD))
    assert "fee" in tips[0].lower() and len(tips) >= 2


def test_highlight_is_escaped_and_marks_matches():
    out = highlight_html("<script>alert(1)</script> Pay a refundable fee & WhatsApp us")
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert out.count("<mark") >= 2
    assert find_spans("nothing suspicious here") == []
