import time

import pytest

from fakejob.patterns import detect


def codes(text):
    return {f["code"] for f in detect(text)["findings"]}


def ignored(text):
    return {i["code"] for i in detect(text)["ignored"]}


@pytest.mark.parametrize("text", [
    "Pay a registration fee of Rs. 500 to confirm your seat.",
    "A refundable registration fee of $50 is required.",
    "Candidates must pay Rs 500 to confirm the seat.",
    "No experience needed, pay a registration fee to join.",      # 'no' belongs to another clause
])
def test_fee_requests_are_flagged(text):
    assert "advance_fee" in codes(text)


@pytest.mark.parametrize("text", [
    "We never ask candidates to pay any registration fee or deposit.",
    "No registration fee is required. Apply on our careers page.",
    "Candidates are not required to pay any registration fee.",
    "Beware of fake agencies that ask for a registration fee.",
    "Please do not pay anyone, even if they ask for a registration fee.",
    "We will cover the visa fee and relocation. Visa costs are reimbursed.",
])
def test_negated_or_warning_fee_mentions_are_not_flagged(text):
    assert "advance_fee" not in codes(text)
    assert "advance_fee" in ignored(text)          # ...but the user can see why it was ignored


def test_paid_internship_is_good_news_not_a_fee():
    assert not codes("This is a paid internship with paid training and weekly pay.")


def test_internship_fee_pattern():
    assert "internship_fee" in codes("Internship program fee Rs 1999 for certificate.")
    assert "internship_fee" in codes("You must pay for the internship certificate.")
    assert not codes("Unpaid internship with a stipend of Rs 10,000 per month.")


def test_whatsapp_needs_a_contact_context():
    assert "chat_app" in codes("Contact our HR on WhatsApp +91 9876543210 for the interview.")
    assert "chat_app" not in codes("Experience with WhatsApp Business API integration is a plus.")
    assert "chat_app" not in codes("We do not conduct interviews on WhatsApp or Telegram.")
    assert "chat_app" in codes("Join via wa.me/919876543210")


def test_sensitive_data_needs_a_request():
    assert "bank_details_request" in codes("Please share your bank account details to confirm the offer.")
    assert "bank_details_request" not in codes("You will build features for bank account management at a fintech.")
    assert "credential_request" in codes("Send the OTP you receive to our recruiter.")
    assert not codes("Valid driving licence required for this delivery role.")


def test_payment_channels_need_a_payment_verb():
    assert "payment_channel" in codes("Please send the amount by wire transfer or buy gift cards.")
    assert not codes("Process wire transfers and reconcile accounts daily for our bank.")


def test_pay_claims():
    assert "guaranteed_income" in codes("Guaranteed income and get rich quick.")
    assert "unrealistic_pay" in codes("Earn $5000 per week working from home.")
    assert not codes("Hourly rate $50 per hour; weekly pay available.")
    assert "guaranteed_job" in codes("100% placement guarantee with no interview required.")
    assert not codes("We do not offer guaranteed placement.")


def test_link_and_email_patterns():
    assert "personal_email" in codes("Send your CV to hr.jobs21@gmail.com")
    assert "url_shortener" in codes("Apply at bit.ly/3abcXYZ today")
    assert "low_trust_domain" in codes("Visit www.best-jobs.xyz for details")


def test_evidence_and_spans_point_into_the_text():
    text = "Hello. Pay a registration fee now."
    r = detect(text)
    f = r["findings"][0]
    s, e = f["spans"][0]
    assert text[s:e].lower().startswith("registration fee") or "fee" in text[s:e].lower()
    assert r["spans"]


@pytest.mark.parametrize("text", [
    "a" * 100_000, " " * 100_000, "fee " * 20_000, "pay " * 20_000, "whatsapp " * 8_000, "no " * 30_000,
    "(" * 50_000, "bank account " * 5_000, "send " * 20_000 + "bank details",
])
def test_hostile_input_is_fast(text):
    start = time.perf_counter()
    detect(text)
    assert time.perf_counter() - start < 5.0
