from fakejob.contacts import FREE_MAIL, analyse_contacts


def test_contacts_are_extracted_and_free_mail_is_identified():
    c = analyse_contacts("Write to hr@gmail.com or boss@acme.com, call +91 98765 43210, see https://acme.com")
    assert c["free_email_addresses"] == ["hr@gmail.com"] and c["urls"] and c["phones"]
    assert "gmail.com" in FREE_MAIL


def test_contacts_of_empty_or_none():
    assert analyse_contacts("")["emails"] == [] and analyse_contacts(None)["urls"] == []
