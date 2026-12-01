from fakejob.preprocessing import clean_text


def test_handles_bad_input():
    assert clean_text(None) == "" and clean_text(float("nan")) == "" and clean_text("   ") == ""


def test_removes_stopwords_and_lowercases():
    out = clean_text("The Developers are WRITING the code")
    assert "the" not in out.split() and out == out.lower()


def test_replaces_contact_details_with_tokens():
    out = clean_text("Mail hr@gmail.com or visit https://x.com or call +91 9876543210. Pay $500")
    for tok in ("emailtoken", "urltoken", "phonetoken", "moneytoken"):
        assert tok in out
    assert "gmail" not in out


def test_strips_html_and_truncates_huge_text():
    assert "div" not in clean_text("<div>Python developer</div>").split()
    assert isinstance(clean_text("python " * 200_000), str)
