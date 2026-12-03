import io

import pytest

from fakejob import config, docs
from fakejob.docs import DocumentError, extract_text
from tests.pdfmaker import make_pdf

TEXT = "Software internship. Pay a registration fee of Rs 500 to confirm your seat."


def test_txt_roundtrip_and_cleaning():
    out = extract_text("offer.txt", ("  Hello   world \n\n\n\n" + TEXT).encode("utf-8"))
    assert out.startswith("Hello world") and "\n\n\n" not in out


def test_txt_with_bad_bytes_does_not_crash():
    assert "fee" in extract_text("o.txt", b"\xff\xfe pay a fee \x00\x00")


@pytest.mark.skipif("docx" not in docs.supported_types(), reason="python-docx not installed")
def test_docx_paragraphs_and_tables():
    import docx
    d = docx.Document()
    d.add_paragraph(TEXT)
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Stipend", "Rs 10,000"
    buf = io.BytesIO()
    d.save(buf)
    out = extract_text("offer.docx", buf.getvalue())
    assert "registration fee" in out and "Stipend | Rs 10,000" in out


@pytest.mark.skipif("pdf" not in docs.supported_types(), reason="pypdf not installed")
def test_pdf_text():
    assert "registration fee" in extract_text("offer.pdf", make_pdf(TEXT))


@pytest.mark.parametrize("name,data,msg", [
    ("empty.txt", b"", "empty"),
    ("bad.exe", b"abc", "Unsupported"),
    ("noext", b"abc", "Unsupported"),
    ("blank.txt", b"   \n  ", "No readable text"),
])
def test_clear_errors(name, data, msg):
    with pytest.raises(DocumentError, match=msg):
        extract_text(name, data)


@pytest.mark.skipif("pdf" not in docs.supported_types(), reason="pypdf not installed")
def test_corrupt_pdf_and_docx_give_friendly_errors():
    with pytest.raises(DocumentError, match="corrupted"):
        extract_text("x.pdf", b"%PDF-1.4 definitely not a pdf")
    if "docx" in docs.supported_types():
        with pytest.raises(DocumentError, match="corrupted"):
            extract_text("x.docx", b"PK not really a zip")


def test_size_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_DOC_MB", 0)
    with pytest.raises(DocumentError, match="larger"):
        extract_text("a.txt", b"hello")


def test_text_is_capped(monkeypatch):
    monkeypatch.setattr(config, "MAX_TEXT_CHARS", 100)
    assert len(extract_text("a.txt", ("word " * 1000).encode())) <= 100
