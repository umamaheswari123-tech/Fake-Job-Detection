"""Read text from an uploaded offer letter / job ad: .txt always, .pdf and .docx when the optional libraries exist.

Everything here is defensive: size limits, page limits, corrupt or encrypted files and scanned PDFs give a clear
``DocumentError`` message instead of a crash.
"""
from __future__ import annotations

import io
import zipfile

from . import config

try:  # optional dependencies
    from pypdf import PdfReader
except Exception:  # pragma: no cover - depends on the environment
    PdfReader = None
try:
    import docx as _docx
except Exception:  # pragma: no cover
    _docx = None


class DocumentError(Exception):
    """A user-presentable problem with an uploaded document."""


def supported_types() -> list[str]:
    types = ["txt"]
    if PdfReader is not None:
        types.append("pdf")
    if _docx is not None:
        types.append("docx")
    return types


def _clean(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\x00", " ").splitlines()]
    out, blank = [], 0
    for line in lines:
        blank = blank + 1 if not line else 0
        if blank <= 1:
            out.append(line)
    return "\n".join(out).strip()


def extract_text(filename: str, data: bytes) -> str:
    """Return the text of a .txt / .pdf / .docx file (at most MAX_TEXT_CHARS characters)."""
    ext = (filename or "").rsplit(".", 1)[-1].lower() if "." in (filename or "") else ""
    if not data:
        raise DocumentError("The file is empty.")
    if len(data) > config.MAX_DOC_MB * 1024 * 1024:
        raise DocumentError(f"The file is larger than {config.MAX_DOC_MB} MB.")
    if ext not in supported_types():
        raise DocumentError(f"Unsupported or unavailable file type '.{ext}'. Supported here: {', '.join(supported_types())}.")
    try:
        if ext == "txt":
            text = data.decode("utf-8", errors="replace")
        elif ext == "pdf":
            text = _read_pdf(data)
        else:
            text = _read_docx(data)
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Could not read this {ext.upper()} file (it may be corrupted): {type(exc).__name__}.") from exc
    text = _clean(text)
    if not text:
        raise DocumentError("No readable text was found. Scanned images are not supported (no OCR); paste the text instead.")
    return text[:config.MAX_TEXT_CHARS]


def _read_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            if not reader.decrypt(""):
                raise DocumentError("This PDF is password-protected.")
        except DocumentError:
            raise
        except Exception as exc:
            raise DocumentError("This PDF is password-protected or encrypted.") from exc
    parts, total = [], 0
    for page in reader.pages[:config.MAX_DOC_PAGES]:
        chunk = page.extract_text() or ""
        parts.append(chunk)
        total += len(chunk)
        if total > config.MAX_TEXT_CHARS:
            break
    return "\n".join(parts)


def _read_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:  # guards against zip bombs before parsing
        if sum(i.file_size for i in zf.infolist()) > 50 * 1024 * 1024:
            raise DocumentError("The document expands to an unreasonable size.")
    document = _docx.Document(io.BytesIO(data))
    parts = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)
