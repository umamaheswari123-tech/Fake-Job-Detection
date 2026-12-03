"""Regression tests for the hardening work: ReDoS, BOM CSVs, EMSCAD placeholders, lazy CLI imports, CIs."""
import io
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from fakejob.data import read_csv_safe
from fakejob.preprocessing import clean_text
from fakejob.contacts import analyse_contacts
from fakejob.patterns import detect
from fakejob.train import bootstrap_ci

ROOT = Path(__file__).resolve().parent.parent

ADVERSARIAL = {
    "dotted_run": "a." * 25_000,
    "www_dotted_run": "www." + "a." * 25_000,
    "long_digits": "1" * 50_000 + "a",
    "digit_space_run": "1 " * 25_000,
    "at_signs": "a@" * 25_000,
    "spaces_after_keyword": "pay" + " " * 50_000,
    "open_tags": "<" * 50_000,
    "placeholders": "#URL_" * 10_000,
}


@pytest.mark.parametrize("name", list(ADVERSARIAL))
def test_no_regex_blowup(name):
    clean_text("warm up")  # first call loads NLTK data - not part of what we time
    text = ADVERSARIAL[name]
    start = time.time()
    clean_text(text)
    detect(text)
    analyse_contacts(text)
    assert time.time() - start < 2.0, f"{name} took too long"


def test_emscad_placeholders_become_tokens():
    out = clean_text("Apply #URL_" + "a1" * 32 + "# or #EMAIL_0123456789abcdef# call #PHONE_0123456789abcdef#")
    assert out.split() == ["apply", "urltoken", "emailtoken", "call", "phonetoken"]


def test_csv_with_bom_keeps_first_column_name():
    raw = "title,description\nPython Dev,Build APIs\n".encode("utf-8-sig")
    assert list(read_csv_safe(io.BytesIO(raw)).columns) == ["title", "description"]


def test_cli_import_is_lightweight():
    """`doctor` must work even when scikit-learn / streamlit are broken, so the CLI may not import them eagerly."""
    code = "import sys, fakejob.__main__; print('sklearn' in sys.modules, 'streamlit' in sys.modules)"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT), timeout=60)
    assert res.stdout.split() == ["False", "False"], res.stderr


def test_bootstrap_ci_bounds():
    rng = np.random.default_rng(0)
    y = np.array([0] * 180 + [1] * 20)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.1, 200), 0, 1)
    ci = bootstrap_ci(y, p, 0.5, n_boot=200)
    assert set(ci) == {"precision", "recall", "f1"}
    for lo, hi in ci.values():
        assert 0.0 <= lo <= hi <= 1.0


def test_dense_row_explanation_does_not_crash(detector):
    dense = np.zeros(len(detector._names))
    dense[:3] = 1.0
    assert isinstance(detector._top_words(dense), list)
