"""`python -m fakejob doctor` - diagnose the environment and explain how to fix problems."""
from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

from . import config

OK, WARN, FAIL = "OK", "WARN", "FAIL"


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, delete=True):
            pass
        return True
    except OSError:
        return False


def run_checks() -> list[tuple[str, str]]:
    res: list[tuple[str, str]] = []
    v = sys.version_info
    if v < (3, 9):
        res.append((FAIL, f"Python {v.major}.{v.minor} is too old. Use Python 3.11."))
    elif v >= (3, 13):
        res.append((WARN, f"Python {v.major}.{v.minor}: scikit-learn may not support it yet. Python 3.11 or 3.12 is recommended."))
    else:
        res.append((OK, f"Python {v.major}.{v.minor}.{v.micro}"))

    for pkg, required in [("pandas", True), ("numpy", True), ("sklearn", True), ("nltk", True), ("joblib", True),
                          ("matplotlib", True), ("flask", True), ("streamlit", True), ("waitress", False),
                          ("pypdf", False), ("docx", False)]:
        try:
            mod = importlib.import_module(pkg)
            res.append((OK, f"{pkg} {getattr(mod, '__version__', '')}".strip()))
        except Exception as exc:
            res.append((FAIL if required else WARN, f"{pkg} not importable ({type(exc).__name__}). "
                        + ("Run: pip install -r requirements.txt" if required else "Optional (PDF/DOCX upload needs pypdf and python-docx): pip install -r requirements.txt")))

    try:
        from nltk.corpus import stopwords, wordnet
        stopwords.words("english")
        wordnet.ensure_loaded()
        res.append((OK, "NLTK data (stopwords, wordnet) available"))
    except Exception:
        res.append((WARN, "NLTK data missing - built-in fallback is used (works). Optional: python -m nltk.downloader stopwords wordnet"))

    for label, folder in [("models folder", config.MODEL_DIR), ("logs folder", config.LOG_DIR),
                          ("database folder", config.DB_PATH.parent)]:
        res.append((OK, f"{label} is writable") if _writable(folder) else (FAIL, f"{label} is not writable: {folder}"))

    if config.DATASET_PATH.exists():
        try:
            from .data import load_dataset
            df = load_dataset(config.DATASET_PATH)
            res.append((OK, f"Dataset OK: {len(df)} rows, fraud rate {df['fraudulent'].mean():.2%}"))
        except Exception as exc:
            res.append((FAIL, f"Dataset problem: {exc}"))
    else:
        res.append((WARN, f"Dataset not found at {config.DATASET_PATH} (needed for real training; --synthetic works without it)"))

    if config.MODEL_PATH.exists():
        try:
            from .predict import FakeJobDetector
            d = FakeJobDetector()
            res.append((OK, f"Model OK: {d.bundle['model_name']} trained on {d.bundle.get('data_source')} data"))
            res.extend((WARN, n) for n in d.notices)
            if d.bundle.get("data_source") == "synthetic":
                res.append((WARN, "Current model is a SYNTHETIC demo model - train on the real dataset for real results"))
        except Exception as exc:
            res.append((FAIL, f"Model problem: {exc}"))
    else:
        res.append((WARN, "No trained model yet. Run: python -m fakejob train --data data/fake_job_postings.csv"))
    return res


def main() -> int:
    results = run_checks()
    for status, msg in results:
        print(f"[{status:^4}] {msg}")
    fails = sum(s == FAIL for s, _ in results)
    warns = sum(s == WARN for s, _ in results)
    print(f"\n{fails} problem(s), {warns} warning(s).")
    return 1 if fails else 0
