"""Model input frame: cleaned text + engineered numeric features.

The rule-based red flags are deliberately NOT a model feature: on the real dataset an ablation showed no
measurable gain from a flag-count feature, and keeping rules separate means editing a rule never invalidates the model.
"""
from __future__ import annotations

import math

import pandas as pd

from .config import MAX_TEXT_CHARS, TEXT_FIELDS
from .preprocessing import clean_text

FEATURE_VERSION = "4"  # bump when features change (invalidates the training cache)
NUMERIC_COLS = [
    "telecommuting", "has_company_logo", "has_questions", "has_salary",
    "has_company_profile", "log_words", "exclaim_count", "caps_ratio",
]


def _s(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _flag(value) -> int:
    try:
        return 1 if int(float(value)) else 0
    except (TypeError, ValueError, OverflowError):
        return 0


def combine_text(row) -> str:
    return " ".join(_s(row.get(f)) for f in TEXT_FIELDS).strip()[:MAX_TEXT_CHARS]


def build_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw job-posting rows into the model input. Tolerates missing columns / NaN values."""
    out = []
    for r in df.to_dict("records"):
        raw = combine_text(r)
        has_profile = int(bool(_s(r.get("company_profile"))))
        has_logo = _flag(r.get("has_company_logo", 0))
        letters = [c for c in raw if c.isalpha()]
        out.append({
            "clean_text": clean_text(raw),
            "telecommuting": _flag(r.get("telecommuting", 0)),
            "has_company_logo": has_logo,
            "has_questions": _flag(r.get("has_questions", 0)),
            "has_salary": int(bool(_s(r.get("salary_range")))),
            "has_company_profile": has_profile,
            "log_words": math.log1p(len(raw.split())),
            "exclaim_count": min(raw.count("!"), 10),
            "caps_ratio": (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0,
        })
    return pd.DataFrame(out, columns=["clean_text"] + NUMERIC_COLS)
