"""Explainability helpers: model weights per feature and safe HTML highlighting."""
from __future__ import annotations

import html

import numpy as np

from .rules import find_spans


def linear_weights(clf):
    """Per-feature weight pushing towards 'fraud' for linear / NB / calibrated-linear models, else None."""
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_[0])
    if hasattr(clf, "feature_log_prob_"):
        return np.asarray(clf.feature_log_prob_[1] - clf.feature_log_prob_[0])
    inner = getattr(clf, "calibrated_classifiers_", None)
    if inner:
        coefs = []
        for c in inner:
            base = getattr(c, "estimator", None) or getattr(c, "base_estimator", None)
            if base is not None and hasattr(base, "coef_"):
                coefs.append(np.asarray(base.coef_[0]))
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def highlight_html(text: str) -> str:
    """HTML-escaped copy of `text` with suspicious phrases wrapped in <mark>. Safe for unsafe_allow_html."""
    text = text or ""
    merged: list[list] = []
    for start, end, code in find_spans(text):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end, code])
    parts, pos = [], 0
    for start, end, code in merged:
        parts.append(html.escape(text[pos:start]))
        parts.append(f'<mark title="{html.escape(code)}">{html.escape(text[start:end])}</mark>')
        pos = end
    parts.append(html.escape(text[pos:]))
    return "".join(parts).replace("\n", "<br>")
