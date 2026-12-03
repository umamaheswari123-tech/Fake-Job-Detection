"""Explainability helpers: model weights per feature and safe (markdown-injection-proof) rendering of untrusted text."""
from __future__ import annotations

import html
import re

import numpy as np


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


# Characters that could turn untrusted posting text into markdown (links, images, math, autolinks) when it is shown
# through st.markdown / st.write / st.caption. They are replaced by numeric entities, which display identically.
_MD_TABLE = {ord(c): f"&#{ord(c)};" for c in "\\`*_{}[]()<>#|~!$@&:\"'"}
_WWW = re.compile(r"\bwww\.", re.I)


def md_safe(text, keep_newlines: bool = False) -> str:
    """Make untrusted text safe to display through Streamlit markdown (no links, images, math or HTML can be injected).

    Use it ONLY for strings rendered as markdown; st.dataframe / st.text show text literally and need no escaping."""
    text = "" if text is None else str(text).replace("\r", "")
    if not keep_newlines:
        text = " ".join(text.split())
    return _WWW.sub("www&#46;", text.translate(_MD_TABLE))


def highlight_html(text: str, spans=None) -> str:
    """The posting text with the given evidence spans wrapped in <mark>. Safe for st.markdown(unsafe_allow_html=True).

    `spans` = [(start, end, code)] of confirmed evidence. All posting text is made markdown-safe, so only our own
    <mark> and <br> tags can ever be interpreted as markup."""
    text = text or ""
    merged: list[list] = []
    for start, end, code in sorted(tuple(x) for x in (spans or [])):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end, code])
    parts, pos = [], 0
    for start, end, code in merged:
        parts.append(md_safe(text[pos:start], keep_newlines=True))
        parts.append(f'<mark title="{html.escape(code)}">{md_safe(text[start:end], keep_newlines=True)}</mark>')
        pos = end
    parts.append(md_safe(text[pos:], keep_newlines=True))
    return "".join(parts).replace("\n", "<br>")
