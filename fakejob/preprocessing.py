"""Text cleaning: normalise -> tokenise -> remove stop-words -> lemmatise (works offline too)."""
from __future__ import annotations

import html
import re
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .config import MAX_TEXT_CHARS
from .contacts import EMAIL_RE, PHONE_RE, URL_RE

_HTML_TAG = re.compile(r"<[^>]{0,500}>")
# EMSCAD redacts contacts as #URL_<hex>#, #EMAIL_<hex>#, #PHONE_<hex>#; map them to the same tokens real
# emails / links / phones get, so training text and live text look alike (and no random hex fragments remain).
_PLACEHOLDER = re.compile(r"#(URL|EMAIL|PHONE)_[0-9a-f]{8,}#", re.I)
_MONEY = re.compile(r"[$₹€£]\s?\d[\d,]*(?:\.\d+)?")
_TOKEN = re.compile(r"[a-z]+")
_KEEP = {"no", "not", "free", "you", "your", "now", "only"}  # stop-words that still carry fraud signal


@lru_cache(maxsize=1)
def _stopwords() -> frozenset:
    try:
        from nltk.corpus import stopwords

        try:
            words = set(stopwords.words("english"))
        except LookupError:
            import nltk

            nltk.download("stopwords", quiet=True)
            words = set(stopwords.words("english"))
    except Exception:  # offline / nltk problem -> built-in list
        words = set(ENGLISH_STOP_WORDS)
    return frozenset(words - _KEEP)


def _simple_stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


@lru_cache(maxsize=1)
def _lemmatizer():
    try:
        from nltk.stem import WordNetLemmatizer

        lemma = WordNetLemmatizer()
        try:
            lemma.lemmatize("tests")
        except LookupError:
            import nltk

            nltk.download("wordnet", quiet=True)
            lemma.lemmatize("tests")
        return lru_cache(maxsize=100_000)(lemma.lemmatize)
    except Exception:  # offline -> light-weight fallback
        return lru_cache(maxsize=100_000)(_simple_stem)


def clean_text(text) -> str:
    """Return a normalised, lemmatised string. Safe for None / NaN / non-str input."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = html.unescape(text[:MAX_TEXT_CHARS])
    text = _HTML_TAG.sub(" ", text)
    text = _PLACEHOLDER.sub(lambda m: f" {m.group(1).lower()}token ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = URL_RE.sub(" urltoken ", text)
    text = _MONEY.sub(" moneytoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    stop, lemma = _stopwords(), _lemmatizer()
    return " ".join(lemma(t) for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in stop)
