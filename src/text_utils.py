"""
NLP preprocessing for free-text chief complaints, using NLTK.
Kept as plain functions (not lambdas/closures) so the fitted sklearn/imblearn
pipeline that references them can be pickled and reloaded with joblib.
"""
import re

try:
    import nltk
    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False

_NLTK_READY = False


def ensure_nltk_data():
    """Download the small NLTK corpora needed for cleaning, once, quietly."""
    global _NLTK_READY
    if _NLTK_READY or not _NLTK_AVAILABLE:
        return
    for pkg, path in [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass  # offline fallback handled by simple regex tokenizer below
    _NLTK_READY = True


_STOPWORDS = None
_LEMMATIZER = None


_FALLBACK_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "with", "of", "this", "that",
    "in", "on", "to", "and", "or", "for", "at", "by", "it", "as", "be", "been",
    "has", "have", "had", "will", "would", "can", "could", "than", "then",
}


def _get_stopwords():
    global _STOPWORDS
    if _STOPWORDS is None:
        if _NLTK_AVAILABLE:
            try:
                from nltk.corpus import stopwords
                _STOPWORDS = set(stopwords.words("english"))
            except Exception:
                _STOPWORDS = set(_FALLBACK_STOPWORDS)
        else:
            _STOPWORDS = set(_FALLBACK_STOPWORDS)
    return _STOPWORDS


def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None and _NLTK_AVAILABLE:
        try:
            from nltk.stem import WordNetLemmatizer
            _LEMMATIZER = WordNetLemmatizer()
        except Exception:
            _LEMMATIZER = None
    return _LEMMATIZER


def clean_complaint_text(text: str) -> str:
    """Lowercase, strip punctuation/digits, tokenize, drop stopwords, lemmatize.

    Clinical negations ("no", "denies") are deliberately kept in a mini
    allow-list since they flip meaning in symptom text (e.g. "no chest pain").
    """
    ensure_nltk_data()
    if not isinstance(text, str) or not text.strip():
        return ""

    negation_keep = {"no", "not", "denies", "without"}
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = None
    if _NLTK_AVAILABLE:
        try:
            from nltk.tokenize import word_tokenize
            tokens = word_tokenize(text)
        except Exception:
            tokens = None
    if tokens is None:
        tokens = text.split()

    stop = _get_stopwords() - negation_keep
    lemmatizer = _get_lemmatizer()

    cleaned = []
    for tok in tokens:
        if tok in stop or len(tok) < 2:
            continue
        if lemmatizer is not None:
            tok = lemmatizer.lemmatize(tok)
        cleaned.append(tok)
    return " ".join(cleaned)


def clean_series(series):
    """Vectorized helper used inside the sklearn pipeline / app."""
    return series.fillna("").astype(str).apply(clean_complaint_text)
