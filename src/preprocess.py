"""Text cleaning used both at training time and inside the API."""
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

_stemmer = PorterStemmer()

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
DIGITS_RE = re.compile(r"\d+")
NON_LETTERS_RE = re.compile(r"[^a-z\s]")


@lru_cache(maxsize=1)
def get_stop_words():
    try:
        return frozenset(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return frozenset(stopwords.words("english"))


@lru_cache(maxsize=50_000)
def _stem(word):
    return _stemmer.stem(word)


def clean_text(text):
    """lowercase -> mask urls/numbers -> keep letters -> drop stop words -> stem"""
    text = str(text).lower()
    # urls and numbers are strong spam signals, so keep a placeholder for them
    text = URL_RE.sub(" urltoken ", text)
    text = DIGITS_RE.sub(" numtoken ", text)
    text = NON_LETTERS_RE.sub(" ", text)

    stop = get_stop_words()
    tokens = [_stem(w) for w in text.split() if w not in stop and len(w) > 1]
    return " ".join(tokens)
