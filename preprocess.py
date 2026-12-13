"""Text cleaning used for both training and prediction."""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

_STOP = set(stopwords.words("english"))
_STEM = PorterStemmer()


def remove_source_leak(text: str) -> str:
    """Remove source tags like 'WASHINGTON (Reuters) -' so the model
    learns the writing/content patterns, not the publisher name."""
    text = re.sub(r"^.{0,60}?\(reuters\)\s*-?\s*", "", text, flags=re.I)
    text = re.sub(r"reuters", " ", text, flags=re.I)
    return text


def clean_text(text: str) -> str:
    text = str(text)
    text = remove_source_leak(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # URLs
    text = re.sub(r"[^a-z\s]", " ", text)           # keep letters only
    words = [_STEM.stem(w) for w in text.split()
             if w not in _STOP and len(w) > 2]
    return " ".join(words)
