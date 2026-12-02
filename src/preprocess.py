"""Leakage-safe raw metadata extraction and text normalization."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from src.config import (
    EXTENDED_METADATA_COLS,
    PRIMARY_METADATA_COLS,
    RAW_DATA_DIR,
)

# Regex patterns specified in protocol (applied to RAW text before cleaning)
URL_PATTERN = re.compile(r"http[s]?://\S+", flags=re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\S+@\S+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")

ARTIFACT_TOKENS: tuple[str, ...] = ("escapenumb", "escapelong")


def _ensure_nltk_path() -> None:
    local_nltk = RAW_DATA_DIR / "nltk_data"
    if local_nltk.exists() and str(local_nltk) not in nltk.data.path:
        nltk.data.path.insert(0, str(local_nltk))


@lru_cache(maxsize=1)
def get_english_stopwords() -> frozenset[str]:
    """Load NLTK English stopwords from local or default nltk_data."""
    _ensure_nltk_path()
    try:
        return frozenset(stopwords.words("english"))
    except LookupError as exc:
        raise RuntimeError(
            "NLTK 'stopwords' corpus not found. Run `python data/download_data.py` first."
        ) from exc


_STEMMER = PorterStemmer()
_STEM_CACHE: dict[str, str] = {}


def _stem_word(token: str) -> str:
    stemmed = _STEM_CACHE.get(token)
    if stemmed is None:
        stemmed = _STEMMER.stem(token)
        if len(_STEM_CACHE) < 250_000:
            _STEM_CACHE[token] = stemmed
    return stemmed


def extract_raw_metadata_row(text: str, include_extended: bool = False) -> dict[str, float]:
    """Extract structural metadata counts from a single RAW email string.

    Must be called BEFORE text normalization (lowercasing, punctuation removal,
    and non-alphabetic stripping), so URLs, digits, and special characters are preserved.
    """
    if not isinstance(text, str):
        text = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)

    urls = len(URL_PATTERN.findall(text))
    emails = len(EMAIL_PATTERN.findall(text))
    digits = sum(1 for ch in text if ch.isdigit())
    exclamations = text.count("!")
    dollars = text.count("$")
    hashes = text.count("#")

    record: dict[str, float] = {
        "url_count": float(urls),
        "email_count": float(emails),
        "digit_count": float(digits),
        "exclamation_count": float(exclamations),
        "dollar_count": float(dollars),
        "hash_count": float(hashes),
    }

    if include_extended:
        questions = text.count("?")
        alpha_chars = sum(1 for ch in text if ch.isalpha())
        upper_chars = sum(1 for ch in text if ch.isupper())
        uppercase_ratio = (upper_chars / alpha_chars) if alpha_chars > 0 else 0.0
        record["question_count"] = float(questions)
        record["uppercase_ratio"] = float(uppercase_ratio)
        record["char_length"] = float(len(text))

    return record


def extract_metadata_df(
    texts: Iterable[str],
    include_extended: bool = False,
) -> pd.DataFrame:
    """Extract metadata DataFrame from an iterable of raw email texts."""
    cols = EXTENDED_METADATA_COLS if include_extended else PRIMARY_METADATA_COLS
    rows = [extract_raw_metadata_row(t, include_extended=include_extended) for t in texts]
    return pd.DataFrame(rows, columns=cols)


def normalize_email_text(text: str, stop_words: frozenset[str] | None = None) -> str:
    """Normalize a single email text: lowercase, alpha-only, stopword removal, Porter stem.

    Dataset-specific placeholder tokens such as 'escapenumb' and 'escapelong'
    are alphabetic lowercase strings and are intentionally preserved here;
    call `detect_artifact_tokens` to flag their presence.
    """
    if not isinstance(text, str):
        text = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)

    sw = stop_words if stop_words is not None else get_english_stopwords()
    lowered = text.lower()
    alpha_only = NON_ALPHA_PATTERN.sub(" ", lowered)
    tokens = WHITESPACE_PATTERN.sub(" ", alpha_only).strip().split()
    kept = [_stem_word(tok) for tok in tokens if tok not in sw]
    return " ".join(kept)


def detect_artifact_tokens(text: str) -> dict[str, int]:
    """Flag dataset-specific placeholder artifacts (e.g. escapenumb, escapelong)."""
    lowered = text.lower() if isinstance(text, str) else ""
    return {tok: lowered.count(tok) for tok in ARTIFACT_TOKENS}


def inspect_missing_values(df: pd.DataFrame, text_col: str, label_col: str) -> dict[str, int]:
    """Inspect missing or empty values before preprocessing."""
    return {
        "total_rows": int(len(df)),
        "missing_text": int(df[text_col].isna().sum()),
        "empty_text": int((df[text_col].fillna("").astype(str).str.strip() == "").sum()),
        "missing_label": int(df[label_col].isna().sum()),
    }


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    include_extended_metadata: bool = False,
) -> pd.DataFrame:
    """Run missing-value audit, raw metadata extraction, artifact flagging, and normalization.

    Returns a new DataFrame with columns:
      - raw_text (preserved if needed for diagnostics)
      - clean_text
      - label (int 0/1)
      - metadata columns (url_count, email_count, digit_count, exclamation_count, dollar_count, hash_count, ...)
      - artifact_escapenumb, artifact_escapelong (counts for flagging)
    """
    out = df[[text_col, label_col]].copy()
    out[text_col] = out[text_col].fillna("").astype(str)
    out["label"] = out[label_col].astype(int)

    raw_texts = out[text_col].tolist()
    meta_df = extract_metadata_df(raw_texts, include_extended=include_extended_metadata)
    sw = get_english_stopwords()
    clean_texts = [normalize_email_text(t, stop_words=sw) for t in raw_texts]

    artifact_numb = [t.lower().count("escapenumb") for t in raw_texts]
    artifact_long = [t.lower().count("escapelong") for t in raw_texts]

    result = pd.DataFrame(
        {
            "raw_text": raw_texts,
            "clean_text": clean_texts,
            "label": out["label"].to_numpy(),
            "artifact_escapenumb": artifact_numb,
            "artifact_escapelong": artifact_long,
        }
    )
    for col in meta_df.columns:
        result[col] = meta_df[col].to_numpy()
    return result
