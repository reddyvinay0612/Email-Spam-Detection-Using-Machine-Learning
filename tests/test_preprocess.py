"""Unit tests for leakage-safe raw metadata extraction and text normalization."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    detect_artifact_tokens,
    extract_raw_metadata_row,
    inspect_missing_values,
    normalize_email_text,
    preprocess_dataframe,
)


def test_metadata_extracted_before_normalization() -> None:
    raw = "URGENT!! Claim $500 NOW #win at https://example.com/claim or mail admin@spam.org 12345!"
    meta = extract_raw_metadata_row(raw, include_extended=True)
    assert meta["url_count"] == 1.0
    assert meta["email_count"] == 1.0
    assert meta["digit_count"] == 8.0  # 500 + 12345
    assert meta["exclamation_count"] == 3.0
    assert meta["dollar_count"] == 1.0
    assert meta["hash_count"] == 1.0
    assert meta["question_count"] == 0.0
    assert meta["uppercase_ratio"] > 0.0
    assert meta["char_length"] == float(len(raw))


def test_text_normalization_removes_punct_stopwords_and_stems() -> None:
    raw = "The running winners are claiming $1000!! Visit https://example.com"
    clean = normalize_email_text(raw)
    assert "$" not in clean
    assert "!" not in clean
    assert "1000" not in clean
    assert "the" not in clean.split()
    assert "run" in clean.split()
    assert "winner" in clean.split()


def test_artifact_tokens_preserved_and_flagged() -> None:
    raw = "Call escapenumber or visit escapelong for details."
    clean = normalize_email_text(raw)
    assert "escapenumb" in clean.split()
    assert "escapelong" in clean.split()
    flags = detect_artifact_tokens(raw)
    assert flags["escapenumb"] == 1
    assert flags["escapelong"] == 1


def test_preprocess_dataframe_handles_missing_and_preserves_order() -> None:
    df = pd.DataFrame(
        {
            "text": [None, "Free money!!! $99", "Meeting at 3pm tomorrow"],
            "label": [0, 1, 0],
        }
    )
    audit = inspect_missing_values(df, "text", "label")
    assert audit["missing_text"] == 1
    proc = preprocess_dataframe(df)
    assert len(proc) == 3
    assert proc.loc[1, "dollar_count"] == 1.0
    assert proc.loc[1, "exclamation_count"] == 3.0
    assert proc.loc[1, "digit_count"] == 2.0
    assert proc.loc[0, "clean_text"] == ""
