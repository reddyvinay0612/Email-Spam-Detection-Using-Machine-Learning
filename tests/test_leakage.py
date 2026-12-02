"""Tests verifying zero train-test leakage and non-negative metadata constraints."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_feature_transformer  # noqa: E402
from src.models import build_model_pipeline  # noqa: E402
from src.preprocess import preprocess_dataframe  # noqa: E402


def _make_toy_df() -> pd.DataFrame:
    raw = pd.DataFrame(
        {
            "text": [
                "Buy cheap pills now!! http://bad.example $100",
                "Win lottery cash #prize user@spam.test 999",
                "Exclusive offer click http://phish.test now!",
                "Quarterly project schedule attached for review",
                "Please confirm meeting room availability tomorrow",
                "Minutes from engineering sync attached below",
            ]
            * 4,
            "label": [1, 1, 1, 0, 0, 0] * 4,
        }
    )
    return preprocess_dataframe(raw)


def test_tfidf_vocab_fitted_only_on_train_split() -> None:
    df = _make_toy_df()
    train_df = df.iloc[:16].copy()
    test_df = df.iloc[16:].copy()
    test_df.loc[test_df.index[0], "clean_text"] = "unseentesttokenonly xyzunique"

    pipe = build_model_pipeline("LR", "Text")
    pipe.fit(train_df, train_df["label"].to_numpy())

    tfidf = pipe.named_steps["features"].named_transformers_["text"]
    assert "unseentesttokenonly" not in tfidf.vocabulary_
    assert "xyzunique" not in tfidf.vocabulary_


def test_scaler_statistics_fitted_only_on_train_split() -> None:
    df = _make_toy_df()
    train_df = df.iloc[:16].copy()
    test_df = df.iloc[16:].copy()
    # Inject extreme outlier in test set; train scaler scale_ must be unchanged
    test_df["digit_count"] = 1_000_000.0

    pipe_clean = build_model_pipeline("LR", "Text+Metadata_Scaled")
    pipe_clean.fit(train_df, train_df["label"].to_numpy())
    scale_before = pipe_clean.named_steps["features"].named_transformers_["meta"].named_steps["scaler"].scale_.copy()

    pipe_with_test = build_model_pipeline("LR", "Text+Metadata_Scaled")
    pipe_with_test.fit(train_df, train_df["label"].to_numpy())
    _ = pipe_with_test.predict(test_df)
    scale_after = pipe_with_test.named_steps["features"].named_transformers_["meta"].named_steps["scaler"].scale_.copy()

    np.testing.assert_allclose(scale_before, scale_after)


def test_multinomial_nb_rejects_negative_metadata() -> None:
    df = _make_toy_df()
    df.loc[0, "digit_count"] = -1.0
    transformer = build_feature_transformer("Metadata")
    with pytest.raises(ValueError, match="non-negative"):
        transformer.fit_transform(df)
