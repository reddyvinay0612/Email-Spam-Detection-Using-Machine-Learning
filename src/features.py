"""Leakage-safe sklearn feature pipelines (Text, Metadata, Text+Metadata, Scaled)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import PRIMARY_METADATA_COLS, TFIDF_PARAMS


class NonNegativeGuard(BaseEstimator, TransformerMixin):
    """Ensure metadata features remain non-negative (required for MultinomialNB)."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "NonNegativeGuard":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if np.any(arr < 0):
            raise ValueError("Metadata features must be non-negative (no mean-centering).")
        return arr


def _select_text_series(df: pd.DataFrame, text_col: str = "clean_text") -> pd.Series:
    if isinstance(df, pd.DataFrame):
        return df[text_col].fillna("").astype(str)
    return pd.Series(df).fillna("").astype(str)


def build_feature_transformer(
    feature_config: str,
    metadata_cols: Sequence[str] = PRIMARY_METADATA_COLS,
    use_bow: bool = False,
    text_col: str = "clean_text",
) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for one of the four feature configurations.

    All data-dependent statistics (TF-IDF vocabulary/IDF, StandardScaler variances)
    are fitted ONLY when `.fit(X_train)` is called inside a CV fold or source training run.

    Supported feature_config values:
      - 'Text': TF-IDF (or optional CountVectorizer) on clean_text only
      - 'Metadata': non-negative handcrafted metadata counts only
      - 'Text+Metadata': hstack of TF-IDF + unscaled metadata counts
      - 'Text+Metadata_Scaled': hstack of TF-IDF + StandardScaler(with_mean=False) metadata
    """
    meta_list = list(metadata_cols)

    if use_bow:
        vectorizer = CountVectorizer(
            max_features=TFIDF_PARAMS["max_features"],
            ngram_range=TFIDF_PARAMS["ngram_range"],
            min_df=TFIDF_PARAMS["min_df"],
            max_df=TFIDF_PARAMS["max_df"],
            token_pattern=TFIDF_PARAMS["token_pattern"],
        )
    else:
        vectorizer = TfidfVectorizer(**TFIDF_PARAMS)

    unscaled_meta = Pipeline(
        steps=[
            ("nonneg", NonNegativeGuard()),
            ("identity", FunctionTransformer(validate=False)),
        ]
    )

    scaled_meta = Pipeline(
        steps=[
            ("nonneg", NonNegativeGuard()),
            ("scaler", StandardScaler(with_mean=False, with_std=True)),
        ]
    )

    if feature_config == "Text":
        return ColumnTransformer(
            transformers=[("text", vectorizer, text_col)],
            remainder="drop",
            sparse_threshold=1.0,
        )
    if feature_config == "Metadata":
        return ColumnTransformer(
            transformers=[("meta", unscaled_meta, meta_list)],
            remainder="drop",
            sparse_threshold=0.0,
        )
    if feature_config == "Metadata_Scaled":
        return ColumnTransformer(
            transformers=[("meta", scaled_meta, meta_list)],
            remainder="drop",
            sparse_threshold=0.0,
        )
    if feature_config == "Text+Metadata":
        return ColumnTransformer(
            transformers=[
                ("text", vectorizer, text_col),
                ("meta", unscaled_meta, meta_list),
            ],
            remainder="drop",
            sparse_threshold=1.0,
        )
    if feature_config == "Text+Metadata_Scaled":
        return ColumnTransformer(
            transformers=[
                ("text", vectorizer, text_col),
                ("meta", scaled_meta, meta_list),
            ],
            remainder="drop",
            sparse_threshold=1.0,
        )

    raise ValueError(f"Unknown feature_config: {feature_config!r}")
