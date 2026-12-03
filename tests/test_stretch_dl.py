"""Tests for stretch-goal Word2Vec (SPPMI-SVD), FastText subword embeddings, and DistilBERT guard."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.stretch_dl import (  # noqa: E402
    DenseSkipGramVectorizer,
    FastTextSubwordVectorizer,
    run_dense_embeddings_cross_corpus,
    run_dense_embeddings_within_cv,
)


def _toy_corpus(n: int = 30) -> pd.DataFrame:
    rows = []
    for i in range(n):
        if i % 2 == 0:
            txt = f"urgent win free cash prize click link bonus {i % 5}"
            lbl = 1
        else:
            txt = f"meeting agenda project team schedule update report {i % 5}"
            lbl = 0
        rows.append({"clean_text": txt, "label": lbl})
    return pd.DataFrame(rows)


def test_dense_skipgram_is_deterministic_and_leak_free() -> None:
    train_texts = _toy_corpus(20)["clean_text"].tolist()
    unseen_texts = ["brandnewtoken lottery prize unseenword"]

    v1 = DenseSkipGramVectorizer(embedding_dim=16, min_count=1, seed=42).fit(train_texts)
    v2 = DenseSkipGramVectorizer(embedding_dim=16, min_count=1, seed=42).fit(train_texts)

    assert "brandnewtoken" not in v1.vocab_
    assert "unseenword" not in v1.vocab_

    x1 = v1.transform(train_texts)
    x2 = v2.transform(train_texts)
    x_unseen = v1.transform(unseen_texts)

    assert x1.shape == (20, 16)
    assert x_unseen.shape == (1, 16)
    assert np.allclose(x1, x2)


def test_fasttext_subword_within_and_cross_pipeline() -> None:
    df_a = _toy_corpus(24)
    df_b = _toy_corpus(20)

    ft = FastTextSubwordVectorizer(embedding_dim=16, max_vocab=200, char_max_features=400, seed=42)
    X_ft = ft.fit_transform(df_a["clean_text"].tolist())
    assert X_ft.shape == (24, 16)

    _, within_df = run_dense_embeddings_within_cv(
        {"A": df_a},
        n_splits=3,
        n_repeats=1,
        seed=42,
    )
    assert set(within_df["model"]) == {
        "Word2Vec_SPPMI_LR",
        "Word2Vec_SPPMI_MLP",
        "FastText_Subword_LR",
        "FastText_Subword_MLP",
    }

    cross_df = run_dense_embeddings_cross_corpus(
        sources={"A": df_a},
        targets={"B": df_b},
        within_summary_df=within_df,
        transfer_pairs=(("A", "B"),),
        seed=42,
    )
    assert len(cross_df) == 4
    assert {"within_f1", "cross_f1", "rrs_pct", "mcc", "fpr"}.issubset(cross_df.columns)
