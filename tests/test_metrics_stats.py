"""Unit tests for evaluation metrics, all-spam detection, bootstrap CI, and Nadeau-Bengio stats."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (  # noqa: E402
    all_spam_baseline_f1,
    bootstrap_f1_ci,
    compute_classification_metrics,
    compute_robustness_metrics,
)
from src.stats import holm_adjust, nadeau_bengio_ttest, run_within_corpus_stats  # noqa: E402


def test_all_spam_detection_and_baseline_f1() -> None:
    y_true = np.array([1] * 60 + [0] * 40)
    y_pred_all_spam = np.ones(100, dtype=int)
    m = compute_classification_metrics(y_true, y_pred_all_spam)
    assert np.isclose(m["all_spam_f1_baseline"], 0.75)
    assert np.isclose(m["f1"], 0.75)
    assert m["fpr"] == 1.0
    assert m["recall"] == 1.0
    assert m["near_all_spam"] is True
    assert m["near_all_ham"] is False


def test_robustness_metrics_and_bootstrap_ci() -> None:
    rob = compute_robustness_metrics(f1_within=0.98, f1_cross=0.882)
    assert np.isclose(rob["abs_degradation"], 0.098)
    assert np.isclose(rob["rrs_pct"], 90.0)

    y_true = np.array([1] * 50 + [0] * 50)
    y_pred = np.array([1] * 45 + [0] * 5 + [0] * 45 + [1] * 5)
    low, high = bootstrap_f1_ci(y_true, y_pred, n_resamples=2000, seed=42)
    assert 0.0 < low < 0.90 < high <= 1.0


def test_nadeau_bengio_and_holm_adjustment() -> None:
    rng = np.random.default_rng(42)
    a = 0.98 + rng.normal(0, 0.002, size=30)
    b = 0.96 + rng.normal(0, 0.002, size=30)
    res = nadeau_bengio_ttest(a, b, n_train=27000, n_test=3000)
    assert res["mean_diff"] > 0.015
    assert res["p_value"] < 0.001
    assert res["ci_95_low"] < res["mean_diff"] < res["ci_95_high"]

    adj = holm_adjust([0.001, 0.02, 0.04, 0.5])
    np.testing.assert_allclose(adj, [0.004, 0.06, 0.08, 0.5])


def test_run_within_corpus_stats_output_shape() -> None:
    rows = []
    rng = np.random.default_rng(7)
    for fold_id in range(30):
        for idx, model in enumerate(["NB", "LR", "RF", "SVM", "XGBoost"]):
            rows.append(
                {
                    "dataset": "A",
                    "feature_config": "Text",
                    "model": model,
                    "fold_id": fold_id,
                    "f1": 0.90 + idx * 0.015 + float(rng.normal(0, 0.002)),
                }
            )
    fold_df = pd.DataFrame(rows)
    friedman_df, pairwise_df = run_within_corpus_stats(fold_df)
    assert len(friedman_df) == 1
    assert len(pairwise_df) == 10
    assert friedman_df.iloc[0]["p_value"] < 0.01
