"""Statistical significance testing: Friedman omnibus and Nadeau-Bengio + Holm."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Holm's step-down family-wise error rate correction."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    sorted_p = p[order]
    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for i, val in enumerate(sorted_p):
        cand = (m - i) * val
        running_max = max(running_max, cand)
        adjusted_sorted[i] = min(1.0, running_max)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def nadeau_bengio_ttest(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_train: int,
    n_test: int,
) -> dict[str, float]:
    """Compute Nadeau-Bengio (2003) corrected resampled paired t-test.

    Accounts for overlapping training sets across J repeated CV folds via
    the variance factor (1 / J + n_test / n_train).
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("scores_a and scores_b must be 1D arrays of equal length.")
    j = len(a)
    if j < 2:
        raise ValueError("Need at least 2 paired fold scores.")

    diffs = a - b
    mean_diff = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    var_factor = (1.0 / j) + (n_test / n_train)
    se_corr = float(np.sqrt(var_factor) * sd)
    df = j - 1

    if se_corr == 0.0:
        if mean_diff == 0.0:
            t_stat = 0.0
            p_val = 1.0
        else:
            t_stat = float(np.sign(mean_diff) * np.inf)
            p_val = 0.0
        ci_low, ci_high = mean_diff, mean_diff
        dz = 0.0 if mean_diff == 0.0 else float(np.sign(mean_diff) * np.inf)
    else:
        t_stat = mean_diff / se_corr
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df))
        t_crit = float(stats.t.ppf(0.975, df=df))
        ci_low = mean_diff - t_crit * se_corr
        ci_high = mean_diff + t_crit * se_corr
        dz = mean_diff / sd

    return {
        "mean_diff": mean_diff,
        "std_diff": sd,
        "se_corrected": se_corr,
        "t_stat": float(t_stat),
        "df": float(df),
        "p_value": p_val,
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "effect_size_dz": float(dz),
    }


def run_within_corpus_stats(
    fold_df: pd.DataFrame,
    metric_col: str = "f1",
    n_train: int = 27000,
    n_test: int = 3000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Friedman omnibus screen + pairwise Nadeau-Bengio tests with Holm correction.

    Expects fold_df columns: ['dataset', 'feature_config', 'model', 'fold_id', metric_col].
    Returns (friedman_summary_df, pairwise_comparisons_df).
    """
    friedman_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []

    for (dataset, feat_cfg), grp in fold_df.groupby(["dataset", "feature_config"], sort=False):
        pivoted = grp.pivot(index="fold_id", columns="model", values=metric_col).sort_index()
        models = list(pivoted.columns)
        if len(models) < 2:
            continue

        # Friedman omnibus screen
        arrays = [pivoted[m].to_numpy(dtype=float) for m in models]
        if all(np.allclose(arrays[0], arr) for arr in arrays[1:]):
            chi2_stat, p_omni = 0.0, 1.0
        else:
            chi2_stat, p_omni = stats.friedmanchisquare(*arrays)

        friedman_rows.append(
            {
                "dataset": dataset,
                "feature_config": feat_cfg,
                "n_folds": len(pivoted),
                "n_models": len(models),
                "friedman_chi2": float(chi2_stat),
                "p_value": float(p_omni),
            }
        )

        # Pairwise Nadeau-Bengio tests
        pair_results = []
        for m_a, m_b in combinations(models, 2):
            res = nadeau_bengio_ttest(
                pivoted[m_a].to_numpy(dtype=float),
                pivoted[m_b].to_numpy(dtype=float),
                n_train=n_train,
                n_test=n_test,
            )
            pair_results.append(
                {
                    "dataset": dataset,
                    "feature_config": feat_cfg,
                    "model_a": m_a,
                    "model_b": m_b,
                    "mean_f1_a": float(pivoted[m_a].mean()),
                    "mean_f1_b": float(pivoted[m_b].mean()),
                    **res,
                }
            )

        p_adj = holm_adjust([r["p_value"] for r in pair_results])
        for row, adj in zip(pair_results, p_adj):
            row["p_holm"] = float(adj)
            row["significant_0_05"] = bool(adj < 0.05)
            pairwise_rows.append(row)

    return pd.DataFrame(friedman_rows), pd.DataFrame(pairwise_rows)
