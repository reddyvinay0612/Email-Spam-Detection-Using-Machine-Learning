"""Explainability (top contributing terms/features) and defensive warning flags."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocess import detect_artifact_tokens
from src.robustness import DefensiveSanitizationResult


def _get_feature_names(pipeline: Pipeline) -> list[str]:
    ct = pipeline.named_steps["features"]
    names: list[str] = []
    for name, trans, cols in ct.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        if name == "text" and hasattr(trans, "get_feature_names_out"):
            names.extend([str(t) for t in trans.get_feature_names_out()])
        elif name == "meta":
            names.extend([f"meta:{c}" for c in cols])
    return names


def explain_prediction(
    pipeline: Pipeline,
    row_df: pd.DataFrame,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Compute top contributing active terms/metadata features for a single email."""
    X_trans = pipeline.named_steps["features"].transform(row_df)
    x_arr = X_trans.toarray().ravel() if hasattr(X_trans, "toarray") else np.asarray(X_trans).ravel()
    names = _get_feature_names(pipeline)
    if len(names) != len(x_arr):
        return []

    clf = pipeline.named_steps["clf"]
    active_idx = np.where(x_arr != 0.0)[0]
    if len(active_idx) == 0:
        return []

    contribs: np.ndarray | None = None
    if hasattr(clf, "coef_"):
        weights = np.asarray(clf.coef_).ravel()
        contribs = weights[active_idx] * x_arr[active_idx]
    elif hasattr(clf, "feature_log_prob_"):
        # MultinomialNB log-likelihood ratio between spam (1) and ham (0)
        log_ratio = np.asarray(clf.feature_log_prob_[1] - clf.feature_log_prob_[0]).ravel()
        contribs = log_ratio[active_idx] * x_arr[active_idx]
    elif hasattr(clf, "feature_importances_"):
        # Tree models: sign-free importance weighted by active feature value (plus SHAP if dense/small)
        imps = np.asarray(clf.feature_importances_).ravel()
        contribs = imps[active_idx] * np.abs(x_arr[active_idx])

    if contribs is None:
        return []

    order = np.argsort(np.abs(contribs))[::-1][:top_k]
    results: list[dict[str, Any]] = []
    for pos in order:
        feat_idx = int(active_idx[pos])
        val = float(contribs[pos])
        if val == 0.0:
            continue
        direction = "spam_indicator" if val > 0 else "ham_indicator"
        if hasattr(clf, "feature_importances_") and not hasattr(clf, "coef_"):
            direction = "high_importance"
        results.append(
            {
                "feature": names[feat_idx],
                "contribution": round(val, 5),
                "feature_value": round(float(x_arr[feat_idx]), 4),
                "direction": direction,
            }
        )
    return results


def build_warning_flags(
    raw_text: str,
    metadata: dict[str, float],
    sanitized: DefensiveSanitizationResult,
) -> list[str]:
    """Generate human-readable security and data-quality warning flags."""
    flags: list[str] = []
    if sanitized.hidden_text_detected:
        flags.append(
            f"Hidden-text salting detected ({sanitized.hidden_fragments_count} fragment(s), "
            f"{sanitized.hidden_chars_removed} hidden chars stripped)"
        )
    for obf in sanitized.obfuscation_flags:
        if obf != "hidden_text_salting":
            flags.append(f"Obfuscation normalized: {obf.replace('_', ' ')}")
    if metadata.get("url_count", 0.0) >= 3:
        flags.append(f"High URL count detected ({int(metadata['url_count'])} links)")
    if metadata.get("exclamation_count", 0.0) >= 3:
        flags.append(f"Excessive exclamation marks ({int(metadata['exclamation_count'])})")
    if metadata.get("dollar_count", 0.0) >= 2:
        flags.append(f"Multiple currency symbols (${int(metadata['dollar_count'])})")

    artifacts = detect_artifact_tokens(raw_text)
    found_arts = [k for k, v in artifacts.items() if v > 0]
    if found_arts:
        flags.append(f"Dataset-specific placeholder artifact(s): {', '.join(found_arts)}")

    return flags
