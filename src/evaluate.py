"""Within-corpus CV, cross-corpus transfer evaluation, robustness, and threshold calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from joblib import parallel_backend
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    CV_REPEATS,
    CV_SPLITS,
    FEATURE_CONFIGS,
    MODEL_NAMES,
    MODELS_DIR,
    PREDICTIONS_DIR,
    PRIMARY_METADATA_COLS,
    PROCESSED_DATA_DIR,
    SEED,
    TABLES_DIR,
    TFIDF_PARAMS,
    save_environment_manifest,
    set_global_seeds,
)
from src.features import build_feature_transformer  # noqa: E402
from src.models import (  # noqa: E402
    build_model_pipeline,
    decision_to_pseudo_prob,
    get_classifier,
    get_decision_scores,
    run_small_hyperparam_search,
)
from src.stats import run_within_corpus_stats  # noqa: E402


def all_spam_baseline_f1(y_true: np.ndarray) -> float:
    """F1-score achieved by a trivial classifier predicting every email as spam."""
    pos_rate = float(np.mean(np.asarray(y_true) == 1))
    if pos_rate == 0.0:
        return 0.0
    return float((2.0 * pos_rate) / (1.0 + pos_rate))


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, FPR, Specificity, MCC, and CM counts."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_t, y_p))
    prec = float(precision_score(y_t, y_p, zero_division=0))
    rec = float(recall_score(y_t, y_p, zero_division=0))
    f1 = float(f1_score(y_t, y_p, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    mcc = float(matthews_corrcoef(y_t, y_p)) if len(np.unique(y_t)) > 1 else 0.0

    pred_pos_rate = float(np.mean(y_p == 1))
    base_f1 = all_spam_baseline_f1(y_t)
    near_all_spam = bool(pred_pos_rate >= 0.99 or (rec >= 0.995 and fpr >= 0.98))
    near_all_ham = bool(pred_pos_rate <= 0.01 or rec <= 0.02)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "specificity": spec,
        "mcc": mcc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "pred_spam_rate": pred_pos_rate,
        "all_spam_f1_baseline": base_f1,
        "near_all_spam": near_all_spam,
        "near_all_ham": near_all_ham,
    }


def bootstrap_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap CI on F1 using exact multinomial resampling of CM counts."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    n = int(tn + fp + fn + tp)
    if n == 0:
        return 0.0, 0.0
    probs = np.array([tn, fp, fn, tp], dtype=float) / n
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, probs, size=n_resamples)
    tp_b = draws[:, 3].astype(float)
    fp_b = draws[:, 1].astype(float)
    fn_b = draws[:, 2].astype(float)
    denom = 2.0 * tp_b + fp_b + fn_b
    f1_b = np.where(denom > 0.0, (2.0 * tp_b) / denom, 0.0)
    low, high = np.percentile(f1_b, [2.5, 97.5])
    return float(low), float(high)


def compute_robustness_metrics(f1_within: float, f1_cross: float) -> dict[str, float]:
    """Compute signed absolute degradation and Relative Retention Score (RRS %)."""
    abs_deg = float(f1_within - f1_cross)
    rrs = float((f1_cross / f1_within) * 100.0) if f1_within > 0.0 else 0.0
    return {"abs_degradation": abs_deg, "rrs_pct": rrs}


def _build_fold_feature_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_configs: Sequence[str],
    metadata_cols: Sequence[str] = PRIMARY_METADATA_COLS,
    use_bow: bool = False,
) -> dict[str, tuple[Any, Any]]:
    """Fit text vectorizer and scaler at most ONCE per fold strictly on train_df."""
    needs_text = any("Text" in cfg for cfg in feature_configs)
    needs_unscaled_meta = any(cfg in ("Metadata", "Text+Metadata") for cfg in feature_configs)
    needs_scaled_meta = any("Scaled" in cfg for cfg in feature_configs)

    X_text_tr = X_text_te = None
    if needs_text:
        vec = (
            CountVectorizer(
                max_features=TFIDF_PARAMS["max_features"],
                ngram_range=TFIDF_PARAMS["ngram_range"],
                min_df=TFIDF_PARAMS["min_df"],
                max_df=TFIDF_PARAMS["max_df"],
                token_pattern=TFIDF_PARAMS["token_pattern"],
            )
            if use_bow
            else TfidfVectorizer(**TFIDF_PARAMS)
        )
        X_text_tr = vec.fit_transform(train_df["clean_text"].fillna("").astype(str))
        X_text_te = vec.transform(test_df["clean_text"].fillna("").astype(str))

    meta_cols = list(metadata_cols)
    X_meta_tr = X_meta_te = None
    if needs_unscaled_meta or needs_scaled_meta:
        X_meta_tr = train_df[meta_cols].to_numpy(dtype=np.float64)
        X_meta_te = test_df[meta_cols].to_numpy(dtype=np.float64)
        if np.any(X_meta_tr < 0) or np.any(X_meta_te < 0):
            raise ValueError("Metadata features must be non-negative (no mean-centering).")

    X_meta_scaled_tr = X_meta_scaled_te = None
    if needs_scaled_meta:
        scaler = StandardScaler(with_mean=False, with_std=True)
        X_meta_scaled_tr = scaler.fit_transform(X_meta_tr)
        X_meta_scaled_te = scaler.transform(X_meta_te)

    out: dict[str, tuple[Any, Any]] = {}
    for cfg in feature_configs:
        if cfg == "Text":
            out[cfg] = (X_text_tr, X_text_te)
        elif cfg == "Metadata":
            out[cfg] = (X_meta_tr, X_meta_te)
        elif cfg == "Metadata_Scaled":
            out[cfg] = (X_meta_scaled_tr, X_meta_scaled_te)
        elif cfg == "Text+Metadata":
            out[cfg] = (
                hstack([X_text_tr, csr_matrix(X_meta_tr)], format="csr"),
                hstack([X_text_te, csr_matrix(X_meta_te)], format="csr"),
            )
        elif cfg == "Text+Metadata_Scaled":
            out[cfg] = (
                hstack([X_text_tr, csr_matrix(X_meta_scaled_tr)], format="csr"),
                hstack([X_text_te, csr_matrix(X_meta_scaled_te)], format="csr"),
            )
        else:
            raise ValueError(f"Unknown feature_config: {cfg!r}")
    return out


def _fit_and_predict(
    model_name: str,
    X_tr: Any,
    y_tr: np.ndarray,
    X_te: Any,
    seed: int = SEED,
) -> tuple[Any, np.ndarray]:
    """Fit classifier safely (threading backend for RF; float32 for XGBoost)."""
    clf = get_classifier(model_name, seed=seed)
    X_tr_use = X_tr.astype(np.float32) if model_name == "XGBoost" else X_tr
    X_te_use = X_te.astype(np.float32) if model_name == "XGBoost" else X_te
    if model_name == "RF":
        with parallel_backend("threading", n_jobs=16):
            clf.fit(X_tr_use, y_tr)
            y_pred = clf.predict(X_te_use)
    else:
        clf.fit(X_tr_use, y_tr)
        y_pred = clf.predict(X_te_use)
    return clf, y_pred


def run_within_corpus_cv(
    datasets: dict[str, pd.DataFrame],
    feature_configs: Sequence[str] = FEATURE_CONFIGS,
    model_names: Sequence[str] = MODEL_NAMES,
    n_splits: int = CV_SPLITS,
    n_repeats: int = CV_REPEATS,
    seed: int = SEED,
    use_bow: bool = False,
    metadata_cols: Sequence[str] = PRIMARY_METADATA_COLS,
    checkpoint_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run RepeatedStratifiedKFold(10, 3) on each dataset and feature configuration.

    Supports fold-level incremental checkpointing so interrupted runs resume cleanly.
    Returns (fold_results_df, summary_df).
    """
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    fold_rows: list[dict[str, Any]] = []
    done_folds: set[tuple[str, int]] = set()
    expected_per_fold = len(feature_configs) * len(model_names)

    if checkpoint_path is not None and checkpoint_path.exists():
        prev_df = pd.read_csv(checkpoint_path)
        if not prev_df.empty:
            fold_rows = prev_df.to_dict(orient="records")
            counts = prev_df.groupby(["dataset", "fold_id"]).size()
            done_folds = {(str(ds), int(fid)) for (ds, fid), cnt in counts.items() if cnt >= expected_per_fold}
            if done_folds:
                print(f"[CV] Resuming from checkpoint ({len(done_folds)} completed dataset-folds loaded)", flush=True)

    for ds_name, df in datasets.items():
        y = df["label"].to_numpy(dtype=int)
        splits = list(rskf.split(df, y))
        t_ds = time.perf_counter()
        print(f"[CV] Dataset={ds_name} | Configs={list(feature_configs)} | Folds={len(splits)}", flush=True)
        for fold_id, (tr_idx, te_idx) in enumerate(splits):
            if (ds_name, fold_id) in done_folds:
                continue
            t_fold = time.perf_counter()
            train_df = df.iloc[tr_idx]
            test_df = df.iloc[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            feat_map = _build_fold_feature_matrices(
                train_df,
                test_df,
                feature_configs=feature_configs,
                metadata_cols=metadata_cols,
                use_bow=use_bow,
            )
            new_rows: list[dict[str, Any]] = []
            for feat_cfg in feature_configs:
                X_tr, X_te = feat_map[feat_cfg]
                for m_name in model_names:
                    _, y_pred = _fit_and_predict(m_name, X_tr, y_tr, X_te, seed=seed)
                    metrics = compute_classification_metrics(y_te, y_pred)
                    new_rows.append(
                        {
                            "dataset": ds_name,
                            "feature_config": feat_cfg,
                            "model": m_name,
                            "fold_id": fold_id,
                            "encoder": "BoW" if use_bow else "TF-IDF",
                            **metrics,
                        }
                    )
            fold_rows.extend(new_rows)
            if checkpoint_path is not None:
                pd.DataFrame(fold_rows).to_csv(checkpoint_path, index=False)
            if (fold_id + 1) % 5 == 0 or fold_id == 0:
                print(
                    f"   [{ds_name}] fold {fold_id + 1}/{len(splits)} done in {time.perf_counter() - t_fold:.1f}s",
                    flush=True,
                )
        print(f"[CV] Dataset={ds_name} finished in {time.perf_counter() - t_ds:.1f}s", flush=True)

    fold_df = pd.DataFrame(fold_rows)
    summary_df = (
        fold_df.groupby(["dataset", "feature_config", "model", "encoder"], sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            fpr_mean=("fpr", "mean"),
            all_spam_folds=("near_all_spam", "sum"),
            all_spam_f1_baseline=("all_spam_f1_baseline", "mean"),
        )
        .reset_index()
    )
    return fold_df, summary_df


def run_cross_corpus_transfers(
    sources: dict[str, pd.DataFrame],
    targets: dict[str, pd.DataFrame],
    transfer_pairs: Sequence[tuple[str, str]],
    within_summary_df: pd.DataFrame,
    feature_configs: Sequence[str] = FEATURE_CONFIGS,
    model_names: Sequence[str] = MODEL_NAMES,
    seed: int = SEED,
    save_predictions: bool = True,
) -> pd.DataFrame:
    """Train on source corpus and evaluate on target corpus for every transfer pair."""
    within_lookup = {
        (row["dataset"], row["feature_config"], row["model"]): float(row["f1_mean"])
        for _, row in within_summary_df.iterrows()
    }

    rows: list[dict[str, Any]] = []
    for src_name, tgt_name in transfer_pairs:
        src_df = sources[src_name]
        tgt_df = targets[tgt_name]
        y_tr = src_df["label"].to_numpy(dtype=int)
        y_te = tgt_df["label"].to_numpy(dtype=int)

        feat_map = _build_fold_feature_matrices(
            src_df,
            tgt_df,
            feature_configs=feature_configs,
        )
        for feat_cfg in feature_configs:
            print(f"[Transfer] {src_name}->{tgt_name} | Features={feat_cfg}", flush=True)
            X_tr, X_te = feat_map[feat_cfg]

            for m_name in model_names:
                clf, y_pred = _fit_and_predict(m_name, X_tr, y_tr, X_te, seed=seed)
                X_te_use = X_te.astype(np.float32) if m_name == "XGBoost" else X_te

                if hasattr(clf, "predict_proba"):
                    raw_scores = clf.predict_proba(X_te_use)[:, 1]
                    pseudo_prob = raw_scores
                elif hasattr(clf, "decision_function"):
                    raw_scores = clf.decision_function(X_te_use)
                    pseudo_prob = decision_to_pseudo_prob(raw_scores, has_proba=False)
                else:
                    raw_scores = y_pred.astype(float)
                    pseudo_prob = raw_scores

                if save_predictions:
                    pred_file = PREDICTIONS_DIR / f"{src_name}_to_{tgt_name}__{feat_cfg}__{m_name}.npz"
                    np.savez_compressed(
                        pred_file,
                        y_true=y_te,
                        y_pred=y_pred.astype(int),
                        score=raw_scores.astype(float),
                        pseudo_prob=pseudo_prob.astype(float),
                    )

                metrics = compute_classification_metrics(y_te, y_pred)
                ci_low, ci_high = bootstrap_f1_ci(y_te, y_pred, n_resamples=BOOTSTRAP_RESAMPLES, seed=seed)
                f1_within = within_lookup.get((src_name, feat_cfg, m_name), np.nan)
                rob = (
                    compute_robustness_metrics(f1_within, metrics["f1"])
                    if not np.isnan(f1_within)
                    else {"abs_degradation": np.nan, "rrs_pct": np.nan}
                )

                rows.append(
                    {
                        "source": src_name,
                        "target": tgt_name,
                        "transfer": f"{src_name}->{tgt_name}",
                        "feature_config": feat_cfg,
                        "model": m_name,
                        "within_f1": f1_within,
                        "cross_f1": metrics["f1"],
                        "ci_95_low": ci_low,
                        "ci_95_high": ci_high,
                        "abs_degradation": rob["abs_degradation"],
                        "rrs_pct": rob["rrs_pct"],
                        **metrics,
                    }
                )

    return pd.DataFrame(rows)


def _best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Find threshold maximizing F1 on a small labeled target calibration sample."""
    quantiles = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 99)))
    best_thresh = float(np.median(scores))
    best_f1 = -1.0
    for thr in quantiles:
        preds = (scores >= thr).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thr)
    return best_thresh, best_f1


def run_threshold_calibration_study(
    sources: dict[str, pd.DataFrame],
    targets: dict[str, pd.DataFrame],
    transfer_pairs: Sequence[tuple[str, str]] = (("A", "B"), ("B", "A"), ("A", "C"), ("B", "C")),
    sample_sizes: Sequence[int] = (100, 500, 1000),
    feature_config: str = "Text+Metadata_Scaled",
    model_names: Sequence[str] = ("NB", "LR", "SVM", "XGBoost"),
    seed: int = SEED,
) -> pd.DataFrame:
    """Compare (i) default threshold, (ii) target threshold tuning, and (iii) target retraining."""
    rows: list[dict[str, Any]] = []
    with parallel_backend("threading", n_jobs=8):
        for src_name, tgt_name in transfer_pairs:
            src_df = sources[src_name]
            tgt_df = targets[tgt_name]
            y_src = src_df["label"].to_numpy(dtype=int)
            y_tgt = tgt_df["label"].to_numpy(dtype=int)

            # Fit base pipelines on source once per model
            base_pipes: dict[str, Any] = {}
            for m_name in model_names:
                pipe = build_model_pipeline(m_name, feature_config, seed=seed)
                pipe.fit(src_df, y_src)
                base_pipes[m_name] = pipe

            for k in sample_sizes:
                cal_df, eval_df = train_test_split(
                    tgt_df,
                    train_size=k,
                    stratify=y_tgt,
                    random_state=seed,
                )
                y_cal = cal_df["label"].to_numpy(dtype=int)
                y_eval = eval_df["label"].to_numpy(dtype=int)

                for m_name in model_names:
                    base_pipe = base_pipes[m_name]
                    # (i) Default prediction on held-out eval_df
                    pred_default = base_pipe.predict(eval_df)
                    m_def = compute_classification_metrics(y_eval, pred_default)
                    rows.append(
                        {
                            "transfer": f"{src_name}->{tgt_name}",
                            "feature_config": feature_config,
                            "model": m_name,
                            "target_labels": k,
                            "strategy": "default_threshold",
                            "f1": m_def["f1"],
                            "accuracy": m_def["accuracy"],
                            "fpr": m_def["fpr"],
                            "mcc": m_def["mcc"],
                        }
                    )

                    # (ii) Threshold tuned on k target samples
                    cal_scores = get_decision_scores(base_pipe, cal_df)
                    eval_scores = get_decision_scores(base_pipe, eval_df)
                    thr, _ = _best_f1_threshold(y_cal, cal_scores)
                    pred_tuned = (eval_scores >= thr).astype(int)
                    m_tun = compute_classification_metrics(y_eval, pred_tuned)
                    rows.append(
                        {
                            "transfer": f"{src_name}->{tgt_name}",
                            "feature_config": feature_config,
                            "model": m_name,
                            "target_labels": k,
                            "strategy": "threshold_tuned",
                            "f1": m_tun["f1"],
                            "accuracy": m_tun["accuracy"],
                            "fpr": m_tun["fpr"],
                            "mcc": m_tun["mcc"],
                        }
                    )

                    # (iii) Retrain source + k target samples
                    merged_df = pd.concat([src_df, cal_df], ignore_index=True)
                    y_merged = merged_df["label"].to_numpy(dtype=int)
                    retrained = build_model_pipeline(m_name, feature_config, seed=seed)
                    retrained.fit(merged_df, y_merged)
                    pred_retrain = retrained.predict(eval_df)
                    m_ret = compute_classification_metrics(y_eval, pred_retrain)
                    rows.append(
                        {
                            "transfer": f"{src_name}->{tgt_name}",
                            "feature_config": feature_config,
                            "model": m_name,
                            "target_labels": k,
                            "strategy": "retrained_with_target",
                            "f1": m_ret["f1"],
                            "accuracy": m_ret["accuracy"],
                            "fpr": m_ret["fpr"],
                            "mcc": m_ret["mcc"],
                        }
                    )
    return pd.DataFrame(rows)


def run_metadata_ablation(
    datasets: dict[str, pd.DataFrame],
    model_names: Sequence[str] = ("LR", "RF", "SVM", "XGBoost"),
    seed: int = SEED,
) -> pd.DataFrame:
    """Drop-one-feature-at-a-time ablation on Metadata_Scaled using 5-fold CV."""
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    rows: list[dict[str, Any]] = []

    with parallel_backend("threading", n_jobs=8):
        for ds_name, df in datasets.items():
            y = df["label"].to_numpy(dtype=int)
            splits = list(skf.split(df, y))
            configs: list[tuple[str, list[str]]] = [("ALL_6", list(PRIMARY_METADATA_COLS))]
            for dropped in PRIMARY_METADATA_COLS:
                configs.append((f"drop_{dropped}", [c for c in PRIMARY_METADATA_COLS if c != dropped]))

            for label, cols in configs:
                for m_name in model_names:
                    f1s = []
                    for tr_idx, te_idx in splits:
                        pipe = build_model_pipeline(m_name, "Metadata_Scaled", metadata_cols=cols, seed=seed)
                        pipe.fit(df.iloc[tr_idx], y[tr_idx])
                        preds = pipe.predict(df.iloc[te_idx])
                        f1s.append(float(f1_score(y[te_idx], preds, zero_division=0)))
                    rows.append(
                        {
                            "dataset": ds_name,
                            "ablation": label,
                            "model": m_name,
                            "f1_mean": float(np.mean(f1s)),
                            "f1_std": float(np.std(f1s)),
                        }
                    )
    ablation_df = pd.DataFrame(rows)
    base = ablation_df[ablation_df["ablation"] == "ALL_6"][["dataset", "model", "f1_mean"]].rename(
        columns={"f1_mean": "baseline_f1"}
    )
    ablation_df = ablation_df.merge(base, on=["dataset", "model"], how="left")
    ablation_df["delta_f1"] = ablation_df["f1_mean"] - ablation_df["baseline_f1"]
    return ablation_df


def export_best_deployment_model(
    sources: dict[str, pd.DataFrame],
    cross_df: pd.DataFrame,
) -> dict[str, Any]:
    """Select and persist the top non-degenerate model/feature-set ranked by mean cross-corpus RRS.

    Excludes degenerate configurations whose high RRS is an artifact of low within-corpus F1
    (e.g., <0.90) or all-spam collapse. Also exports selectable models for the web app.
    """
    ranked = (
        cross_df.groupby(["source", "feature_config", "model"], as_index=False)
        .agg(
            mean_within_f1=("within_f1", "mean"),
            mean_rrs=("rrs_pct", "mean"),
            mean_cross_f1=("cross_f1", "mean"),
            mean_mcc=("mcc", "mean"),
            all_spam_runs=("near_all_spam", "sum"),
        )
    )
    ranked["valid_non_degenerate"] = (
        (ranked["mean_within_f1"] >= 0.95)
        & (ranked["all_spam_runs"] == 0)
        & (ranked["mean_mcc"] >= 0.70)
    )
    ranked = ranked.sort_values(["valid_non_degenerate", "mean_rrs", "mean_cross_f1"], ascending=[False, False, False])
    ranked.to_csv(TABLES_DIR / "model_retention_ranking.csv", index=False)

    valid = ranked[ranked["valid_non_degenerate"]]
    best = valid.iloc[0] if not valid.empty else ranked.iloc[0]

    # Export top deployment candidate + key selectable models trained on best source
    exported: list[dict[str, Any]] = []
    best_src = str(best["source"])
    src_df = sources[best_src]
    data_hash = hashlib.sha256(
        "\n".join(src_df["raw_text"].head(500).tolist()).encode("utf-8", errors="ignore")
    ).hexdigest()[:16]

    candidates = [
        (best_src, str(best["feature_config"]), str(best["model"]), True),
        (best_src, "Text", "SVM", False),
        (best_src, "Text+Metadata_Scaled", "LR", False),
        (best_src, "Text+Metadata_Scaled", "XGBoost", False),
        (best_src, "Text", "NB", False),
        ("A", "Text+Metadata_Scaled", "SVM", False),
    ]
    seen: set[tuple[str, str, str]] = set()
    for s_name, f_cfg, m_name, is_default in candidates:
        key = (s_name, f_cfg, m_name)
        if key in seen and not is_default:
            continue
        seen.add(key)
        df_train = sources[s_name]
        pipe = build_model_pipeline(m_name, f_cfg, seed=SEED)
        with parallel_backend("threading", n_jobs=8):
            pipe.fit(df_train, df_train["label"].to_numpy(dtype=int))
        clf = pipe.named_steps["clf"]
        if hasattr(clf, "get_booster"):
            clf.set_params(device="cpu")
            clf.get_booster().set_param({"device": "cpu"})

        row_stats = ranked[
            (ranked["source"] == s_name) & (ranked["feature_config"] == f_cfg) & (ranked["model"] == m_name)
        ]
        mean_rrs = float(row_stats["mean_rrs"].iloc[0]) if not row_stats.empty else 0.0
        mean_f1 = float(row_stats["mean_cross_f1"].iloc[0]) if not row_stats.empty else 0.0

        tag = "default_best_retention" if is_default else f"{s_name}_{m_name}_{f_cfg}".replace("+", "_")
        model_path = MODELS_DIR / f"{tag}.joblib"
        meta_path = MODELS_DIR / f"{tag}.metadata.json"
        joblib.dump(pipe, model_path)
        meta = {
            "version": "v1.0.0",
            "tag": tag,
            "is_default": is_default,
            "source_corpus": s_name,
            "feature_config": f_cfg,
            "model_name": m_name,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_hash": data_hash,
            "n_train": int(len(df_train)),
            "mean_cross_rrs_pct": round(mean_rrs, 4),
            "mean_cross_f1": round(mean_f1, 4),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        exported.append(meta)

    return exported[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run within-corpus, cross-corpus, stats, and calibration.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "within", "cross", "dedup", "calibration", "optional"],
        help="Which evaluation stage to run (default: all).",
    )
    parser.add_argument("--skip-optional", action="store_true", help="Skip BoW/HP/ablation/NxN optional runs.")
    args = parser.parse_args()

    set_global_seeds(SEED)
    save_environment_manifest()

    a_30k = pd.read_parquet(PROCESSED_DATA_DIR / "A_30k.parquet")
    b_30k = pd.read_parquet(PROCESSED_DATA_DIR / "B_30k.parquet")
    a_src = pd.read_parquet(PROCESSED_DATA_DIR / "A_src_27k.parquet")
    b_src = pd.read_parquet(PROCESSED_DATA_DIR / "B_src_27k.parquet")
    a_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "A_tgt_9956.parquet")
    b_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "B_tgt_9956.parquet")
    c_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "C_tgt_9956.parquet")
    sources = {"A": a_src, "B": b_src}
    targets = {"A": a_tgt, "B": b_tgt, "C": c_tgt}

    # 1. Within-corpus RepeatedStratifiedKFold (10x3) + stats
    if args.stage in ("all", "within"):
        fold_df, within_summary = run_within_corpus_cv(
            {"A": a_30k, "B": b_30k},
            checkpoint_path=TABLES_DIR / "_ckpt_within_folds.csv",
        )
        fold_df.to_csv(TABLES_DIR / "within_corpus_folds.csv", index=False)
        within_summary.to_csv(TABLES_DIR / "within_corpus_summary.csv", index=False)

        friedman_df, pairwise_df = run_within_corpus_stats(fold_df, metric_col="f1", n_train=27000, n_test=3000)
        friedman_df.to_csv(TABLES_DIR / "stats_friedman.csv", index=False)
        pairwise_df.to_csv(TABLES_DIR / "stats_pairwise_nadeau_bengio.csv", index=False)
    else:
        within_summary = pd.read_csv(TABLES_DIR / "within_corpus_summary.csv")

    # 2. Cross-corpus transfers (A->B, B->A, A->C, B->C) + deployment export
    if args.stage in ("all", "cross"):
        cross_df = run_cross_corpus_transfers(
            sources=sources,
            targets=targets,
            transfer_pairs=[("A", "B"), ("B", "A"), ("A", "C"), ("B", "C")],
            within_summary_df=within_summary,
        )
        cross_df.to_csv(TABLES_DIR / "cross_corpus_results.csv", index=False)
        best_meta = export_best_deployment_model(sources=sources, cross_df=cross_df)
        print(f"\n[Deployment] Best retention model exported: {best_meta}", flush=True)

    # 3. Duplicate sensitivity analysis (deduplicated clean_text on A & B)
    if args.stage in ("all", "dedup"):
        a_dedup = a_30k.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
        b_dedup = b_30k.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
        _, dedup_summary = run_within_corpus_cv(
            {"A_dedup": a_dedup, "B_dedup": b_dedup},
            feature_configs=["Text", "Text+Metadata_Scaled"],
            checkpoint_path=TABLES_DIR / "_ckpt_dedup_folds.csv",
        )
        dedup_summary.to_csv(TABLES_DIR / "duplicate_sensitivity.csv", index=False)

    # 4. Threshold calibration & small-sample retraining
    if args.stage in ("all", "calibration"):
        cal_df = run_threshold_calibration_study(sources=sources, targets=targets)
        cal_df.to_csv(TABLES_DIR / "threshold_calibration.csv", index=False)

    # 5. Optional experiments (BoW baseline, small HP grid, metadata ablation, N x N matrix)
    if (args.stage == "optional") or (args.stage == "all" and not args.skip_optional):
        _, bow_summary = run_within_corpus_cv(
            {"A": a_30k, "B": b_30k},
            feature_configs=["Text"],
            use_bow=True,
        )
        bow_summary.to_csv(TABLES_DIR / "bow_baseline_within.csv", index=False)

        hp_df = run_small_hyperparam_search(a_src, a_src["label"].to_numpy(dtype=int), feature_config="Text")
        hp_df.to_csv(TABLES_DIR / "hyperparam_search.csv", index=False)

        ablation_df = run_metadata_ablation({"A": a_30k, "B": b_30k})
        ablation_df.to_csv(TABLES_DIR / "metadata_ablation.csv", index=False)

        ext_corpora = {}
        for opt in ("Ling", "SpamAssassin", "CEAS08"):
            p = PROCESSED_DATA_DIR / f"{opt}.parquet"
            if p.exists():
                ext_corpora[opt] = pd.read_parquet(p)
        if ext_corpora:
            all_src = {**sources, **ext_corpora}
            all_tgt = {**targets, **ext_corpora}
            nxn_pairs = [(s, t) for s in all_src for t in all_tgt if s != t]
            nxn_df = run_cross_corpus_transfers(
                sources=all_src,
                targets=all_tgt,
                transfer_pairs=nxn_pairs,
                within_summary_df=within_summary,
                feature_configs=["Text", "Text+Metadata_Scaled"],
                model_names=["NB", "LR", "SVM", "XGBoost"],
                save_predictions=False,
            )
            nxn_df.to_csv(TABLES_DIR / "extended_nxn_transfers.csv", index=False)


if __name__ == "__main__":
    main()
