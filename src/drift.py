"""Drift monitoring (PSI, KS-test, domain-classifier AUC) and gated retraining workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from joblib import parallel_backend
from scipy.stats import ks_2samp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.characterize import compute_covariate_shift_auc  # noqa: E402
from src.config import (  # noqa: E402
    FEEDBACK_DB_PATH,
    MODELS_DIR,
    PRIMARY_METADATA_COLS,
    PROCESSED_DATA_DIR,
    SEED,
    TABLES_DIR,
    TFIDF_PARAMS,
)
from src.evaluate import compute_classification_metrics  # noqa: E402
from src.models import build_model_pipeline  # noqa: E402


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and incoming distributions."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        # Constant baseline feature; compare exact equality vs shifted values
        same_exp = float(np.mean(exp == exp[0]))
        same_act = float(np.mean(act == exp[0]))
        eps = 1e-4
        p_e = np.clip([same_exp, 1.0 - same_exp], eps, 1.0)
        p_a = np.clip([same_act, 1.0 - same_act], eps, 1.0)
        return float(np.sum((p_a - p_e) * np.log(p_a / p_e)))

    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / len(exp), eps, 1.0)
    act_pct = np.clip(act_counts / len(act), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def _psi_severity(psi: float) -> str:
    if psi >= 0.25:
        return "SEVERE"
    if psi >= 0.10:
        return "MODERATE"
    return "NONE"


def monitor_drift(
    baseline_df: pd.DataFrame,
    incoming_df: pd.DataFrame,
    top_k_terms: int = 15,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compare incoming emails against baseline using PSI, KS tests, and domain-classifier AUC."""
    base = baseline_df.copy()
    inc = incoming_df.copy()

    base["token_length"] = base["clean_text"].fillna("").astype(str).str.split().str.len().astype(float)
    inc["token_length"] = inc["clean_text"].fillna("").astype(str).str.split().str.len().astype(float)

    monitored_cols = ["token_length", *PRIMARY_METADATA_COLS]
    feature_reports: list[dict[str, Any]] = []
    for col in monitored_cols:
        b_vals = base[col].to_numpy(dtype=float)
        i_vals = inc[col].to_numpy(dtype=float)
        psi = compute_psi(b_vals, i_vals)
        ks_stat, ks_p = ks_2samp(b_vals, i_vals)
        feature_reports.append(
            {
                "feature": col,
                "baseline_mean": float(np.mean(b_vals)),
                "incoming_mean": float(np.mean(i_vals)),
                "psi": psi,
                "psi_severity": _psi_severity(psi),
                "ks_stat": float(ks_stat),
                "ks_p_value": float(ks_p),
                "ks_drift_detected": bool(ks_p < 0.01),
            }
        )

    # Top-term TF-IDF frequency shift (KS test on top-K baseline terms)
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_base = vec.fit_transform(base["clean_text"].fillna("").astype(str))
    X_inc = vec.transform(inc["clean_text"].fillna("").astype(str))
    mean_tfidf = np.asarray(X_base.mean(axis=0)).ravel()
    terms = np.asarray(vec.get_feature_names_out())
    top_idx = np.argsort(mean_tfidf)[::-1][:top_k_terms]

    term_reports: list[dict[str, Any]] = []
    for idx in top_idx:
        b_col = X_base[:, idx].toarray().ravel()
        i_col = X_inc[:, idx].toarray().ravel()
        ks_stat, ks_p = ks_2samp(b_col, i_col)
        term_reports.append(
            {
                "term": str(terms[idx]),
                "baseline_mean_tfidf": float(np.mean(b_col)),
                "incoming_mean_tfidf": float(np.mean(i_col)),
                "ks_stat": float(ks_stat),
                "ks_p_value": float(ks_p),
                "ks_drift_detected": bool(ks_p < 0.01),
            }
        )

    domain_auc = compute_covariate_shift_auc(base, inc, max_per_domain=3000, seed=seed)
    severe_features = sum(1 for r in feature_reports if r["psi_severity"] == "SEVERE")
    drifted_terms = sum(1 for r in term_reports if r["ks_drift_detected"])
    overall_alert = bool(domain_auc >= 0.75 or severe_features >= 1 or drifted_terms >= max(3, top_k_terms // 3))

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_baseline": int(len(base)),
        "n_incoming": int(len(inc)),
        "domain_classifier_auc": domain_auc,
        "severe_psi_features": severe_features,
        "drifted_top_terms": drifted_terms,
        "overall_drift_alert": overall_alert,
        "feature_drift": feature_reports,
        "top_term_drift": term_reports,
    }


def load_feedback_records(db_path: Path = FEEDBACK_DB_PATH) -> pd.DataFrame:
    """Load user-corrected feedback samples from SQLite for retraining."""
    if not db_path.exists():
        return pd.DataFrame(columns=["clean_text", "label", *PRIMARY_METADATA_COLS])
    with closing(sqlite3.connect(db_path)) as conn:
        cols_info = conn.execute("PRAGMA table_info(feedback)").fetchall()
        if not cols_info:
            return pd.DataFrame(columns=["clean_text", "label", *PRIMARY_METADATA_COLS])
        df = pd.read_sql_query(
            """
            SELECT email_hash, clean_text, corrected_label AS label,
                   url_count, email_count, digit_count,
                   exclamation_count, dollar_count, hash_count
            FROM feedback
            WHERE clean_text IS NOT NULL AND clean_text != ''
            """,
            conn,
        )
    return df


def retrain_with_promotion_gate(
    base_train_df: pd.DataFrame,
    external_eval_df: pd.DataFrame,
    current_model_path: Path | None = None,
    current_meta_path: Path | None = None,
    feedback_df: pd.DataFrame | None = None,
    db_path: Path = FEEDBACK_DB_PATH,
    model_name: str | None = None,
    feature_config: str | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    """Merge feedback data, retrain, and promote ONLY if candidate beats current on external corpus."""
    model_path = current_model_path or (MODELS_DIR / "default_best_retention.joblib")
    meta_path = current_meta_path or (MODELS_DIR / "default_best_retention.metadata.json")

    current_meta: dict[str, Any] = {}
    if meta_path.exists():
        current_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    chosen_model = model_name or current_meta.get("model_name", "XGBoost")
    chosen_feat = feature_config or current_meta.get("feature_config", "Text+Metadata_Scaled")

    fb = feedback_df if feedback_df is not None else load_feedback_records(db_path)
    if not fb.empty:
        needed_cols = ["clean_text", "label", *PRIMARY_METADATA_COLS]
        merged_train = pd.concat([base_train_df[needed_cols], fb[needed_cols]], ignore_index=True)
    else:
        merged_train = base_train_df.copy()

    y_ext = external_eval_df["label"].to_numpy(dtype=int)

    # Evaluate current production model on external held-out corpus
    if model_path.exists():
        current_pipe = joblib.load(model_path)
        cur_preds = current_pipe.predict(external_eval_df)
        cur_metrics = compute_classification_metrics(y_ext, cur_preds)
        cur_f1 = cur_metrics["f1"]
    else:
        cur_f1 = -1.0
        cur_metrics = {}

    # Train candidate on merged dataset
    cand_pipe = build_model_pipeline(chosen_model, chosen_feat, seed=seed)
    with parallel_backend("threading", n_jobs=8):
        cand_pipe.fit(merged_train, merged_train["label"].to_numpy(dtype=int))
    clf = cand_pipe.named_steps["clf"]
    if hasattr(clf, "get_booster"):
        clf.set_params(device="cpu")
        clf.get_booster().set_param({"device": "cpu"})
    cand_preds = cand_pipe.predict(external_eval_df)
    cand_metrics = compute_classification_metrics(y_ext, cand_preds)
    cand_f1 = cand_metrics["f1"]

    promoted = bool(cand_f1 > cur_f1)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    data_hash = hashlib.sha256(
        "\n".join(merged_train["clean_text"].astype(str).head(1000).tolist()).encode("utf-8", errors="ignore")
    ).hexdigest()[:16]

    new_version = f"v_{timestamp}"
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": chosen_model,
        "feature_config": chosen_feat,
        "n_base_train": int(len(base_train_df)),
        "n_feedback_merged": int(len(fb)),
        "n_external_eval": int(len(external_eval_df)),
        "current_external_f1": float(cur_f1),
        "candidate_external_f1": float(cand_f1),
        "candidate_external_mcc": float(cand_metrics["mcc"]),
        "candidate_external_fpr": float(cand_metrics["fpr"]),
        "promoted": promoted,
        "data_hash": data_hash,
    }

    if promoted:
        version_dir = model_path.parent
        version_dir.mkdir(parents=True, exist_ok=True)
        versioned_model = version_dir / f"model_{new_version}.joblib"
        versioned_meta = version_dir / f"model_{new_version}.metadata.json"
        joblib.dump(cand_pipe, versioned_model)
        joblib.dump(cand_pipe, model_path)
        meta_payload = {
            "version": new_version,
            "is_default": True,
            "model_name": chosen_model,
            "feature_config": chosen_feat,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_hash": data_hash,
            "n_train": int(len(merged_train)),
            "n_feedback": int(len(fb)),
            "external_eval_metrics": {
                "f1": cand_metrics["f1"],
                "accuracy": cand_metrics["accuracy"],
                "precision": cand_metrics["precision"],
                "recall": cand_metrics["recall"],
                "fpr": cand_metrics["fpr"],
                "mcc": cand_metrics["mcc"],
            },
        }
        versioned_meta.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
        report["promoted_artifact"] = str(versioned_model)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run drift monitoring and optional gated retraining.")
    parser.add_argument("--baseline", default="A_src_27k.parquet", help="Baseline processed parquet in data/processed/")
    parser.add_argument("--incoming", default="C_tgt_9956.parquet", help="Incoming processed parquet in data/processed/")
    parser.add_argument("--external-eval", default="B_tgt_9956.parquet", help="External held-out parquet for promotion gate")
    parser.add_argument("--retrain", action="store_true", help="Run feedback-merged retraining with promotion gate")
    args = parser.parse_args()

    base_df = pd.read_parquet(PROCESSED_DATA_DIR / args.baseline)
    inc_df = pd.read_parquet(PROCESSED_DATA_DIR / args.incoming)
    report = monitor_drift(base_df, inc_df)

    (TABLES_DIR / "drift_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(report["feature_drift"]).to_csv(TABLES_DIR / "drift_feature_psi_ks.csv", index=False)
    pd.DataFrame(report["top_term_drift"]).to_csv(TABLES_DIR / "drift_top_terms_ks.csv", index=False)
    print(f"[Drift] Domain AUC={report['domain_classifier_auc']:.4f} | Alert={report['overall_drift_alert']}")

    if args.retrain:
        ext_df = pd.read_parquet(PROCESSED_DATA_DIR / args.external_eval)
        retrain_report = retrain_with_promotion_gate(base_train_df=base_df, external_eval_df=ext_df)
        (TABLES_DIR / "retrain_promotion_report.json").write_text(
            json.dumps(retrain_report, indent=2), encoding="utf-8"
        )
        print(f"[Retrain] Promoted={retrain_report['promoted']} | cur_f1={retrain_report['current_external_f1']:.4f} -> cand_f1={retrain_report['candidate_external_f1']:.4f}")


if __name__ == "__main__":
    main()
