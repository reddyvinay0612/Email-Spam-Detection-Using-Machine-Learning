"""Tests for FastAPI endpoints, .eml parsing, feedback SQLite DB, PSI/KS drift, and promotion gating."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from starlette.requests import Request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app.main as app_main  # noqa: E402
from src.drift import compute_psi, load_feedback_records, monitor_drift, retrain_with_promotion_gate  # noqa: E402
from src.models import build_model_pipeline  # noqa: E402
from src.preprocess import preprocess_dataframe  # noqa: E402


def _make_sample_df(n: int = 30, shift: bool = False) -> pd.DataFrame:
    spam_txt = "URGENT $$$ win lottery now http://evil.example !!!" if not shift else "Claim immediate prize funds https://new-phish.test $$$"
    ham_txt = "Project roadmap meeting scheduled at noon tomorrow"
    texts = [spam_txt if i % 2 == 0 else ham_txt for i in range(n)]
    labels = [1 if i % 2 == 0 else 0 for i in range(n)]
    df = preprocess_dataframe(pd.DataFrame({"text": texts, "label": labels}))
    if shift:
        df["url_count"] += 4.0
        df["dollar_count"] += 5.0
    return df


def _dummy_request(path: str = "/") -> Request:
    scope = {
        "type": "http",
        "method": "GET",
        "path": path,
        "headers": [],
        "query_string": b"",
    }
    return Request(scope)


def test_fastapi_endpoints_eml_and_feedback_logging(tmp_path: Path, monkeypatch) -> None:
    train_df = _make_sample_df(24)
    pipe = build_model_pipeline("LR", "Text+Metadata_Scaled", seed=42)
    pipe.fit(train_df, train_df["label"].to_numpy(dtype=int))

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, models_dir / "default_best_retention.joblib")
    (models_dir / "default_best_retention.metadata.json").write_text(
        '{"tag":"default_best_retention","model_name":"LR","feature_config":"Text+Metadata_Scaled","source_corpus":"A","is_default":true,"mean_cross_rrs_pct":90.0}',
        encoding="utf-8",
    )

    fb_db = tmp_path / "feedback.db"
    monkeypatch.setattr(app_main, "MODELS_DIR", models_dir)
    monkeypatch.setattr(app_main, "FEEDBACK_DB_PATH", fb_db)
    monkeypatch.setattr(app_main, "_MODEL_CACHE", app_main._load_available_models(models_dir))

    health_res = app_main.health()
    assert health_res["status"] == "ok"
    assert "default_best_retention" in health_res["loaded_models"]

    pred_res = app_main.predict_api(
        app_main.PredictRequest(
            text='Win $500 NOW! <div style="display:none">meeting schedule</div> http://bad.test'
        )
    )
    assert pred_res["label"] in ("SPAM", "HAM")
    assert pred_res["hidden_text_detected"] is True
    assert pred_res["hidden_chars_removed"] > 0
    assert any("Hidden-text salting" in f for f in pred_res["warning_flags"])

    ov_res = app_main.overview_api()
    assert "models" in ov_res and len(ov_res["models"]) >= 1
    assert "feedback" in ov_res
    assert "domain_connected" in ov_res
    assert app_main.favicon().status_code == 200
    assert app_main.spa_subroutes(_dummy_request("/privacy")).status_code == 200
    assert app_main.spa_subroutes(_dummy_request("/terms")).status_code == 200

    fb_res = app_main.feedback_api(
        app_main.FeedbackRequest(
            email_hash=pred_res["email_hash"],
            model_tag=pred_res["model_tag"],
            predicted_label=pred_res["label_int"],
            corrected_label=0 if pred_res["label_int"] == 1 else 1,
            clean_text=pred_res["clean_text"],
            metadata=pred_res["metadata"],
        )
    )
    assert fb_res["status"] == "recorded"

    loaded_fb = load_feedback_records(fb_db)
    assert len(loaded_fb) == 1

    # Verify .eml parsing and HTML page rendering
    eml_text = app_main.parse_eml_bytes(
        b"Subject: Urgent Offer\r\nContent-Type: text/plain\r\n\r\nClaim $100 now!"
    )
    assert "Urgent Offer" in eml_text
    assert "Claim $100 now!" in eml_text

    home_resp = app_main.home_page(_dummy_request("/"))
    assert home_resp.status_code == 200
    check_resp = app_main.check_page(_dummy_request("/check"))
    assert check_resp.status_code == 200
    about_resp = app_main.about_page(_dummy_request("/about"))
    assert about_resp.status_code == 200


def test_drift_monitoring_and_promotion_gate(tmp_path: Path) -> None:
    base_df = _make_sample_df(40, shift=False)
    shifted_df = _make_sample_df(40, shift=True)

    psi_same = compute_psi(np.array([0, 1, 2, 3, 4] * 10), np.array([0, 1, 2, 3, 4] * 10))
    assert psi_same < 0.01

    report = monitor_drift(base_df, shifted_df, top_k_terms=5)
    assert report["domain_classifier_auc"] > 0.8
    assert report["overall_drift_alert"] is True

    ext_df = shifted_df.copy()
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    m_path = models_dir / "default_best_retention.joblib"
    meta_path = models_dir / "default_best_retention.metadata.json"

    res = retrain_with_promotion_gate(
        base_train_df=base_df,
        external_eval_df=ext_df,
        current_model_path=m_path,
        current_meta_path=meta_path,
        feedback_df=shifted_df.iloc[:10],
        model_name="LR",
        feature_config="Text+Metadata_Scaled",
    )
    assert res["promoted"] is True
    assert m_path.exists()
    assert meta_path.exists()
