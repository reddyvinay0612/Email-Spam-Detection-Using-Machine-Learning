"""Tests for FastAPI endpoints, .eml parsing, feedback SQLite DB, PSI/KS drift, and promotion gating."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import app.main as app_main  # noqa: E402
from src.drift import compute_psi, monitor_drift, retrain_with_promotion_gate  # noqa: E402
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


def test_fastapi_endpoints_and_feedback_logging(tmp_path: Path, monkeypatch) -> None:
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

    monkeypatch.setattr(app_main, "MODELS_DIR", models_dir)
    monkeypatch.setattr(app_main, "FEEDBACK_DB_PATH", tmp_path / "feedback.db")
    monkeypatch.setattr(app_main, "_MODEL_CACHE", app_main._load_available_models(models_dir))

    with TestClient(app_main.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        p = client.post(
            "/predict",
            json={"text": 'Win $500 NOW! <div style="display:none">meeting schedule</div> http://bad.test'},
        )
        assert p.status_code == 200
        body = p.json()
        assert body["label"] in ("SPAM", "HAM")
        assert any("Hidden-text salting" in f for f in body["warning_flags"])

        fb = client.post(
            "/feedback",
            json={
                "email_hash": body["email_hash"],
                "model_tag": body["model_tag"],
                "predicted_label": body["label_int"],
                "corrected_label": 0 if body["label_int"] == 1 else 1,
                "clean_text": body["clean_text"],
                "metadata": body["metadata"],
            },
        )
        assert fb.status_code == 200
        assert fb.json()["status"] == "recorded"

        home = client.get("/")
        assert home.status_code == 200
        about = client.get("/about")
        assert about.status_code == 200


def test_drift_monitoring_and_promotion_gate(tmp_path: Path) -> None:
    base_df = _make_sample_df(40, shift=False)
    shifted_df = _make_sample_df(40, shift=True)

    psi_same = compute_psi(np.array([0, 1, 2, 3, 4] * 10), np.array([0, 1, 2, 3, 4] * 10))
    assert psi_same < 0.01

    report = monitor_drift(base_df, shifted_df, top_k_terms=5)
    assert report["domain_classifier_auc"] > 0.8
    assert report["overall_drift_alert"] is True

    # Promotion gate test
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
