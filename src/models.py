"""Classical ML model factories, full sklearn Pipelines, and small hyperparameter search."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.config import PRIMARY_METADATA_COLS, SEED
from src.features import build_feature_transformer


@lru_cache(maxsize=1)
def _xgb_device() -> str:
    """Use CUDA if an NVIDIA GPU is available for XGBoost; otherwise fall back to CPU."""
    try:
        probe = XGBClassifier(n_estimators=1, tree_method="hist", device="cuda", eval_metric="logloss", n_jobs=1)
        probe.fit(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32), np.array([0, 1]))
        return "cuda"
    except Exception:
        return "cpu"


def get_classifier(model_name: str, seed: int = SEED) -> Any:
    """Instantiate one of the five benchmark classifiers with fixed hyperparameters."""
    if model_name == "NB":
        return MultinomialNB(alpha=1.0, fit_prior=True)
    if model_name == "LR":
        return LogisticRegression(
            solver="saga",
            C=0.1,
            max_iter=20000,
            tol=1e-3,
            random_state=seed,
        )
    if model_name == "RF":
        return RandomForestClassifier(
            n_estimators=100,
            max_features="sqrt",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "SVM":
        return LinearSVC(
            C=1.0,
            loss="squared_hinge",
            max_iter=5000,
            tol=1e-4,
            random_state=seed,
        )
    if model_name == "XGBoost":
        dev = _xgb_device()
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device=dev,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1 if dev == "cuda" else 4,
        )
    raise ValueError(f"Unknown model_name: {model_name!r}")


def build_model_pipeline(
    model_name: str,
    feature_config: str,
    metadata_cols: Sequence[str] = PRIMARY_METADATA_COLS,
    use_bow: bool = False,
    seed: int = SEED,
) -> Pipeline:
    """Build an unfitted leakage-safe sklearn Pipeline (features -> classifier)."""
    features = build_feature_transformer(
        feature_config=feature_config,
        metadata_cols=metadata_cols,
        use_bow=use_bow,
    )
    clf = get_classifier(model_name=model_name, seed=seed)
    return Pipeline(steps=[("features", features), ("clf", clf)])


def get_decision_scores(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return continuous spam scores (probabilities if available, else decision_function)."""
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    if hasattr(clf, "decision_function"):
        return pipeline.decision_function(X)
    return pipeline.predict(X).astype(float)


def decision_to_pseudo_prob(scores: np.ndarray, has_proba: bool) -> np.ndarray:
    """Convert raw decision scores to [0, 1] via logistic sigmoid when probabilities are absent."""
    if has_proba:
        return np.clip(scores, 0.0, 1.0)
    clipped = np.clip(scores, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def run_small_hyperparam_search(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_config: str = "Text",
    seed: int = SEED,
) -> pd.DataFrame:
    """Separate small grid search experiment on NB, LR, and SVM over a 3-fold CV split."""
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search_spaces: dict[str, dict[str, list[Any]]] = {
        "NB": {"clf__alpha": [0.1, 0.5, 1.0, 2.0]},
        "LR": {"clf__C": [0.05, 0.1, 1.0, 5.0]},
        "SVM": {"clf__C": [0.1, 0.5, 1.0, 2.0]},
    }
    rows: list[dict[str, Any]] = []
    for model_name, grid in search_spaces.items():
        pipe = build_model_pipeline(model_name=model_name, feature_config=feature_config, seed=seed)
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=False,
        )
        gs.fit(X_train, y_train)
        for idx, params in enumerate(gs.cv_results_["params"]):
            rows.append(
                {
                    "model": model_name,
                    "feature_config": feature_config,
                    "params": str(params),
                    "mean_cv_f1": float(gs.cv_results_["mean_test_score"][idx]),
                    "std_cv_f1": float(gs.cv_results_["std_test_score"][idx]),
                    "rank": int(gs.cv_results_["rank_test_score"][idx]),
                }
            )
    return pd.DataFrame(rows)
