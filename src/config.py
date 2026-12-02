"""Central configuration, fixed seeds, paths, and hyperparameters."""

from __future__ import annotations

import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
TABLES_DIR: Path = RESULTS_DIR / "tables"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
PREDICTIONS_DIR: Path = RESULTS_DIR / "predictions"
MODELS_DIR: Path = RESULTS_DIR / "models"

APP_DIR: Path = PROJECT_ROOT / "app"
FEEDBACK_DB_PATH: Path = APP_DIR / "feedback.db"

for _dir in (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    TABLES_DIR,
    FIGURES_DIR,
    PREDICTIONS_DIR,
    MODELS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# Sampling & Cross-Validation configuration
SAMPLE_SIZE: int = 30000
SOURCE_SIZE: int = 27000
TARGET_SIZE: int = 9956
CV_SPLITS: int = 10
CV_REPEATS: int = 3
BOOTSTRAP_RESAMPLES: int = 10000

# Kaggle dataset identifiers (from Manolakis-Sempagios et al., 2026)
DATASETS: dict[str, dict[str, Any]] = {
    "A": {
        "name": "Dataset A (TREC07 + Enron-Spam)",
        "kaggle_slug": "purusinghvi/email-spam-classification-dataset",
        "license": "MIT",
        "role": "source_and_target",
    },
    "B": {
        "name": "Dataset B (Enron/Ling/CEAS/Nazario/Nigerian/SpamAssassin)",
        "kaggle_slug": "naserabdullahalam/phishing-email-dataset",
        "license": "CC BY-SA 4.0",
        "role": "source_and_target",
    },
    "C": {
        "name": "Dataset C (LLM-Generated Synthetic)",
        "kaggle_slug": "kuladeep19/phishing-and-legitimate-emails-dataset",
        "license": "CC BY-SA 4.0",
        "role": "target_only",
    },
}

# Primary 6 non-negative metadata features + optional extended features
PRIMARY_METADATA_COLS: list[str] = [
    "url_count",
    "email_count",
    "digit_count",
    "exclamation_count",
    "dollar_count",
    "hash_count",
]

EXTENDED_METADATA_COLS: list[str] = PRIMARY_METADATA_COLS + [
    "question_count",
    "uppercase_ratio",
    "char_length",
]

# TF-IDF configuration
TFIDF_PARAMS: dict[str, Any] = {
    "max_features": 20000,
    "ngram_range": (1, 2),
    "min_df": 1,
    "max_df": 1.0,
    "norm": "l2",
    "sublinear_tf": False,
    "token_pattern": r"(?u)\b\w\w+\b",
}

FEATURE_CONFIGS: list[str] = [
    "Text",
    "Metadata",
    "Text+Metadata",
    "Text+Metadata_Scaled",
]

MODEL_NAMES: list[str] = ["NB", "LR", "RF", "SVM", "XGBoost"]


def set_global_seeds(seed: int = SEED) -> None:
    """Fix Python, NumPy, and hash seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_environment_versions() -> dict[str, str]:
    """Collect installed library versions for reproducibility logging."""
    versions: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in (
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "xgboost",
        "nltk",
        "bs4",
        "langdetect",
        "fastapi",
        "joblib",
        "matplotlib",
        "seaborn",
        "shap",
        "pytest",
    ):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def save_environment_manifest(out_path: Path | None = None) -> Path:
    """Save library versions and seed config to results/environment.json."""
    target = out_path or (RESULTS_DIR / "environment.json")
    payload = {
        "seed": SEED,
        "versions": get_environment_versions(),
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target
