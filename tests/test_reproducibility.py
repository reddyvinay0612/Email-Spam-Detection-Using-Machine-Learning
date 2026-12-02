"""Pipeline reproducibility and seed determinism tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import parallel_backend

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import build_model_pipeline  # noqa: E402
from src.preprocess import preprocess_dataframe  # noqa: E402


def test_pipeline_reproducibility_fixed_seed() -> None:
    df = preprocess_dataframe(
        pd.DataFrame(
            {
                "text": [
                    "Win $1000 cash now! http://win.test",
                    "Urgent wire transfer $5000 #alert",
                    "Free pills online click http://meds.test",
                    "Team meeting notes attached for Monday",
                    "Quarterly engineering report review",
                    "Can we reschedule lunch to Thursday?",
                ]
                * 5,
                "label": [1, 1, 1, 0, 0, 0] * 5,
            }
        )
    )
    train_df = df.iloc[:24]
    test_df = df.iloc[24:]
    y_train = train_df["label"].to_numpy(dtype=int)

    with parallel_backend("threading", n_jobs=4):
        for model_name in ("NB", "LR", "RF", "SVM", "XGBoost"):
            p1 = build_model_pipeline(model_name, "Text+Metadata_Scaled", seed=42)
            p2 = build_model_pipeline(model_name, "Text+Metadata_Scaled", seed=42)
            p1.fit(train_df, y_train)
            p2.fit(train_df, y_train)
            np.testing.assert_array_equal(p1.predict(test_df), p2.predict(test_df))
