"""Pytest bootstrap: pre-load compiled ML extensions before assertion rewriting."""

import sklearn  # noqa: F401
import xgboost  # noqa: F401
