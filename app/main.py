"""FastAPI spam detection web application with .eml parsing, explainability, and feedback DB."""

from __future__ import annotations

import email
import json
import sys
from email import policy
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.db import get_feedback_summary, hash_email_text, init_feedback_db, log_feedback  # noqa: E402
from app.explain import build_warning_flags, explain_prediction  # noqa: E402
from src.config import APP_DIR, FEEDBACK_DB_PATH, MODELS_DIR, TABLES_DIR  # noqa: E402
from src.models import decision_to_pseudo_prob, get_decision_scores  # noqa: E402
from src.preprocess import extract_raw_metadata_row, normalize_email_text  # noqa: E402
from src.robustness import defensive_sanitize_email  # noqa: E402

app = FastAPI(
    title="Robust Spam Email Detection",
    description="Cross-corpus evaluated spam classifier with defensive HTML normalization and feedback logging.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

_MODEL_CACHE: dict[str, tuple[Any, dict[str, Any]]] = {}


def _load_available_models(models_dir: Path | None = None) -> dict[str, tuple[Any, dict[str, Any]]]:
    target_dir = models_dir or MODELS_DIR
    if not target_dir.exists():
        return {}
    loaded: dict[str, tuple[Any, dict[str, Any]]] = {}
    for model_file in sorted(target_dir.glob("*.joblib")):
        tag = model_file.stem
        meta_file = target_dir / f"{tag}.metadata.json"
        meta: dict[str, Any] = {"tag": tag, "model_name": tag, "feature_config": "unknown", "is_default": tag == "default_best_retention"}
        if meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        try:
            pipe = joblib.load(model_file)
            loaded[tag] = (pipe, meta)
        except Exception:
            continue
    return loaded


def get_model_registry(force_reload: bool = False) -> dict[str, tuple[Any, dict[str, Any]]]:
    global _MODEL_CACHE
    if force_reload or not _MODEL_CACHE:
        _MODEL_CACHE = _load_available_models()
    return _MODEL_CACHE


def _resolve_model(model_tag: str | None) -> tuple[str, Any, dict[str, Any]]:
    registry = get_model_registry()
    if not registry:
        raise HTTPException(status_code=503, detail="No trained model artifacts available in results/models/.")
    if model_tag and model_tag in registry:
        pipe, meta = registry[model_tag]
        return model_tag, pipe, meta
    if "default_best_retention" in registry:
        pipe, meta = registry["default_best_retention"]
        return "default_best_retention", pipe, meta
    first_tag = next(iter(registry))
    pipe, meta = registry[first_tag]
    return first_tag, pipe, meta


def parse_eml_bytes(raw_bytes: bytes) -> str:
    """Extract subject + body text from an uploaded .eml RFC-5322 message."""
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    parts: list[str] = []
    subj = msg.get("subject", "")
    if subj:
        parts.append(str(subj))
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype in ("text/plain", "text/html") and part.get_content_disposition() != "attachment":
                try:
                    parts.append(str(part.get_content()))
                except Exception:
                    payload = part.get_payload(decode=True) or b""
                    parts.append(payload.decode("utf-8", errors="replace"))
    else:
        try:
            parts.append(str(msg.get_content()))
        except Exception:
            payload = msg.get_payload(decode=True) or b""
            parts.append(payload.decode("utf-8", errors="replace"))
    return "\n\n".join(p for p in parts if p)


def run_single_inference(
    raw_text: str,
    model_tag: str | None = None,
    use_defensive_normalization: bool = True,
) -> dict[str, Any]:
    """Run metadata extraction, defensive normalization, classification, and explanation."""
    resolved_tag, pipe, meta_info = _resolve_model(model_tag)
    metadata = extract_raw_metadata_row(raw_text, include_extended=False)
    sanitized = defensive_sanitize_email(raw_text)
    clean_text = sanitized.normalized_tokens_text if use_defensive_normalization else normalize_email_text(raw_text)

    row_df = pd.DataFrame([{"clean_text": clean_text, **metadata}])
    pred_label = int(pipe.predict(row_df)[0])

    clf = pipe.named_steps["clf"]
    has_proba = hasattr(clf, "predict_proba")
    raw_score = float(get_decision_scores(pipe, row_df)[0])
    spam_prob = float(decision_to_pseudo_prob([raw_score], has_proba=has_proba)[0])

    top_terms = explain_prediction(pipe, row_df, top_k=8)
    warnings = build_warning_flags(raw_text, metadata, sanitized)

    return {
        "email_hash": hash_email_text(raw_text),
        "model_tag": resolved_tag,
        "model_meta": meta_info,
        "label": "SPAM" if pred_label == 1 else "HAM",
        "label_int": pred_label,
        "spam_probability": round(spam_prob, 4),
        "raw_score": round(raw_score, 4),
        "score_type": "probability" if has_proba else "decision_margin",
        "metadata": {k: int(v) for k, v in metadata.items()},
        "top_terms": top_terms,
        "warning_flags": warnings,
        "defensive_normalization": use_defensive_normalization,
        "clean_text": clean_text,
    }


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw email text or HTML body.")
    model_tag: str | None = Field(default=None, description="Model tag to use (defaults to best cross-corpus retention).")
    defensive_normalization: bool = Field(default=True, description="Apply HTML hidden-text & obfuscation normalization.")


class FeedbackRequest(BaseModel):
    email_hash: str
    model_tag: str
    predicted_label: int
    corrected_label: int
    clean_text: str = ""
    metadata: dict[str, float] = Field(default_factory=dict)


@app.on_event("startup")
def _on_startup() -> None:
    init_feedback_db(FEEDBACK_DB_PATH)
    get_model_registry(force_reload=True)


@app.get("/health")
def health() -> dict[str, Any]:
    registry = get_model_registry()
    default_meta = registry.get("default_best_retention", (None, {}))[1]
    return {
        "status": "ok" if registry else "degraded",
        "loaded_models": list(registry.keys()),
        "default_model": default_meta,
    }


@app.post("/predict")
def predict_api(payload: PredictRequest) -> dict[str, Any]:
    return run_single_inference(
        raw_text=payload.text,
        model_tag=payload.model_tag,
        use_defensive_normalization=payload.defensive_normalization,
    )


@app.post("/feedback")
def feedback_api(payload: FeedbackRequest) -> dict[str, Any]:
    if payload.predicted_label not in (0, 1) or payload.corrected_label not in (0, 1):
        raise HTTPException(status_code=400, detail="Labels must be 0 (HAM) or 1 (SPAM).")
    row_id = log_feedback(
        email_hash=payload.email_hash,
        model_tag=payload.model_tag,
        predicted_label=payload.predicted_label,
        corrected_label=payload.corrected_label,
        clean_text=payload.clean_text,
        metadata=payload.metadata,
        db_path=FEEDBACK_DB_PATH,
    )
    return {
        "status": "recorded",
        "feedback_id": row_id,
        "privacy_note": "Only SHA-256 hash, sanitized stemmed tokens, metadata counts, and labels are stored; raw email headers/bodies are not persisted.",
    }


@app.get("/", response_class=HTMLResponse)
def home_page(request: Request) -> HTMLResponse:
    registry = get_model_registry()
    default_meta = registry.get("default_best_retention", (None, {}))[1]
    fb_summary = get_feedback_summary(FEEDBACK_DB_PATH)
    return templates.TemplateResponse(
        request,
        "index.html",
        {"default_meta": default_meta, "model_count": len(registry), "feedback_count": fb_summary["total_feedback"]},
    )


@app.get("/check", response_class=HTMLResponse)
def check_page(request: Request) -> HTMLResponse:
    registry = get_model_registry()
    models_list = [meta for _, (_, meta) in registry.items()]
    return templates.TemplateResponse(request, "check.html", {"models": models_list})


@app.post("/check", response_class=HTMLResponse)
async def check_submit(
    request: Request,
    email_text: str = Form(default=""),
    model_tag: str = Form(default="default_best_retention"),
    use_defense: bool = Form(default=False),
    eml_file: UploadFile | None = File(default=None),
) -> HTMLResponse:
    raw_text = email_text.strip()
    if eml_file is not None and eml_file.filename:
        raw_bytes = await eml_file.read()
        if raw_bytes:
            raw_text = parse_eml_bytes(raw_bytes)
    if not raw_text:
        registry = get_model_registry()
        models_list = [meta for _, (_, meta) in registry.items()]
        return templates.TemplateResponse(
            request,
            "check.html",
            {"models": models_list, "error": "Please paste email text or upload a .eml file."},
            status_code=400,
        )

    result = run_single_inference(
        raw_text=raw_text,
        model_tag=model_tag,
        use_defensive_normalization=use_defense,
    )
    return templates.TemplateResponse(request, "result.html", {"res": result})


@app.post("/feedback-form", response_class=HTMLResponse)
def feedback_form(
    request: Request,
    email_hash: str = Form(...),
    model_tag: str = Form(...),
    predicted_label: int = Form(...),
    corrected_label: int = Form(...),
    clean_text: str = Form(default=""),
    url_count: float = Form(default=0.0),
    email_count: float = Form(default=0.0),
    digit_count: float = Form(default=0.0),
    exclamation_count: float = Form(default=0.0),
    dollar_count: float = Form(default=0.0),
    hash_count: float = Form(default=0.0),
) -> HTMLResponse:
    log_feedback(
        email_hash=email_hash,
        model_tag=model_tag,
        predicted_label=predicted_label,
        corrected_label=corrected_label,
        clean_text=clean_text,
        metadata={
            "url_count": url_count,
            "email_count": email_count,
            "digit_count": digit_count,
            "exclamation_count": exclamation_count,
            "dollar_count": dollar_count,
            "hash_count": hash_count,
        },
        db_path=FEEDBACK_DB_PATH,
    )
    registry = get_model_registry()
    models_list = [meta for _, (_, meta) in registry.items()]
    return templates.TemplateResponse(
        request,
        "check.html",
        {"models": models_list, "success": f"Feedback recorded for hash {email_hash[:12]}... Thank you!"},
    )


@app.get("/about", response_class=HTMLResponse)
def about_page(request: Request) -> HTMLResponse:
    registry = get_model_registry()
    models_list = [meta for _, (_, meta) in registry.items()]
    fb_summary = get_feedback_summary(FEEDBACK_DB_PATH)
    retention_rows: list[dict[str, Any]] = []
    rank_path = TABLES_DIR / "model_retention_ranking.csv"
    if rank_path.exists():
        retention_rows = pd.read_csv(rank_path).head(10).to_dict(orient="records")
    drift_summary: dict[str, Any] = {}
    drift_path = TABLES_DIR / "drift_report.json"
    if drift_path.exists():
        drift_summary = json.loads(drift_path.read_text(encoding="utf-8"))
    return templates.TemplateResponse(
        request,
        "about.html",
        {
            "models": models_list,
            "retention_rows": retention_rows,
            "drift": drift_summary,
            "feedback": fb_summary,
        },
    )
