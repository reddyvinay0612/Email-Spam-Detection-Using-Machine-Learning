"""FastAPI spam detection web application with React SPA, .eml parsing, explainability, and shift analytics."""

from __future__ import annotations

import email
import json
import math
import os
import sys
import time
from email import policy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.db import get_feedback_summary, hash_email_text, init_feedback_db, log_feedback  # noqa: E402
from app.explain import build_warning_flags, explain_prediction  # noqa: E402
from src.config import APP_DIR, FEEDBACK_DB_PATH, FIGURES_DIR, MODELS_DIR, RESULTS_DIR, TABLES_DIR  # noqa: E402
from src.models import decision_to_pseudo_prob, get_decision_scores  # noqa: E402
from src.preprocess import extract_raw_metadata_row, normalize_email_text  # noqa: E402
from src.robustness import defensive_sanitize_email  # noqa: E402

CUSTOM_DOMAIN: str | None = os.getenv("CUSTOM_DOMAIN", "").strip() or None
_RAW_ALLOWED = os.getenv("ALLOWED_HOSTS", "").strip()

app = FastAPI(
    title="Robust Spam Email Detection",
    description="Cross-corpus evaluated spam classifier with defensive HTML normalization, shift analytics, and feedback logging.",
    version="2.0.0",
)

if _RAW_ALLOWED:
    allowed_list = [h.strip() for h in _RAW_ALLOWED.split(",") if h.strip()]
    for local_host in ("localhost", "127.0.0.1", "testserver"):
        if local_host not in allowed_list:
            allowed_list.append(local_host)
    if CUSTOM_DOMAIN and CUSTOM_DOMAIN not in allowed_list:
        allowed_list.append(CUSTOM_DOMAIN)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_list)

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

_MODEL_CACHE: dict[str, tuple[Any, dict[str, Any]]] = {}
_SPA_INDEX: Path = APP_DIR / "static" / "dist" / "index.html"
_FAVICON_FALLBACK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none">'
    '<rect width="32" height="32" rx="7" fill="#0d1117"/>'
    '<path d="M16 4.5L25.5 8.5V15.4C25.5 21.1 21.45 25.85 16 27.5C10.55 25.85 6.5 21.1 6.5 15.4V8.5L16 4.5Z" '
    'fill="#111827" stroke="#0ea5e9" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M11.75 16.2L14.6 19.05L20.5 13.15" stroke="#10b981" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

_FIGURE_CATALOG: list[dict[str, str]] = [
    {
        "file": "within_corpus_f1_grouped.png",
        "title": "Within-Corpus 10x3 CV Performance",
        "category": "Within-Corpus",
        "caption": "Grouped F1 across Text, Metadata, and Scaled Text+Metadata on Datasets A and B (30 folds).",
    },
    {
        "file": "cross_corpus_rrs_heatmap.png",
        "title": "Cross-Corpus RRS Transfer Heatmap",
        "category": "Dataset Shift",
        "caption": "Relative Retention Score across A->B, B->A, A->C, and B->C highlighting directional asymmetry.",
    },
    {
        "file": "extended_nxn_heatmap.png",
        "title": "Extended 5x6 Corpus Matrix",
        "category": "Dataset Shift",
        "caption": "Cross-corpus F1 across A, B, Ling, SpamAssassin, and CEAS08 sources.",
    },
    {
        "file": "key_confusion_matrices.png",
        "title": "Key Confusion Matrices",
        "category": "Diagnostics",
        "caption": "True confusion counts contrasting strong cross-corpus models against degenerate collapses.",
    },
    {
        "file": "top10_tfidf_terms.png",
        "title": "Top-10 TF-IDF Terms per Corpus",
        "category": "Characterization",
        "caption": "Highest TF-IDF terms per dataset revealing Dataset A placeholder artifacts (escapenumb).",
    },
    {
        "file": "metadata_frequency_heatmap.png",
        "title": "Raw Metadata Frequency Profiles",
        "category": "Characterization",
        "caption": "URL, email, digit, and punctuation disparities explaining metadata collapse.",
    },
    {
        "file": "threshold_calibration_curves.png",
        "title": "Few-Shot Threshold Calibration & Retraining",
        "category": "Adaptation",
        "caption": "F1 recovery using 100/500/1000 target labels (rescuing NB B->C from 0.680 to 0.944).",
    },
    {
        "file": "evasion_robustness_comparison.png",
        "title": "Adversarial Evasion & Defense Suite",
        "category": "Security",
        "caption": "F1 drops under obfuscation, word salad, and hidden-text salting with vs. without HTML sanitization.",
    },
    {
        "file": "domain_auc_vs_rrs.png",
        "title": "Domain Classifier AUC vs. Retention",
        "category": "Characterization",
        "caption": "Quantitative covariate shift AUC plotted against cross-corpus RRS across transfer pairs.",
    },
]


def _sanitize_value(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return None
    if isinstance(val, (np.floating,)):
        fval = float(val)
        return None if not math.isfinite(fval) else fval
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def _read_csv_records(filename: str, limit: int | None = None) -> list[dict[str, Any]]:
    path = TABLES_DIR / filename
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if limit is not None:
        df = df.head(limit)
    records = df.to_dict(orient="records")
    return [{k: _sanitize_value(v) for k, v in row.items()} for row in records]


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_available_models(models_dir: Path | None = None) -> dict[str, tuple[Any, dict[str, Any]]]:
    target_dir = models_dir or MODELS_DIR
    if not target_dir.exists():
        return {}
    loaded: dict[str, tuple[Any, dict[str, Any]]] = {}
    for model_file in sorted(target_dir.glob("*.joblib")):
        tag = model_file.stem
        meta_file = target_dir / f"{tag}.metadata.json"
        meta: dict[str, Any] = {
            "tag": tag,
            "model_name": tag,
            "feature_config": "unknown",
            "is_default": tag == "default_best_retention",
        }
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
    t0 = time.perf_counter()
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
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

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
        "sanitized_visible_text": sanitized.clean_visible_text[:800],
        "hidden_text_detected": sanitized.hidden_text_detected,
        "hidden_fragments_count": sanitized.hidden_fragments_count,
        "hidden_chars_removed": sanitized.hidden_chars_removed,
        "obfuscation_flags": sanitized.obfuscation_flags,
        "inference_ms": elapsed_ms,
    }


def _serve_spa_or_template(request: Request, template_name: str, context: dict[str, Any]) -> HTMLResponse:
    if _SPA_INDEX.exists():
        return HTMLResponse(content=_SPA_INDEX.read_text(encoding="utf-8"))
    return templates.TemplateResponse(request, template_name, context)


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
        "custom_domain": CUSTOM_DOMAIN,
        "domain_connected": bool(CUSTOM_DOMAIN),
    }


@app.get("/favicon.ico", include_in_schema=False)
@app.get("/favicon.svg", include_in_schema=False)
def favicon() -> Response:
    dist_icon = APP_DIR / "static" / "dist" / "favicon.svg"
    if dist_icon.exists():
        return Response(content=dist_icon.read_bytes(), media_type="image/svg+xml")
    return Response(content=_FAVICON_FALLBACK_SVG, media_type="image/svg+xml")


@app.post("/predict")
def predict_api(payload: PredictRequest) -> dict[str, Any]:
    return run_single_inference(
        raw_text=payload.text,
        model_tag=payload.model_tag,
        use_defensive_normalization=payload.defensive_normalization,
    )


@app.post("/api/predict-eml")
async def predict_eml_api(
    eml_file: UploadFile = File(...),
    model_tag: str = Form(default="default_best_retention"),
    defensive_normalization: bool = Form(default=True),
) -> dict[str, Any]:
    raw_bytes = await eml_file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded .eml file is empty.")
    raw_text = parse_eml_bytes(raw_bytes)
    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text content from .eml file.")
    res = run_single_inference(
        raw_text=raw_text,
        model_tag=model_tag,
        use_defensive_normalization=defensive_normalization,
    )
    res["extracted_preview"] = raw_text[:1200]
    res["filename"] = eml_file.filename or "uploaded.eml"
    return res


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


@app.get("/api/feedback")
def feedback_summary_api() -> dict[str, Any]:
    return get_feedback_summary(FEEDBACK_DB_PATH)


@app.get("/api/overview")
def overview_api() -> dict[str, Any]:
    """Return models, benchmark summaries, shift diagnostics, evasion results, drift, and figures."""
    registry = get_model_registry()
    models_list = [meta for _, (_, meta) in registry.items()]
    models_list.sort(key=lambda m: (not bool(m.get("is_default")), str(m.get("tag", ""))))

    figures = [
        {**fig, "url": f"/figures/{fig['file']}"}
        for fig in _FIGURE_CATALOG
        if (FIGURES_DIR / fig["file"]).exists()
    ]

    return {
        "models": models_list,
        "custom_domain": CUSTOM_DOMAIN,
        "domain_connected": bool(CUSTOM_DOMAIN),
        "feedback": get_feedback_summary(FEEDBACK_DB_PATH),
        "environment": _read_json_file(RESULTS_DIR / "environment.json"),
        "drift_report": _read_json_file(TABLES_DIR / "drift_report.json"),
        "retrain_report": _read_json_file(TABLES_DIR / "retrain_promotion_report.json"),
        "missing_audit": _read_json_file(TABLES_DIR / "missing_values_audit.json"),
        "dataset_summary": _read_csv_records("dataset_summary_and_duplicates.csv"),
        "corpus_characterization": _read_csv_records("corpus_characterization.csv"),
        "vocab_coverage": _read_csv_records("vocabulary_overlap_and_coverage.csv"),
        "covariate_shift": _read_csv_records("covariate_shift_auc.csv"),
        "within_summary": _read_csv_records("within_corpus_summary.csv"),
        "bow_baseline": _read_csv_records("bow_baseline_within.csv"),
        "duplicate_sensitivity": _read_csv_records("duplicate_sensitivity.csv"),
        "cross_corpus": _read_csv_records("cross_corpus_results.csv"),
        "retention_ranking": _read_csv_records("model_retention_ranking.csv"),
        "extended_nxn": _read_csv_records("extended_nxn_transfers.csv"),
        "threshold_calibration": _read_csv_records("threshold_calibration.csv"),
        "robustness_evasion": _read_csv_records("robustness_evasion.csv"),
        "stats_friedman": _read_csv_records("stats_friedman.csv"),
        "stretch_embeddings_within": _read_csv_records("stretch_embeddings_within.csv"),
        "stretch_embeddings_cross": _read_csv_records("stretch_embeddings_cross.csv"),
        "stretch_embeddings_retention": _read_csv_records("stretch_embeddings_retention.csv"),
        "figures": figures,
    }


@app.get("/", response_class=HTMLResponse)
def home_page(request: Request) -> HTMLResponse:
    registry = get_model_registry()
    default_meta = registry.get("default_best_retention", (None, {}))[1]
    fb_summary = get_feedback_summary(FEEDBACK_DB_PATH)
    return _serve_spa_or_template(
        request,
        "index.html",
        {"default_meta": default_meta, "model_count": len(registry), "feedback_count": fb_summary["total_feedback"]},
    )


@app.get("/check", response_class=HTMLResponse)
def check_page(request: Request) -> HTMLResponse:
    registry = get_model_registry()
    models_list = [meta for _, (_, meta) in registry.items()]
    return _serve_spa_or_template(request, "check.html", {"models": models_list})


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
    retention_rows = _read_csv_records("model_retention_ranking.csv", limit=10)
    drift_summary = _read_json_file(TABLES_DIR / "drift_report.json")
    return _serve_spa_or_template(
        request,
        "about.html",
        {
            "models": models_list,
            "retention_rows": retention_rows,
            "drift": drift_summary,
            "feedback": fb_summary,
        },
    )


@app.get("/shift", response_class=HTMLResponse)
@app.get("/security", response_class=HTMLResponse)
@app.get("/research", response_class=HTMLResponse)
@app.get("/privacy", response_class=HTMLResponse)
@app.get("/terms", response_class=HTMLResponse)
def spa_subroutes(request: Request) -> HTMLResponse:
    return home_page(request)
