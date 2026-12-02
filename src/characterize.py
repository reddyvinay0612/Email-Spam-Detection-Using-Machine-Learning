"""Corpus characterization, vocabulary overlap/coverage, and covariate-shift AUC."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    PRIMARY_METADATA_COLS,
    PROCESSED_DATA_DIR,
    SEED,
    TABLES_DIR,
    TFIDF_PARAMS,
)

DetectorFactory.seed = SEED


def _detect_lang_safe(text: str) -> str:
    snippet = (text or "").strip()[:500]
    if len(snippet) < 20:
        return "unknown"
    try:
        return str(detect(snippet))
    except LangDetectException:
        return "unknown"


def summarize_single_corpus(
    name: str,
    df: pd.DataFrame,
    lang_sample_size: int = 1000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute structural, lexical, language, and TF-IDF sparsity metrics for one corpus."""
    tokens_per_doc = df["clean_text"].fillna("").astype(str).str.split()
    lengths = tokens_per_doc.str.len().to_numpy(dtype=float)

    vocab_set: set[str] = set()
    total_tokens = 0
    for toks in tokens_per_doc:
        total_tokens += len(toks)
        vocab_set.update(toks)
    vocab_size = len(vocab_set)
    ttr = (vocab_size / total_tokens) if total_tokens > 0 else 0.0

    # TF-IDF sparsity using project vectorizer settings
    vec = TfidfVectorizer(**TFIDF_PARAMS)
    X_tfidf = vec.fit_transform(df["clean_text"].fillna("").astype(str))
    n_elems = X_tfidf.shape[0] * X_tfidf.shape[1]
    sparsity_pct = (1.0 - (X_tfidf.nnz / n_elems)) * 100.0 if n_elems > 0 else 100.0

    # Language distribution on deterministic sample
    sample_df = df.sample(n=min(lang_sample_size, len(df)), random_state=seed)
    langs = [_detect_lang_safe(t) for t in sample_df["raw_text"].tolist()]
    lang_counts = pd.Series(langs).value_counts(normalize=True)
    english_pct = float(lang_counts.get("en", 0.0) * 100.0)
    top_langs = "; ".join(f"{k}:{v*100:.1f}%" for k, v in lang_counts.head(4).items())

    raw_lower = df["raw_text"].fillna("").astype(str).str.lower()
    html_pct = float(raw_lower.str.contains("<html|<body|<div|<p|<a ", regex=True).mean() * 100.0)
    img_pct = float(raw_lower.str.contains("<img|content-type: image", regex=True).mean() * 100.0)
    att_pct = float(raw_lower.str.contains("content-disposition: attachment|filename=", regex=True).mean() * 100.0)

    spam_pct = float((df["label"] == 1).mean() * 100.0)
    return {
        "corpus": name,
        "n_emails": int(len(df)),
        "mean_length_tokens": float(np.mean(lengths)),
        "median_length_tokens": float(np.median(lengths)),
        "vocab_size": int(vocab_size),
        "total_tokens": int(total_tokens),
        "ttr": float(ttr),
        "spam_pct": spam_pct,
        "ham_pct": 100.0 - spam_pct,
        "tfidf_sparsity_pct": float(sparsity_pct),
        "english_pct": english_pct,
        "top_languages": top_langs,
        "html_tag_pct": html_pct,
        "image_ref_pct": img_pct,
        "attachment_ref_pct": att_pct,
    }


def compute_vocab_overlap_and_coverage(corpora: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute pairwise Jaccard overlap AND directional source-to-target token coverage."""
    vocab_sets: dict[str, set[str]] = {}
    token_lists: dict[str, list[list[str]]] = {}
    for name, df in corpora.items():
        docs = df["clean_text"].fillna("").astype(str).str.split().tolist()
        token_lists[name] = docs
        v: set[str] = set()
        for toks in docs:
            v.update(toks)
        vocab_sets[name] = v

    rows: list[dict[str, Any]] = []
    names = list(corpora.keys())
    for src in names:
        for tgt in names:
            if src == tgt:
                continue
            v_src = vocab_sets[src]
            v_tgt = vocab_sets[tgt]
            inter = len(v_src & v_tgt)
            union = len(v_src | v_tgt)
            jaccard_pct = (100.0 * inter / union) if union > 0 else 0.0
            type_coverage_pct = (100.0 * inter / len(v_tgt)) if len(v_tgt) > 0 else 0.0

            # Token-occurrence coverage: fraction of target tokens present in source vocab
            tgt_total_toks = 0
            tgt_covered_toks = 0
            for toks in token_lists[tgt]:
                tgt_total_toks += len(toks)
                tgt_covered_toks += sum(1 for tok in toks if tok in v_src)
            token_coverage_pct = (100.0 * tgt_covered_toks / tgt_total_toks) if tgt_total_toks > 0 else 0.0

            rows.append(
                {
                    "source": src,
                    "target": tgt,
                    "pair": f"{src}->{tgt}",
                    "shared_vocab": inter,
                    "jaccard_overlap_pct": float(jaccard_pct),
                    "target_type_coverage_pct": float(type_coverage_pct),
                    "target_token_coverage_pct": float(token_coverage_pct),
                }
            )
    return pd.DataFrame(rows)


def extract_top_tfidf_terms(corpora: dict[str, pd.DataFrame], top_k: int = 10) -> pd.DataFrame:
    """Extract top-K mean TF-IDF terms per dataset (with globally min-max normalized scores)."""
    rows: list[dict[str, Any]] = []
    for name, df in corpora.items():
        vec = TfidfVectorizer(**TFIDF_PARAMS)
        X = vec.fit_transform(df["clean_text"].fillna("").astype(str))
        mean_scores = np.asarray(X.mean(axis=0)).ravel()
        terms = np.asarray(vec.get_feature_names_out())
        top_idx = np.argsort(mean_scores)[::-1][:top_k]
        for rank, idx in enumerate(top_idx, start=1):
            rows.append(
                {
                    "corpus": name,
                    "rank": rank,
                    "term": str(terms[idx]),
                    "mean_tfidf": float(mean_scores[idx]),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        lo, hi = out["mean_tfidf"].min(), out["mean_tfidf"].max()
        out["normalized_tfidf"] = (out["mean_tfidf"] - lo) / (hi - lo) if hi > lo else 0.0
    return out


def compute_metadata_means_table(corpora: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute mean metadata frequencies and column-normalized intensities across corpora."""
    rows: list[dict[str, Any]] = []
    for name, df in corpora.items():
        row: dict[str, Any] = {"corpus": name}
        for col in PRIMARY_METADATA_COLS:
            row[col] = float(df[col].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    for col in PRIMARY_METADATA_COLS:
        max_val = out[col].max()
        out[f"{col}_norm"] = out[col] / max_val if max_val > 0 else 0.0
    return out


def compute_covariate_shift_auc(
    src_df: pd.DataFrame,
    tgt_df: pd.DataFrame,
    max_per_domain: int = 5000,
    seed: int = SEED,
) -> float:
    """Train a 5-fold domain classifier (source=0 vs target=1) and return out-of-fold ROC-AUC."""
    s = src_df.sample(n=min(max_per_domain, len(src_df)), random_state=seed)
    t = tgt_df.sample(n=min(max_per_domain, len(tgt_df)), random_state=seed)
    texts = pd.concat([s["clean_text"], t["clean_text"]], ignore_index=True).fillna("").astype(str)
    y_dom = np.concatenate([np.zeros(len(s), dtype=int), np.ones(len(t), dtype=int)])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_dom), dtype=float)
    for tr_idx, te_idx in skf.split(texts, y_dom):
        vec = TfidfVectorizer(**TFIDF_PARAMS)
        X_tr = vec.fit_transform(texts.iloc[tr_idx])
        X_te = vec.transform(texts.iloc[te_idx])
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        clf.fit(X_tr, y_dom[tr_idx])
        oof_probs[te_idx] = clf.predict_proba(X_te)[:, 1]
    return float(roc_auc_score(y_dom, oof_probs))


def main() -> None:
    a_30k = pd.read_parquet(PROCESSED_DATA_DIR / "A_30k.parquet")
    b_30k = pd.read_parquet(PROCESSED_DATA_DIR / "B_30k.parquet")
    c_9956 = pd.read_parquet(PROCESSED_DATA_DIR / "C_tgt_9956.parquet")
    a_src = pd.read_parquet(PROCESSED_DATA_DIR / "A_src_27k.parquet")
    b_src = pd.read_parquet(PROCESSED_DATA_DIR / "B_src_27k.parquet")
    a_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "A_tgt_9956.parquet")
    b_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "B_tgt_9956.parquet")

    corpora = {"A": a_30k, "B": b_30k, "C": c_9956}
    char_rows = [summarize_single_corpus(name, df) for name, df in corpora.items()]
    char_df = pd.DataFrame(char_rows)
    char_df.to_csv(TABLES_DIR / "corpus_characterization.csv", index=False)

    overlap_df = compute_vocab_overlap_and_coverage({"A_src": a_src, "B_src": b_src, "A_tgt": a_tgt, "B_tgt": b_tgt, "C": c_9956})
    overlap_df.to_csv(TABLES_DIR / "vocabulary_overlap_and_coverage.csv", index=False)

    top_terms_df = extract_top_tfidf_terms(corpora, top_k=10)
    top_terms_df.to_csv(TABLES_DIR / "top10_tfidf_terms.csv", index=False)

    meta_df = compute_metadata_means_table(corpora)
    meta_df.to_csv(TABLES_DIR / "metadata_frequencies.csv", index=False)

    # Covariate-shift AUC for each transfer direction
    sources = {"A": a_src, "B": b_src}
    targets = {"A": a_tgt, "B": b_tgt, "C": c_9956}
    shift_rows = []
    for s_name, t_name in [("A", "B"), ("B", "A"), ("A", "C"), ("B", "C")]:
        auc = compute_covariate_shift_auc(sources[s_name], targets[t_name])
        shift_rows.append({"transfer": f"{s_name}->{t_name}", "source": s_name, "target": t_name, "domain_auc": auc})
    shift_df = pd.DataFrame(shift_rows)

    cross_path = TABLES_DIR / "cross_corpus_results.csv"
    if cross_path.exists():
        cross_df = pd.read_csv(cross_path)
        text_cross = cross_df[cross_df["feature_config"].isin(["Text", "Text+Metadata_Scaled"])]
        rrs_by_transfer = text_cross.groupby("transfer", as_index=False)["rrs_pct"].mean()
        shift_df = shift_df.merge(rrs_by_transfer, on="transfer", how="left")
        if shift_df["rrs_pct"].notna().sum() >= 3:
            pr, pp = pearsonr(shift_df["domain_auc"], shift_df["rrs_pct"])
            sr, sp = spearmanr(shift_df["domain_auc"], shift_df["rrs_pct"])
            shift_df["pearson_r_vs_rrs"] = float(pr)
            shift_df["pearson_p"] = float(pp)
            shift_df["spearman_rho_vs_rrs"] = float(sr)
            shift_df["spearman_p"] = float(sp)

    shift_df.to_csv(TABLES_DIR / "covariate_shift_auc.csv", index=False)
    print("\n=== Corpus Characterization ===")
    print(char_df.to_string(index=False))
    print("\n=== Covariate Shift AUC ===")
    print(shift_df.to_string(index=False))


if __name__ == "__main__":
    main()
