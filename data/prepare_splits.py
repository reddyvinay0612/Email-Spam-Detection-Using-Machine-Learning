"""Prepare stratified samples, source/target splits, duplicate audit, and preprocessed caches."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLE_SIZE,
    SEED,
    SOURCE_SIZE,
    TABLES_DIR,
    TARGET_SIZE,
    set_global_seeds,
)
from src.preprocess import inspect_missing_values, preprocess_dataframe  # noqa: E402


def _stratified_sample(df: pd.DataFrame, n: int, label_col: str = "label", seed: int = SEED) -> pd.DataFrame:
    if len(df) <= n:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sampled, _ = train_test_split(
        df,
        train_size=n,
        stratify=df[label_col],
        random_state=seed,
    )
    return sampled.reset_index(drop=True)


def _dup_stats(df_a: pd.DataFrame, df_b: pd.DataFrame, name_a: str, name_b: str) -> dict[str, int]:
    raw_a = set(df_a["raw_text"])
    raw_b = set(df_b["raw_text"])
    clean_a = set(df_a["clean_text"])
    clean_b = set(df_b["clean_text"])
    return {
        "pair": f"{name_a} vs {name_b}",
        "shared_unique_raw": len(raw_a & raw_b),
        "shared_unique_clean": len(clean_a & clean_b),
        "target_rows_in_source_raw": int(df_b["raw_text"].isin(raw_a).sum()),
        "target_rows_in_source_clean": int(df_b["clean_text"].isin(clean_a).sum()),
    }


def load_raw_corpora() -> dict[str, pd.DataFrame]:
    """Load raw CSV files for Datasets A, B, C and optional sub-corpora."""
    a_df = pd.read_csv(RAW_DATA_DIR / "A" / "combined_data.csv")[["text", "label"]].copy()
    b_df = (
        pd.read_csv(RAW_DATA_DIR / "B" / "phishing_email.csv")
        .rename(columns={"text_combined": "text"})[["text", "label"]]
        .copy()
    )
    c_df = pd.read_csv(RAW_DATA_DIR / "C" / "phishing_legit_dataset_KD_10000.csv")[["text", "label"]].copy()

    corpora: dict[str, pd.DataFrame] = {"A": a_df, "B": b_df, "C": c_df}

    # Optional individual sub-corpora from Dataset B folder for N x N matrix
    for opt_key, filename in [
        ("Ling", "Ling.csv"),
        ("SpamAssassin", "SpamAssasin.csv"),
        ("CEAS08", "CEAS_08.csv"),
    ]:
        path = RAW_DATA_DIR / "B" / filename
        if path.exists():
            sub = pd.read_csv(path)
            subj = sub["subject"].fillna("").astype(str) if "subject" in sub.columns else ""
            body = sub["body"].fillna("").astype(str) if "body" in sub.columns else ""
            text_series = (subj + " " + body).str.strip()
            corpora[opt_key] = pd.DataFrame({"text": text_series, "label": sub["label"].astype(int)})

    return corpora


def main() -> None:
    set_global_seeds(SEED)
    corpora = load_raw_corpora()

    missing_audit: dict[str, dict[str, int]] = {}
    for name, df in corpora.items():
        missing_audit[name] = inspect_missing_values(df, text_col="text", label_col="label")
        print(f"[audit] {name}: {missing_audit[name]}")

    # Stratified 30,000 samples for A and B
    a_30k_raw = _stratified_sample(corpora["A"], SAMPLE_SIZE, seed=SEED)
    b_30k_raw = _stratified_sample(corpora["B"], SAMPLE_SIZE, seed=SEED)

    # Dataset C: preserve exact count before & after raw duplicate removal (44 rows -> 9,956)
    c_full_raw = corpora["C"].copy()
    c_raw_dup_count = int(c_full_raw["text"].fillna("").astype(str).duplicated().sum())
    c_dedup_raw = c_full_raw.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"[C] Raw rows={len(c_full_raw)}, exact raw duplicates removed={c_raw_dup_count}, final={len(c_dedup_raw)}")

    # Preprocess primary datasets (metadata extracted BEFORE normalization)
    print("[preprocess] Preprocessing Dataset A (30k)...")
    a_30k = preprocess_dataframe(a_30k_raw)
    print("[preprocess] Preprocessing Dataset B (30k)...")
    b_30k = preprocess_dataframe(b_30k_raw)
    print("[preprocess] Preprocessing Dataset C (9,956)...")
    c_9956 = preprocess_dataframe(c_dedup_raw)

    # Source (27,000) and Target (9,956) stratified subsets from 30,000 samples
    target_n = len(c_9956)  # 9,956
    a_src_27k = _stratified_sample(a_30k, SOURCE_SIZE, seed=SEED)
    b_src_27k = _stratified_sample(b_30k, SOURCE_SIZE, seed=SEED)
    a_tgt_9956 = _stratified_sample(a_30k, target_n, seed=SEED)
    b_tgt_9956 = _stratified_sample(b_30k, target_n, seed=SEED)

    # Save processed datasets (parquet for fast loading)
    a_30k.to_parquet(PROCESSED_DATA_DIR / "A_30k.parquet", index=False)
    b_30k.to_parquet(PROCESSED_DATA_DIR / "B_30k.parquet", index=False)
    a_src_27k.to_parquet(PROCESSED_DATA_DIR / "A_src_27k.parquet", index=False)
    b_src_27k.to_parquet(PROCESSED_DATA_DIR / "B_src_27k.parquet", index=False)
    a_tgt_9956.to_parquet(PROCESSED_DATA_DIR / "A_tgt_9956.parquet", index=False)
    b_tgt_9956.to_parquet(PROCESSED_DATA_DIR / "B_tgt_9956.parquet", index=False)
    c_9956.to_parquet(PROCESSED_DATA_DIR / "C_tgt_9956.parquet", index=False)

    # Optional sub-corpora for extended N x N matrix
    for opt_name in ("Ling", "SpamAssassin", "CEAS08"):
        if opt_name in corpora:
            opt_raw = _stratified_sample(corpora[opt_name], min(len(corpora[opt_name]), TARGET_SIZE), seed=SEED)
            opt_proc = preprocess_dataframe(opt_raw)
            opt_proc.to_parquet(PROCESSED_DATA_DIR / f"{opt_name}.parquet", index=False)
            print(f"[optional] Saved {opt_name}.parquet ({len(opt_proc)} rows)")

    # Duplicate report within & across datasets
    within_rows = []
    for label, df in [
        ("A_full_raw", corpora["A"].rename(columns={"text": "raw_text"})),
        ("B_full_raw", corpora["B"].rename(columns={"text": "raw_text"})),
        ("C_full_raw", corpora["C"].rename(columns={"text": "raw_text"})),
        ("A_30k", a_30k),
        ("B_30k", b_30k),
        ("A_src_27k", a_src_27k),
        ("B_src_27k", b_src_27k),
        ("A_tgt_9956", a_tgt_9956),
        ("B_tgt_9956", b_tgt_9956),
        ("C_tgt_9956", c_9956),
    ]:
        raw_dups = int(df["raw_text"].fillna("").astype(str).duplicated().sum())
        clean_dups = int(df["clean_text"].duplicated().sum()) if "clean_text" in df.columns else -1
        n_rows = len(df)
        spam_cnt = int((df["label"] == 1).sum())
        ham_cnt = int((df["label"] == 0).sum())
        within_rows.append(
            {
                "subset": label,
                "n_rows": n_rows,
                "ham_count": ham_cnt,
                "spam_count": spam_cnt,
                "spam_rate": round(spam_cnt / n_rows, 4),
                "exact_raw_duplicates": raw_dups,
                "exact_raw_dup_pct": round(100.0 * raw_dups / n_rows, 4),
                "exact_clean_duplicates": clean_dups,
                "exact_clean_dup_pct": round(100.0 * clean_dups / n_rows, 4) if clean_dups >= 0 else None,
                "escapenumb_docs": int((df["artifact_escapenumb"] > 0).sum()) if "artifact_escapenumb" in df.columns else -1,
                "escapelong_docs": int((df["artifact_escapelong"] > 0).sum()) if "artifact_escapelong" in df.columns else -1,
            }
        )

    within_df = pd.DataFrame(within_rows)
    within_df.to_csv(TABLES_DIR / "dataset_summary_and_duplicates.csv", index=False)

    cross_rows = [
        _dup_stats(a_src_27k, b_tgt_9956, "A_src_27k", "B_tgt_9956"),
        _dup_stats(b_src_27k, a_tgt_9956, "B_src_27k", "A_tgt_9956"),
        _dup_stats(a_src_27k, c_9956, "A_src_27k", "C_tgt_9956"),
        _dup_stats(b_src_27k, c_9956, "B_src_27k", "C_tgt_9956"),
        _dup_stats(a_30k, b_30k, "A_30k", "B_30k"),
    ]
    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(TABLES_DIR / "cross_corpus_duplicates.csv", index=False)

    (TABLES_DIR / "missing_values_audit.json").write_text(json.dumps(missing_audit, indent=2), encoding="utf-8")

    print("\n=== Dataset & Duplicate Summary ===")
    print(within_df.to_string(index=False))
    print("\n=== Cross-Corpus Duplicate Overlap ===")
    print(cross_df.to_string(index=False))


if __name__ == "__main__":
    main()
