"""Clearly separated stretch-goal benchmark: Word2Vec (SPPMI-SVD), FastText subword embeddings, and DistilBERT.

Classical TF-IDF + Metadata pipelines in src/evaluate.py remain the primary benchmark.
- Dense Word2Vec-style (SPPMI-SVD Skip-Gram) and FastText-style (char_wb subword + word SVD)
  embeddings run natively in NumPy/SciPy/scikit-learn without requiring gensim C++ builds.
- DistilBERT fine-tuning is provided via PyTorch + HuggingFace Transformers (runnable on Linux,
  Docker via Dockerfile.dl, or Windows environments where PyTorch DLLs are permitted).
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BOOTSTRAP_RESAMPLES,
    CV_REPEATS,
    CV_SPLITS,
    PROCESSED_DATA_DIR,
    SEED,
    TABLES_DIR,
    set_global_seeds,
)
from src.evaluate import (  # noqa: E402
    all_spam_baseline_f1,
    bootstrap_f1_ci,
    compute_classification_metrics,
    compute_robustness_metrics,
)


class DenseSkipGramVectorizer(BaseEstimator, TransformerMixin):
    """Pure-NumPy/SciPy Word2Vec (SPPMI-SVD Skip-Gram) document embedding transformer."""

    def __init__(
        self,
        embedding_dim: int = 128,
        window_size: int = 5,
        max_vocab: int = 20000,
        min_count: int = 2,
        shift_k: float = 5.0,
        max_doc_tokens: int = 300,
        use_idf: bool = True,
        seed: int = SEED,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.max_vocab = max_vocab
        self.min_count = min_count
        self.shift_k = shift_k
        self.max_doc_tokens = max_doc_tokens
        self.use_idf = use_idf
        self.seed = seed

    def fit(self, X: Sequence[str], y: Any = None) -> "DenseSkipGramVectorizer":
        docs = [str(text).split()[: self.max_doc_tokens] for text in X]
        counts: Counter[str] = Counter()
        doc_freq: Counter[str] = Counter()
        for toks in docs:
            counts.update(toks)
            doc_freq.update(set(toks))

        vocab_items = [
            (tok, cnt)
            for tok, cnt in counts.items()
            if cnt >= self.min_count
        ]
        # Deterministic sort by descending frequency, then alphabetically
        vocab_items.sort(key=lambda kv: (-kv[1], kv[0]))
        vocab_items = vocab_items[: self.max_vocab]

        self.vocab_: dict[str, int] = {tok: idx for idx, (tok, _) in enumerate(vocab_items)}
        vocab_size = len(self.vocab_)
        n_docs = max(len(docs), 1)

        if vocab_size < 2:
            self.word_vectors_ = np.zeros((max(vocab_size, 1), self.embedding_dim), dtype=np.float32)
            self.idf_ = np.ones(max(vocab_size, 1), dtype=np.float32)
            return self

        self.idf_ = np.ones(vocab_size, dtype=np.float32)
        if self.use_idf:
            for tok, idx in self.vocab_.items():
                self.idf_[idx] = float(np.log((n_docs + 1.0) / (doc_freq[tok] + 1.0)) + 1.0)

        # Build skip-gram co-occurrence index pairs in vectorized slices per offset
        rows_list: list[np.ndarray] = []
        cols_list: list[np.ndarray] = []
        vocab_get = self.vocab_.get
        for toks in docs:
            ids = np.array([vocab_get(t, -1) for t in toks], dtype=np.int32)
            ids = ids[ids >= 0]
            if len(ids) < 2:
                continue
            max_off = min(self.window_size, len(ids) - 1)
            for off in range(1, max_off + 1):
                rows_list.append(ids[:-off])
                cols_list.append(ids[off:])

        if not rows_list:
            self.word_vectors_ = np.zeros((vocab_size, self.embedding_dim), dtype=np.float32)
            return self

        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        data = np.ones(len(rows), dtype=np.float32)
        cooc = csr_matrix((data, (rows, cols)), shape=(vocab_size, vocab_size), dtype=np.float32)
        cooc = (cooc + cooc.T).tocoo()

        total_mass = float(cooc.data.sum())
        row_sums = np.asarray(cooc.sum(axis=1), dtype=np.float64).ravel()
        denom = np.maximum(row_sums[cooc.row] * row_sums[cooc.col], 1e-12)
        pmi = np.log(np.maximum((cooc.data.astype(np.float64) * total_mass) / denom, 1e-12)) - np.log(self.shift_k)
        mask = pmi > 0.0
        sppmi = coo_matrix(
            (pmi[mask].astype(np.float32), (cooc.row[mask], cooc.col[mask])),
            shape=(vocab_size, vocab_size),
        ).tocsr()

        n_comp = min(self.embedding_dim, max(vocab_size - 1, 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        vecs = svd.fit_transform(sppmi).astype(np.float32)
        if n_comp < self.embedding_dim:
            pad = np.zeros((vocab_size, self.embedding_dim - n_comp), dtype=np.float32)
            vecs = np.hstack([vecs, pad])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        self.word_vectors_ = np.divide(vecs, np.maximum(norms, 1e-8), dtype=np.float32)
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:
        vocab_size = len(self.vocab_)
        n_docs = len(X)
        if vocab_size < 2 or n_docs == 0:
            return np.zeros((n_docs, self.embedding_dim), dtype=np.float32)

        vocab_get = self.vocab_.get
        indptr = [0]
        indices: list[int] = []
        values: list[float] = []
        for text in X:
            counts: Counter[int] = Counter()
            for tok in str(text).split():
                idx = vocab_get(tok, -1)
                if idx >= 0:
                    counts[idx] += 1
            for idx, cnt in counts.items():
                indices.append(idx)
                values.append(float(cnt) * float(self.idf_[idx]))
            indptr.append(len(indices))

        doc_term = csr_matrix(
            (np.asarray(values, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
            shape=(n_docs, vocab_size),
        )
        doc_vecs = doc_term @ self.word_vectors_
        norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        return np.divide(doc_vecs, np.maximum(norms, 1e-8), dtype=np.float32)


class FastTextSubwordVectorizer(BaseEstimator, TransformerMixin):
    """FastText-style OOV-capable subword + word embeddings via char_wb centroid projection."""

    def __init__(
        self,
        embedding_dim: int = 128,
        max_vocab: int = 20000,
        char_max_features: int = 16000,
        min_n: int = 3,
        max_n: int = 5,
        seed: int = SEED,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.max_vocab = max_vocab
        self.char_max_features = char_max_features
        self.min_n = min_n
        self.max_n = max_n
        self.seed = seed

    def fit_from_skipgram(self, w2v: DenseSkipGramVectorizer, X: Sequence[str] | None = None) -> "FastTextSubwordVectorizer":
        """Build subword embedding table anchored to an already-fitted DenseSkipGramVectorizer."""
        vocab_words = [tok for tok, _ in sorted(w2v.vocab_.items(), key=lambda kv: kv[1])]
        self.embedding_dim_ = w2v.word_vectors_.shape[1]
        self.train_vocab_ = dict(w2v.vocab_)
        self.train_word_vectors_ = w2v.word_vectors_
        self.idf_ = w2v.idf_
        self.default_idf_ = float(np.median(w2v.idf_)) if len(w2v.idf_) > 0 else 1.0

        self.char_vec_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(self.min_n, self.max_n),
            max_features=self.char_max_features,
            sublinear_tf=True,
        )
        C_vocab = self.char_vec_.fit_transform(vocab_words)
        # Subword embeddings as normalized centroids of training word vectors containing each n-gram
        subword_vecs = (C_vocab.T @ w2v.word_vectors_).astype(np.float32)
        norms = np.linalg.norm(subword_vecs, axis=1, keepdims=True)
        self.subword_vectors_ = np.divide(subword_vecs, np.maximum(norms, 1e-8), dtype=np.float32)
        return self

    def fit(self, X: Sequence[str], y: Any = None) -> "FastTextSubwordVectorizer":
        w2v = DenseSkipGramVectorizer(
            embedding_dim=self.embedding_dim,
            max_vocab=self.max_vocab,
            seed=self.seed,
        ).fit(X)
        return self.fit_from_skipgram(w2v, X)

    def transform(self, X: Sequence[str]) -> np.ndarray:
        n_docs = len(X)
        if n_docs == 0 or not hasattr(self, "train_vocab_") or len(self.train_vocab_) < 2:
            return np.zeros((n_docs, self.embedding_dim), dtype=np.float32)

        # Collect all unique tokens in target/eval batch so subword lookup runs once per unique token
        tokenized = [str(t).split() for t in X]
        unique_tokens: dict[str, int] = {}
        for toks in tokenized:
            for tok in toks:
                if tok not in unique_tokens:
                    unique_tokens[tok] = len(unique_tokens)

        n_unique = len(unique_tokens)
        if n_unique == 0:
            return np.zeros((n_docs, self.embedding_dim_), dtype=np.float32)

        ordered_tokens = [tok for tok, _ in sorted(unique_tokens.items(), key=lambda kv: kv[1])]
        C_unique = self.char_vec_.transform(ordered_tokens)
        oov_vecs = (C_unique @ self.subword_vectors_).astype(np.float32)
        oov_norms = np.linalg.norm(oov_vecs, axis=1, keepdims=True)
        oov_vecs = np.divide(oov_vecs, np.maximum(oov_norms, 1e-8), dtype=np.float32)

        # Combine known training word vector + subword compositional vector (FastText sum rule)
        token_vecs = oov_vecs
        token_weights = np.full(n_unique, self.default_idf_, dtype=np.float32)
        train_vocab = self.train_vocab_
        for tok, u_idx in unique_tokens.items():
            t_idx = train_vocab.get(tok, -1)
            if t_idx >= 0:
                combined = self.train_word_vectors_[t_idx] + oov_vecs[u_idx]
                norm = float(np.linalg.norm(combined))
                if norm > 1e-8:
                    token_vecs[u_idx] = combined / norm
                token_weights[u_idx] = float(self.idf_[t_idx])

        indptr = [0]
        indices: list[int] = []
        values: list[float] = []
        for toks in tokenized:
            counts: Counter[int] = Counter(unique_tokens[t] for t in toks)
            for u_idx, cnt in counts.items():
                indices.append(u_idx)
                values.append(float(cnt) * float(token_weights[u_idx]))
            indptr.append(len(indices))

        doc_tok = csr_matrix(
            (np.asarray(values, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
            shape=(n_docs, n_unique),
        )
        doc_vecs = doc_tok @ token_vecs
        norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        return np.divide(doc_vecs, np.maximum(norms, 1e-8), dtype=np.float32)


def _fit_dense_classifier(clf_name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int) -> tuple[Any, np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    if clf_name == "LR":
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    elif clf_name == "MLP":
        clf = MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            alpha=1e-3,
            batch_size=min(128, max(len(X_tr_s), 1)),
            max_iter=25,
            early_stopping=True,
            n_iter_no_change=4,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported dense head: {clf_name!r}")
    clf.fit(X_tr_s, y_tr)
    y_pred = clf.predict(X_te_s)
    probs = clf.predict_proba(X_te_s)[:, 1]
    return clf, y_pred, probs


def run_dense_embeddings_within_cv(
    datasets: dict[str, pd.DataFrame],
    n_splits: int = CV_SPLITS,
    n_repeats: int = CV_REPEATS,
    seed: int = SEED,
    checkpoint_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run RepeatedStratifiedKFold CV for Word2Vec (SPPMI-SVD) and FastText-subword dense variants."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    variants = [
        ("Word2Vec_SPPMI", "LR"),
        ("Word2Vec_SPPMI", "MLP"),
        ("FastText_Subword", "LR"),
        ("FastText_Subword", "MLP"),
    ]

    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, int]] = set()
    if checkpoint_path and checkpoint_path.exists():
        prev = pd.read_csv(checkpoint_path)
        rows = prev.to_dict("records")
        counts_per_fold = prev.groupby(["dataset", "fold_id"]).size()
        done_keys = {k for k, cnt in counts_per_fold.items() if cnt >= len(variants)}

    for ds_name, df in datasets.items():
        y = df["label"].to_numpy(dtype=int)
        texts = df["clean_text"].fillna("").astype(str).to_numpy()
        t0_ds = time.perf_counter()
        print(f"[Stretch CV] Dataset={ds_name} | Splits={n_splits}x{n_repeats}", flush=True)

        for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(texts, y)):
            if (ds_name, fold_idx) in done_keys:
                continue
            t0_fold = time.perf_counter()
            texts_tr, texts_te = texts[tr_idx], texts[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]

            w2v = DenseSkipGramVectorizer(embedding_dim=128, seed=seed).fit(texts_tr)
            ft = FastTextSubwordVectorizer(embedding_dim=128, seed=seed).fit_from_skipgram(w2v)
            emb_cache = {
                "Word2Vec_SPPMI": (w2v.transform(texts_tr), w2v.transform(texts_te)),
                "FastText_Subword": (ft.transform(texts_tr), ft.transform(texts_te)),
            }

            fold_rows: list[dict[str, Any]] = []
            for emb_name, head_name in variants:
                X_tr_emb, X_te_emb = emb_cache[emb_name]
                _, y_pred, _ = _fit_dense_classifier(head_name, X_tr_emb, y_tr, X_te_emb, seed=seed)
                m = compute_classification_metrics(y_te, y_pred)
                fold_rows.append(
                    {
                        "dataset": ds_name,
                        "fold_id": fold_idx,
                        "embedding": emb_name,
                        "head": head_name,
                        "model": f"{emb_name}_{head_name}",
                        **m,
                    }
                )
            rows.extend(fold_rows)
            if checkpoint_path:
                pd.DataFrame(rows).to_csv(checkpoint_path, index=False)
            if fold_idx == 0 or (fold_idx + 1) % 5 == 0:
                print(
                    f"   [{ds_name}] fold {fold_idx + 1}/{n_splits * n_repeats} done in {time.perf_counter() - t0_fold:.1f}s",
                    flush=True,
                )
        print(f"[Stretch CV] Dataset={ds_name} finished in {time.perf_counter() - t0_ds:.1f}s", flush=True)

    fold_df = pd.DataFrame(rows)
    summary_df = (
        fold_df.groupby(["dataset", "embedding", "head", "model"], sort=False)
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            precision_mean=("precision", "mean"),
            precision_std=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            fpr_mean=("fpr", "mean"),
            mcc_mean=("mcc", "mean"),
            all_spam_folds=("near_all_spam", "sum"),
            all_spam_f1_baseline=("all_spam_f1_baseline", "mean"),
        )
        .reset_index()
    )
    return fold_df, summary_df


def run_dense_embeddings_cross_corpus(
    sources: dict[str, pd.DataFrame],
    targets: dict[str, pd.DataFrame],
    within_summary_df: pd.DataFrame,
    transfer_pairs: Sequence[tuple[str, str]] = (("A", "B"), ("B", "A"), ("A", "C"), ("B", "C")),
    seed: int = SEED,
) -> pd.DataFrame:
    """Train Word2Vec (SPPMI-SVD) & FastText subword embeddings on full sources and evaluate cross-corpus."""
    within_lookup = {
        (row["dataset"], row["model"]): float(row["f1_mean"])
        for _, row in within_summary_df.iterrows()
    }
    variants = [
        ("Word2Vec_SPPMI", "LR"),
        ("Word2Vec_SPPMI", "MLP"),
        ("FastText_Subword", "LR"),
        ("FastText_Subword", "MLP"),
    ]

    source_cache: dict[str, dict[str, tuple[BaseEstimator, np.ndarray, np.ndarray]]] = {}
    for src_name, src_df in sources.items():
        texts_src = src_df["clean_text"].fillna("").astype(str).to_numpy()
        y_src = src_df["label"].to_numpy(dtype=int)
        w2v = DenseSkipGramVectorizer(embedding_dim=128, seed=seed).fit(texts_src)
        ft = FastTextSubwordVectorizer(embedding_dim=128, seed=seed).fit_from_skipgram(w2v)
        source_cache[src_name] = {
            "Word2Vec_SPPMI": (w2v, w2v.transform(texts_src), y_src),
            "FastText_Subword": (ft, ft.transform(texts_src), y_src),
        }

    rows: list[dict[str, Any]] = []
    for src_name, tgt_name in transfer_pairs:
        tgt_df = targets[tgt_name]
        texts_tgt = tgt_df["clean_text"].fillna("").astype(str).to_numpy()
        y_tgt = tgt_df["label"].to_numpy(dtype=int)

        tgt_emb_cache = {
            emb_name: vec.transform(texts_tgt)
            for emb_name, (vec, _, _) in source_cache[src_name].items()
        }

        for emb_name, head_name in variants:
            model_tag = f"{emb_name}_{head_name}"
            _, X_tr, y_tr = source_cache[src_name][emb_name]
            X_te = tgt_emb_cache[emb_name]
            _, y_pred, _ = _fit_dense_classifier(head_name, X_tr, y_tr, X_te, seed=seed)
            m = compute_classification_metrics(y_tgt, y_pred)
            ci_low, ci_high = bootstrap_f1_ci(y_tgt, y_pred, n_resamples=BOOTSTRAP_RESAMPLES, seed=seed)
            f1_w = within_lookup.get((src_name, model_tag), np.nan)
            rob = compute_robustness_metrics(f1_w, m["f1"]) if not np.isnan(f1_w) else {"abs_degradation": np.nan, "rrs_pct": np.nan}
            rows.append(
                {
                    "source": src_name,
                    "target": tgt_name,
                    "transfer": f"{src_name}->{tgt_name}",
                    "embedding": emb_name,
                    "head": head_name,
                    "model": model_tag,
                    "within_f1": f1_w,
                    "cross_f1": m["f1"],
                    "ci_95_low": ci_low,
                    "ci_95_high": ci_high,
                    "abs_degradation": rob["abs_degradation"],
                    "rrs_pct": rob["rrs_pct"],
                    **m,
                }
            )
    return pd.DataFrame(rows)


def _require_torch_transformers() -> tuple[Any, Any]:
    """Import torch + transformers cleanly, surfacing Windows App Control / installation blocks."""
    try:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415
    except OSError as exc:
        raise RuntimeError(
            "PyTorch native library failed to load on this host (likely Windows Application Control / WinError 4551). "
            "Run DistilBERT inside the Linux Docker container via Dockerfile.dl or on an unrestricted Python host."
        ) from exc
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch / HuggingFace Transformers are not installed. Install optional dependencies with "
            "`pip install -r requirements-dl.txt` or run inside Dockerfile.dl."
        ) from exc
    return torch, (AutoTokenizer, AutoModelForSequenceClassification)


def run_distilbert_stretch(
    sources: dict[str, pd.DataFrame],
    targets: dict[str, pd.DataFrame],
    transfer_pairs: Sequence[tuple[str, str]] = (("A", "B"), ("B", "A"), ("A", "C"), ("B", "C")),
    model_name_hf: str = "distilbert-base-uncased",
    max_length: int = 128,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 2e-5,
    train_subset: int | None = None,
    seed: int = SEED,
) -> pd.DataFrame:
    """Fine-tune DistilBERT on each source corpus (within-corpus val + cross-corpus transfers)."""
    import gc  # noqa: PLC0415

    torch, (AutoTokenizer, AutoModelForSequenceClassification) = _require_torch_transformers()
    from torch.utils.data import DataLoader, Dataset  # noqa: PLC0415

    set_global_seeds(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DistilBERT] Device={device} | max_length={max_length} | epochs={epochs} | train_subset={train_subset}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name_hf)

    class _EmailDataset(Dataset):
        def __init__(self, texts: list[str], labels: np.ndarray) -> None:
            self.texts = texts
            self.labels = labels

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> tuple[str, int]:
            return self.texts[idx], int(self.labels[idx])

    def _collate(batch: list[tuple[str, int]]) -> dict[str, Any]:
        texts_b, labels_b = zip(*batch)
        enc = tokenizer(list(texts_b), truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        enc["labels"] = torch.tensor(labels_b, dtype=torch.long)
        return enc

    @torch.no_grad()
    def _predict_loader(model: Any, loader: DataLoader, tag: str = "") -> np.ndarray:
        model.eval()
        preds: list[np.ndarray] = []
        n_batches = len(loader)
        for idx, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            logits = model(**batch).logits
            preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
            if tag and (idx + 1) % 50 == 0:
                print(f"   [{tag}] eval batch {idx + 1}/{n_batches}", flush=True)
        return np.concatenate(preds)

    rows: list[dict[str, Any]] = []
    pair_map: dict[str, list[str]] = {}
    for s_name, t_name in transfer_pairs:
        pair_map.setdefault(s_name, []).append(t_name)

    for src_name, src_df in sources.items():
        t0_src = time.perf_counter()
        work_df = src_df
        if train_subset is not None and train_subset < len(src_df):
            work_df, _ = train_test_split(src_df, train_size=train_subset, stratify=src_df["label"], random_state=seed)
        tr_df, val_df = train_test_split(work_df, test_size=0.1, stratify=work_df["label"], random_state=seed)

        tr_texts = tr_df["raw_text"].fillna("").astype(str).tolist() if "raw_text" in tr_df else tr_df["clean_text"].fillna("").astype(str).tolist()
        val_texts = val_df["raw_text"].fillna("").astype(str).tolist() if "raw_text" in val_df else val_df["clean_text"].fillna("").astype(str).tolist()
        tr_loader = DataLoader(_EmailDataset(tr_texts, tr_df["label"].to_numpy(dtype=int)), batch_size=batch_size, shuffle=True, collate_fn=_collate)
        val_loader = DataLoader(_EmailDataset(val_texts, val_df["label"].to_numpy(dtype=int)), batch_size=batch_size * 4, shuffle=False, collate_fn=_collate)

        model = AutoModelForSequenceClassification.from_pretrained(model_name_hf, num_labels=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        n_steps = len(tr_loader)
        for ep in range(epochs):
            model.train()
            t0_ep = time.perf_counter()
            for step_i, batch in enumerate(tr_loader):
                opt.zero_grad()
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                loss = model(**batch_dev).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if (step_i + 1) % 25 == 0 or (step_i + 1) == n_steps:
                    print(
                        f"   [DistilBERT train {src_name}] ep {ep + 1}/{epochs} step {step_i + 1}/{n_steps} loss={loss.item():.4f}",
                        flush=True,
                    )
            print(f"   [DistilBERT train {src_name}] epoch {ep + 1} finished in {time.perf_counter() - t0_ep:.1f}s", flush=True)

        val_preds = _predict_loader(model, val_loader)
        val_metrics = compute_classification_metrics(val_df["label"].to_numpy(dtype=int), val_preds)
        within_f1 = val_metrics["f1"]
        print(f"   [DistilBERT val {src_name}] F1={within_f1:.4f} (in {time.perf_counter() - t0_src:.1f}s)", flush=True)
        rows.append(
            {
                "source": src_name,
                "target": src_name,
                "transfer": f"{src_name}->{src_name} (val)",
                "model": "DistilBERT",
                "train_n": int(len(tr_df)),
                "within_f1": within_f1,
                "cross_f1": within_f1,
                "ci_95_low": np.nan,
                "ci_95_high": np.nan,
                "abs_degradation": 0.0,
                "rrs_pct": 100.0,
                **val_metrics,
            }
        )

        for tgt_name in pair_map.get(src_name, []):
            t0_tgt = time.perf_counter()
            tgt_df = targets[tgt_name]
            tgt_texts = tgt_df["raw_text"].fillna("").astype(str).tolist() if "raw_text" in tgt_df else tgt_df["clean_text"].fillna("").astype(str).tolist()
            y_tgt = tgt_df["label"].to_numpy(dtype=int)
            tgt_loader = DataLoader(_EmailDataset(tgt_texts, y_tgt), batch_size=batch_size * 4, shuffle=False, collate_fn=_collate)
            preds = _predict_loader(model, tgt_loader, tag=f"{src_name}->{tgt_name}")
            m = compute_classification_metrics(y_tgt, preds)
            ci_low, ci_high = bootstrap_f1_ci(y_tgt, preds, n_resamples=BOOTSTRAP_RESAMPLES, seed=seed)
            rob = compute_robustness_metrics(within_f1, m["f1"])
            print(
                f"   [DistilBERT {src_name}->{tgt_name}] F1={m['f1']:.4f} RRS={rob['rrs_pct']:.2f}% MCC={m['mcc']:.4f} ({time.perf_counter() - t0_tgt:.1f}s)",
                flush=True,
            )
            rows.append(
                {
                    "source": src_name,
                    "target": tgt_name,
                    "transfer": f"{src_name}->{tgt_name}",
                    "model": "DistilBERT",
                    "train_n": int(len(tr_df)),
                    "within_f1": within_f1,
                    "cross_f1": m["f1"],
                    "ci_95_low": ci_low,
                    "ci_95_high": ci_high,
                    "abs_degradation": rob["abs_degradation"],
                    "rrs_pct": rob["rrs_pct"],
                    **m,
                }
            )

        del model
        gc.collect()

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run stretch-goal Word2Vec, FastText, and DistilBERT benchmarks.")
    parser.add_argument("--mode", default="embeddings", choices=["embeddings", "distilbert", "all"])
    parser.add_argument("--n-splits", type=int, default=CV_SPLITS)
    parser.add_argument("--n-repeats", type=int, default=CV_REPEATS)
    parser.add_argument("--bert-train-size", type=int, default=None)
    parser.add_argument("--bert-epochs", type=int, default=2)
    parser.add_argument("--bert-max-length", type=int, default=128)
    parser.add_argument("--bert-batch-size", type=int, default=16)
    args = parser.parse_args()

    set_global_seeds(SEED)
    a_src = pd.read_parquet(PROCESSED_DATA_DIR / "A_src_27k.parquet")
    b_src = pd.read_parquet(PROCESSED_DATA_DIR / "B_src_27k.parquet")
    a_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "A_tgt_9956.parquet")
    b_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "B_tgt_9956.parquet")
    c_tgt = pd.read_parquet(PROCESSED_DATA_DIR / "C_tgt_9956.parquet")

    sources = {"A": a_src, "B": b_src}
    targets = {"A": a_tgt, "B": b_tgt, "C": c_tgt}

    if args.mode in ("embeddings", "all"):
        a_30k = pd.read_parquet(PROCESSED_DATA_DIR / "A_30k.parquet")
        b_30k = pd.read_parquet(PROCESSED_DATA_DIR / "B_30k.parquet")
        fold_df, within_df = run_dense_embeddings_within_cv(
            {"A": a_30k, "B": b_30k},
            n_splits=args.n_splits,
            n_repeats=args.n_repeats,
            checkpoint_path=TABLES_DIR / "_ckpt_stretch_emb_folds.csv",
        )
        fold_df.to_csv(TABLES_DIR / "stretch_embeddings_within_folds.csv", index=False)
        within_df.to_csv(TABLES_DIR / "stretch_embeddings_within.csv", index=False)

        cross_df = run_dense_embeddings_cross_corpus(
            sources=sources,
            targets=targets,
            within_summary_df=within_df,
        )
        cross_df.to_csv(TABLES_DIR / "stretch_embeddings_cross.csv", index=False)

        ranking = (
            cross_df.groupby(["source", "embedding", "head", "model"], as_index=False)
            .agg(
                mean_within_f1=("within_f1", "mean"),
                mean_rrs=("rrs_pct", "mean"),
                mean_cross_f1=("cross_f1", "mean"),
                mean_mcc=("mcc", "mean"),
                all_spam_runs=("near_all_spam", "sum"),
            )
            .sort_values("mean_rrs", ascending=False)
        )
        ranking.to_csv(TABLES_DIR / "stretch_embeddings_retention.csv", index=False)
        print("[Stretch] Saved dense Word2Vec & FastText results to results/tables/stretch_embeddings_*.csv", flush=True)

    if args.mode in ("distilbert", "all"):
        bert_df = run_distilbert_stretch(
            sources=sources,
            targets=targets,
            max_length=args.bert_max_length,
            epochs=args.bert_epochs,
            batch_size=args.bert_batch_size,
            train_subset=args.bert_train_size,
        )
        bert_df.to_csv(TABLES_DIR / "stretch_distilbert_results.csv", index=False)
        print("[Stretch] Saved DistilBERT results to results/tables/stretch_distilbert_results.csv", flush=True)


if __name__ == "__main__":
    main()
