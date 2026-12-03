# Robust Spam Email Detection: Cross-Corpus Evaluation, Dataset-Shift Analysis, and a Deployable Web App

End-to-end, reproducible ML engineering and dataset-shift research system built to test a core thesis:

> **High within-corpus cross-validation F1 (>98%) does NOT guarantee robustness on unseen email sources. Spam detectors must be evaluated cross-corpus, guarded against trivial prior collapse, defended against HTML obfuscation, and monitored for feature/concept drift.**

---

## 1. Repository Structure

```text
spam-shift-project/
├── data/
│   ├── README.md                  # Provenance, licenses, splits, duplicate & artifact audit
│   ├── download_data.py           # Reproducible KaggleHub + NLTK stopwords acquisition
│   └── prepare_splits.py          # Leakage-safe stratified splits (seed=42) & duplicate audit
├── src/
│   ├── config.py                  # Paths, fixed seeds, corpus registry, model hyperparameters
│   ├── preprocess.py              # Raw metadata extraction BEFORE normalization + Porter stemming
│   ├── features.py                # Text (TF-IDF/BoW), Metadata, Scaled Metadata & NonNegativeGuard
│   ├── models.py                  # NB, LR (SAGA), RF, LinearSVC, XGBoost, hyperparameter search
│   ├── evaluate.py                # 10x3 CV, cross-corpus NxN, dedup, ablation, calibration, export
│   ├── stats.py                   # Friedman omnibus + Nadeau–Bengio corrected t-tests + Holm
│   ├── characterize.py            # Corpus stats, Jaccard vs directional coverage, domain AUC vs RRS
│   ├── robustness.py              # Defensive BeautifulSoup hidden-text stripper + evasion benchmark
│   ├── drift.py                   # PSI / KS-test / domain-AUC drift monitor & promoted-only retrain
│   ├── stretch_dl.py              # Optional stretch: Word2Vec (SPPMI-SVD), FastText subword & DistilBERT
│   └── plots.py                   # Publication-quality matplotlib/seaborn figures
├── app/
│   ├── main.py                    # FastAPI app + SPA router + .eml parser + REST JSON APIs
│   ├── db.py                      # Minimal-storage SQLite feedback store (SHA-256 hash + tokens)
│   ├── explain.py                 # Local term-contribution explainability & warning flags
│   ├── templates/                 # Fallback Jinja2 templates (index, check, result, about, base)
│   └── static/
│       ├── style.css
│       └── dist/                  # Compiled Vite + React 19 bundle + favicon.svg
├── frontend/                      # Source React SPA (Vite, Lucide Icons)
│   ├── src/components/            # Overview, Scanner, Shift Lab, Security, Research, Legal pages
│   └── public/favicon.svg         # Geometric vector shield favicon
├── Caddyfile                      # Automatic HTTPS reverse proxy config for custom domain
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_within_corpus.ipynb
│   ├── 03_cross_corpus.ipynb
│   ├── 04_stats.ipynb
│   ├── 05_robustness.ipynb
│   └── 06_threshold_calibration.ipynb
├── results/
│   ├── environment.json           # Logged library versions & seed manifest
│   ├── tables/                    # All benchmark, stats, drift, characterization CSV/JSON tables
│   ├── figures/                   # 9 publication-ready PNG figures
│   ├── predictions/               # Saved compressed .npz (y_true, y_pred, score, pseudo_prob)
│   └── models/                    # Trained joblib pipelines + versioned metadata JSONs
├── tests/
│   ├── conftest.py
│   ├── test_preprocess.py
│   ├── test_leakage.py
│   ├── test_metrics_stats.py
│   ├── test_robustness.py
│   ├── test_reproducibility.py
│   ├── test_app_drift.py
│   └── test_stretch_dl.py
├── .dockerignore
├── Dockerfile
├── Dockerfile.dl                  # Optional Linux container for PyTorch + DistilBERT stretch runs
├── Makefile
├── requirements.txt
└── requirements-dl.txt            # Optional PyTorch / HuggingFace Transformers dependencies
```

---

## 2. Setup, Reproducibility & Quickstart

### Environment & Dependencies
All experiments use `SEED = 42`. Verified execution environment ([`results/environment.json`](results/environment.json)):
- Python `3.14.6` (Windows-11), `numpy==2.5.3`, `pandas==3.0.6`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `nltk==3.9.1`, `beautifulsoup4==4.15.0`, `fastapi==0.142.1`, `shap==0.54.1`, `pytest==9.1.1`.

> **Note**: Classical ML pipelines + XGBoost are the primary benchmark. The dense embedding stretch goal (`Word2Vec_SPPMI` + `FastText_Subword` in [`src/stretch_dl.py`](src/stretch_dl.py)) runs natively in pure NumPy/SciPy/scikit-learn (no C++ `gensim` build required), while `DistilBERT` uses optional [`requirements-dl.txt`](requirements-dl.txt) / [`Dockerfile.dl`](Dockerfile.dl).

```bash
# 1. Install dependencies
make setup

# 2. Download public Kaggle corpora + prepare leakage-safe splits
make data

# 3. Run full evaluation suite (10x3 CV, cross-corpus, dedup, calibration, optional BoW/NxN/ablation)
make evaluate

# 4. Run corpus shift characterization, defensive evasion suite, drift monitor, and figures
make characterize
make robustness
make drift
make plots

# 5. Run unit & leakage tests
make test

# Or run the full pipeline end-to-end:
make all
```

*(Note on Windows multiprocessing: the project uses `threading` backend for Random Forest and pre-imports `sklearn`/`xgboost` in `tests/conftest.py` to avoid loky/OpenMP contention on Windows.)*

---

## 3. Datasets & Preprocessing Audit

See [`data/README.md`](data/README.md) for complete provenance, licenses, and exact duplicate counts.

| Corpus | Role | Raw Size | Sampled Split | Spam % | Clean Dups | Key Artifacts / Characteristics |
|---|---|---:|---|---:|---:|---|
| **Dataset A** (`purusinghvi/email-spam-classification-dataset`) | Source & Target | 83,448 | `A_30k` / `A_src_27k` / `A_tgt_9956` | 52.62% | 492 (1.64%) | `escapenumb` in 15,969 docs; `escapelong` in 4,711 docs |
| **Dataset B** (`naserabdullahalam/phishing-email-dataset`) | Source & Target | 82,486 | `B_30k` / `B_src_27k` / `B_tgt_9956` | 52.00% | 481 (1.60%) | Punctuation & URLs pre-stripped (`!`/`$`/`#` = 0 in raw source, high digit runs) |
| **Dataset C** (`kuladeep19/phishing-and-legitimate-emails-dataset`) | Target Only | 10,000 | `C_tgt_9956` (44 raw dups removed) | 60.27% | 4 (0.04%) | Synthetic; 526-word vocabulary, 24.99 mean tokens |
| **Sub-corpora from B** (`Ling`, `SpamAssassin`, `CEAS08`) | Extended $N \times N$ | 2,859 / 5,809 / 9,956 | Full / 9,956 | 16.02% / 29.57% / 55.79% | — | Included for larger $5 \times 6$ cross-corpus matrix |

- **Zero raw cross-corpus duplicates** exist across `A_src`, `B_src`, and `C_tgt` (10–26 clean-text overlaps between A and B subsets, `<=0.26%`).
- **Leakage-safe preprocessing**: Handcrafted metadata counts (`url_count`, `email_count`, `digit_count`, `exclamation_count`, `dollar_count`, `hash_count`) are extracted from raw text *before* lowercasing, punctuation removal, NLTK stopword removal, and Porter stemming. All `TfidfVectorizer` and `StandardScaler(with_mean=False)` transforms fit strictly inside `sklearn` Pipelines on training folds only.

---

## 4. Key Experimental Results

### A. Within-Corpus Benchmark (`RepeatedStratifiedKFold(10, 3)`)
From [`results/tables/within_corpus_summary.csv`](results/tables/within_corpus_summary.csv), [`results/tables/bow_baseline_within.csv`](results/tables/bow_baseline_within.csv), and [`results/tables/duplicate_sensitivity.csv`](results/tables/duplicate_sensitivity.csv):

- **Text (TF-IDF, 20k features, 1–2 ngrams)** reaches `>0.962` F1 across all models, led by **LinearSVC**: `0.9872 ± 0.0021` on Dataset A and `0.9863 ± 0.0018` on Dataset B, followed by RF (`0.9830` / `0.9781`) and XGBoost (`0.9776` / `0.9774`).
- **Metadata-only collapse**: Performance drops near the trivial all-spam baseline (`0.6896` on A, `0.6842` on B): `0.7056–0.7173` F1 on A (FPR `0.704–0.795`) and `0.6272–0.6845` on B where **NB and LinearSVC collapse to predicting all-spam in 30/30 folds** (and LR in 27/30 folds; Friedman $p = 0.8985$).
- **Scaling fix for `Text+Metadata`**: Adding unscaled metadata causes Logistic Regression (`SAGA`) to destabilize (`0.8196 ± 0.0072` on A; `0.6323 ± 0.1766` with 4 all-spam folds on B). Applying non-negative `StandardScaler(with_mean=False)` restores LR to `0.9558 ± 0.0040` (A) and `0.9631 ± 0.0038` (B) and boosts NB (`0.9304 -> 0.9700` on A; `0.9316 -> 0.9627` on B).
- **BoW (`CountVectorizer`) comparison**: Tree models remain similar (`RF`: `0.9812` A / `0.9786` B; `XGBoost`: `0.9777` A / `0.9769` B), whereas TF-IDF yields clear gains for NB (`+0.0121` A, `+0.0235` B), LR (`+0.0142` A, `+0.0475` B), and SVM (`+0.0078` A, `+0.0069` B).
- **Duplicate sensitivity**: Removing exact clean-text duplicates (`~1.6%` of A/B) shifts within-corpus F1 by `<0.001` across all TF-IDF configurations (e.g., `A_dedup Text SVM`: `0.9870`; `B_dedup Text SVM`: `0.9862`), confirming that high CV scores are not explained by exact-duplicate leakage.
- **Statistical tests** ([`results/tables/stats_friedman.csv`](results/tables/stats_friedman.csv), [`results/tables/stats_pairwise_nadeau_bengio.csv`](results/tables/stats_pairwise_nadeau_bengio.csv)): Friedman omnibus tests are significant ($p < 0.001$) on all 7 non-degenerate `(dataset, config)` combinations; pairwise Nadeau–Bengio corrected resampled $t$-tests with Holm adjustment confirm significant differences between model families.

### B. Cross-Corpus Generalization & Relative Retention (`A->B`, `B->A`, `A->C`, `B->C`)
From [`results/tables/cross_corpus_results.csv`](results/tables/cross_corpus_results.csv) and [`results/tables/model_retention_ranking.csv`](results/tables/model_retention_ranking.csv):

- **Top valid non-degenerate model overall**: **`B | Text | XGBoost`** achieves mean Relative Retention Score (**RRS**) of **`96.36%`**, mean cross-corpus F1 of **`0.9418`**, mean MCC of **`0.8676`**, and `0` trivial all-spam collapses.
  - Note why raw RRS alone can mislead: low-baseline `Metadata`-only classifiers score >100% RRS simply by predicting nearly all-spam across corpora (`valid_non_degenerate=False` filters out models with `within_f1 < 0.95`, `mean_mcc < 0.70`, or any all-spam collapse).
- **Directional asymmetry (`A->B` vs `B->A`)**:
  - `A->B` drops sharply across classical models: best is NB (`Text+Metadata_Scaled`) at `0.8627` F1 (RRS `88.94%`, MCC `0.7369`), XGBoost (`Text+Metadata_Scaled`) at `0.8542`, while SVM (`Text`) drops to `0.8256` with FPR rising to `0.2591`.
  - `B->A` transfers much better: XGBoost (`Text`) retains `0.9182` F1 (RRS `93.95%`, MCC `0.8234`) and SVM (`Text`) reaches `0.9074` (RRS `92.01%`), because Dataset B blends 6 diverse email corpora while Dataset A over-relies on `escapenumb`/`escapelong` tokens absent in B.
- **Transfer to Synthetic Corpus C (`A->C`, `B->C`)**:
  - High separability for discriminative models: SVM (`A | Text+Metadata_Scaled`) hits `0.9807` F1 (`99.37%` RRS, FPR `0.0`, MCC `0.9539`) and XGBoost (`B | Text`) hits `0.9653` F1 (`98.77%` RRS, MCC `0.9117`).
  - Conversely, MultinomialNB drops sharply (`0.7680` `A->C`, `0.6709` `B->C`) due to logit miscalibration (`recall = 0.5048` on `B->C`, `FPR = 0.0`), while Metadata-only LR/SVM collapse to all-spam (`0.7521` F1, `FPR = 1.0`, `MCC = 0.0`).
- **Extended $N \times N$ matrix** ([`results/tables/extended_nxn_transfers.csv`](results/tables/extended_nxn_transfers.csv)): Sub-corpus shifts can cause catastrophic *reverse* collapse—models trained on low-spam `Ling` (`16.02%` spam prior) suffer all-HAM collapse under LR (`F1 = 0.0`, `recall = 0.0` on `Ling->B/C/CEAS08`), whereas `B->CEAS08` reaches `0.9837` (SVM) because CEAS08 is a constituent of B.

### C. Why Transfer Fails & Threshold Calibration
From [`results/tables/corpus_characterization.csv`](results/tables/corpus_characterization.csv), [`results/tables/vocabulary_overlap_and_coverage.csv`](results/tables/vocabulary_overlap_and_coverage.csv), [`results/tables/covariate_shift_auc.csv`](results/tables/covariate_shift_auc.csv), and [`results/tables/threshold_calibration.csv`](results/tables/threshold_calibration.csv):

- **Asymmetric vocabulary vs coverage**: Jaccard overlap between `A_src`/`B_src` and `C_tgt` is tiny (`0.42%` and `0.22%`) due to Corpus C's narrow `526`-token synthetic vocabulary (`mean length = 24.99`, `TTR = 0.0021` vs `130k`/`484k` vocab in A/B), yet directional token coverage of C inside A and B is **`99.92%`** and **`99.96%`**.
- **Covariate shift AUC**: Domain classifiers cleanly separate corpora (`AUC = 0.9231` `A->B`, `0.9205` `B->A`, `1.0000` `A->C` and `B->C`). Across only $n=4$ primary transfer pairs, linear correlation between domain AUC and mean RRS is inconclusive ($r = -0.0771, p = 0.923$; Spearman $\rho = -0.3162, p = 0.684$).
- **Threshold shift recovery**: Tuning only the decision threshold on **100** labeled target emails rescues MultinomialNB from `0.6800 -> 0.9442` F1 on `B->C` and `0.7627 -> 0.9481` on `A->C`. Adding 1,000 target labels during retraining lifts `A->B` SVM from `0.8238 -> 0.9453`.

### D. Defensive Spammer-Strategy Evasion Suite
From [`results/tables/robustness_evasion.csv`](results/tables/robustness_evasion.csv):
- **Hidden-text salting** (white-on-white / `0px` / `display:none` benign injection) degrades unnormalized classifiers by **`-0.161` to `-0.214` F1**. Enabling the defensive `BeautifulSoup` hidden-text stripper restores F1 to **`0.961–1.000`** (drop `<= 0.002`).
- **Word-salad ham injection** remains an open vector (`-0.055` to `-0.121` F1 drop across classifiers).

### E. Drift Monitoring & Gated Retraining
From [`results/tables/drift_report.json`](results/tables/drift_report.json) and [`results/tables/retrain_promotion_report.json`](results/tables/retrain_promotion_report.json):
- Comparing incoming Corpus C against Corpus A baseline triggers `overall_drift_alert: true` (`domain_classifier_auc = 1.0`, `severe_psi_features = 2` on `token_length` PSI `6.16` and `digit_count` PSI `1.45`, and `15/15` top terms showing KS drift including `escapenumb`).
- Candidate retraining requires beating the deployed model on held-out external data: in `retrain_promotion_report.json`, the candidate achieved `0.8466` external F1 against `0.9894` deployed F1 and was safely rejected (`promoted: false`).

### F. Stretch Goal: Dense Embeddings (`Word2Vec` / `FastText`) & `DistilBERT`
From [`results/tables/stretch_embeddings_within.csv`](results/tables/stretch_embeddings_within.csv), [`results/tables/stretch_embeddings_cross.csv`](results/tables/stretch_embeddings_cross.csv), and [`results/tables/stretch_embeddings_retention.csv`](results/tables/stretch_embeddings_retention.csv) (`128`-dim `Word2Vec_SPPMI` and OOV-capable `FastText_Subword`, same `10×3` CV & `27k -> 9,956` split protocol):
- **Within-corpus 10×3 CV**: `FastText_Subword_MLP` reaches `0.9820 ± 0.0024` (A) and `0.9818 ± 0.0025` (B); `Word2Vec_SPPMI_MLP` reaches `0.9819` (A) and `0.9811` (B).
- **Stronger natural-corpus shift (`A->B`, `B->A`), weaker on short synthetic C**:
  - On `A->B`, `FastText_Subword_LR` achieves **`0.8793`** F1 (`91.22%` RRS, MCC `0.7414`) and `Word2Vec_SPPMI_LR` reaches **`0.8636`** F1 — both exceeding every sparse classical TF-IDF model on `A->B` (best classical: `0.8627`). On `B->A`, `Word2Vec_SPPMI_MLP` reaches **`0.9201`** F1 (`93.78%` RRS, MCC `0.8370`).
  - Conversely, on short synthetic Corpus C (`24.99` mean tokens), mean-pooled 128-dim dense vectors lose sharp keyword recall (`0.2958–0.5645` recall -> `0.4565–0.7214` F1, dragging mean RRS down to `81.92%` for `B | FastText_Subword_MLP` vs `96.36%` for `B | Text | XGBoost`).
- **DistilBERT fine-tune (`src/stretch_dl.py --mode distilbert`)**: Implemented with `AutoModelForSequenceClassification` (`distilbert-base-uncased`). On this Windows 11 host, `torch==2.15.0+cpu` is blocked at load time by Windows Application Control (`OSError: [WinError 4551]` on `torch_python.dll`), and `gensim` lacks a Windows Python 3.14 wheel without MSVC; use [`Dockerfile.dl`](Dockerfile.dl) on Docker/Linux to run DistilBERT cleanly inside a Linux container.

---

## 5. Publication Figures

All 9 figures in [`results/figures/`](results/figures/):
- [`within_corpus_f1_grouped.png`](results/figures/within_corpus_f1_grouped.png)
- [`cross_corpus_rrs_heatmap.png`](results/figures/cross_corpus_rrs_heatmap.png)
- [`extended_nxn_heatmap.png`](results/figures/extended_nxn_heatmap.png)
- [`key_confusion_matrices.png`](results/figures/key_confusion_matrices.png)
- [`top10_tfidf_terms.png`](results/figures/top10_tfidf_terms.png)
- [`metadata_frequency_heatmap.png`](results/figures/metadata_frequency_heatmap.png)
- [`threshold_calibration_curves.png`](results/figures/threshold_calibration_curves.png)
- [`evasion_robustness_comparison.png`](results/figures/evasion_robustness_comparison.png)
- [`domain_auc_vs_rrs.png`](results/figures/domain_auc_vs_rrs.png)

---

## 6. Interactive React Web Application & Docker Deployment

Built with **React 19 + Vite + FastAPI + SQLite** ([`frontend/src/App.jsx`](frontend/src/App.jsx), [`app/main.py`](app/main.py)):
- **Workspaces (`app/static/dist/`)**:
  1. **Overview (`/`)**: Data-driven KPIs and benchmark bars computed dynamically from `/api/overview`, 3-corpus provenance profiles, and leakage-safe pipeline architecture.
  2. **Scanner (`/check`)**: Sample payload presets, drag-and-drop `.eml` parser (`POST /api/predict-eml`), 6-model switcher (defaulting to `default_best_retention`: `B | Text | XGBoost`, `96.36%` mean RRS), **Compare Defense ON vs. OFF**, confidence gauge, local attribution bars, sanitized token inspector, and `"Report Wrong Prediction"` SQLite feedback logging.
  3. **Shift Lab (`/shift`)**: Live cross-corpus transfer explorer (`A->B`, `B->A`, `A->C`, `B->C`, Extended `5×6 N×N`, Non-Degenerate RRS Leaderboard, `Word2Vec` & `FastText` embeddings), Jaccard vs. directional coverage table, clickable `2×2` confusion matrix diagnostic, and SVG few-shot calibration curve (`100 -> 500 -> 1,000` labels).
  4. **Defense & Drift (`/security`)**: Evasion benchmark bars (`hidden_text_salting`, `word_salad`, `obfuscation`, `multilingual_mixing`), PSI/KS covariate drift telemetry, external promotion gate verdict, and SQLite feedback queue.
  5. **Figures & Stats (`/research`)**: Zoomable gallery of all 9 matplotlib/seaborn publication figures (`/figures/*`), Friedman significance table, and study limitations.
  6. **Legal & Pre-Launch (`/privacy`, `/terms`, `/favicon.svg`)**: Explicit Privacy Policy, Terms and Conditions, SVG favicon, and `CUSTOM_DOMAIN` / `ALLOWED_HOSTS` / [`Caddyfile`](Caddyfile) custom-domain configuration (`domain_connected: false` until operator domain DNS is attached).
- Endpoints: `GET /`, `/check`, `/shift`, `/security`, `/research`, `/about`, `/privacy`, `/terms`, `/favicon.ico`, `GET /health`, `GET /api/overview`, `GET /api/feedback`, `POST /predict`, `POST /api/predict-eml`, `POST /feedback`.

```bash
# Run locally
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Build & run with Docker Desktop (after installing Docker Desktop + generating models via `make evaluate`)
docker build -t spam-shift-app .
docker run --rm -p 8000:8000 spam-shift-app

# Optional: run DistilBERT + DL stretch benchmarks in Linux container (bypasses Windows App Control)
docker build -f Dockerfile.dl -t spam-shift-dl .
docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/results:/app/results" spam-shift-dl
```

> **Windows Notes**:
> - If an existing IDE terminal cannot find `docker` or `docker-credential-desktop`, refresh `PATH` first: `$env:PATH = "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin;$env:PATH"`.
> - For CPU DistilBERT runs inside `spam-shift-dl`, mount local `data/` and `results/` and pass `--bert-train-size 2000`:
>   `docker run --rm -v "${PWD}/data:/app/data" -v "${PWD}/results:/app/results" spam-shift-dl python -u src/stretch_dl.py --mode distilbert --bert-train-size 2000 --bert-epochs 2 --bert-max-length 128`

---

## 7. Findings & Limitations

1. **Sampled Corpora Scope**: Findings apply strictly to the sampled subsets used here (`30,000` stratified emails from Datasets A and B; `27,000` train / `9,956` target splits; `9,956` deduplicated rows from Dataset C; and the `Ling`, `SpamAssassin`, `CEAS08` subsets of B).
2. **Not a Temporal / Out-of-Time Test**: Although cross-corpus evaluation separates email origins cleanly, evaluating across Kaggle compilations (including historical TREC07, Enron, and CEAS08 mixtures) is **not** a chronological train-on-past / test-on-future experiment and cannot isolate temporal concept drift alone.
3. **Synthetic Corpus Generality (Dataset C)**: Dataset C contains only `526` unique cleaned tokens with `24.99` mean tokens and undisclosed LLM version, prompting, and validation protocol. High F1 on Dataset C (`0.965–0.981`) demonstrates separability from this specific synthetic artifact rather than robustness against modern LLM-generated spear phishing in general.
4. **Prior & Preprocessing Artifacts in Metadata Features**: Metadata-only gains and cross-corpus shifts strongly reflect dataset class priors (`52–60%` spam vs `16%` in `Ling`) and upstream dataset creation quirks (pre-stripped URLs/punctuation in Dataset B; `escapenumb`/`escapelong` tokens in Dataset A). High RRS (>100%) on weak baselines is an artifact of all-spam collapse, not domain generalization.
5. **No Causal Claims**: Without randomized interventions beyond our single-feature leave-one-out metadata ablation ([`results/tables/metadata_ablation.csv`](results/tables/metadata_ablation.csv)), associations between corpus shift scores (`domain_classifier_auc`) and retention (`rrs_pct`) across $n=4$ primary transfer pairs ($p = 0.923$) are observational and statistically underpowered.
6. **Ethical & Defensive Scope**: Evasion experiments and normalization pipelines exist solely for defensive filter robustness benchmarking and auditing; no offensive or spam-sending functionality is included.
