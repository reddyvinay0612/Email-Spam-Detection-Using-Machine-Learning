# Dataset Provenance, Splits, and Duplicate Audit

Raw dataset files are downloaded locally via `python data/download_data.py` into `data/raw/` (gitignored) and are **not** redistributed in this repository.

## 1. Corpora Overview

| Dataset | Kaggle Slug | Original Sources | License | Raw Rows | Ham / Spam | Spam Rate | Role |
|---|---|---|---|---:|---|---:|---|
| **Dataset A** | `purusinghvi/email-spam-classification-dataset` | 2007 TREC Public Spam Corpus + Enron-Spam | MIT | 83,448 | 39,538 / 43,910 | 52.62% | Source & Target |
| **Dataset B** | `naserabdullahalam/phishing-email-dataset` | Enron, Ling, CEAS_08, Nazario, Nigerian Fraud, SpamAssassin | CC BY-SA 4.0 | 82,486 | 39,595 / 42,891 | 52.00% | Source & Target |
| **Dataset C** | `kuladeep19/phishing-and-legitimate-emails-dataset` | LLM-generated synthetic corpus (10 categories) | CC BY-SA 4.0 | 10,000 | 4,000 / 6,000 | 60.00% | Target Only |

### Optional Sub-Corpora (Extracted from Dataset B for Extended $N \times N$ Matrix)
| Sub-Corpus | Raw File | Rows Used | Ham / Spam | Notes |
|---|---|---:|---|---|
| **Ling** | `Ling.csv` | 2,859 | 2,401 / 458 | Full Ling-Spam subset (subject + body) |
| **SpamAssassin** | `SpamAssasin.csv` | 5,809 | 4,091 / 1,718 | Full SpamAssassin subset (1 missing body imputed to `""`) |
| **CEAS08** | `CEAS_08.csv` | 9,956 | 4,402 / 5,554 | Stratified sample matching target size |

## 2. Stratified Sampling Protocol (`seed = 42`)

1. **Within-corpus evaluation**: 30,000 stratified emails sampled from Dataset A (`A_30k`: 14,214 ham / 15,786 spam) and Dataset B (`B_30k`: 14,401 ham / 15,599 spam).
2. **Cross-corpus source subsets**: 27,000 stratified emails sampled from `A_30k` (`A_src_27k`) and `B_30k` (`B_src_27k`).
3. **Cross-corpus target subsets**: Dataset C after removing 44 exact raw duplicates (`C_tgt_9956`: 9,956 emails; 3,956 ham / 6,000 spam, 60.27% spam). Stratified 9,956-email target subsets `A_tgt_9956` and `B_tgt_9956` are drawn from `A_30k` and `B_30k` to match target sample sizes across all transfer experiments.

## 3. Dataset-Specific Preprocessing Artifacts

- **Dataset A** contains creator-inserted placeholder tokens: `escapenumber` (stemmed to `escapenumb`) appears in **15,969 / 30,000** sampled emails (53.23%), and `escapelong` appears in **4,711 / 30,000** emails (15.70%).
- **Dataset B** and **Dataset C** contain **0** occurrences of `escapenumber`/`escapenumb` and `escapelong`.
- These placeholder tokens are retained during text normalization and explicitly flagged via `artifact_escapenumb` / `artifact_escapelong` columns so cross-corpus effects can be audited transparently.

## 4. Exact-Duplicate Audit (Retained in Primary Benchmark; Tested in Sensitivity Analysis)

| Subset | Rows | Exact Raw Duplicates | Exact Clean-Text Duplicates |
|---|---:|---:|---:|
| `A_full_raw` | 83,448 | 2 (0.0024%) | — |
| `B_full_raw` | 82,486 | 408 (0.4946%) | — |
| `C_full_raw` | 10,000 | 44 (0.4400%) | — |
| `A_30k` | 30,000 | 0 (0.0000%) | 492 (1.6400%) |
| `B_30k` | 30,000 | 61 (0.2033%) | 481 (1.6033%) |
| `A_src_27k` | 27,000 | 0 (0.0000%) | 430 (1.5926%) |
| `B_src_27k` | 27,000 | 50 (0.1852%) | 410 (1.5185%) |
| `A_tgt_9956` | 9,956 | 0 (0.0000%) | 126 (1.2656%) |
| `B_tgt_9956` | 9,956 | 4 (0.0402%) | 90 (0.9040%) |
| `C_tgt_9956` | 9,956 | 0 (0.0000%) | 4 (0.0402%) |

### Cross-Corpus Overlap
- `A_src_27k` vs `B_tgt_9956`: 0 raw duplicates; 10 clean-text matches (0.10%).
- `B_src_27k` vs `A_tgt_9956`: 0 raw duplicates; 15 unique clean-text matches (26 target rows, 0.26%).
- `A_src_27k` vs `C_tgt_9956`: 0 raw, 0 clean-text matches.
- `B_src_27k` vs `C_tgt_9956`: 0 raw, 0 clean-text matches.

## 5. Provenance Caveat on Dataset C

Dataset C was acquired as a pre-generated Kaggle dataset. Its accompanying documentation states it was created using an LLM and a structured keyword-driven process across 10 categories, but exact model versions, prompts, temperature settings, and label-validation procedures are not published. Therefore, results on Dataset C characterize transfer to this specific synthetic corpus rather than LLM-generated spam in general.
