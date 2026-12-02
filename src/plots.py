"""Publication-quality visualizations for within-corpus, cross-corpus, calibration, and robustness."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, PREDICTIONS_DIR, PRIMARY_METADATA_COLS, TABLES_DIR  # noqa: E402

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def plot_within_corpus_bars(within_df: pd.DataFrame) -> None:
    """Grouped bar chart of within-corpus F1 mean ± std across feature configs."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, ds in zip(axes, ["A", "B"]):
        sub = within_df[within_df["dataset"] == ds]
        sns.barplot(
            data=sub,
            x="model",
            y="f1_mean",
            hue="feature_config",
            ax=ax,
            palette="viridis",
        )
        ax.set_title(f"Dataset {ds}: Within-Corpus 10x3 CV F1-Score")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Mean F1-Score")
        ax.set_xlabel("Classifier")
        ax.legend(title="Feature Config", loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "within_corpus_f1_grouped.png", dpi=300)
    plt.close(fig)


def plot_cross_corpus_rrs_heatmap(cross_df: pd.DataFrame) -> None:
    """Heatmap of Relative Retention Score (RRS %) across transfers and models."""
    sub = cross_df[cross_df["feature_config"].isin(["Text", "Text+Metadata_Scaled"])].copy()
    sub["col_label"] = sub["transfer"] + "\n(" + sub["feature_config"].str.replace("_Scaled", " [S]") + ")"
    piv = sub.pivot(index="model", columns="col_label", values="rrs_pct")
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="RdYlGn", center=90.0, vmin=40.0, vmax=105.0, ax=ax)
    ax.set_title("Cross-Corpus Relative Retention Score (RRS %, Text & Scaled Text+Metadata)")
    ax.set_ylabel("Classifier")
    ax.set_xlabel("Transfer Direction & Feature Configuration")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cross_corpus_rrs_heatmap.png", dpi=300)
    plt.close(fig)


def plot_extended_nxn_heatmap(nxn_path: Path) -> None:
    """Heatmap of N x N cross-corpus F1 matrix if extended sub-corpora were run."""
    if not nxn_path.exists():
        return
    df = pd.read_csv(nxn_path)
    sub = df[(df["model"] == "SVM") & (df["feature_config"] == "Text+Metadata_Scaled")]
    if sub.empty:
        return
    piv = sub.pivot(index="source", columns="target", values="cross_f1")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.4, vmax=1.0, ax=ax)
    ax.set_title("Extended N x N Cross-Corpus F1 Matrix (LinearSVC, Text+Metadata_Scaled)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "extended_nxn_heatmap.png", dpi=300)
    plt.close(fig)


def plot_confusion_matrices(cross_df: pd.DataFrame) -> None:
    """Plot real confusion matrices from saved prediction files for key A->C and B->C runs."""
    pairs = [
        ("A_to_C__Text+Metadata_Scaled__XGBoost.npz", "XGBoost (A->C, Scaled Text+Meta)"),
        ("A_to_C__Text+Metadata_Scaled__NB.npz", "Naive Bayes (A->C, Scaled Text+Meta)"),
        ("B_to_C__Text+Metadata_Scaled__SVM.npz", "LinearSVC (B->C, Scaled Text+Meta)"),
        ("B_to_A__Text+Metadata_Scaled__LR.npz", "Logistic Regression (B->A, Scaled Text+Meta)"),
    ]
    available = [(PREDICTIONS_DIR / fname, title) for fname, title in pairs if (PREDICTIONS_DIR / fname).exists()]
    if not available:
        return
    fig, axes = plt.subplots(1, len(available), figsize=(4.2 * len(available), 3.8))
    if len(available) == 1:
        axes = [axes]
    for ax, (path, title) in zip(axes, available):
        data = np.load(path)
        y_t = data["y_true"]
        y_p = data["y_pred"]
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "key_confusion_matrices.png", dpi=300)
    plt.close(fig)


def plot_top_tfidf_terms(top_terms_df: pd.DataFrame) -> None:
    """Bar plots of top-10 mean TF-IDF terms per dataset."""
    corpora = list(top_terms_df["corpus"].unique())
    fig, axes = plt.subplots(1, len(corpora), figsize=(4.5 * len(corpora), 4.5))
    if len(corpora) == 1:
        axes = [axes]
    for ax, name in zip(axes, corpora):
        sub = top_terms_df[top_terms_df["corpus"] == name].sort_values("mean_tfidf", ascending=True)
        ax.barh(sub["term"], sub["mean_tfidf"], color="#0ea5e9")
        ax.set_title(f"Dataset {name}: Top-10 TF-IDF Terms")
        ax.set_xlabel("Mean TF-IDF")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top10_tfidf_terms.png", dpi=300)
    plt.close(fig)


def plot_metadata_heatmap(meta_df: pd.DataFrame) -> None:
    """Heatmap of normalized metadata feature frequencies across corpora."""
    norm_cols = [f"{c}_norm" for c in PRIMARY_METADATA_COLS]
    mat = meta_df.set_index("corpus")[norm_cols]
    mat.columns = PRIMARY_METADATA_COLS
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(mat.T, annot=True, fmt=".2f", cmap="Blues", vmin=0.0, vmax=1.0, ax=ax)
    ax.set_title("Normalized Metadata Feature Frequencies Across Corpora")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "metadata_frequency_heatmap.png", dpi=300)
    plt.close(fig)


def plot_threshold_calibration(cal_df: pd.DataFrame) -> None:
    """Line plots of F1 vs. target calibration sample size (100, 500, 1000)."""
    transfers = list(cal_df["transfer"].unique())
    fig, axes = plt.subplots(1, len(transfers), figsize=(4.2 * len(transfers), 4), sharey=True)
    if len(transfers) == 1:
        axes = [axes]
    avg = cal_df.groupby(["transfer", "target_labels", "strategy"], as_index=False)["f1"].mean()
    for ax, tr in zip(axes, transfers):
        sub = avg[avg["transfer"] == tr]
        sns.lineplot(data=sub, x="target_labels", y="f1", hue="strategy", marker="o", ax=ax)
        ax.set_title(f"Calibration: {tr}")
        ax.set_xlabel("Target Labels Used")
        ax.set_ylabel("Mean F1-Score")
        ax.set_ylim(0.5, 1.0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_calibration_curves.png", dpi=300)
    plt.close(fig)


def plot_evasion_robustness(rob_df: pd.DataFrame) -> None:
    """Grouped comparison of F1 drop with vs. without defensive normalization."""
    sub = rob_df[rob_df["attack"] != "clean"].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=sub,
        x="attack",
        y="f1",
        hue="defensive_normalization",
        ax=ax,
        palette=["#ef4444", "#22c55e"],
    )
    ax.set_title("Evasion Robustness: Mean Classifier F1 Without vs. With Defensive Normalization")
    ax.set_ylabel("F1-Score")
    ax.set_xlabel("Adversarial Perturbation")
    ax.set_ylim(0.4, 1.05)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "evasion_robustness_comparison.png", dpi=300)
    plt.close(fig)


def plot_shift_vs_rrs(shift_df: pd.DataFrame) -> None:
    """Scatter plot of Domain Classifier AUC vs. Mean Cross-Corpus RRS."""
    if "rrs_pct" not in shift_df.columns or shift_df["rrs_pct"].isna().all():
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.regplot(data=shift_df, x="domain_auc", y="rrs_pct", ci=None, ax=ax, scatter_kws={"s": 80})
    for _, r in shift_df.iterrows():
        ax.annotate(r["transfer"], (r["domain_auc"], r["rrs_pct"]), xytext=(5, 5), textcoords="offset points")
    ax.set_title("Covariate Shift (Domain Classifier AUC) vs. Mean RRS (%)")
    ax.set_xlabel("Domain Classifier Out-of-Fold ROC-AUC")
    ax.set_ylabel("Mean Relative Retention Score (%)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "domain_auc_vs_rrs.png", dpi=300)
    plt.close(fig)


def main() -> None:
    within_path = TABLES_DIR / "within_corpus_summary.csv"
    cross_path = TABLES_DIR / "cross_corpus_results.csv"
    top_terms_path = TABLES_DIR / "top10_tfidf_terms.csv"
    meta_path = TABLES_DIR / "metadata_frequencies.csv"
    cal_path = TABLES_DIR / "threshold_calibration.csv"
    rob_path = TABLES_DIR / "robustness_evasion.csv"
    shift_path = TABLES_DIR / "covariate_shift_auc.csv"

    if within_path.exists():
        plot_within_corpus_bars(pd.read_csv(within_path))
    if cross_path.exists():
        cross_df = pd.read_csv(cross_path)
        plot_cross_corpus_rrs_heatmap(cross_df)
        plot_confusion_matrices(cross_df)
    plot_extended_nxn_heatmap(TABLES_DIR / "extended_nxn_transfers.csv")
    if top_terms_path.exists():
        plot_top_tfidf_terms(pd.read_csv(top_terms_path))
    if meta_path.exists():
        plot_metadata_heatmap(pd.read_csv(meta_path))
    if cal_path.exists():
        plot_threshold_calibration(pd.read_csv(cal_path))
    if rob_path.exists():
        plot_evasion_robustness(pd.read_csv(rob_path))
    if shift_path.exists():
        plot_shift_vs_rrs(pd.read_csv(shift_path))
    print(f"[Plots] Generated figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
