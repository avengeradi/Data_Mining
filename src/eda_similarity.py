"""Exploratory Data Analysis, Chi-Square hypothesis testing, and proximity metrics."""

from typing import Dict
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics.pairwise import cosine_similarity

from src.config import FIGURES_DIR, TABLES_DIR, VIRUS_COLORS, VIRUS_ORDER


def run_eda_and_similarity(df: pd.DataFrame) -> Dict:
    """Compute descriptive stats, IQR outlier counts, Chi-Square tests, and proximity plots."""
    summary_rows = []
    for virus, group in df.groupby("respiratory_virus"):
        q1, q3 = group["positivity_rate"].quantile([0.25, 0.75])
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        n_outliers = int((group["positivity_rate"] > upper_fence).sum())
        peak_row = group.loc[group["positivity_rate"].idxmax()]
        summary_rows.append({
            "Virus": virus,
            "Mean_Tests": round(group["total_tests"].mean(), 1),
            "Mean_Positives": round(group["positive_tests"].mean(), 1),
            "Mean_PosRate_%": round(group["positivity_rate"].mean() * 100, 2),
            "Median_PosRate_%": round(group["positivity_rate"].median() * 100, 2),
            "SD_PosRate_%": round(group["positivity_rate"].std() * 100, 2),
            "Skewness": round(group["positivity_rate"].skew(), 2),
            "IQR_%": round(iqr * 100, 2),
            "IQR_Outliers": n_outliers,
            "Max_PosRate_%": round(peak_row["positivity_rate"] * 100, 2),
            "Peak_Week": peak_row["week_start_date"],
        })
    eda_summary = pd.DataFrame(summary_rows)
    eda_summary.to_csv(TABLES_DIR / "eda_virus_summary.csv", index=False)

    # Pearson Chi-Square independence tests
    chi2_va, p_va, dof_va, _ = stats.chi2_contingency(
        pd.crosstab(df["respiratory_virus"], df["activity_level"])
    )
    chi2_sa, p_sa, dof_sa, _ = stats.chi2_contingency(
        pd.crosstab(df["season"], df["activity_level"])
    )

    # Cross-virus similarity & Minkowski distance matrices
    piv_pos = df.pivot(index="week_start", columns="respiratory_virus", values="positivity_rate")
    piv_tot = df.pivot(index="week_start", columns="respiratory_virus", values="total_tests")
    piv_pos_norm = (piv_pos - piv_pos.min()) / (piv_pos.max() - piv_pos.min())

    corr_pos = piv_pos.corr()
    corr_tot = piv_tot.corr()
    cos_pos = pd.DataFrame(
        cosine_similarity(piv_pos.T), index=piv_pos.columns, columns=piv_pos.columns
    )
    euc_pos = pd.DataFrame(
        squareform(pdist(piv_pos_norm.T, metric="euclidean")),
        index=piv_pos.columns,
        columns=piv_pos.columns,
    )
    man_pos = pd.DataFrame(
        squareform(pdist(piv_pos_norm.T, metric="cityblock")),
        index=piv_pos.columns,
        columns=piv_pos.columns,
    )

    corr_pos.round(4).to_csv(TABLES_DIR / "cross_virus_positivity_corr.csv")
    corr_tot.round(4).to_csv(TABLES_DIR / "cross_virus_volume_corr.csv")
    cos_pos.round(4).to_csv(TABLES_DIR / "cross_virus_cosine_similarity.csv")

    _plot_temporal_trends(piv_pos, piv_tot)
    _plot_distributions_and_similarity(df, corr_pos, cos_pos)

    return {
        "eda_summary": eda_summary,
        "chi2_virus_activity": (float(chi2_va), int(dof_va), float(p_va)),
        "chi2_season_activity": (float(chi2_sa), int(dof_sa), float(p_sa)),
        "corr_pos": corr_pos,
        "corr_tot": corr_tot,
        "cos_pos": cos_pos,
        "euc_pos": euc_pos,
        "man_pos": man_pos,
    }


def _plot_temporal_trends(piv_pos: pd.DataFrame, piv_tot: pd.DataFrame) -> None:
    """Save Figure 1: Weekly positivity rates and testing volumes."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True)
    for virus in VIRUS_ORDER:
        axes[0].plot(piv_pos.index, piv_pos[virus] * 100, label=virus, color=VIRUS_COLORS[virus], lw=2.0)
        axes[1].plot(piv_tot.index, piv_tot[virus], label=virus, color=VIRUS_COLORS[virus], lw=1.8, alpha=0.9)

    axes[0].annotate(
        "Summer 2025 COVID-19 Wave\n(13.2% peak, Aug 2025)",
        xy=(pd.Timestamp("2025-08-17"), 13.17),
        xytext=(pd.Timestamp("2025-09-10"), 18.5),
        arrowprops=dict(arrowstyle="->", color="#1B4F72", lw=1.2),
        fontsize=8.5,
        color="#1B4F72",
        fontweight="bold",
    )
    axes[0].annotate(
        "Winter 2025/26 Flu-RSV\nDual Surge (Flu 20.3%, RSV 6.7%)",
        xy=(pd.Timestamp("2026-01-25"), 20.25),
        xytext=(pd.Timestamp("2026-02-20"), 21.8),
        arrowprops=dict(arrowstyle="->", color="#B03A2E", lw=1.2),
        fontsize=8.5,
        color="#B03A2E",
        fontweight="bold",
    )
    axes[0].annotate(
        "Early Fall 2026 Flu Surge\n(24.6% all-time peak)",
        xy=(pd.Timestamp("2026-11-01"), 24.56),
        xytext=(pd.Timestamp("2026-07-05"), 22.8),
        arrowprops=dict(arrowstyle="->", color="#7B241C", lw=1.2),
        fontsize=8.5,
        color="#7B241C",
        fontweight="bold",
    )

    axes[0].set_title(
        "Figure 1: Weekly Respiratory Virus Positivity Rates and Testing Volumes (Jun 2025 - Nov 2026)",
        fontweight="bold",
        pad=10,
    )
    axes[0].set_ylabel("Positivity Rate (%)")
    axes[0].set_ylim(-0.5, 27.5)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white")

    axes[1].set_ylabel("Weekly Tests Conducted")
    axes[1].set_xlabel("Epidemiological Week Start Date")
    axes[1].text(
        pd.Timestamp("2026-04-12"),
        1660,
        "Flu & RSV testing volumes move in lockstep\n(r = 0.990), reflecting multiplex panel usage",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8F9F9", edgecolor="#BDC3C7"),
    )
    axes[1].legend(loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_temporal_trends.png", bbox_inches="tight")
    plt.close()


def _plot_distributions_and_similarity(
    df: pd.DataFrame, corr_pos: pd.DataFrame, cos_pos: pd.DataFrame
) -> None:
    """Save Figure 2: Distributional boxplots and cross-virus similarity heatmaps."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))

    sns.boxplot(
        data=df,
        x="respiratory_virus",
        y=df["positivity_rate"] * 100,
        order=VIRUS_ORDER,
        palette=VIRUS_COLORS,
        width=0.5,
        fliersize=4,
        ax=axes[0],
    )
    axes[0].set_title("A. Positivity Rate Distributions", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Positivity Rate (%)")

    sns.heatmap(
        corr_pos, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, cbar=False, ax=axes[1], annot_kws={"size": 9.5, "weight": "bold"},
    )
    axes[1].set_title("B. Positivity Correlation (r)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")

    sns.heatmap(
        cos_pos, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1,
        square=True, cbar=False, ax=axes[2], annot_kws={"size": 9.5, "weight": "bold"},
    )
    axes[2].set_title("C. Positivity Cosine Similarity", fontweight="bold")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("")

    plt.suptitle(
        "Figure 2: Distributional Skewness, Surge Outliers, and Cross-Virus Proximity",
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_distributions_similarity.png", bbox_inches="tight")
    plt.close()
