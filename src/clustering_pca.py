"""Unsupervised K-Means demand regime clustering and PCA dimensionality reduction."""

from typing import Dict
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import FIGURES_DIR, RANDOM_STATE, REGIME_PALETTE, SEASON_MAP, TABLES_DIR, VIRUS_ORDER


def run_clustering_and_pca(df: pd.DataFrame, optimal_k: int = 4) -> Dict:
    """Cluster weekly multi-virus surveillance vectors and project onto 2D PCA space."""
    piv_pos = df.pivot(index="week_start", columns="respiratory_virus", values="positivity_rate")
    piv_tot = df.pivot(index="week_start", columns="respiratory_virus", values="total_tests")

    weekly = pd.DataFrame(index=piv_pos.index)
    for virus in VIRUS_ORDER:
        weekly[f"{virus}_pos"] = piv_pos[virus]
        weekly[f"{virus}_tests"] = piv_tot[virus]
    weekly["total_all_tests"] = piv_tot.sum(axis=1)
    weekly["season"] = weekly.index.month.map(SEASON_MAP)

    clust_cols = [
        "COVID-19_pos", "Influenza_pos", "RSV_pos",
        "COVID-19_tests", "Influenza_tests", "RSV_tests",
    ]
    X_scaled = StandardScaler().fit_transform(weekly[clust_cols])

    # Evaluate k = 2..7
    ks = list(range(2, 8))
    selection_rows = []
    for k in ks:
        km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels_tmp = km_tmp.fit_predict(X_scaled)
        selection_rows.append({
            "k": k,
            "SSE": round(float(km_tmp.inertia_), 2),
            "Silhouette": round(float(silhouette_score(X_scaled, labels_tmp)), 4),
        })
    selection_df = pd.DataFrame(selection_rows)
    selection_df.to_csv(TABLES_DIR / "kmeans_selection_metrics.csv", index=False)

    # Fit final K-Means
    km_final = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=20)
    weekly["cluster_raw"] = km_final.fit_predict(X_scaled)

    # Semantic regime labeling based on centroids
    centroids = weekly.groupby("cluster_raw")[["COVID-19_pos", "Influenza_pos", "total_all_tests"]].mean()
    regime_map = {}
    for cid, row in centroids.iterrows():
        if row["Influenza_pos"] > 0.12:
            regime_map[cid] = "R1: Peak Flu-RSV Surge"
        elif row["COVID-19_pos"] > 0.07:
            regime_map[cid] = "R2: Summer COVID-19 Wave"
        elif row["total_all_tests"] > 2600:
            regime_map[cid] = "R3: Shoulder-Season Transition"
        else:
            regime_map[cid] = "R4: Low-Demand Baseline"
    weekly["regime"] = weekly["cluster_raw"].map(regime_map)

    # 2D PCA projection
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    weekly["PC1"], weekly["PC2"] = X_pca[:, 0], X_pca[:, 1]

    profile = weekly.groupby("regime")[clust_cols + ["total_all_tests"]].mean()
    profile["Weeks"] = weekly.groupby("regime").size()
    profile.round(4).to_csv(TABLES_DIR / "cluster_regime_profiles.csv")

    _plot_clustering_pca(selection_df, weekly, pca, optimal_k)

    return {
        "selection_df": selection_df,
        "profile_df": profile,
        "pca_variance_ratio": pca.explained_variance_ratio_,
        "weekly_df": weekly,
    }


def _plot_clustering_pca(
    selection_df: pd.DataFrame, weekly: pd.DataFrame, pca: PCA, optimal_k: int
) -> None:
    """Save Figure 3: Elbow/Silhouette selection and 2D PCA cluster scatter."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    ax1 = axes[0]
    l1 = ax1.plot(selection_df["k"], selection_df["SSE"], marker="o", color="#1B4F72", lw=2, label="SSE (Inertia)")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Sum of Squared Errors (SSE)", color="#1B4F72")
    ax1.tick_params(axis="y", labelcolor="#1B4F72")
    ax1.axvline(optimal_k, color="#7F8C8D", linestyle="--", alpha=0.8)
    ax1.set_title("A. Elbow (SSE) & Silhouette Selection", fontweight="bold")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    l2 = ax1b.plot(
        selection_df["k"], selection_df["Silhouette"],
        marker="s", color="#B03A2E", lw=2, linestyle="-.", label="Silhouette Score"
    )
    ax1b.set_ylabel("Silhouette Score", color="#B03A2E")
    ax1b.tick_params(axis="y", labelcolor="#B03A2E")
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, facecolor="white")

    for regime in sorted(REGIME_PALETTE.keys()):
        sub = weekly[weekly["regime"] == regime]
        axes[1].scatter(
            sub["PC1"], sub["PC2"], s=58, alpha=0.88, edgecolors="white", lw=0.6,
            color=REGIME_PALETTE[regime], label=f"{regime} (n={len(sub)})",
        )
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    axes[1].set_title(
        f"B. Weekly Demand Regimes in PCA Space ({pca.explained_variance_ratio_.sum() * 100:.1f}% Var.)",
        fontweight="bold",
    )
    axes[1].legend(loc="best", frameon=True, facecolor="white", fontsize=8)

    plt.suptitle(
        "Figure 3: Unsupervised K-Means Clustering of Weekly Surveillance Demand Regimes",
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_clustering_pca.png", bbox_inches="tight")
    plt.close()
