"""End-to-end CLI entrypoint for the B141 Data Mining KDD pipeline."""

import argparse
import warnings

from src.apriori_mining import run_association_mining
from src.clustering_pca import run_clustering_and_pca
from src.config import DEFAULT_DATA_PATH, FIGURES_DIR, TABLES_DIR, configure_plotting, ensure_output_dirs
from src.eda_similarity import run_eda_and_similarity
from src.preprocessing import build_supervised_dataset, load_and_clean_data
from src.supervised import run_supervised_benchmarks

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete B141 Data Mining KDD pipeline on test_results.csv."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help="Path or direct URL to test_results.csv (default: data/test_results.csv).",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=4,
        help="Number of K-Means demand regime clusters (default: 4).",
    )
    parser.add_argument(
        "--min-support",
        type=float,
        default=0.15,
        help="Apriori minimum support threshold (default: 0.15).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.65,
        help="Apriori minimum confidence threshold (default: 0.65).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_plotting()
    ensure_output_dirs()

    print("=" * 72)
    print("B141 DATA MINING PIPELINE: RESPIRATORY VIRUS SURVEILLANCE ANALYTICS")
    print("=" * 72)

    # 1. Data Loading, Cleaning & Quality Auditing
    df, audit = load_and_clean_data(args.data_path)
    print(f"\n[1/5] Data Audit Passed: {audit['rows']} rows x {audit['columns']} cols "
          f"({audit['date_min']} to {audit['date_max']})")
    print(f"      Missing: {audit['missing_total']} | Duplicates: {audit['duplicates']} | "
          f"Arithmetic diff: {audit['max_sum_discrepancy']} | "
          f"Rate diff: {audit['max_positivity_rate_discrepancy']:.2e}")

    # 2. Exploratory Data Analysis, Chi-Square & Proximity
    eda_res = run_eda_and_similarity(df)
    print("\n[2/5] EDA Summary by Virus:")
    print(eda_res["eda_summary"].to_string(index=False))
    c1, d1, p1 = eda_res["chi2_virus_activity"]
    c2, d2, p2 = eda_res["chi2_season_activity"]
    print(f"      Chi2 (Virus vs Activity) : chi2={c1:.2f}, dof={d1}, p={p1:.2e}")
    print(f"      Chi2 (Season vs Activity): chi2={c2:.2f}, dof={d2}, p={p2:.2e}")
    print(f"      Flu-RSV Volume Corr: r={eda_res['corr_tot'].loc['Influenza', 'RSV']:.3f} | "
          f"Positivity Cosine: {eda_res['cos_pos'].loc['Influenza', 'RSV']:.3f}")

    # 3. Unsupervised Learning: K-Means + PCA
    clust_res = run_clustering_and_pca(df, optimal_k=args.clusters)
    var = clust_res["pca_variance_ratio"]
    print(f"\n[3/5] K-Means (k={args.clusters}) & PCA (2D variance={var.sum() * 100:.2f}%):")
    print(clust_res["profile_df"][["COVID-19_pos", "Influenza_pos", "RSV_pos", "total_all_tests", "Weeks"]].round(4).to_string())

    # 4. Association Pattern Mining (Apriori)
    apr_res = run_association_mining(df, min_support=args.min_support, min_confidence=args.min_confidence)
    print(f"\n[4/5] Apriori Association Mining (N={apr_res['n_baskets']} baskets): "
          f"{apr_res['n_frequent_itemsets']} frequent itemsets, {apr_res['n_rules']} rules")
    print("      Top High-Lift Actionable Rules:")
    print(apr_res["actionable_rules"][["Antecedent (LHS)", "Consequent (RHS)", "Support", "Confidence", "Lift"]].head(6).to_string(index=False))

    # 5. Leak-Free 1-Week-Ahead Supervised Learning
    model_df = build_supervised_dataset(df)
    sup_res = run_supervised_benchmarks(model_df)
    print(f"\n[5/5] Supervised Modeling (Train={sup_res['n_train']}, Holdout={sup_res['n_test']} from {sup_res['cutoff_date']}):")
    print("\n  Classification Benchmark:")
    print(sup_res["clf_results"].to_string(index=False))
    print("\n  Logistic Regression Threshold Tuning:")
    print(sup_res["thr_df"].to_string(index=False))
    print("\n  Regression Benchmark (1-Week-Ahead Positivity Rate):")
    print(sup_res["reg_results"].to_string(index=False))

    print("\n" + "=" * 72)
    print(f"Pipeline complete! Figures saved to: {FIGURES_DIR}")
    print(f"Summary tables saved to           : {TABLES_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
