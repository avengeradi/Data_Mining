# B141 Data Mining — Respiratory Virus Surveillance Analytics

End-to-end Knowledge Discovery in Databases (KDD) pipeline analyzing 72 weeks of regional clinical laboratory test results (`data/test_results.csv`, June 2025 – November 2026) across **COVID-19**, **Influenza**, and **RSV** to support inventory procurement, laboratory staffing, and seasonal pharmacy merchandising.

## Project Structure

```text
b141-respiratory-surveillance-mining/
├── data/
│   └── test_results.csv                # Raw weekly surveillance dataset (216 rows x 14 cols)
├── notebooks/
│   └── B141_Data_Mining_Pipeline.ipynb # Self-contained Google Colab / Jupyter notebook
├── outputs/
│   ├── figures/                        # Generated 300-DPI figures (Fig 1 - Fig 5)
│   └── tables/                         # Exported CSV audit & benchmark tables
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, constants, palettes & matplotlib styling
│   ├── preprocessing.py                # Cleaning, consistency auditing & leak-free lag features
│   ├── eda_similarity.py               # Descriptive stats, IQR outliers, Chi2 & proximity metrics
│   ├── clustering_pca.py               # K-Means demand regime clustering (k=4) & 2D PCA
│   ├── apriori_mining.py               # Pure-Python Apriori with anti-monotonic pruning & Lift
│   ├── supervised.py                   # 5-Fold CV & chronological holdout classification/regression
│   └── main.py                         # CLI pipeline orchestrator
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (Git Bash):
source .venv/Scripts/activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Full Modular Pipeline
```bash
python -m src.main
```
You can also point directly to a remote CSV URL for reproducible execution:
```bash
python -m src.main --data-path "https://your-direct-dataset-url/test_results.csv"
```

## Key Analytical Results

| Pipeline Stage | Method | Headline Result |
| :--- | :--- | :--- |
| **Data Auditing** | Arithmetic & leakage checks | 0 missing/duplicates; comma-string counts cleaned; deterministic `activity_level`/`trend` leakage eliminated via 1-week-ahead targets |
| **Proximity Analysis** | Pearson $r$, Cosine, $L_1/L_2$ | Flu–RSV test volume $r = 0.990$ (multiplex coupling); COVID-19 counter-cyclical to RSV ($r = -0.567$) |
| **Unsupervised** | K-Means ($k=4$) + PCA | 4 weekly operational demand regimes; 2D PCA retains **86.54%** variance (Silhouette = **0.411**) |
| **Association Mining** | Custom Apriori (`minsup=0.15`, `minconf=0.65`) | `{RSV:Elevated} -> {Season=Winter}` (Lift = **6.00**); `{RSV:Elevated} -> {Influenza:Elevated}` (Conf = **100%**, Lift = **2.06**); filters Lift < 1 base-rate artifacts |
| **Surge Classification** | Logistic Regression (Chronological Holdout) | **0.945 ROC AUC**, **0.846 F1** ($\tau=0.50$), and **86.7% Recall** at $\tau=0.30$ across the early Fall 2026 Flu surge |
| **Positivity Regression** | Residual Ridge vs. Random Forest | Residual Ridge achieves **0.91 pp MAE** ($R^2 = \mathbf{0.953}$) and extrapolates smoothly to the 24.56% peak where Random Forest caps at 20.25% ($R^2 = 0.716$) |
