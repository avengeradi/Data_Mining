"""Data loading, quality auditing, cleaning, and leak-free feature engineering."""

from pathlib import Path
from typing import Dict, Tuple, Union
import numpy as np
import pandas as pd

from src.config import ELEVATED_STATES, SEASON_MAP


def load_and_clean_data(data_path: Union[str, Path]) -> Tuple[pd.DataFrame, Dict]:
    """Load test_results.csv (local path or direct URL), clean types, and audit quality."""
    raw_df = pd.read_csv(data_path)
    df = raw_df.copy()

    # Strip thousand-separator commas from string-encoded count columns
    for col in ["total_tests", "negative_tests"]:
        df[col] = df[col].astype(str).str.replace(",", "", regex=False).astype(int)

    # Parse dates and enforce chronological ordering
    df["week_start"] = pd.to_datetime(df["week_start_date"])
    df["week_end"] = pd.to_datetime(df["week_end_date"])
    df = df.sort_values(["week_start", "respiratory_virus"]).reset_index(drop=True)

    # Arithmetic consistency audit
    sum_diff = int(
        (df["positive_tests"] + df["negative_tests"] + df["indeterminate_tests"] - df["total_tests"])
        .abs()
        .max()
    )
    rate_diff = float((df["positive_tests"] / df["total_tests"] - df["positivity_rate"]).abs().max())

    # Calendar / Season feature construction
    df["month"] = df["week_start"].dt.month
    df["season"] = df["month"].map(SEASON_MAP)

    # Audit deterministic reporting formulas (leakage prevention evidence)
    activity_bounds = (
        df.groupby(["respiratory_virus", "activity_level"])["positivity_rate"]
        .agg(["count", "min", "max"])
        .round(4)
    )
    df_v = df.sort_values(["respiratory_virus", "week_start"]).copy()
    df_v["wow_diff"] = df_v.groupby("respiratory_virus")["positivity_rate"].diff()
    trend_bounds = df_v.groupby("trend")["wow_diff"].agg(["count", "min", "max"]).round(4)

    audit_report = {
        "rows": int(raw_df.shape[0]),
        "columns": int(raw_df.shape[1]),
        "missing_total": int(raw_df.isnull().sum().sum()),
        "duplicates": int(raw_df.duplicated().sum()),
        "max_sum_discrepancy": sum_diff,
        "max_positivity_rate_discrepancy": rate_diff,
        "data_as_of_nunique": int(df["data_as_of"].nunique()),
        "data_loaded_at_nunique": int(df["data_loaded_at"].nunique()),
        "date_min": str(df["week_start"].min().date()),
        "date_max": str(df["week_end"].max().date()),
        "activity_bounds": activity_bounds,
        "trend_bounds": trend_bounds,
    }
    return df, audit_report


def build_supervised_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly leak-free week-t features to predict week-(t+1) targets."""
    piv_pos = df.pivot(index="week_start", columns="respiratory_virus", values="positivity_rate")

    df_sup = df.sort_values(["respiratory_virus", "week_start"]).copy()
    df_sup["is_elevated"] = df_sup["activity_level"].isin(ELEVATED_STATES).astype(int)

    # Merge cross-virus current-week positivity context (available at week t)
    df_sup = df_sup.merge(
        piv_pos.rename(columns={"COVID-19": "cov_pos_t", "Influenza": "flu_pos_t", "RSV": "rsv_pos_t"}),
        on="week_start",
        how="left",
    )

    # Autoregressive, momentum, and rolling features strictly <= t
    grp = df_sup.groupby("respiratory_virus")
    df_sup["pos_lag1"] = grp["positivity_rate"].shift(1)
    df_sup["pos_lag2"] = grp["positivity_rate"].shift(2)
    df_sup["wow_delta"] = df_sup["positivity_rate"] - df_sup["pos_lag1"]
    df_sup["roll3_pos"] = grp["positivity_rate"].transform(lambda s: s.rolling(3).mean())
    df_sup["tests_lag1"] = grp["total_tests"].shift(1)
    df_sup["tests_wow_ratio"] = df_sup["total_tests"] / df_sup["tests_lag1"]

    # Cyclical seasonality encoding
    df_sup["week_sin"] = np.sin(2 * np.pi * df_sup["epi_week"] / 52.0)
    df_sup["week_cos"] = np.cos(2 * np.pi * df_sup["epi_week"] / 52.0)

    # 1-week-ahead targets (t + 1)
    df_sup["target_next_elevated"] = grp["is_elevated"].shift(-1)
    df_sup["target_next_pos_rate"] = grp["positivity_rate"].shift(-1)
    df_sup["target_delta_pos"] = df_sup["target_next_pos_rate"] - df_sup["positivity_rate"]

    # Preserve virus name for reporting while one-hot encoding for modeling
    df_sup["virus_name"] = df_sup["respiratory_virus"]
    df_sup = pd.get_dummies(df_sup, columns=["respiratory_virus"], prefix="virus", dtype=int)

    model_df = df_sup.dropna(
        subset=["pos_lag2", "target_next_elevated", "target_next_pos_rate"]
    ).copy()
    model_df["target_next_elevated"] = model_df["target_next_elevated"].astype(int)
    return model_df
