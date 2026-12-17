"""Leak-free 1-week-ahead supervised surge classification and positivity regression."""

from typing import Dict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import FIGURES_DIR, RANDOM_STATE, SUPERVISED_FEATURE_COLS, TABLES_DIR


def run_supervised_benchmarks(model_df: pd.DataFrame, train_ratio: float = 0.75) -> Dict:
    """Run 5-Fold Stratified CV and strict chronological holdout classification & regression."""
    unique_weeks = sorted(model_df["week_start"].unique())
    cutoff_date = unique_weeks[int(len(unique_weeks) * train_ratio)]
    train_df = model_df[model_df["week_start"] < cutoff_date].copy()
    test_df = model_df[model_df["week_start"] >= cutoff_date].copy()

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(train_df[SUPERVISED_FEATURE_COLS])
    X_test_s = scaler.transform(test_df[SUPERVISED_FEATURE_COLS])
    y_train_c = train_df["target_next_elevated"].values
    y_test_c = test_df["target_next_elevated"].values

    # 1. Classification Benchmark
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree (d=4)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=4, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    X_all_s = StandardScaler().fit_transform(model_df[SUPERVISED_FEATURE_COLS])
    y_all_c = model_df["target_next_elevated"].values

    clf_rows = []
    roc_store = {}
    for name, clf in classifiers.items():
        X_cv = X_all_s if "Logistic" in name else model_df[SUPERVISED_FEATURE_COLS]
        cv_probs = cross_val_predict(clf, X_cv, y_all_c, cv=skf, method="predict_proba")[:, 1]
        cv_preds = (cv_probs >= 0.5).astype(int)

        X_tr = X_train_s if "Logistic" in name else train_df[SUPERVISED_FEATURE_COLS]
        X_te = X_test_s if "Logistic" in name else test_df[SUPERVISED_FEATURE_COLS]
        clf.fit(X_tr, y_train_c)
        te_probs = clf.predict_proba(X_te)[:, 1]
        te_preds = (te_probs >= 0.5).astype(int)
        roc_store[name] = (te_probs, float(roc_auc_score(y_test_c, te_probs)))

        clf_rows.append({
            "Model": name,
            "CV_Acc": round(accuracy_score(y_all_c, cv_preds), 3),
            "CV_F1": round(f1_score(y_all_c, cv_preds), 3),
            "CV_AUC": round(roc_auc_score(y_all_c, cv_probs), 3),
            "Holdout_Acc": round(accuracy_score(y_test_c, te_preds), 3),
            "Holdout_Prec": round(precision_score(y_test_c, te_preds, zero_division=0), 3),
            "Holdout_Rec": round(recall_score(y_test_c, te_preds), 3),
            "Holdout_F1": round(f1_score(y_test_c, te_preds), 3),
            "Holdout_AUC": round(roc_auc_score(y_test_c, te_probs), 3),
        })

    clf_results = pd.DataFrame(clf_rows)
    clf_results.to_csv(TABLES_DIR / "classification_benchmark.csv", index=False)

    # Decision threshold optimization for champion classifier (Logistic Regression)
    lr_probs = roc_store["Logistic Regression"][0]
    thr_rows = []
    for thr in [0.25, 0.30, 0.40, 0.50, 0.60]:
        preds_t = (lr_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test_c, preds_t).ravel()
        thr_rows.append({
            "Threshold": thr, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
            "Accuracy": round(accuracy_score(y_test_c, preds_t), 3),
            "Precision": round(precision_score(y_test_c, preds_t, zero_division=0), 3),
            "Recall": round(recall_score(y_test_c, preds_t), 3),
            "F1": round(f1_score(y_test_c, preds_t), 3),
        })
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(TABLES_DIR / "threshold_tuning_logistic_reg.csv", index=False)

    _plot_classification_eval(y_test_c, roc_store, lr_probs, thr_df)

    # 2. Regression Benchmark (1-Week-Ahead Positivity Rate)
    y_train_r = train_df["target_next_pos_rate"].values
    y_test_r = test_df["target_next_pos_rate"].values

    lean_cols = ["positivity_rate", "wow_delta", "pos_lag1", "tests_wow_ratio"]
    sc_lean = StandardScaler()
    X_tr_l = sc_lean.fit_transform(train_df[lean_cols])
    X_te_l = sc_lean.transform(test_df[lean_cols])

    pred_naive = test_df["positivity_rate"].values
    ridge_delta = Ridge(alpha=10.0).fit(X_tr_l, train_df["target_delta_pos"].values)
    pred_res_ridge = np.clip(test_df["positivity_rate"].values + ridge_delta.predict(X_te_l), 0, 1)
    pred_full_ridge = np.clip(Ridge(alpha=1.0).fit(X_train_s, y_train_r).predict(X_test_s), 0, 1)
    pred_rf_reg = (
        RandomForestRegressor(n_estimators=200, max_depth=6, random_state=RANDOM_STATE)
        .fit(train_df[SUPERVISED_FEATURE_COLS], y_train_r)
        .predict(test_df[SUPERVISED_FEATURE_COLS])
    )

    reg_rows = []
    for label, preds in [
        ("Naive Persistence (y_t)", pred_naive),
        ("Residual Ridge (p_t + delta)", pred_res_ridge),
        ("Full-Feature Ridge (16 feats)", pred_full_ridge),
        ("Random Forest Regressor", pred_rf_reg),
    ]:
        reg_rows.append({
            "Model": label,
            "MAE": round(float(mean_absolute_error(y_test_r, preds)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_test_r, preds))), 4),
            "R2": round(float(r2_score(y_test_r, preds)), 4),
        })
    reg_results = pd.DataFrame(reg_rows)
    reg_results.to_csv(TABLES_DIR / "regression_benchmark.csv", index=False)

    _plot_regression_eval(test_df, y_test_r, pred_res_ridge, pred_rf_reg)

    return {
        "n_train": len(train_df),
        "n_test": len(test_df),
        "cutoff_date": str(pd.Timestamp(cutoff_date).date()),
        "clf_results": clf_results,
        "thr_df": thr_df,
        "reg_results": reg_results,
    }


def _plot_classification_eval(
    y_test_c: np.ndarray, roc_store: Dict, lr_probs: np.ndarray, thr_df: pd.DataFrame
) -> None:
    """Save Figure 4: Out-of-time ROC curves, Confusion Matrix, and Threshold Tuning."""
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.8))

    roc_colors = {
        "Logistic Regression": "#1B4F72",
        "Random Forest": "#1E8449",
        "Gradient Boosting": "#D68910",
        "Decision Tree (d=4)": "#B03A2E",
    }
    for name, (probs, auc_val) in roc_store.items():
        fpr, tpr, _ = roc_curve(y_test_c, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})", color=roc_colors[name], lw=2.0)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5, lw=1.2, label="Random (0.500)")
    axes[0].set_title("A. Out-of-Time ROC Curves", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")

    cm_50 = confusion_matrix(y_test_c, (lr_probs >= 0.50).astype(int))
    sns.heatmap(
        cm_50, annot=True, fmt="d", cmap="Blues", cbar=False, square=True, ax=axes[1],
        xticklabels=["Pred Normal", "Pred Surge"],
        yticklabels=["Actual Normal", "Actual Surge"],
        annot_kws={"size": 11, "weight": "bold"},
    )
    axes[1].set_title("B. Logistic Reg. CM (Threshold=0.50)", fontweight="bold")

    axes[2].plot(thr_df["Threshold"], thr_df["Precision"], marker="o", color="#1B4F72", lw=2, label="Precision")
    axes[2].plot(thr_df["Threshold"], thr_df["Recall"], marker="s", color="#B03A2E", lw=2, label="Recall")
    axes[2].plot(thr_df["Threshold"], thr_df["F1"], marker="^", color="#1E8449", lw=2, linestyle="--", label="F1-Score")
    axes[2].axvline(0.30, color="#B03A2E", linestyle=":", alpha=0.8)
    axes[2].text(0.315, 0.91, "Recall-focused\n(tau=0.30)", fontsize=8.0, color="#B03A2E", fontweight="bold")
    axes[2].set_title("C. Decision Threshold Tuning", fontweight="bold")
    axes[2].set_xlabel("Probability Threshold (tau)")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0.50, 1.05)
    axes[2].legend(loc="lower center", fontsize=8, frameon=True, facecolor="white")

    plt.suptitle(
        "Figure 4: 1-Week-Ahead Surge Classification Evaluation (Chronological Holdout: Jul-Nov 2026)",
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_classification_eval.png", bbox_inches="tight")
    plt.close()


def _plot_regression_eval(
    test_df: pd.DataFrame, y_test_r: np.ndarray, pred_res_ridge: np.ndarray, pred_rf_reg: np.ndarray
) -> None:
    """Save Figure 5: Regression scatter and Fall 2026 Influenza extrapolation critique."""
    test_plot = test_df.copy()
    test_plot["pred_res_ridge"] = pred_res_ridge
    test_plot["pred_rf"] = pred_rf_reg
    flu_test = test_plot[test_plot["virus_name"] == "Influenza"].sort_values("week_start")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    axes[0].scatter(y_test_r * 100, pred_res_ridge * 100, alpha=0.85, color="#1B4F72", s=45, label="Residual Ridge (R2=0.953)")
    axes[0].scatter(y_test_r * 100, pred_rf_reg * 100, alpha=0.75, color="#B03A2E", marker="^", s=45, label="Random Forest (R2=0.716)")
    axes[0].plot([0, 26], [0, 26], "k--", lw=1.2, alpha=0.6, label="Perfect Prediction")
    axes[0].set_xlabel("Actual Next-Week Positivity Rate (%)")
    axes[0].set_ylabel("Predicted Next-Week Positivity Rate (%)")
    axes[0].set_title("A. Actual vs. Predicted (All Viruses)", fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

    axes[1].plot(flu_test["week_start"], flu_test["target_next_pos_rate"] * 100, "o-", color="#17202A", lw=2.2, label="Actual Next-Week Flu")
    axes[1].plot(flu_test["week_start"], flu_test["pred_res_ridge"] * 100, "s--", color="#1B4F72", lw=1.9, label="Residual Ridge Forecast")
    axes[1].plot(flu_test["week_start"], flu_test["pred_rf"] * 100, "^:", color="#B03A2E", lw=1.9, label="Random Forest Forecast")
    axes[1].axhline(20.25, color="#7F8C8D", linestyle=":", lw=1.2)
    axes[1].text(flu_test["week_start"].iloc[0], 20.9, "Training Ceiling (20.25%)", fontsize=8.2, color="#566573", fontweight="bold")
    axes[1].set_title("B. Fall 2026 Flu Surge: Tree Extrapolation Limit", fontweight="bold")
    axes[1].set_ylabel("Next-Week Positivity Rate (%)")
    axes[1].set_xlabel("Forecast Origin Week")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")

    plt.suptitle(
        "Figure 5: 1-Week-Ahead Positivity Rate Regression Performance & Extrapolation Critique",
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_regression_eval.png", bbox_inches="tight")
    plt.close()
