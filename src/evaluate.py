"""Regression evaluation metrics, slice stability analysis, latency measurement, and plots."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from src.config import TARGET_COLUMN


def compute_regression_metrics(
    y_true_lkr: np.ndarray,
    y_pred_log: np.ndarray,
) -> dict[str, float]:
    """Inverse-transform log1p predictions via expm1 and compute all LKR & log-space metrics."""
    y_true = np.asarray(y_true_lkr, dtype=float)
    y_pred_lkr = np.clip(np.expm1(np.asarray(y_pred_log, dtype=float)), 0.0, None)

    mae = float(mean_absolute_error(y_true, y_pred_lkr))
    rmse = float(root_mean_squared_error(y_true, y_pred_lkr))
    med_ae = float(median_absolute_error(y_true, y_pred_lkr))
    rmsle = float(root_mean_squared_error(np.log1p(y_true), np.log1p(y_pred_lkr)))
    r2 = float(r2_score(y_true, y_pred_lkr))

    return {
        "test_mae_lkr": round(mae, 2),
        "test_rmse_lkr": round(rmse, 2),
        "test_median_ae_lkr": round(med_ae, 2),
        "test_rmsle": round(rmsle, 5),
        "test_r2": round(r2, 5),
    }


def measure_prediction_latency_ms(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    sample_df: pd.DataFrame,
    repeats: int = 30,
) -> float:
    """Measure median single-row prediction latency in milliseconds."""
    single_row = sample_df.iloc[[0]].copy()
    # Warm up once
    _ = predict_fn(single_row)
    timings_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict_fn(single_row)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(timings_ms)), 3)


def compute_segment_stability(
    test_df: pd.DataFrame,
    y_pred_log: np.ndarray,
) -> dict[str, Any]:
    """Evaluate error stability across top districts, price bands, and property types."""
    y_true = test_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_pred = np.clip(np.expm1(np.asarray(y_pred_log, dtype=float)), 0.0, None)
    abs_err = np.abs(y_true - y_pred)

    frame = pd.DataFrame({
        "district": test_df["district"].astype(str),
        "property_type": test_df["property_type"].astype(str),
        "y_true": y_true,
        "y_pred": y_pred,
        "abs_err": abs_err,
    })

    # District breakdown (top 6 + Other)
    top_districts = frame["district"].value_counts().head(6).index.tolist()
    frame["district_group"] = np.where(frame["district"].isin(top_districts), frame["district"], "Other")
    district_stats = {}
    for name, grp in frame.groupby("district_group"):
        district_stats[str(name)] = {
            "count": int(len(grp)),
            "mae_lkr": round(float(grp["abs_err"].mean()), 2),
            "median_ae_lkr": round(float(grp["abs_err"].median()), 2),
        }

    # Price band breakdown
    bins = [0, 50_000, 150_000, 500_000, float("inf")]
    labels = ["<50k LKR", "50k-150k LKR", "150k-500k LKR", ">500k LKR"]
    frame["price_band"] = pd.cut(frame["y_true"], bins=bins, labels=labels, right=False)
    band_stats = {}
    for name, grp in frame.groupby("price_band", observed=False):
        band_stats[str(name)] = {
            "count": int(len(grp)),
            "mae_lkr": round(float(grp["abs_err"].mean()), 2) if len(grp) else 0.0,
            "median_ae_lkr": round(float(grp["abs_err"].median()), 2) if len(grp) else 0.0,
        }

    # Property type breakdown (top 6 + Other)
    top_types = frame["property_type"].value_counts().head(6).index.tolist()
    frame["type_group"] = np.where(frame["property_type"].isin(top_types), frame["property_type"], "Other")
    type_stats = {}
    for name, grp in frame.groupby("type_group"):
        type_stats[str(name)] = {
            "count": int(len(grp)),
            "mae_lkr": round(float(grp["abs_err"].mean()), 2),
            "median_ae_lkr": round(float(grp["abs_err"].median()), 2),
        }

    return {
        "by_district": district_stats,
        "by_price_band": band_stats,
        "by_property_type": type_stats,
    }


def generate_evaluation_plots(
    y_true_lkr: np.ndarray,
    y_pred_log: np.ndarray,
    feature_names: list[str],
    feature_importances: np.ndarray | None,
    comparison_df: pd.DataFrame,
    segment_stats: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate actual-vs-predicted, residual, feature-importance, and comparison plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    created: list[Path] = []

    y_true_log = np.log1p(np.asarray(y_true_lkr, dtype=float))
    y_pred_log_arr = np.asarray(y_pred_log, dtype=float)
    residuals_log = y_true_log - y_pred_log_arr

    # 1. Actual vs Predicted (log scale)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(y_true_log, y_pred_log_arr, alpha=0.2, s=12, color="#2563eb", edgecolors="none")
    lims = [min(y_true_log.min(), y_pred_log_arr.min()), max(y_true_log.max(), y_pred_log_arr.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal prediction")
    ax.set_xlabel("Actual log1p(monthly_rent_lkr)")
    ax.set_ylabel("Predicted log1p(monthly_rent_lkr)")
    ax.set_title("Actual vs Predicted Monthly Rent (Log Scale)")
    ax.legend()
    p1 = figures_dir / "actual_vs_predicted.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1)

    # 2. Residual Plot
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(y_pred_log_arr, residuals_log, alpha=0.2, s=12, color="#0d9488", edgecolors="none")
    ax.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Predicted log1p(monthly_rent_lkr)")
    ax.set_ylabel("Residual (Actual - Predicted, log scale)")
    ax.set_title("Residuals vs Predicted Values")
    p2 = figures_dir / "residual_plot.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2)

    # 3. Feature Importance (top 20)
    if feature_importances is not None and len(feature_importances) == len(feature_names):
        imp_df = (
            pd.DataFrame({"feature": feature_names, "importance": feature_importances})
            .sort_values("importance", ascending=False)
            .head(20)
            .iloc[::-1]
        )
        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        ax.barh(imp_df["feature"], imp_df["importance"], color="#4f46e5")
        ax.set_xlabel("Importance")
        ax.set_title("Top 20 Feature Importances (Selected CatBoost Model)")
        p3 = figures_dir / "feature_importance.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        created.append(p3)

    # 4. Model Comparison (Test MAE & RMSLE)
    if not comparison_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        plot_df = comparison_df.sort_values("test_mae_lkr", ascending=True)
        axes[0].barh(plot_df["run_name"], plot_df["test_mae_lkr"], color="#2563eb")
        axes[0].set_xlabel("Test MAE (LKR)")
        axes[0].set_title("Model Comparison — Test MAE (Lower is Better)")

        axes[1].barh(plot_df["run_name"], plot_df["test_rmsle"], color="#059669")
        axes[1].set_xlabel("Test RMSLE")
        axes[1].set_title("Model Comparison — Test RMSLE (Lower is Better)")

        p4 = figures_dir / "model_comparison.png"
        fig.tight_layout()
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        created.append(p4)

    # 5. Segment Stability (District & Price Band Median AE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    dist_df = pd.DataFrame.from_dict(segment_stats["by_district"], orient="index").sort_values("median_ae_lkr")
    axes[0].barh(dist_df.index, dist_df["median_ae_lkr"], color="#7c3aed")
    axes[0].set_xlabel("Median Absolute Error (LKR)")
    axes[0].set_title("Error by District")

    band_df = pd.DataFrame.from_dict(segment_stats["by_price_band"], orient="index")
    axes[1].bar(band_df.index, band_df["median_ae_lkr"], color="#ea580c")
    axes[1].set_ylabel("Median Absolute Error (LKR)")
    axes[1].set_title("Error by Rent Price Band")
    axes[1].tick_params(axis="x", rotation=15)

    p5 = figures_dir / "segment_stability.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    created.append(p5)

    return created
