"""Generate reproducible global and local CatBoost TreeSHAP report artefacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import Pool

from src.config import ARTIFACTS_DIR, DEFAULT_FEATURES_DATA_PATH, REPORTS_DIR
from src.features import build_feature_dataframe
from src.predict import RentalPricePredictor


def _group_shap(feature_names: list[str], values: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Combine the 44 amenity flags and amenity_count into one additive SHAP group."""
    grouped: dict[str, np.ndarray] = {}
    for index, name in enumerate(feature_names):
        group = "amenities_combined" if name.startswith("amenity_") else name
        if group not in grouped:
            grouped[group] = np.zeros(values.shape[0], dtype=float)
        grouped[group] += values[:, index]
    return list(grouped), np.column_stack(list(grouped.values()))


def generate_shap_report(
    data_path: Path = DEFAULT_FEATURES_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    sample_size: int = 500,
    random_state: int = 42,
) -> dict:
    predictor = RentalPricePredictor(artifacts_dir=artifacts_dir)
    raw = pd.read_csv(data_path)
    sample = raw.sample(n=min(sample_size, len(raw)), random_state=random_state)
    features = build_feature_dataframe(
        sample,
        include_source=bool(predictor.feature_schema.get("include_source", False)),
    )
    pool = Pool(
        features,
        cat_features=list(predictor.feature_schema.get("categorical_columns", [])),
    )
    shap_with_base = np.asarray(predictor.model.get_feature_importance(pool, type="ShapValues"))
    shap_values = shap_with_base[:, :-1]
    base_values = shap_with_base[:, -1]
    names, grouped = _group_shap(list(features.columns), shap_values)

    output_dir = reports_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    mean_abs = np.mean(np.abs(grouped), axis=0)
    order = np.argsort(mean_abs)[::-1]
    top = order[:15][::-1]
    labels = [names[i].replace("_", " ").title() for i in top]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(labels, mean_abs[top], color="#0f766e")
    ax.set_xlabel("Mean absolute SHAP value (log1p rent)")
    ax.set_title("Global CatBoost TreeSHAP Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    global_path = output_dir / "shap_global_importance.png"
    fig.savefig(global_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    example_index = int(np.argmax(np.sum(np.abs(grouped), axis=1)))
    local_order = np.argsort(np.abs(grouped[example_index]))[::-1][:10][::-1]
    local_values = grouped[example_index, local_order]
    local_labels = [names[i].replace("_", " ").title() for i in local_order]
    colors = ["#0f766e" if value >= 0 else "#dc2626" for value in local_values]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(local_labels, local_values, color=colors)
    ax.axvline(0, color="#334155", linewidth=0.8)
    ax.set_xlabel("SHAP contribution (log1p rent)")
    ax.set_title("Local TreeSHAP Explanation - Representative Listing")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    local_path = output_dir / "shap_local_example.png"
    fig.savefig(local_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "method": "CatBoost TreeSHAP",
        "output_space": "log1p(monthly_rent_lkr)",
        "sample_size": int(len(features)),
        "random_state": random_state,
        "mean_base_value_log": float(np.mean(base_values)),
        "global_importance": [
            {"feature": names[i], "mean_abs_shap": round(float(mean_abs[i]), 8)}
            for i in order
        ],
        "figures": {
            "global_importance": str(global_path),
            "local_example": str(local_path),
        },
    }
    summary_path = reports_dir / "shap_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_FEATURES_DATA_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--sample-size", type=int, default=500)
    args = parser.parse_args()
    summary = generate_shap_report(
        data_path=args.data,
        artifacts_dir=args.artifacts_dir,
        reports_dir=args.reports_dir,
        sample_size=args.sample_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
