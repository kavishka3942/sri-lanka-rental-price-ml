"""Shared feature engineering, grouped stratified splitting, and feature schema export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    AMENITY_COLUMNS,
    BOOLEAN_NUMERIC_COLUMNS,
    CV_FOLDS,
    DEFAULT_CATEGORICAL_VALUES,
    DEFAULT_NUMERIC_VALUES,
    NUMERIC_INFERENCE_COLUMNS,
    RANDOM_STATE,
    SCHEMA_VERSION,
    TARGET_COLUMN,
    get_feature_columns,
)
from src.data_validation import assert_no_leakage_in_features


def build_feature_dataframe(
    df: pd.DataFrame,
    include_source: bool = False,
) -> pd.DataFrame:
    """Transform a raw/validated DataFrame or inference record into the exact model feature matrix."""
    feature_order, cat_cols, _ = get_feature_columns(include_source=include_source)
    assert_no_leakage_in_features(feature_order)

    out = pd.DataFrame(index=df.index)

    for col in cat_cols:
        default_val = DEFAULT_CATEGORICAL_VALUES.get(col, "unknown")
        if col in df.columns:
            series = df[col].fillna(default_val).astype(str).str.strip()
            series = series.replace("", default_val)
        else:
            series = pd.Series(default_val, index=df.index, dtype="object")
        out[col] = series

    for col in AMENITY_COLUMNS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            out[col] = (vals > 0).astype(int)
        else:
            out[col] = 0

    for col in BOOLEAN_NUMERIC_COLUMNS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            out[col] = (vals > 0).astype(int)
        else:
            out[col] = int(DEFAULT_NUMERIC_VALUES.get(col, 0))

    base_num_cols = [c for c in NUMERIC_INFERENCE_COLUMNS if c != "amenity_count"]
    for col in base_num_cols:
        default_num = float(DEFAULT_NUMERIC_VALUES.get(col, 0.0))
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(default_num).astype(float)
            out[col] = vals
        else:
            out[col] = default_num

    # Always derive amenity_count identically from the 44 binary amenity indicators
    out["amenity_count"] = out[AMENITY_COLUMNS].sum(axis=1).astype(float)

    return out[feature_order]


def build_inference_frame(
    payload: dict[str, Any],
    feature_schema: dict[str, Any],
) -> pd.DataFrame:
    """Build a single-row DataFrame matching feature_schema.json exactly for API inference."""
    include_source = bool(feature_schema.get("include_source", False))
    expected_order = list(feature_schema["feature_order"])
    allowed = feature_schema.get("allowed_categories", {})
    defaults_cat = feature_schema.get("default_categorical_values", DEFAULT_CATEGORICAL_VALUES)

    record: dict[str, Any] = {}
    for col in feature_schema.get("categorical_columns", []):
        raw_val = str(payload.get(col) or defaults_cat.get(col, "unknown")).strip()
        if not raw_val:
            raw_val = defaults_cat.get(col, "unknown")
        # Normalize case-insensitively against known training categories when available
        known_vals = allowed.get(col)
        if known_vals:
            lookup = {v.lower(): v for v in known_vals}
            raw_val = lookup.get(raw_val.lower(), raw_val)
        record[col] = raw_val

    base_num = [c for c in NUMERIC_INFERENCE_COLUMNS if c != "amenity_count"]
    for col in base_num:
        record[col] = float(payload.get(col, DEFAULT_NUMERIC_VALUES.get(col, 0.0)))

    selected_amenities = set(payload.get("amenities") or [])
    for col in AMENITY_COLUMNS:
        if col in payload:
            record[col] = int(bool(payload[col]))
        else:
            record[col] = 1 if col in selected_amenities else 0

    record["is_short_term"] = int(bool(payload.get("is_short_term", 0)))

    df_single = build_feature_dataframe(pd.DataFrame([record]), include_source=include_source)
    if list(df_single.columns) != expected_order:
        raise ValueError(
            f"Feature order mismatch: expected {len(expected_order)} cols, got {list(df_single.columns)}"
        )
    return df_single


def make_rent_quantile_bins(y: pd.Series, n_bins: int = 10) -> pd.Series:
    """Create quantile bins of monthly_rent_lkr for stratified grouped splitting."""
    return pd.qcut(y.astype(float), q=n_bins, labels=False, duplicates="drop")


def create_grouped_train_test_split(
    df: pd.DataFrame,
    group_col: str = "near_dup_group_id",
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reserve 20% as untouched final test set using StratifiedGroupKFold (5 folds -> fold 0)."""
    from sklearn.model_selection import StratifiedGroupKFold

    bins = make_rent_quantile_bins(df[TARGET_COLUMN], n_bins=10)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, bins, groups=df[group_col]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Assert zero group overlap between train/val and untouched test set
    overlap = set(train_df[group_col]).intersection(set(test_df[group_col]))
    if overlap:
        raise RuntimeError(f"Group leakage detected across train/test split: {len(overlap)} groups")
    return train_df, test_df


def create_grouped_cv_splits(
    train_df: pd.DataFrame,
    group_col: str = "near_dup_group_id",
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate reproducible 3-fold StratifiedGroupKFold indices on the 80% training pool."""
    from sklearn.model_selection import StratifiedGroupKFold

    bins = make_rent_quantile_bins(train_df[TARGET_COLUMN], n_bins=10)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(cv.split(train_df, bins, groups=train_df[group_col]))


def export_feature_schema(
    train_df: pd.DataFrame,
    output_path: Path,
    include_source: bool = False,
) -> dict[str, Any]:
    """Build and persist artifacts/feature_schema.json from training data."""
    feature_order, cat_cols, num_cols = get_feature_columns(include_source=include_source)
    assert_no_leakage_in_features(feature_order)

    allowed_categories = {
        col: sorted(train_df[col].fillna("unknown").astype(str).unique().tolist())
        for col in cat_cols
    }

    schema = {
        "schema_version": SCHEMA_VERSION,
        "include_source": include_source,
        "feature_count": len(feature_order),
        "feature_order": feature_order,
        "categorical_columns": cat_cols,
        "numeric_columns": num_cols,
        "amenity_columns": AMENITY_COLUMNS,
        "boolean_columns": BOOLEAN_NUMERIC_COLUMNS,
        "derived_feature_rules": {
            "amenity_count": "Sum of all 44 binary amenity_* indicator columns.",
        },
        "default_categorical_values": {col: DEFAULT_CATEGORICAL_VALUES[col] for col in cat_cols},
        "default_numeric_values": DEFAULT_NUMERIC_VALUES,
        "unknown_category_behavior": (
            "Unseen categorical values are matched case-insensitively against allowed_categories; "
            "if still unseen, passed as raw string to CatBoost (which natively handles unseen string categories) "
            "or mapped to 'unknown' when blank."
        ),
        "allowed_categories": allowed_categories,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return schema
