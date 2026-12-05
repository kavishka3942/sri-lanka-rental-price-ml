"""Tests for feature building, grouped splitting, and training/inference parity."""

import numpy as np
import pandas as pd

from src.config import AMENITY_COLUMNS, TARGET_COLUMN, get_feature_columns
from src.data_validation import validate_and_prepare_dataset
from src.features import (
    build_feature_dataframe,
    build_inference_frame,
    create_grouped_cv_splits,
    create_grouped_train_test_split,
    export_feature_schema,
)


def _make_synthetic_dataset(n_rows: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    feature_cols, cat_cols, num_cols = get_feature_columns(include_source=True)
    for i in range(n_rows):
        rent = float(30000 + i * 5000 + rng.integers(0, 2000))
        row = {
            "record_id": f"rec-{i}",
            "source_file": "test.csv",
            "listing_id": f"lst-{i}",
            TARGET_COLUMN: rent,
            "log_monthly_rent_lkr": float(np.log1p(rent)),
            "has_description": 1,
            "description_length": 50,
            "feature_anomaly_count": 0,
            "posted_year": 2023,
            "posted_month": 4,
            "property_type": "Apartment" if i % 2 == 0 else "House",
            "district": "Colombo",
            "location": f"Colombo {(i % 5) + 1}",
            "furnishing_status": "furnished" if i % 3 == 0 else "unfurnished",
            "source": "ikman_category",
        }
        for col in num_cols:
            row[col] = 0.0
        row["bedrooms"] = float((i % 4) + 1)
        row["bathrooms"] = float((i % 3) + 1)
        row["floor_area_sqft"] = float(800 + (i % 10) * 150)
        row["amenity_hot_water"] = 1 if i % 2 == 0 else 0
        row["amenity_gym"] = 1 if i % 4 == 0 else 0
        row["amenity_count"] = float(row["amenity_hot_water"] + row["amenity_gym"])
        rows.append(row)
    return pd.DataFrame(rows)


def test_training_and_inference_feature_order_identical(tmp_path):
    df = _make_synthetic_dataset(40)
    cleaned, _ = validate_and_prepare_dataset(df)
    schema = export_feature_schema(cleaned, tmp_path / "feature_schema.json", include_source=False)

    X_train = build_feature_dataframe(cleaned, include_source=False)
    payload = {
        "property_type": "Apartment",
        "district": "Colombo",
        "location": "colombo 3",  # case-insensitive normalization test
        "furnishing_status": "furnished",
        "bedrooms": 3,
        "bathrooms": 2,
        "floor_area_sqft": 1500,
        "land_perches": 0,
        "floor_number": 5,
        "car_parking_spaces": 1,
        "deposit_months": 2,
        "advance_months": 1,
        "lease_term_months": 12,
        "is_short_term": False,
        "amenities": ["amenity_hot_water", "amenity_gym"],
    }
    X_infer = build_inference_frame(payload, schema)

    assert list(X_train.columns) == list(X_infer.columns) == schema["feature_order"]
    assert X_infer.loc[0, "location"] == "Colombo 3"
    assert X_infer.loc[0, "amenity_count"] == 2.0
    assert X_infer.loc[0, "amenity_hot_water"] == 1
    assert X_infer.loc[0, "amenity_swimming_pool"] == 0


def test_unseen_location_and_empty_amenities_handled(tmp_path):
    df = _make_synthetic_dataset(40)
    cleaned, _ = validate_and_prepare_dataset(df)
    schema = export_feature_schema(cleaned, tmp_path / "feature_schema.json", include_source=False)

    X_infer = build_inference_frame(
        {
            "property_type": "Apartment",
            "district": "Colombo",
            "location": "Unseen Imaginary Town",
            "amenities": [],
        },
        schema,
    )
    assert X_infer.loc[0, "location"] == "Unseen Imaginary Town"
    assert X_infer.loc[0, "amenity_count"] == 0.0
    assert int(X_infer[AMENITY_COLUMNS].sum(axis=1).iloc[0]) == 0


def test_grouped_split_prevents_group_leakage():
    df = _make_synthetic_dataset(60)
    # Force duplicate near-group rows with slightly perturbed floor_area_sqft
    dup = df.iloc[0:3].copy()
    dup["record_id"] = ["dup-0", "dup-1", "dup-2"]
    dup["listing_id"] = ["dupl-0", "dupl-1", "dupl-2"]
    dup["floor_area_sqft"] = dup["floor_area_sqft"] + 2.0  # still in same 25-sqft bin
    combined = pd.concat([df, dup], ignore_index=True)

    cleaned, _ = validate_and_prepare_dataset(combined)
    train_df, test_df = create_grouped_train_test_split(cleaned)

    assert len(set(train_df["near_dup_group_id"]).intersection(set(test_df["near_dup_group_id"]))) == 0
    cv_splits = create_grouped_cv_splits(train_df)
    assert len(cv_splits) == 3
    for tr_idx, va_idx in cv_splits:
        tr_groups = set(train_df.iloc[tr_idx]["near_dup_group_id"])
        va_groups = set(train_df.iloc[va_idx]["near_dup_group_id"])
        assert len(tr_groups.intersection(va_groups)) == 0
