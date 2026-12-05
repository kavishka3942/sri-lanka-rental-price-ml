"""Unit tests for dataset validation, leakage guards, and near-duplicate grouping."""

import numpy as np
import pandas as pd
import pytest

from src.config import get_feature_columns
from src.data_validation import (
    assert_no_leakage_in_features,
    compute_near_duplicate_group_ids,
    validate_and_prepare_dataset,
    verify_target_integrity,
)


def _sample_row(**overrides):
    feature_cols, cat_cols, num_cols = get_feature_columns(include_source=True)
    row = {
        "record_id": "rec-1",
        "source_file": "apartment_rentals_properties.csv",
        "listing_id": "lst-1",
        "monthly_rent_lkr": 150000.0,
        "log_monthly_rent_lkr": float(np.log1p(150000.0)),
        "has_description": 1,
        "description_length": 120,
        "feature_anomaly_count": 0,
        "posted_year": 2023,
        "posted_month": 5,
    }
    for col in cat_cols:
        row[col] = "unknown"
    row["property_type"] = "Apartment"
    row["district"] = "Colombo"
    row["location"] = "Colombo 5"
    row["furnishing_status"] = "furnished"
    row["source"] = "ikman_category"
    for col in num_cols:
        row[col] = 0.0
    row["bedrooms"] = 3.0
    row["bathrooms"] = 2.0
    row["floor_area_sqft"] = 1400.0
    row["amenity_hot_water"] = 1
    row["amenity_count"] = 1.0
    row.update(overrides)
    return row


def test_leakage_guard_rejects_target_and_ids():
    for forbidden in ["monthly_rent_lkr", "log_monthly_rent_lkr", "record_id", "listing_id", "source_file"]:
        with pytest.raises(ValueError, match="Leakage"):
            assert_no_leakage_in_features(["bedrooms", forbidden])


def test_leakage_guard_rejects_non_inference_columns():
    for col in ["description_length", "has_description", "feature_anomaly_count", "posted_year"]:
        with pytest.raises(ValueError, match="Leakage"):
            assert_no_leakage_in_features(["bedrooms", col])


def test_verify_target_integrity_detects_bad_log_target():
    df = pd.DataFrame([_sample_row(log_monthly_rent_lkr=1.0)])
    with pytest.raises(ValueError, match="diverges"):
        verify_target_integrity(df)


def test_validate_removes_exact_feature_duplicates_and_groups_near_dups():
    r1 = _sample_row(record_id="r1", listing_id="l1", floor_area_sqft=1400.0)
    r2 = _sample_row(record_id="r2", listing_id="l2", floor_area_sqft=1400.0)  # exact feature duplicate
    r3 = _sample_row(record_id="r3", listing_id="l3", floor_area_sqft=1405.0, bedrooms=3.0)  # near duplicate (rounds to 1400)
    r4 = _sample_row(record_id="r4", listing_id="l4", floor_area_sqft=2200.0, monthly_rent_lkr=320000.0, log_monthly_rent_lkr=float(np.log1p(320000.0)))

    df = pd.DataFrame([r1, r2, r3, r4])
    cleaned, report = validate_and_prepare_dataset(df)

    assert report["summary"]["raw_rows"] == 4
    assert report["summary"]["exact_feature_duplicates_removed"] == 1
    assert len(cleaned) == 3
    groups = compute_near_duplicate_group_ids(cleaned)
    assert groups.iloc[0] == groups.iloc[1]
    assert groups.iloc[0] != groups.iloc[2]
