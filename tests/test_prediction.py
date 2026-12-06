"""Contract tests for RentalPricePredictor (expm1 conversion, failures, schema mismatch)."""

import json

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor

from src.config import SCHEMA_VERSION, get_feature_columns
from src.features import build_feature_dataframe, export_feature_schema
from src.predict import ModelLoadError, RentalPricePredictor


def _create_dummy_artifacts(tmp_path, schema_version: str = SCHEMA_VERSION):
    feature_order, cat_cols, num_cols = get_feature_columns(include_source=False)
    rows = []
    for i in range(12):
        row = {
            "property_type": "Apartment" if i % 2 == 0 else "House",
            "district": "Colombo",
            "location": "Colombo 5",
            "furnishing_status": "furnished",
            "bedrooms": float((i % 3) + 1),
            "bathrooms": 2.0,
            "floor_area_sqft": float(1000 + i * 100),
            "land_perches": 0.0,
            "floor_number": 3.0,
            "car_parking_spaces": 1.0,
            "deposit_months": 2.0,
            "advance_months": 1.0,
            "lease_term_months": 12.0,
            "amenity_hot_water": 1,
            "is_short_term": 0,
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    X = build_feature_dataframe(df, include_source=False)
    y_log = np.log1p(145000.0 + np.arange(len(df), dtype=float) * 1000.0)

    model = CatBoostRegressor(iterations=15, depth=3, random_seed=42, allow_writing_files=False, verbose=False)
    model.fit(X, y_log, cat_features=cat_cols)
    model.save_model(str(tmp_path / "rental_catboost.cbm"))

    schema = export_feature_schema(df, tmp_path / "feature_schema.json", include_source=False)
    if schema_version != SCHEMA_VERSION:
        schema["schema_version"] = schema_version
        (tmp_path / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")

    metadata = {
        "model_name": "sri-lanka-rental-catboost",
        "model_version": "1",
        "mlflow_run_id": "test-run-id",
        "schema_version": schema_version,
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_predictor_applies_expm1_and_formats_lkr(tmp_path):
    _create_dummy_artifacts(tmp_path)
    predictor = RentalPricePredictor(artifacts_dir=tmp_path)
    result = predictor.predict(
        {
            "property_type": "Apartment",
            "district": "Colombo",
            "location": "Colombo 5",
            "furnishing_status": "furnished",
            "bedrooms": 2,
            "bathrooms": 2,
            "floor_area_sqft": 1200,
            "amenities": ["amenity_hot_water"],
        }
    )
    assert 130000 <= result.predicted_monthly_rent_lkr <= 170000
    assert result.currency == "LKR"
    assert result.formatted_prediction.startswith("LKR ")
    assert result.explanation is not None
    assert result.explanation["method"] == "CatBoost TreeSHAP"
    assert result.explanation["output_space"] == "log1p(monthly_rent_lkr)"
    assert abs(result.explanation["local_accuracy_error"]) < 1e-6
    assert 1 <= len(result.explanation["top_factors"]) <= 6
    assert {factor["direction"] for factor in result.explanation["top_factors"]} <= {
        "raises",
        "lowers",
    }


def test_predictor_can_skip_explanation(tmp_path):
    _create_dummy_artifacts(tmp_path)
    predictor = RentalPricePredictor(artifacts_dir=tmp_path)
    result = predictor.predict(
        {
            "property_type": "House",
            "district": "Colombo",
            "location": "Colombo 5",
            "furnishing_status": "furnished",
            "bedrooms": 3,
            "bathrooms": 2,
            "floor_area_sqft": 1400,
            "amenities": [],
        },
        include_explanation=False,
    )
    assert result.explanation is None


def test_predictor_raises_on_missing_model_file(tmp_path):
    with pytest.raises(ModelLoadError, match="Missing required model artifact"):
        RentalPricePredictor(artifacts_dir=tmp_path)


def test_predictor_raises_on_schema_version_mismatch(tmp_path):
    _create_dummy_artifacts(tmp_path, schema_version="wrong_schema_v99")
    with pytest.raises(ModelLoadError, match="Schema version mismatch"):
        RentalPricePredictor(artifacts_dir=tmp_path)
