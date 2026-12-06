"""API integration and contract tests covering validation, endpoints, and failure modes."""

import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from fastapi.testclient import TestClient

from api.main import create_app
from src.config import SCHEMA_VERSION, get_feature_columns
from src.features import build_feature_dataframe, export_feature_schema


def _build_test_artifacts(tmp_path, schema_version: str = SCHEMA_VERSION):
    _, cat_cols, _ = get_feature_columns(include_source=False)
    rows = []
    for i in range(16):
        rows.append(
            {
                "property_type": "Apartment" if i % 2 == 0 else "House",
                "district": "Colombo" if i % 3 != 0 else "Gampaha",
                "location": "Colombo 5" if i % 2 == 0 else "Nugegoda",
                "furnishing_status": "furnished",
                "bedrooms": float((i % 4) + 1),
                "bathrooms": 2.0,
                "floor_area_sqft": float(900 + i * 100),
                "land_perches": 0.0,
                "floor_number": 3.0,
                "car_parking_spaces": 1.0,
                "deposit_months": 2.0,
                "advance_months": 1.0,
                "lease_term_months": 12.0,
                "amenity_hot_water": 1,
                "amenity_gym": 1 if i % 2 == 0 else 0,
                "is_short_term": 0,
            }
        )
    df = pd.DataFrame(rows)
    X = build_feature_dataframe(df, include_source=False)
    y_log = np.log1p(120000.0 + np.arange(len(df), dtype=float) * 8000.0)

    model = CatBoostRegressor(
        iterations=20,
        depth=3,
        random_seed=42,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(X, y_log, cat_features=cat_cols)
    model.save_model(str(tmp_path / "rental_catboost.cbm"))

    schema = export_feature_schema(df, tmp_path / "feature_schema.json", include_source=False)
    if schema_version != SCHEMA_VERSION:
        schema["schema_version"] = schema_version
        (tmp_path / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")

    metadata = {
        "model_name": "sri-lanka-rental-catboost",
        "model_version": "1",
        "mlflow_run_id": "test-run-123",
        "dataset_version": "rental-features-v1",
        "dataset_url": "https://example.com/dataset",
        "git_commit": "abc1234",
        "target": "monthly_rent_lkr",
        "target_transform": "log1p",
        "schema_version": schema_version,
        "test_mae_lkr": 15000.0,
        "test_rmse_lkr": 22000.0,
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def _valid_payload():
    return {
        "property_type": "Apartment",
        "district": "Colombo",
        "location": "Colombo 5",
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


def test_health_and_model_info_endpoints(tmp_path):
    _build_test_artifacts(tmp_path)
    app = create_app(artifacts_dir=tmp_path)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["model_loaded"] is True
        assert body["status"] == "healthy"
        assert body["schema_version"] == SCHEMA_VERSION

        info = client.get("/model-info")
        assert info.status_code == 200
        assert info.json()["mlflow_run_id"] == "test-run-123"
        assert "supported_amenities" in info.json()
        assert info.json()["explainability"]["method"] == "CatBoost TreeSHAP"


def test_predict_valid_request(tmp_path):
    _build_test_artifacts(tmp_path)
    app = create_app(artifacts_dir=tmp_path)
    with TestClient(app) as client:
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 200
        data = resp.json()
        assert data["predicted_monthly_rent_lkr"] > 0
        assert data["currency"] == "LKR"
        assert data["formatted_prediction"].startswith("LKR ")
        assert data["explanation"]["method"] == "CatBoost TreeSHAP"
        assert data["explanation"]["top_factors"]


def test_predict_can_disable_explanation(tmp_path):
    _build_test_artifacts(tmp_path)
    app = create_app(artifacts_dir=tmp_path)
    payload = _valid_payload()
    payload["include_explanation"] = False
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        assert resp.json()["explanation"] is None


def test_predict_missing_required_field_returns_422(tmp_path):
    _build_test_artifacts(tmp_path)
    app = create_app(artifacts_dir=tmp_path)
    payload = _valid_payload()
    del payload["location"]
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422


def test_predict_negative_bedrooms_or_floor_area_returns_422(tmp_path):
    _build_test_artifacts(tmp_path)
    app = create_app(artifacts_dir=tmp_path)
    with TestClient(app) as client:
        p1 = _valid_payload()
        p1["bedrooms"] = -1
        assert client.post("/predict", json=p1).status_code == 422

        p2 = _valid_payload()
        p2["floor_area_sqft"] = -250
        assert client.post("/predict", json=p2).status_code == 422


def test_predict_unknown_location_and_empty_amenities(tmp_path):
    _build_test_artifacts(tmp_path)
    app = create_app(artifacts_dir=tmp_path)
    payload = _valid_payload()
    payload["location"] = "Unknown Remote Village XYZ"
    payload["amenities"] = []
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        assert resp.json()["predicted_monthly_rent_lkr"] > 0


def test_predict_rejects_invalid_amenity_name(tmp_path):
    _build_test_artifacts(tmp_path)
    app = create_app(artifacts_dir=tmp_path)
    payload = _valid_payload()
    payload["amenities"] = ["amenity_nonexistent_fake"]
    with TestClient(app) as client:
        assert client.post("/predict", json=payload).status_code == 422


def test_model_load_failure_and_schema_mismatch_return_503(tmp_path):
    # Missing artifacts -> 503 without exposing secrets
    app_missing = create_app(artifacts_dir=tmp_path / "does_not_exist")
    with TestClient(app_missing) as client:
        h = client.get("/health")
        assert h.status_code == 503
        assert h.json()["model_loaded"] is False
        p = client.post("/predict", json=_valid_payload())
        assert p.status_code == 503

    # Schema mismatch -> 503
    bad_dir = tmp_path / "bad_schema"
    bad_dir.mkdir()
    _build_test_artifacts(bad_dir, schema_version="mismatched_v99")
    app_mismatch = create_app(artifacts_dir=bad_dir)
    with TestClient(app_mismatch) as client:
        h = client.get("/health")
        assert h.status_code == 503
        assert h.json()["model_loaded"] is False
