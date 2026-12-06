"""Phase 8 tests: split reproducibility, fold-safe encoding, candidate loading, SHAP, and parity."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from api.schemas import RentalPredictionResponse
from src.candidate_predictor import CandidateRentalPredictor, FoldSafeCategoricalEncoder
from src.config import SCHEMA_VERSION, TARGET_COLUMN, get_feature_columns
from src.data_validation import validate_and_prepare_dataset
from src.features import (
    build_feature_dataframe,
    create_grouped_cv_splits,
    create_grouped_train_test_split,
    export_feature_schema,
)
from src.predict import ModelLoadError


def _synthetic_listings(n: int = 45) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    _, _, num_cols = get_feature_columns(include_source=True)
    rows = []
    for i in range(n):
        rent = float(40000 + i * 6000 + rng.integers(0, 1500))
        row = {
            "record_id": f"r-{i}",
            "source_file": "test.csv",
            "listing_id": f"l-{i}",
            TARGET_COLUMN: rent,
            "log_monthly_rent_lkr": float(np.log1p(rent)),
            "has_description": 1,
            "description_length": 80,
            "feature_anomaly_count": 0,
            "posted_year": 2024,
            "posted_month": 6,
            "property_type": "Apartment" if i % 2 == 0 else "House",
            "district": "Colombo" if i % 3 != 0 else "Kandy",
            "location": f"Colombo {(i % 6) + 1}",
            "furnishing_status": "furnished" if i % 2 == 0 else "unfurnished",
            "source": "ikman_category",
        }
        for col in num_cols:
            row[col] = 0.0
        row["bedrooms"] = float((i % 4) + 1)
        row["bathrooms"] = float((i % 3) + 1)
        row["floor_area_sqft"] = float(800 + (i % 8) * 120)
        row["amenity_hot_water"] = 1 if i % 2 == 0 else 0
        row["amenity_gym"] = 1 if i % 3 == 0 else 0
        row["amenity_count"] = float(row["amenity_hot_water"] + row["amenity_gym"])
        rows.append(row)
    return pd.DataFrame(rows)


def test_split_reproducibility_and_zero_group_overlap():
    raw = _synthetic_listings(60)
    cleaned1, _ = validate_and_prepare_dataset(raw, include_source_in_dedup=False)
    cleaned2, _ = validate_and_prepare_dataset(raw, include_source_in_dedup=False)

    tr1, te1 = create_grouped_train_test_split(cleaned1, random_state=42)
    tr2, te2 = create_grouped_train_test_split(cleaned2, random_state=42)
    assert tr1["record_id"].tolist() == tr2["record_id"].tolist()
    assert te1["record_id"].tolist() == te2["record_id"].tolist()
    assert set(tr1["near_dup_group_id"]).isdisjoint(set(te1["near_dup_group_id"]))

    cv1 = create_grouped_cv_splits(tr1, n_splits=3, random_state=42)
    cv2 = create_grouped_cv_splits(tr2, n_splits=3, random_state=42)
    for (a_tr, a_va), (b_tr, b_va) in zip(cv1, cv2, strict=True):
        assert np.array_equal(a_tr, b_tr)
        assert np.array_equal(a_va, b_va)
        assert set(tr1.iloc[a_tr]["near_dup_group_id"]).isdisjoint(set(tr1.iloc[a_va]["near_dup_group_id"]))


def test_fold_safe_categorical_encoder_handles_unseen_and_aligns_dtypes():
    raw = _synthetic_listings(30)
    cleaned, _ = validate_and_prepare_dataset(raw, include_source_in_dedup=False)
    _, cat_cols, _ = get_feature_columns(include_source=False)
    X = build_feature_dataframe(cleaned, include_source=False)

    tr = X.iloc[:20].copy()
    va = X.iloc[20:].copy()
    va.iloc[0, va.columns.get_loc("location")] = "Completely Unseen Village"
    va.iloc[1, va.columns.get_loc("property_type")] = "Castle"

    enc = FoldSafeCategoricalEncoder(cat_cols=cat_cols, as_int=False)
    X_tr = enc.fit_transform(tr)
    X_va = enc.transform(va)

    for col in cat_cols:
        assert X_tr[col].dtype == X_va[col].dtype
        assert 0 in X_tr[col].cat.categories
    assert int(X_va.iloc[0]["location"]) == 0
    assert int(X_va.iloc[1]["property_type"]) == 0


def _create_lgbm_candidate_dir(tmp_path):
    raw = _synthetic_listings(36)
    cleaned, _ = validate_and_prepare_dataset(raw, include_source_in_dedup=False)
    _, cat_cols, _ = get_feature_columns(include_source=False)
    X = build_feature_dataframe(cleaned, include_source=False)
    y_log = np.log1p(cleaned[TARGET_COLUMN].to_numpy(dtype=float))

    enc = FoldSafeCategoricalEncoder(cat_cols=cat_cols, as_int=False)
    X_enc = enc.fit_transform(X)
    model = LGBMRegressor(
        n_estimators=25,
        learning_rate=0.1,
        num_leaves=7,
        min_child_samples=3,
        random_state=42,
        verbosity=-1,
    )
    model.fit(X_enc, y_log)

    joblib.dump({"encoder": enc, "model": model, "cat_cols": cat_cols}, tmp_path / "rental_lightgbm.joblib")
    export_feature_schema(cleaned, tmp_path / "feature_schema.json", include_source=False)
    meta = {
        "model_name": "sri-lanka-rental-lightgbm",
        "model_family": "lightgbm",
        "model_version": "2.0.0-rc1",
        "artifact_filename": "rental_lightgbm.joblib",
        "schema_version": SCHEMA_VERSION,
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def test_candidate_lightgbm_predictor_shap_deterministic_and_unseen(tmp_path):
    _create_lgbm_candidate_dir(tmp_path)
    predictor = CandidateRentalPredictor(tmp_path)

    payload = {
        "property_type": "Apartment",
        "district": "Colombo",
        "location": "Unseen Future Township",
        "furnishing_status": "furnished",
        "bedrooms": 3,
        "bathrooms": 2,
        "floor_area_sqft": 1400,
        "amenities": ["amenity_hot_water", "amenity_gym"],
    }
    res1 = predictor.predict(payload, include_explanation=True)
    res2 = predictor.predict(payload, include_explanation=True)

    assert res1.predicted_monthly_rent_lkr == res2.predicted_monthly_rent_lkr
    assert res1.predicted_monthly_rent_lkr > 0
    assert res1.explanation is not None
    assert res1.explanation["method"] == "LightGBM TreeSHAP"
    assert abs(res1.explanation["local_accuracy_error"]) < 1e-6
    assert res1.explanation["top_factors"]

    # Check compatibility with API response contract when CatBoost literal is swapped
    d = res1.to_dict()
    d["explanation"]["method"] = "CatBoost TreeSHAP"
    validated = RentalPredictionResponse(**d)
    assert validated.predicted_monthly_rent_lkr == res1.predicted_monthly_rent_lkr


def test_real_candidate_and_production_artifact_integrity():
    from pathlib import Path
    from fastapi.testclient import TestClient
    from api.main import create_app
    from src.predict import RentalPricePredictor

    prod_dir = Path("artifacts")
    if (prod_dir / "rental_lightgbm.joblib").exists():
        prod = RentalPricePredictor(prod_dir)
        r = prod.predict({
            "property_type": "Apartment",
            "district": "Colombo",
            "location": "Colombo 5",
            "furnishing_status": "furnished",
            "bedrooms": 3,
            "bathrooms": 2,
            "floor_area_sqft": 1500,
        })
        assert r.predicted_monthly_rent_lkr > 0
        assert r.explanation is not None
        assert r.explanation["method"] == "LightGBM TreeSHAP"
        assert abs(r.explanation["local_accuracy_error"]) < 1e-6

        app = create_app(artifacts_dir=prod_dir)
        with TestClient(app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["model_version"] == "2.0.0"
            info = client.get("/model-info")
            assert info.status_code == 200
            assert info.json()["explainability"]["method"] == "LightGBM TreeSHAP"
            pred = client.post("/predict", json={
                "property_type": "House",
                "district": "Colombo",
                "location": "Nugegoda",
                "furnishing_status": "unfurnished",
                "bedrooms": 3,
                "bathrooms": 2,
                "floor_area_sqft": 1800,
                "amenities": ["amenity_hot_water", "amenity_garage"],
            })
            assert pred.status_code == 200
            body = pred.json()
            assert body["predicted_monthly_rent_lkr"] > 0
            assert body["explanation"]["method"] == "LightGBM TreeSHAP"

    backup_v1 = Path("artifacts/backups/catboost_v1")
    if (backup_v1 / "rental_catboost.cbm").exists():
        cb_prod = RentalPricePredictor(backup_v1)
        r_cb = cb_prod.predict({
            "property_type": "Apartment",
            "district": "Colombo",
            "location": "Colombo 5",
            "furnishing_status": "furnished",
            "bedrooms": 3,
            "bathrooms": 2,
            "floor_area_sqft": 1500,
        })
        assert r_cb.predicted_monthly_rent_lkr > 0
        assert r_cb.explanation["method"] == "CatBoost TreeSHAP"
        assert abs(r_cb.explanation["local_accuracy_error"]) < 1e-6

    cand_dir = Path("artifacts/candidates/lightgbm_v2")
    if cand_dir.exists():
        cand = CandidateRentalPredictor(cand_dir)
        payload = {
            "property_type": "House",
            "district": "Colombo",
            "location": "Unseen Future Suburb",
            "furnishing_status": "unfurnished",
            "bedrooms": 3,
            "bathrooms": 2,
            "floor_area_sqft": 1800,
            "amenities": ["amenity_hot_water", "amenity_garage"],
        }
        r1 = cand.predict(payload, include_explanation=True)
        r2 = cand.predict(payload, include_explanation=True)
        assert r1.predicted_monthly_rent_lkr == r2.predicted_monthly_rent_lkr
        assert r1.predicted_monthly_rent_lkr > 0
        assert r1.explanation is not None
        assert abs(r1.explanation["local_accuracy_error"]) < 1e-6


def test_candidate_predictor_raises_on_missing_or_schema_mismatch(tmp_path):
    with pytest.raises(ModelLoadError, match="Missing required candidate artifact"):
        CandidateRentalPredictor(tmp_path)

    _create_lgbm_candidate_dir(tmp_path)
    schema = json.loads((tmp_path / "feature_schema.json").read_text(encoding="utf-8"))
    schema["schema_version"] = "wrong_v999"
    (tmp_path / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(ModelLoadError, match="Schema version mismatch"):
        CandidateRentalPredictor(tmp_path)
