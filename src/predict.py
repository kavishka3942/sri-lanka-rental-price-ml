"""Production inference loader and predictor (no MLflow/AWS runtime dependency)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from catboost import CatBoostRegressor, Pool

from src.config import ARTIFACTS_DIR, SCHEMA_VERSION
from src.features import build_inference_frame


class ModelLoadError(RuntimeError):
    """Raised when production model artifacts are missing or incompatible."""


@dataclass
class PredictionResult:
    predicted_monthly_rent_lkr: int
    formatted_prediction: str
    model_name: str
    model_version: str
    currency: str = "LKR"
    explanation: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_monthly_rent_lkr": self.predicted_monthly_rent_lkr,
            "formatted_prediction": self.formatted_prediction,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "currency": self.currency,
            "explanation": self.explanation,
        }


class RentalPricePredictor:
    """Loads the exported model (LightGBM or CatBoost) and schema once for low-latency prediction."""

    def __init__(
        self,
        artifacts_dir: Path = ARTIFACTS_DIR,
        expected_schema_version: str = SCHEMA_VERSION,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        schema_path = self.artifacts_dir / "feature_schema.json"
        metadata_path = self.artifacts_dir / "model_metadata.json"

        for path in (schema_path, metadata_path):
            if not path.exists():
                raise ModelLoadError(f"Missing required model artifact: {path}")

        try:
            self.feature_schema: dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8"))
            self.model_metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelLoadError(f"Failed to parse model JSON artifacts: {exc}") from exc

        actual_schema_version = self.feature_schema.get("schema_version")
        if actual_schema_version != expected_schema_version:
            raise ModelLoadError(
                f"Schema version mismatch: expected '{expected_schema_version}', "
                f"got '{actual_schema_version}'"
            )

        self.model_family = str(self.model_metadata.get("model_family", "catboost")).lower()
        self.encoder = None

        if self.model_family == "lightgbm":
            artifact_name = str(self.model_metadata.get("artifact_filename", "rental_lightgbm.joblib"))
            model_path = self.artifacts_dir / artifact_name
            if not model_path.exists():
                raise ModelLoadError(f"Missing required model artifact: {model_path}")
            try:
                bundle = joblib.load(model_path)
                if isinstance(bundle, dict) and "model" in bundle:
                    self.encoder = bundle.get("encoder")
                    self.model = bundle["model"]
                else:
                    self.model = bundle
            except Exception as exc:
                raise ModelLoadError(f"Failed to load LightGBM model from {model_path}: {exc}") from exc
            self.explainability_method = "LightGBM TreeSHAP"
        else:
            artifact_name = str(self.model_metadata.get("artifact_filename", "rental_catboost.cbm"))
            model_path = self.artifacts_dir / artifact_name
            if not model_path.exists():
                raise ModelLoadError(f"Missing required model artifact: {model_path}")
            try:
                model = CatBoostRegressor()
                model.load_model(str(model_path))
                self.model = model
            except Exception as exc:
                raise ModelLoadError(f"Failed to load CatBoost model from {model_path}: {exc}") from exc
            self.explainability_method = "CatBoost TreeSHAP"

    @staticmethod
    def _feature_label(name: str) -> str:
        labels = {
            "property_type": "Property type",
            "district": "District",
            "location": "Location",
            "furnishing_status": "Furnishing status",
            "floor_area_sqft": "Floor area",
            "land_perches": "Land size",
            "car_parking_spaces": "Parking spaces",
            "lease_term_months": "Minimum lease",
            "is_short_term": "Short-term rental",
            "amenities": "Amenities (combined)",
        }
        return labels.get(name, name.replace("_", " ").title())

    @staticmethod
    def _display_value(name: str, value: Any, selected_amenities: int) -> str:
        if name == "amenities":
            return f"{selected_amenities} selected"
        if isinstance(value, (np.bool_, bool)):
            return "Yes" if bool(value) else "No"
        if isinstance(value, (np.integer, int)):
            return f"{int(value):,}"
        if isinstance(value, (np.floating, float)):
            number = float(value)
            return f"{number:,.0f}" if number.is_integer() else f"{number:,.2f}"
        return str(value)

    def _build_explanation_payload(
        self,
        raw_features,
        contributions: np.ndarray,
        base_value_log: float,
        pred_log: float,
    ) -> dict[str, Any]:
        """Aggregate amenity flags into one readable factor and format exact TreeSHAP payload."""
        feature_names = list(raw_features.columns)
        grouped: dict[str, float] = {}
        grouped_values: dict[str, Any] = {}
        amenity_columns = list(self.feature_schema.get("amenity_columns", []))
        selected_amenities = int(
            sum(int(raw_features.iloc[0][name]) for name in amenity_columns if name in raw_features)
        )
        for name, shap_value in zip(feature_names, contributions, strict=True):
            group = "amenities" if name.startswith("amenity_") else name
            grouped[group] = grouped.get(group, 0.0) + float(shap_value)
            if group == "amenities":
                grouped_values[group] = selected_amenities
            else:
                grouped_values[group] = raw_features.iloc[0][name]

        ranked = sorted(grouped.items(), key=lambda item: abs(item[1]), reverse=True)
        factors = []
        for name, shap_value in ranked[:6]:
            factors.append(
                {
                    "feature": name,
                    "label": self._feature_label(name),
                    "value": self._display_value(name, grouped_values[name], selected_amenities),
                    "shap_value_log": round(shap_value, 6),
                    "direction": "raises" if shap_value >= 0 else "lowers",
                    "approximate_percent_change": round(float(np.expm1(shap_value) * 100.0), 2),
                }
            )

        reconstructed_log = base_value_log + float(sum(grouped.values()))
        return {
            "method": self.explainability_method,
            "output_space": "log1p(monthly_rent_lkr)",
            "base_value_log": round(base_value_log, 6),
            "base_rent_lkr": int(round(max(0.0, float(np.expm1(base_value_log))))),
            "prediction_value_log": round(pred_log, 6),
            "local_accuracy_error": round(pred_log - reconstructed_log, 10),
            "top_factors": factors,
            "note": (
                "Positive SHAP values raise the estimate and negative values lower it. "
                "Percent changes are approximate because the model predicts log1p rent."
            ),
        }

    def _explain(self, raw_features, encoded_features, pred_log: float) -> dict[str, Any]:
        """Return an exact local TreeSHAP explanation in the model's log1p output space."""
        if self.model_family == "lightgbm":
            raw = np.asarray(self.model.predict(encoded_features, pred_contrib=True), dtype=float)[0]
        else:
            categorical = list(self.feature_schema.get("categorical_columns", []))
            pool = Pool(raw_features, cat_features=categorical)
            raw = np.asarray(self.model.get_feature_importance(pool, type="ShapValues"))[0]
        return self._build_explanation_payload(
            raw_features=raw_features,
            contributions=raw[:-1].astype(float),
            base_value_log=float(raw[-1]),
            pred_log=pred_log,
        )

    def predict(self, payload: dict[str, Any], include_explanation: bool = True) -> PredictionResult:
        """Build exact inference feature vector, predict log rent, and convert back via expm1."""
        features_df = build_inference_frame(payload, self.feature_schema)
        model_input = self.encoder.transform(features_df) if self.encoder is not None else features_df
        pred_log = float(self.model.predict(model_input)[0])
        pred_lkr = max(0.0, float(np.expm1(pred_log)))
        rounded_lkr = int(round(pred_lkr))
        explanation = self._explain(features_df, model_input, pred_log) if include_explanation else None

        default_name = "sri-lanka-rental-lightgbm" if self.model_family == "lightgbm" else "sri-lanka-rental-catboost"
        return PredictionResult(
            predicted_monthly_rent_lkr=rounded_lkr,
            formatted_prediction=f"LKR {rounded_lkr:,} per month",
            model_name=str(self.model_metadata.get("model_name", default_name)),
            model_version=str(self.model_metadata.get("model_version", "1")),
            currency="LKR",
            explanation=explanation,
        )
