"""Production inference loader and predictor (no MLflow/AWS runtime dependency)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from catboost import CatBoostRegressor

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_monthly_rent_lkr": self.predicted_monthly_rent_lkr,
            "formatted_prediction": self.formatted_prediction,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "currency": self.currency,
        }


class RentalPricePredictor:
    """Loads the exported CatBoost model and feature schema once for low-latency prediction."""

    def __init__(
        self,
        artifacts_dir: Path = ARTIFACTS_DIR,
        expected_schema_version: str = SCHEMA_VERSION,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        model_path = self.artifacts_dir / "rental_catboost.cbm"
        schema_path = self.artifacts_dir / "feature_schema.json"
        metadata_path = self.artifacts_dir / "model_metadata.json"

        for path in (model_path, schema_path, metadata_path):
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

        try:
            model = CatBoostRegressor()
            model.load_model(str(model_path))
            self.model = model
        except Exception as exc:
            raise ModelLoadError(f"Failed to load CatBoost model from {model_path}: {exc}") from exc

    def predict(self, payload: dict[str, Any]) -> PredictionResult:
        """Build exact inference feature vector, predict log rent, and convert back via expm1."""
        features_df = build_inference_frame(payload, self.feature_schema)
        pred_log = float(self.model.predict(features_df)[0])
        pred_lkr = float(np.expm1(pred_log))
        pred_lkr = max(0.0, pred_lkr)
        rounded_lkr = int(round(pred_lkr))

        return PredictionResult(
            predicted_monthly_rent_lkr=rounded_lkr,
            formatted_prediction=f"LKR {rounded_lkr:,} per month",
            model_name=str(self.model_metadata.get("model_name", "sri-lanka-rental-catboost")),
            model_version=str(self.model_metadata.get("model_version", "1")),
            currency="LKR",
        )
