"""Serializable fold-safe categorical encoder and candidate predictor wrapper.

Allows evaluating and testing non-CatBoost candidate models (e.g., LightGBM,
XGBoost, ExtraTrees) alongside the production CatBoost model without
modifying or overwriting the live production artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OrdinalEncoder

from src.config import SCHEMA_VERSION
from src.features import build_inference_frame
from src.predict import ModelLoadError, PredictionResult, RentalPricePredictor


class FoldSafeCategoricalEncoder(BaseEstimator, TransformerMixin):
    """Fold-fitted OrdinalEncoder producing aligned pandas CategoricalDtype columns.

    Category code 0 is explicitly reserved for unseen/unknown categories at
    transform/inference time, while known training categories map to 1..K.
    Both train and validation/test frames receive identical CategoricalDtype
    definitions per column so LightGBM and XGBoost handle unseen values safely.
    """

    def __init__(self, cat_cols: list[str], as_int: bool = False) -> None:
        self.cat_cols = list(cat_cols)
        self.as_int = as_int
        self.encoder_: OrdinalEncoder | None = None
        self.dtypes_: dict[str, pd.CategoricalDtype] = {}

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FoldSafeCategoricalEncoder":
        self.encoder_ = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64,
        )
        cat_values = X[self.cat_cols].fillna("unknown").astype(str)
        self.encoder_.fit(cat_values)
        self.dtypes_ = {}
        for idx, col in enumerate(self.cat_cols):
            n_known = len(self.encoder_.categories_[idx])
            self.dtypes_[col] = pd.CategoricalDtype(categories=list(range(0, n_known + 1)))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.encoder_ is None:
            raise RuntimeError("FoldSafeCategoricalEncoder must be fitted before transform().")
        out = X.copy()
        cat_values = out[self.cat_cols].fillna("unknown").astype(str)
        encoded = self.encoder_.transform(cat_values).astype(np.int64) + 1
        for idx, col in enumerate(self.cat_cols):
            if self.as_int:
                out[col] = encoded[:, idx].astype(np.int64)
            else:
                out[col] = pd.Series(encoded[:, idx], index=out.index, dtype=self.dtypes_[col])
        return out


class CandidateRentalPredictor:
    """Loads a versioned candidate model bundle (LightGBM / XGBoost / ExtraTrees / CatBoost)."""

    def __init__(
        self,
        candidate_dir: Path,
        expected_schema_version: str = SCHEMA_VERSION,
    ) -> None:
        self.candidate_dir = Path(candidate_dir)
        schema_path = self.candidate_dir / "feature_schema.json"
        metadata_path = self.candidate_dir / "model_metadata.json"

        for p in (schema_path, metadata_path):
            if not p.exists():
                raise ModelLoadError(f"Missing required candidate artifact: {p}")

        self.feature_schema: dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8"))
        self.model_metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
        actual_schema = self.feature_schema.get("schema_version")
        if actual_schema != expected_schema_version:
            raise ModelLoadError(
                f"Schema version mismatch: expected '{expected_schema_version}', got '{actual_schema}'"
            )

        self.model_family = str(self.model_metadata.get("model_family", "lightgbm"))
        if self.model_family == "catboost":
            self._delegate = RentalPricePredictor(
                artifacts_dir=self.candidate_dir,
                expected_schema_version=expected_schema_version,
            )
            self.model = self._delegate.model
            self.encoder = None
        else:
            self._delegate = None
            bundle_path = self.candidate_dir / str(self.model_metadata.get("artifact_filename", "candidate_model.joblib"))
            if not bundle_path.exists():
                raise ModelLoadError(f"Missing candidate model bundle: {bundle_path}")
            bundle = joblib.load(bundle_path)
            if isinstance(bundle, dict) and "model" in bundle:
                self.encoder: FoldSafeCategoricalEncoder | None = bundle.get("encoder")
                self.model = bundle["model"]
            else:
                self.encoder = None
                self.model = bundle

    def _transform(self, features_df: pd.DataFrame) -> pd.DataFrame:
        if self.encoder is not None:
            return self.encoder.transform(features_df)
        return features_df

    def _explain_lightgbm(self, X_encoded: pd.DataFrame, raw_features: pd.DataFrame, pred_log: float) -> dict[str, Any]:
        """Compute exact local TreeSHAP explanation via LightGBM native pred_contrib=True."""
        contrib = np.asarray(self.model.predict(X_encoded, pred_contrib=True), dtype=float)[0]
        feature_names = list(raw_features.columns)
        contributions = contrib[:-1]
        base_value_log = float(contrib[-1])

        grouped: dict[str, float] = {}
        grouped_values: dict[str, Any] = {}
        amenity_cols = list(self.feature_schema.get("amenity_columns", []))
        selected_amenities = int(
            sum(int(raw_features.iloc[0][name]) for name in amenity_cols if name in raw_features)
        )
        for name, shap_val in zip(feature_names, contributions, strict=True):
            group = "amenities" if name.startswith("amenity_") else name
            grouped[group] = grouped.get(group, 0.0) + float(shap_val)
            grouped_values[group] = selected_amenities if group == "amenities" else raw_features.iloc[0][name]

        ranked = sorted(grouped.items(), key=lambda item: abs(item[1]), reverse=True)
        factors = []
        for name, shap_val in ranked[:6]:
            factors.append(
                {
                    "feature": name,
                    "label": RentalPricePredictor._feature_label(name),
                    "value": RentalPricePredictor._display_value(name, grouped_values[name], selected_amenities),
                    "shap_value_log": round(shap_val, 6),
                    "direction": "raises" if shap_val >= 0 else "lowers",
                    "approximate_percent_change": round(float(np.expm1(shap_val) * 100.0), 2),
                }
            )

        reconstructed_log = base_value_log + float(sum(grouped.values()))
        return {
            "method": "LightGBM TreeSHAP",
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

    def predict(self, payload: dict[str, Any], include_explanation: bool = True) -> PredictionResult:
        if self._delegate is not None:
            return self._delegate.predict(payload, include_explanation=include_explanation)

        raw_features = build_inference_frame(payload, self.feature_schema)
        X_encoded = self._transform(raw_features)
        pred_log = float(self.model.predict(X_encoded)[0])
        pred_lkr = max(0.0, float(np.expm1(pred_log)))
        rounded_lkr = int(round(pred_lkr))

        explanation = None
        if include_explanation and self.model_family == "lightgbm":
            explanation = self._explain_lightgbm(X_encoded, raw_features, pred_log)

        return PredictionResult(
            predicted_monthly_rent_lkr=rounded_lkr,
            formatted_prediction=f"LKR {rounded_lkr:,} per month",
            model_name=str(self.model_metadata.get("model_name", f"sri-lanka-rental-{self.model_family}")),
            model_version=str(self.model_metadata.get("model_version", "2.0.0-rc1")),
            currency="LKR",
            explanation=explanation,
        )
