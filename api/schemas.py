"""Pydantic request and response schemas for the FastAPI rental prediction service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import AMENITY_COLUMNS

VALID_AMENITY_SET = set(AMENITY_COLUMNS)


class RentalPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    property_type: str = Field(..., min_length=1, max_length=64, examples=["Apartment"])
    district: str = Field(default="unknown", max_length=64, examples=["Colombo"])
    location: str = Field(..., min_length=1, max_length=120, examples=["Colombo 5"])
    furnishing_status: str = Field(default="unknown", max_length=32, examples=["furnished"])

    bedrooms: float = Field(default=2.0, ge=0.0, le=20.0, examples=[3])
    bathrooms: float = Field(default=1.0, ge=0.0, le=20.0, examples=[2])
    floor_area_sqft: float = Field(default=1000.0, ge=0.0, le=150000.0, examples=[1500])
    land_perches: float = Field(default=0.0, ge=0.0, le=1000.0, examples=[0])
    floor_number: float = Field(default=0.0, ge=0.0, le=80.0, examples=[5])
    car_parking_spaces: float = Field(default=0.0, ge=0.0, le=50.0, examples=[1])
    deposit_months: float = Field(default=0.0, ge=0.0, le=60.0, examples=[2])
    advance_months: float = Field(default=0.0, ge=0.0, le=72.0, examples=[1])
    lease_term_months: float = Field(default=12.0, ge=0.0, le=120.0, examples=[12])
    is_short_term: bool = Field(default=False, examples=[False])
    amenities: list[str] = Field(
        default_factory=list,
        examples=[["amenity_hot_water", "amenity_lifts", "amenity_gym"]],
    )
    include_explanation: bool = Field(
        default=True,
        description="Return a local TreeSHAP explanation with the prediction.",
    )

    @field_validator("property_type", "location")
    @classmethod
    def _non_blank_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("district", "furnishing_status")
    @classmethod
    def _normalize_optional_text(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned or "unknown"

    @field_validator("amenities")
    @classmethod
    def _validate_amenities(cls, items: list[str]) -> list[str]:
        invalid = [item for item in items if item not in VALID_AMENITY_SET]
        if invalid:
            raise ValueError(
                f"Unknown amenity identifier(s): {invalid}. "
                "Use valid 'amenity_*' keys from /model-info."
            )
        return list(dict.fromkeys(items))


class ShapFactor(BaseModel):
    feature: str
    label: str
    value: str
    shap_value_log: float
    direction: Literal["raises", "lowers"]
    approximate_percent_change: float


class PredictionExplanation(BaseModel):
    method: Literal["CatBoost TreeSHAP", "LightGBM TreeSHAP"]
    output_space: str
    base_value_log: float
    base_rent_lkr: int
    prediction_value_log: float
    local_accuracy_error: float
    top_factors: list[ShapFactor]
    note: str


class RentalPredictionResponse(BaseModel):
    predicted_monthly_rent_lkr: int
    formatted_prediction: str
    model_name: str
    model_version: str
    currency: Literal["LKR"] = "LKR"
    explanation: PredictionExplanation | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    schema_version: str | None = None
    detail: str | None = None
