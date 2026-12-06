"""FastAPI prediction service for Sri Lankan residential rental price estimation."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.schemas import (
    HealthResponse,
    RentalPredictionRequest,
    RentalPredictionResponse,
)
from src.config import AMENITY_COLUMNS, ARTIFACTS_DIR
from src.predict import ModelLoadError, RentalPricePredictor


def _get_allowed_origins() -> list[str]:
    raw = os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    )
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:5173"]


def create_app(artifacts_dir: Path | None = None) -> FastAPI:
    """Create and configure the FastAPI application with one-time startup model loading."""
    resolved_artifacts = artifacts_dir or Path(
        os.environ.get("ARTIFACTS_DIR", str(ARTIFACTS_DIR))
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.predictor = None
        application.state.load_error = None
        try:
            application.state.predictor = RentalPricePredictor(artifacts_dir=resolved_artifacts)
        except ModelLoadError as exc:
            application.state.load_error = str(exc)
        yield

    application = FastAPI(
        title="Sri Lankan Residential Rental Price API",
        description=(
            "Predicts monthly residential rental prices in LKR using a trained gradient-boosted "
            "regression model. Estimates are indicative asking-rent predictions rather than formal valuations."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_get_allowed_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request):
        predictor: RentalPricePredictor | None = getattr(request.app.state, "predictor", None)
        if predictor is None:
            payload = HealthResponse(
                status="unhealthy",
                model_loaded=False,
                detail="Model artifacts could not be loaded.",
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

        meta = predictor.model_metadata
        schema = predictor.feature_schema
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_name=str(meta.get("model_name", "sri-lanka-rental-catboost")),
            model_version=str(meta.get("model_version", "1")),
            schema_version=str(schema.get("schema_version")),
        )

    @application.get("/model-info", tags=["Metadata"])
    def model_info(request: Request) -> dict[str, Any]:
        predictor: RentalPricePredictor | None = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not loaded.",
            )

        allowed = predictor.feature_schema.get("allowed_categories", {})
        return {
            **predictor.model_metadata,
            "feature_count": predictor.feature_schema.get("feature_count"),
            "categorical_columns": predictor.feature_schema.get("categorical_columns", []),
            "supported_amenities": AMENITY_COLUMNS,
            "explainability": {
                "enabled": True,
                "method": predictor.explainability_method,
                "scope": "local per-prediction factors in log1p target space",
            },
            "category_counts": {k: len(v) for k, v in allowed.items()},
            "sample_options": {
                "property_types": allowed.get("property_type", []),
                "districts": allowed.get("district", []),
                "furnishing_statuses": allowed.get("furnishing_status", []),
                "locations": allowed.get("location", [])[:250],
            },
        }

    @application.post("/predict", response_model=RentalPredictionResponse, tags=["Inference"])
    def predict(payload: RentalPredictionRequest, request: Request) -> RentalPredictionResponse:
        predictor: RentalPricePredictor | None = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model service is unavailable.",
            )

        try:
            request_data = payload.model_dump()
            include_explanation = request_data.pop("include_explanation", True)
            result = predictor.predict(request_data, include_explanation=include_explanation)
            return RentalPredictionResponse(**result.to_dict())
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction failed due to an internal inference error.",
            ) from exc

    return application


app = create_app()
