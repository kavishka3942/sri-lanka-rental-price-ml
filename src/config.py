"""Central configuration, constants, and feature definitions for the rental price ML pipeline."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
DEFAULT_FEATURES_DATA_PATH = DATASET_DIR / "rental_features_v1.csv"
DEFAULT_CLEANED_DATA_PATH = DATASET_DIR / "rental_cleaned.csv"

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Reproducibility & experiment tracking
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 3
SCHEMA_VERSION = "rental_features_v1_inference"
DATASET_VERSION = "rental-features-v1"
MODEL_NAME = "sri-lanka-rental-catboost"
MLFLOW_EXPERIMENT_NAME = "sri-lanka-rental-price-prediction"

# Target definitions
TARGET_COLUMN = "monthly_rent_lkr"
TRANSFORMED_TARGET_COLUMN = "log_monthly_rent_lkr"

# Columns that must NEVER be passed to any model as features
IDENTIFIER_COLUMNS = [
    "record_id",
    "source_file",
    "listing_id",
]

TARGET_LEAKAGE_COLUMNS = [
    TARGET_COLUMN,
    TRANSFORMED_TARGET_COLUMN,
]

# Columns present in the CSV that are NOT reproducible or valid at API inference time:
# - has_description / description_length: UI does not accept listing description text
# - feature_anomaly_count: depends on cleaning-time flags (including price bounds -> target leakage)
# - posted_year / posted_month: temporal metadata, not a property characteristic entered by users
NON_INFERENCE_COLUMNS = [
    "has_description",
    "description_length",
    "feature_anomaly_count",
    "posted_year",
    "posted_month",
]

LEAKAGE_AND_EXCLUDED_COLUMNS = (
    IDENTIFIER_COLUMNS + TARGET_LEAKAGE_COLUMNS + NON_INFERENCE_COLUMNS
)

# Model input features (identical between training and FastAPI inference)
CATEGORICAL_COLUMNS_NO_SOURCE = [
    "property_type",
    "district",
    "location",
    "furnishing_status",
]

CATEGORICAL_COLUMNS_WITH_SOURCE = CATEGORICAL_COLUMNS_NO_SOURCE + ["source"]

NUMERIC_INFERENCE_COLUMNS = [
    "bedrooms",
    "bathrooms",
    "floor_area_sqft",
    "land_perches",
    "floor_number",
    "car_parking_spaces",
    "deposit_months",
    "advance_months",
    "lease_term_months",
    "amenity_count",
]

AMENITY_COLUMNS = [
    "amenity_24_hour_security",
    "amenity_3_phase_electricity",
    "amenity_ac_rooms",
    "amenity_attached_toilets",
    "amenity_backup_generator",
    "amenity_balcony",
    "amenity_bbq_area",
    "amenity_beachfront_sea_view",
    "amenity_brand_new",
    "amenity_business_center",
    "amenity_cable_sat_tv",
    "amenity_cafe_restaurant",
    "amenity_central_ac",
    "amenity_club_house",
    "amenity_fiber_internet",
    "amenity_fire_detection",
    "amenity_fully_furnished",
    "amenity_garage",
    "amenity_garbage_removal",
    "amenity_gated_community",
    "amenity_gym",
    "amenity_home_security_system",
    "amenity_hot_water",
    "amenity_internet",
    "amenity_jogging_track",
    "amenity_kids_play_area",
    "amenity_laundry",
    "amenity_lawn_garden",
    "amenity_lifts",
    "amenity_luxury_specs",
    "amenity_maids_room",
    "amenity_maids_toilet",
    "amenity_on_site_parking",
    "amenity_outdoor_garden",
    "amenity_overhead_water_storage",
    "amenity_pet_friendly",
    "amenity_private_entrance",
    "amenity_private_pool",
    "amenity_roof_top_garden",
    "amenity_separate_kitchen",
    "amenity_serviced_apartment",
    "amenity_sport_facilities",
    "amenity_swimming_pool",
    "amenity_waterfront_riverside",
]

BOOLEAN_NUMERIC_COLUMNS = [
    "is_short_term",
]

DEFAULT_CATEGORICAL_VALUES = {
    "property_type": "unknown",
    "district": "unknown",
    "location": "unknown",
    "furnishing_status": "unknown",
    "source": "user_input",
}

DEFAULT_NUMERIC_VALUES = {
    "bedrooms": 0.0,
    "bathrooms": 0.0,
    "floor_area_sqft": 0.0,
    "land_perches": 0.0,
    "floor_number": 0.0,
    "car_parking_spaces": 0.0,
    "deposit_months": 0.0,
    "advance_months": 0.0,
    "lease_term_months": 0.0,
    "amenity_count": 0.0,
    "is_short_term": 0,
}


def get_feature_columns(include_source: bool = False) -> tuple[list[str], list[str], list[str]]:
    """Return (all_feature_columns, categorical_columns, numeric_columns) in canonical order."""
    cat_cols = list(
        CATEGORICAL_COLUMNS_WITH_SOURCE if include_source else CATEGORICAL_COLUMNS_NO_SOURCE
    )
    num_cols = list(NUMERIC_INFERENCE_COLUMNS) + list(AMENITY_COLUMNS) + list(BOOLEAN_NUMERIC_COLUMNS)
    return cat_cols + num_cols, cat_cols, num_cols
