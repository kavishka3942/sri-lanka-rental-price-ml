"""Dataset validation, leakage checks, deduplication, and zero-versus-missing audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_FEATURES_DATA_PATH,
    IDENTIFIER_COLUMNS,
    LEAKAGE_AND_EXCLUDED_COLUMNS,
    REPORTS_DIR,
    TARGET_COLUMN,
    TRANSFORMED_TARGET_COLUMN,
    get_feature_columns,
)


@dataclass(frozen=True)
class ValidationSummary:
    raw_rows: int
    raw_columns: int
    duplicate_record_ids: int
    duplicate_listing_ids: int
    exact_feature_duplicates_removed: int
    validated_rows: int
    unique_near_dup_groups: int
    max_log_target_diff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_rows": self.raw_rows,
            "raw_columns": self.raw_columns,
            "duplicate_record_ids": self.duplicate_record_ids,
            "duplicate_listing_ids": self.duplicate_listing_ids,
            "exact_feature_duplicates_removed": self.exact_feature_duplicates_removed,
            "validated_rows": self.validated_rows,
            "unique_near_dup_groups": self.unique_near_dup_groups,
            "max_log_target_diff": self.max_log_target_diff,
        }


NEAR_DUPLICATE_KEY_COLUMNS = [
    "location",
    "property_type",
    "bedrooms",
    "bathrooms",
    "floor_area_sqft",
    TARGET_COLUMN,
]


def check_required_columns(df: pd.DataFrame, include_source: bool = True) -> None:
    """Verify required identifiers, targets, and inference features are present."""
    feature_cols, _, _ = get_feature_columns(include_source=include_source)
    required = set(IDENTIFIER_COLUMNS + [TARGET_COLUMN, TRANSFORMED_TARGET_COLUMN] + feature_cols)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")


def verify_target_integrity(df: pd.DataFrame) -> float:
    """Validate positive rents and consistency of precomputed log_monthly_rent_lkr."""
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Target column monthly_rent_lkr contains NaN values.")
    if (df[TARGET_COLUMN] <= 0).any():
        raise ValueError("Target column monthly_rent_lkr contains non-positive values.")

    if TRANSFORMED_TARGET_COLUMN in df.columns:
        computed_log = np.log1p(df[TARGET_COLUMN].astype(float))
        max_diff = float(np.max(np.abs(computed_log - df[TRANSFORMED_TARGET_COLUMN].astype(float))))
        if max_diff > 1e-3:
            raise ValueError(
                f"log_monthly_rent_lkr diverges from log1p(monthly_rent_lkr) by {max_diff:.6f}"
            )
        return max_diff
    return 0.0


def assert_no_leakage_in_features(feature_columns: list[str]) -> None:
    """Fail fast if any target, identifier, or non-inference column enters model features."""
    forbidden = set(LEAKAGE_AND_EXCLUDED_COLUMNS)
    overlap = sorted(forbidden.intersection(feature_columns))
    if overlap:
        raise ValueError(f"Leakage or non-inference columns found in feature list: {overlap}")


def compute_near_duplicate_group_ids(df: pd.DataFrame) -> pd.Series:
    """Assign deterministic group IDs for listings sharing key location/size/rent attributes."""
    def _row_key(row: pd.Series) -> str:
        parts = [
            str(row["location"]).strip().lower(),
            str(row["property_type"]).strip().lower(),
            f"{float(row['bedrooms']):.1f}",
            f"{float(row['bathrooms']):.1f}",
            f"{round(float(row['floor_area_sqft']) / 25.0) * 25:.0f}",
            f"{float(row[TARGET_COLUMN]):.0f}",
        ]
        raw = "|".join(parts)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    return df[NEAR_DUPLICATE_KEY_COLUMNS].apply(_row_key, axis=1)


def zero_versus_missing_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize zero rates globally and across major property types for zero-vs-missing docs."""
    audit_cols = [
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
    global_rates = {
        col: {
            "zero_fraction": round(float((df[col] == 0).mean()), 4),
            "min": float(df[col].min()),
            "median": float(df[col].median()),
            "max": float(df[col].max()),
        }
        for col in audit_cols
        if col in df.columns
    }

    by_property_type: dict[str, dict[str, float]] = {}
    for pt in ["Apartment", "House", "Room", "Annex", "Office space"]:
        sub = df[df["property_type"] == pt]
        if len(sub) == 0:
            continue
        by_property_type[pt] = {
            col: round(float((sub[col] == 0).mean()), 4)
            for col in audit_cols
            if col in sub.columns
        }

    return {
        "global": global_rates,
        "by_property_type_zero_fraction": by_property_type,
        "semantics_notes": {
            "land_perches": "Zero is Not Applicable for apartments/rooms or missing when not stated for houses.",
            "floor_number": "Zero conflates ground floor and unavailable floor metadata.",
            "car_parking_spaces": "Zero can represent either zero parking spaces or omitted parking info.",
            "deposit_months": "Zero represents no deposit or omitted term metadata.",
            "advance_months": "Zero represents no advance or omitted term metadata.",
            "lease_term_months": "Zero represents flexible/unspecified lease term.",
        },
    }


def validate_and_prepare_dataset(
    df: pd.DataFrame,
    include_source_in_dedup: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run schema checks, leakage checks, deduplication, and near-duplicate grouping."""
    check_required_columns(df, include_source=True)
    max_log_diff = verify_target_integrity(df)

    raw_rows = len(df)
    raw_columns = len(df.columns)
    dup_record_ids = int(df["record_id"].duplicated().sum())
    dup_listing_ids = int(df["listing_id"].duplicated().sum())

    cleaned = df.copy()
    if dup_record_ids > 0:
        cleaned = cleaned.drop_duplicates(subset=["record_id"], keep="first")
    if dup_listing_ids > 0:
        cleaned = cleaned.drop_duplicates(subset=["listing_id"], keep="first")

    # Normalize categorical strings cleanly
    for col in ["property_type", "district", "location", "furnishing_status", "source"]:
        cleaned[col] = cleaned[col].fillna("unknown").astype(str).str.strip()
        cleaned.loc[cleaned[col] == "", col] = "unknown"

    # Recompute amenity_count deterministically from amenity flags for training/API parity
    feature_cols, _, _ = get_feature_columns(include_source=include_source_in_dedup)
    assert_no_leakage_in_features(feature_cols)

    dedup_subset = feature_cols + [TARGET_COLUMN]
    before_exact = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=dedup_subset, keep="first").reset_index(drop=True)
    exact_removed = before_exact - len(cleaned)

    cleaned["near_dup_group_id"] = compute_near_duplicate_group_ids(cleaned)
    unique_groups = int(cleaned["near_dup_group_id"].nunique())

    summary = ValidationSummary(
        raw_rows=raw_rows,
        raw_columns=raw_columns,
        duplicate_record_ids=dup_record_ids,
        duplicate_listing_ids=dup_listing_ids,
        exact_feature_duplicates_removed=exact_removed,
        validated_rows=len(cleaned),
        unique_near_dup_groups=unique_groups,
        max_log_target_diff=max_log_diff,
    )

    rent = cleaned[TARGET_COLUMN].astype(float)
    report: dict[str, Any] = {
        "summary": summary.to_dict(),
        "target_distribution_validated": {
            "count": int(len(rent)),
            "min": float(rent.min()),
            "p05": float(np.percentile(rent, 5)),
            "p25": float(np.percentile(rent, 25)),
            "median": float(rent.median()),
            "mean": round(float(rent.mean()), 2),
            "p75": float(np.percentile(rent, 75)),
            "p90": float(np.percentile(rent, 90)),
            "p95": float(np.percentile(rent, 95)),
            "max": float(rent.max()),
        },
        "property_type_counts": cleaned["property_type"].value_counts().to_dict(),
        "district_counts": cleaned["district"].value_counts().to_dict(),
        "source_counts": cleaned["source"].value_counts().to_dict(),
        "furnishing_counts": cleaned["furnishing_status"].value_counts().to_dict(),
        "zero_versus_missing_audit": zero_versus_missing_audit(cleaned),
        "excluded_leakage_and_non_inference_columns": LEAKAGE_AND_EXCLUDED_COLUMNS,
    }
    return cleaned, report


def run_validation_cli(
    input_path: Path = DEFAULT_FEATURES_DATA_PATH,
    report_path: Path = REPORTS_DIR / "data_validation_report.json",
) -> dict[str, Any]:
    """Load dataset, run validation, save JSON report, and return the report dict."""
    df = pd.read_csv(input_path)
    _, report = validate_and_prepare_dataset(df)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Sri Lankan rental dataset and audit statistics.")
    parser.add_argument("--input", type=Path, default=DEFAULT_FEATURES_DATA_PATH)
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "data_validation_report.json")
    args = parser.parse_args()
    report = run_validation_cli(args.input, args.report)
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved validation report to {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
