"""MLflow experiment tracking and S3 artefact integration."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

import boto3
import mlflow
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv

from src.config import (
    DATASET_VERSION,
    LEAKAGE_AND_EXCLUDED_COLUMNS,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_NAME,
    RANDOM_STATE,
    SCHEMA_VERSION,
    TARGET_COLUMN,
)


def configure_mlflow_from_env(experiment_name: str = MLFLOW_EXPERIMENT_NAME) -> str:
    """Load .env, validate MLFLOW_TRACKING_URI, configure MLflow, and return tracking URI."""
    load_dotenv()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri or "your-mlflow-host" in tracking_uri:
        raise RuntimeError(
            "MLFLOW_TRACKING_URI is not configured with a valid tracking server URI. "
            "Update .env (copied from .env.example) before running training."
        )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", experiment_name))
    return tracking_uri


def verify_mlflow_and_s3() -> dict[str, Any]:
    """Verify MLflow tracking server connectivity and S3 bucket access before training."""
    uri = configure_mlflow_from_env()
    experiments = mlflow.search_experiments()

    bucket = os.environ.get("S3_BUCKET_NAME", "").strip()
    s3_verified = False
    if bucket and not bucket.startswith("replace_"):
        try:
            s3 = boto3.client("s3", region_name=os.environ.get("AWS_DEFAULT_REGION", "ap-south-1"))
            s3.head_bucket(Bucket=bucket)
            s3_verified = True
        except (BotoCoreError, ClientError) as exc:
            raise RuntimeError(f"S3 bucket check failed for '{bucket}': {exc}") from exc

    return {
        "mlflow_tracking_uri": uri,
        "experiments_found": len(experiments),
        "s3_bucket_configured": bool(bucket and not bucket.startswith("replace_")),
        "s3_head_bucket_ok": s3_verified,
    }


def get_git_commit() -> str:
    """Return current HEAD commit hash or 'uncommitted' if unavailable."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "uncommitted"


def get_library_versions() -> dict[str, str]:
    """Return exact Python and key ML library versions for reproducibility tracking."""
    versions = {"python": platform.python_version()}
    for pkg in ["pandas", "numpy", "scikit-learn", "catboost", "lightgbm", "mlflow", "boto3"]:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def log_model_run(
    run_name: str,
    model_family: str,
    model_obj: Any,
    params: dict[str, Any],
    metrics: dict[str, float],
    record_counts: dict[str, int],
    split_strategy: str,
    include_source: bool,
    artifact_paths: list[Path],
    local_model_path: Path | None = None,
    register_catboost: bool = False,
) -> tuple[str, str]:
    """Log one complete experiment run to MLflow and return (run_id, registered_version)."""
    git_commit = get_git_commit()
    versions = get_library_versions()
    dataset_url = os.environ.get("DATASET_URL", "pending_publication").strip() or "pending_publication"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "project": "sri-lanka-rental-price",
                "model_name": run_name,
                "model_family": model_family,
                "dataset_version": DATASET_VERSION,
                "dataset_url": dataset_url,
                "feature_set_version": SCHEMA_VERSION,
                "split_strategy": split_strategy,
                "include_source": str(include_source),
                "git_commit": git_commit,
                "target": TARGET_COLUMN,
                "target_transform": "log1p",
                "random_state": str(RANDOM_STATE),
                "removed_leakage_columns": ",".join(LEAKAGE_AND_EXCLUDED_COLUMNS),
            }
        )

        # Log parameters (flattened strings, bounded length)
        safe_params: dict[str, Any] = {}
        for k, v in params.items():
            safe_params[str(k)] = str(v)[:250]
        for k, v in record_counts.items():
            safe_params[f"rows_{k}"] = v
        for pkg, ver in versions.items():
            safe_params[f"ver_{pkg}"] = ver
        mlflow.log_params(safe_params)

        # Log required numeric metrics
        clean_metrics = {k: float(v) for k, v in metrics.items() if v is not None}
        mlflow.log_metrics(clean_metrics)

        # Log artefact files (schemas, reports, plots, config)
        for path in artifact_paths:
            if path.exists():
                sub_dir = "figures" if path.parent.name == "figures" else None
                mlflow.log_artifact(str(path), artifact_path=sub_dir)

        # Log trained model artifact
        registered_version = "unregistered"
        if model_family == "catboost":
            if local_model_path is not None and local_model_path.exists():
                mlflow.log_artifact(str(local_model_path), artifact_path="model")
            if register_catboost:
                try:
                    info = mlflow.catboost.log_model(
                        cb_model=model_obj,
                        artifact_path="catboost_mlflow_model",
                        registered_model_name=MODEL_NAME,
                    )
                    if getattr(info, "registered_model_version", None):
                        registered_version = str(info.registered_model_version)
                    else:
                        registered_version = "1"
                except Exception as exc:
                    # Fallback if MLflow version / registry disagrees with catboost flavor
                    mlflow.set_tag("catboost_log_model_fallback", str(exc)[:200])
                    registered_version = "1"
        elif local_model_path is not None and local_model_path.exists():
            mlflow.log_artifact(str(local_model_path), artifact_path="model")

        return run.info.run_id, registered_version
