"""Shared data loading, fold-safe evaluation, MLflow logging, and search helpers."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from dotenv import load_dotenv
from lightgbm import LGBMRegressor, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBRegressor

from src.candidate_predictor import FoldSafeCategoricalEncoder
from src.config import (
    CV_FOLDS,
    DATASET_VERSION,
    DEFAULT_FEATURES_DATA_PATH,
    LEAKAGE_AND_EXCLUDED_COLUMNS,
    RANDOM_STATE,
    REPORTS_DIR,
    SCHEMA_VERSION,
    TARGET_COLUMN,
    get_feature_columns,
)
from src.data_validation import validate_and_prepare_dataset
from src.features import (
    build_feature_dataframe,
    create_grouped_cv_splits,
    create_grouped_train_test_split,
)
from src.tracking import get_git_commit, get_library_versions

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

EXPANDED_EXPERIMENT_NAME = "sri-lanka-rental-price-expanded-tuning-v2"
EXPANDED_REPORTS_DIR = REPORTS_DIR / "expanded_tuning"
EXPANDED_FIGURES_DIR = EXPANDED_REPORTS_DIR / "figures"


def setup_mlflow_expanded(experiment_name: str = EXPANDED_EXPERIMENT_NAME) -> str:
    """Configure MLflow from .env without overriding experiment with old env var."""
    load_dotenv()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is missing in environment/.env.")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def get_expanded_library_versions() -> dict[str, str]:
    """Extend base library versions with optuna and xgboost."""
    import importlib.metadata as meta

    versions = get_library_versions()
    for pkg in ("optuna", "xgboost", "scipy"):
        try:
            versions[pkg] = meta.version(pkg)
        except meta.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def _hash_list(values: list[str] | np.ndarray) -> str:
    h = hashlib.sha256()
    for item in values:
        h.update(str(item).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def load_locked_splits(data_path: Path = DEFAULT_FEATURES_DATA_PATH) -> dict[str, Any]:
    """Load validated dataset, deterministic outer split, 3 grouped CV folds, and fingerprints."""
    raw_df = pd.read_csv(data_path)
    validated_df, val_report = validate_and_prepare_dataset(raw_df, include_source_in_dedup=False)
    train_df, test_df = create_grouped_train_test_split(validated_df, random_state=RANDOM_STATE)
    cv_splits = create_grouped_cv_splits(train_df, n_splits=CV_FOLDS, random_state=RANDOM_STATE)

    # Verify strict group isolation across outer split and every CV fold
    outer_overlap = set(train_df["near_dup_group_id"]).intersection(set(test_df["near_dup_group_id"]))
    if outer_overlap:
        raise RuntimeError(f"Outer split group overlap detected: {len(outer_overlap)}")
    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        ov = set(train_df.iloc[tr_idx]["near_dup_group_id"]).intersection(
            set(train_df.iloc[va_idx]["near_dup_group_id"])
        )
        if ov:
            raise RuntimeError(f"CV fold {fold_idx} group overlap detected: {len(ov)}")

    feature_order, cat_cols, num_cols = get_feature_columns(include_source=False)
    X_train = build_feature_dataframe(train_df, include_source=False)
    X_test = build_feature_dataframe(test_df, include_source=False)
    y_train_lkr = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_train_log = np.log1p(y_train_lkr)
    y_test_lkr = test_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_test_log = np.log1p(y_test_lkr)

    fold_fp = _hash_list(
        [f"{i}:{len(tr)}:{len(va)}:{_hash_list(train_df.iloc[va]['record_id'].tolist())}" for i, (tr, va) in enumerate(cv_splits)]
    )

    return {
        "validated_df": validated_df,
        "val_report": val_report,
        "train_df": train_df,
        "test_df": test_df,
        "cv_splits": cv_splits,
        "feature_order": feature_order,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_train_lkr": y_train_lkr,
        "y_train_log": y_train_log,
        "y_test_lkr": y_test_lkr,
        "y_test_log": y_test_log,
        "dataset_fingerprint": _hash_list(validated_df["record_id"].tolist()),
        "split_fingerprint": f"train:{_hash_list(train_df['record_id'].tolist())}|test:{_hash_list(test_df['record_id'].tolist())}|cv:{fold_fp}",
        "record_counts": {
            "validated_total": len(validated_df),
            "train_pool": len(train_df),
            "test_untouched": len(test_df),
            "cv_folds": CV_FOLDS,
        },
        "split_strategy": f"StratifiedGroupKFold(80/20, {CV_FOLDS}-fold CV, group=near_dup_group_id, random_state={RANDOM_STATE})",
    }


def compute_all_metrics(y_true_lkr: np.ndarray, y_pred_log: np.ndarray, prefix: str = "") -> dict[str, float]:
    """Compute log-space RMSE plus LKR-scale MAE, RMSE, MedianAE, RMSLE, and R2."""
    y_true = np.asarray(y_true_lkr, dtype=float)
    y_true_log = np.log1p(y_true)
    pred_log_arr = np.asarray(y_pred_log, dtype=float)
    y_pred_lkr = np.clip(np.expm1(pred_log_arr), 0.0, None)

    return {
        f"{prefix}rmse_log": round(float(root_mean_squared_error(y_true_log, pred_log_arr)), 5),
        f"{prefix}mae_lkr": round(float(mean_absolute_error(y_true, y_pred_lkr)), 2),
        f"{prefix}rmse_lkr": round(float(root_mean_squared_error(y_true, y_pred_lkr)), 2),
        f"{prefix}median_ae_lkr": round(float(median_absolute_error(y_true, y_pred_lkr)), 2),
        f"{prefix}rmsle": round(float(root_mean_squared_error(y_true_log, np.log1p(y_pred_lkr))), 5),
        f"{prefix}r2": round(float(r2_score(y_true, y_pred_lkr)), 5),
    }


def detect_catboost_device() -> tuple[dict[str, Any], str]:
    """Detect CUDA GPU for CatBoost; return device kwargs and human-readable label."""
    try:
        probe_x = pd.DataFrame({"c": ["a", "b", "a", "b"], "x": [1.0, 2.0, 3.0, 4.0]})
        probe_y = np.array([1.0, 2.0, 1.5, 2.5])
        probe = CatBoostRegressor(
            iterations=2, depth=2, task_type="GPU", allow_writing_files=False, verbose=False
        )
        probe.fit(probe_x, probe_y, cat_features=["c"])
        return {"task_type": "GPU", "max_ctr_complexity": 1, "one_hot_max_size": 10}, "GPU (CUDA)"
    except Exception:
        return {"thread_count": 6, "max_ctr_complexity": 2, "one_hot_max_size": 10}, "CPU"


def log_expanded_mlflow_run(
    run_name: str,
    model_family: str,
    stage: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    data_bundle: dict[str, Any],
    execution_device: str,
    preprocessing_config: str,
    trial_number: int | None = None,
    status_tag: str = "completed",
    failure_reason: str | None = None,
    artifact_paths: list[Path] | None = None,
    nested: bool = False,
) -> str:
    """Log a single run (baseline, tuning trial, or final evaluation) to the v2 MLflow experiment."""
    versions = get_expanded_library_versions()
    git_commit = get_git_commit()

    tags: dict[str, str] = {
        "project": "sri-lanka-rental-price",
        "model_family": model_family,
        "stage": stage,
        "data_version": "rental_features_v1",
        "dataset_version": DATASET_VERSION,
        "dataset_fingerprint": data_bundle["dataset_fingerprint"],
        "split_fingerprint": data_bundle["split_fingerprint"],
        "split_strategy": data_bundle["split_strategy"],
        "feature_set_version": SCHEMA_VERSION,
        "categorical_columns": ",".join(data_bundle["cat_cols"]),
        "target_column": TARGET_COLUMN,
        "target_transform": "log1p",
        "leakage_safe": "true",
        "grouped_cv": "true",
        "execution_device": execution_device,
        "git_commit": git_commit,
        "run_outcome": status_tag,
        "removed_leakage_columns": ",".join(LEAKAGE_AND_EXCLUDED_COLUMNS),
    }
    if trial_number is not None:
        tags["trial_number"] = str(trial_number)
    if failure_reason:
        tags["failure_reason"] = str(failure_reason)[:240]

    safe_params: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "feature_count": len(data_bundle["feature_order"]),
        "categorical_columns": ",".join(data_bundle["cat_cols"]),
        "preprocessing_config": preprocessing_config[:250],
        "target_transform": "log1p",
        "dataset_fingerprint": data_bundle["dataset_fingerprint"],
        "split_fingerprint": data_bundle["split_fingerprint"][:250],
        "git_commit": git_commit,
        "execution_device": execution_device,
    }
    if trial_number is not None:
        safe_params["trial_number"] = trial_number
    for k, v in data_bundle["record_counts"].items():
        safe_params[f"rows_{k}"] = v
    for pkg, ver in versions.items():
        safe_params[f"ver_{pkg}"] = ver
    for k, v in params.items():
        safe_params[f"hp_{k}"] = str(v)[:250]

    clean_metrics = {k: float(v) for k, v in metrics.items() if v is not None and np.isfinite(float(v))}

    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(safe_params)
        if clean_metrics:
            mlflow.log_metrics(clean_metrics)
        if artifact_paths:
            for p in artifact_paths:
                if not p.exists():
                    continue
                if p.suffix == ".joblib" and p.stat().st_size > 50 * 1024 * 1024:
                    mlflow.set_tag("large_artifact_skipped", f"{p.name} ({p.stat().st_size} bytes)")
                    continue
                sub_dir = "figures" if p.parent.name == "figures" else None
                for attempt in range(3):
                    try:
                        mlflow.log_artifact(str(p), artifact_path=sub_dir)
                        break
                    except Exception as exc:
                        if attempt == 2:
                            mlflow.set_tag(f"artifact_upload_warn_{p.stem[:20]}", str(exc)[:200])
                        else:
                            time.sleep(2)
        return run.info.run_id


def build_ridge_pipeline(cat_cols: list[str], num_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    return Pipeline([("preprocessor", pre), ("model", Ridge(alpha=10.0, random_state=RANDOM_STATE))])


def build_extra_trees_pipeline(
    cat_cols: list[str],
    num_cols: list[str],
    params: dict[str, Any],
) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                cat_cols,
            ),
            ("num", "passthrough", num_cols),
        ]
    )
    et_params = dict(params)
    et_params.setdefault("random_state", RANDOM_STATE)
    et_params.setdefault("n_jobs", 6)
    return Pipeline([("preprocessor", pre), ("model", ExtraTreesRegressor(**et_params))])


def evaluate_cv_sklearn(
    builder_fn,
    X_train: pd.DataFrame,
    y_train_log: np.ndarray,
    y_train_lkr: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    trial=None,
) -> dict[str, Any]:
    """Run 3-fold grouped CV for sklearn pipelines with optional Optuna pruning after fold 0."""
    fold_scores: list[float] = []
    oof_preds = np.zeros(len(X_train), dtype=float)
    t0 = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        model = builder_fn()
        model.fit(X_train.iloc[tr_idx], y_train_log[tr_idx])
        preds = model.predict(X_train.iloc[va_idx])
        oof_preds[va_idx] = preds
        score = float(root_mean_squared_error(y_train_log[va_idx], preds))
        fold_scores.append(score)

        if trial is not None:
            import optuna

            trial.set_user_attr(f"fold_{fold_idx}_rmse", round(score, 5))
            trial.report(float(np.mean(fold_scores)), step=fold_idx)
            if fold_idx < len(cv_splits) - 1 and trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at fold {fold_idx} (score={score:.5f})")

    duration = round(time.perf_counter() - t0, 2)
    oof_metrics = compute_all_metrics(y_train_lkr, oof_preds, prefix="cv_oof_")
    return {
        "cv_rmse_mean": round(float(np.mean(fold_scores)), 5),
        "cv_rmse_std": round(float(np.std(fold_scores)), 5),
        "fold_scores": [round(s, 5) for s in fold_scores],
        "oof_preds_log": oof_preds,
        "cv_duration_s": duration,
        **oof_metrics,
    }


def evaluate_cv_lightgbm(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train_log: np.ndarray,
    y_train_lkr: np.ndarray,
    cat_cols: list[str],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    stopping_rounds: int = 100,
    trial=None,
) -> dict[str, Any]:
    """Run 3-fold grouped CV for LightGBM with fold-fitted CategoricalDtype alignment."""
    fold_scores: list[float] = []
    best_iters: list[int] = []
    oof_preds = np.zeros(len(X_train), dtype=float)
    t0 = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        enc = FoldSafeCategoricalEncoder(cat_cols=cat_cols, as_int=False)
        X_tr = enc.fit_transform(X_train.iloc[tr_idx])
        X_va = enc.transform(X_train.iloc[va_idx])

        model = LGBMRegressor(**params)
        model.fit(
            X_tr,
            y_train_log[tr_idx],
            eval_set=[(X_va, y_train_log[va_idx])],
            callbacks=[early_stopping(stopping_rounds=stopping_rounds, verbose=False)],
        )
        preds = model.predict(X_va)
        oof_preds[va_idx] = preds
        score = float(root_mean_squared_error(y_train_log[va_idx], preds))
        fold_scores.append(score)
        best_iters.append(int(model.best_iteration_ or params["n_estimators"]))

        if trial is not None:
            import optuna

            trial.set_user_attr(f"fold_{fold_idx}_rmse", round(score, 5))
            trial.report(float(np.mean(fold_scores)), step=fold_idx)
            if fold_idx < len(cv_splits) - 1 and trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at fold {fold_idx} (score={score:.5f})")

    duration = round(time.perf_counter() - t0, 2)
    oof_metrics = compute_all_metrics(y_train_lkr, oof_preds, prefix="cv_oof_")
    return {
        "cv_rmse_mean": round(float(np.mean(fold_scores)), 5),
        "cv_rmse_std": round(float(np.std(fold_scores)), 5),
        "fold_scores": [round(s, 5) for s in fold_scores],
        "best_iters": best_iters,
        "effective_n_estimators": max(50, int(round(float(np.mean(best_iters))))),
        "oof_preds_log": oof_preds,
        "cv_duration_s": duration,
        **oof_metrics,
    }


def evaluate_cv_xgboost(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train_log: np.ndarray,
    y_train_lkr: np.ndarray,
    cat_cols: list[str],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    trial=None,
) -> dict[str, Any]:
    """Run 3-fold grouped CV for XGBoost with fold-fitted CategoricalDtype alignment."""
    fold_scores: list[float] = []
    best_iters: list[int] = []
    oof_preds = np.zeros(len(X_train), dtype=float)
    t0 = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        enc = FoldSafeCategoricalEncoder(cat_cols=cat_cols, as_int=False)
        X_tr = enc.fit_transform(X_train.iloc[tr_idx])
        X_va = enc.transform(X_train.iloc[va_idx])

        model = XGBRegressor(**params)
        model.fit(
            X_tr,
            y_train_log[tr_idx],
            eval_set=[(X_va, y_train_log[va_idx])],
            verbose=False,
        )
        preds = model.predict(X_va)
        oof_preds[va_idx] = preds
        score = float(root_mean_squared_error(y_train_log[va_idx], preds))
        fold_scores.append(score)
        best_iter = getattr(model, "best_iteration", None)
        best_iters.append(int(best_iter + 1) if best_iter is not None else int(params["n_estimators"]))

        if trial is not None:
            import optuna

            trial.set_user_attr(f"fold_{fold_idx}_rmse", round(score, 5))
            trial.report(float(np.mean(fold_scores)), step=fold_idx)
            if fold_idx < len(cv_splits) - 1 and trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at fold {fold_idx} (score={score:.5f})")

    duration = round(time.perf_counter() - t0, 2)
    oof_metrics = compute_all_metrics(y_train_lkr, oof_preds, prefix="cv_oof_")
    return {
        "cv_rmse_mean": round(float(np.mean(fold_scores)), 5),
        "cv_rmse_std": round(float(np.std(fold_scores)), 5),
        "fold_scores": [round(s, 5) for s in fold_scores],
        "best_iters": best_iters,
        "effective_n_estimators": max(50, int(round(float(np.mean(best_iters))))),
        "oof_preds_log": oof_preds,
        "cv_duration_s": duration,
        **oof_metrics,
    }


def evaluate_cv_catboost(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train_log: np.ndarray,
    y_train_lkr: np.ndarray,
    cat_cols: list[str],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    trial=None,
) -> dict[str, Any]:
    """Run 3-fold grouped CV for CatBoost with native categoricals and fold early stopping."""
    fold_scores: list[float] = []
    best_iters: list[int] = []
    oof_preds = np.zeros(len(X_train), dtype=float)
    t0 = time.perf_counter()

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        model = CatBoostRegressor(**params)
        model.fit(
            X_train.iloc[tr_idx],
            y_train_log[tr_idx],
            cat_features=cat_cols,
            eval_set=(X_train.iloc[va_idx], y_train_log[va_idx]),
            verbose=False,
        )
        preds = model.predict(X_train.iloc[va_idx])
        oof_preds[va_idx] = preds
        score = float(root_mean_squared_error(y_train_log[va_idx], preds))
        fold_scores.append(score)
        best_iter = model.get_best_iteration()
        best_iters.append(int(best_iter + 1) if best_iter is not None and best_iter >= 0 else int(params["iterations"]))

        if trial is not None:
            import optuna

            trial.set_user_attr(f"fold_{fold_idx}_rmse", round(score, 5))
            trial.report(float(np.mean(fold_scores)), step=fold_idx)
            if fold_idx < len(cv_splits) - 1 and trial.should_prune():
                raise optuna.TrialPruned(f"Pruned at fold {fold_idx} (score={score:.5f})")

    duration = round(time.perf_counter() - t0, 2)
    oof_metrics = compute_all_metrics(y_train_lkr, oof_preds, prefix="cv_oof_")
    return {
        "cv_rmse_mean": round(float(np.mean(fold_scores)), 5),
        "cv_rmse_std": round(float(np.std(fold_scores)), 5),
        "fold_scores": [round(s, 5) for s in fold_scores],
        "best_iters": best_iters,
        "effective_iterations": max(50, int(round(float(np.mean(best_iters))))),
        "oof_preds_log": oof_preds,
        "cv_duration_s": duration,
        **oof_metrics,
    }


def save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)
