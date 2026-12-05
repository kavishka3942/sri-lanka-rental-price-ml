"""End-to-end reproducible training, CV tuning, evaluation, and MLflow/S3 logging pipeline."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    DATASET_VERSION,
    DEFAULT_FEATURES_DATA_PATH,
    FIGURES_DIR,
    MODEL_NAME,
    RANDOM_STATE,
    REPORTS_DIR,
    SCHEMA_VERSION,
    TARGET_COLUMN,
    get_feature_columns,
)
from src.data_validation import validate_and_prepare_dataset
from src.evaluate import (
    compute_regression_metrics,
    compute_segment_stability,
    generate_evaluation_plots,
    measure_prediction_latency_ms,
)
from src.features import (
    build_feature_dataframe,
    create_grouped_cv_splits,
    create_grouped_train_test_split,
    export_feature_schema,
)
from src.tracking import (
    get_git_commit,
    get_library_versions,
    log_model_run,
    verify_mlflow_and_s3,
)
import mlflow


def _detect_catboost_device() -> dict[str, Any]:
    """Use GPU with bounded CTR complexity when CUDA GPU is available, else CPU."""
    try:
        probe_x = pd.DataFrame({"c": ["a", "b", "a", "b"], "x": [1.0, 2.0, 3.0, 4.0]})
        probe_y = np.array([1.0, 2.0, 1.5, 2.5])
        probe = CatBoostRegressor(
            iterations=2, depth=2, task_type="GPU", allow_writing_files=False, verbose=False
        )
        probe.fit(probe_x, probe_y, cat_features=["c"])
        print("CatBoost GPU detected — using task_type='GPU' (max_ctr_complexity=1, one_hot_max_size=10).", flush=True)
        return {"task_type": "GPU", "max_ctr_complexity": 1, "one_hot_max_size": 10}
    except Exception:
        print("CatBoost GPU unavailable — using multi-core CPU (max_ctr_complexity=2).", flush=True)
        return {"thread_count": -1, "max_ctr_complexity": 2, "one_hot_max_size": 10}


def _get_existing_finished_run(run_name: str) -> dict[str, Any] | None:
    """Return existing FINISHED MLflow run row for run_name if present in the active experiment."""
    runs = mlflow.search_runs(
        experiment_names=[os.environ.get("MLFLOW_EXPERIMENT_NAME", "sri-lanka-rental-price-prediction")],
        filter_string=f"tags.mlflow.runName = '{run_name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        return None
    row = runs.iloc[0]
    metric_keys = [
        "cv_rmse_mean",
        "cv_rmse_std",
        "test_mae_lkr",
        "test_rmse_lkr",
        "test_median_ae_lkr",
        "test_rmsle",
        "test_r2",
        "prediction_latency_ms",
        "training_duration_s",
        "model_size_bytes",
    ]
    result = {"run_name": run_name, "mlflow_run_id": str(row["run_id"])}
    for k in metric_keys:
        col = f"metrics.{k}"
        if col in row and pd.notna(row[col]):
            result[k] = float(row[col])
    return result


def _rmse_log(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    return float(root_mean_squared_error(y_true_log, y_pred_log))


def _evaluate_sklearn_cv(
    builder_fn,
    X_train: pd.DataFrame,
    y_train_log: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    fold_scores: list[float] = []
    for tr_idx, va_idx in cv_splits:
        model = builder_fn()
        model.fit(X_train.iloc[tr_idx], y_train_log[tr_idx])
        preds = model.predict(X_train.iloc[va_idx])
        fold_scores.append(_rmse_log(y_train_log[va_idx], preds))
    return round(float(np.mean(fold_scores)), 5), round(float(np.std(fold_scores)), 5)


def _build_ridge_pipeline(cat_cols: list[str], num_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    return Pipeline([("preprocessor", pre), ("model", Ridge(alpha=10.0, random_state=RANDOM_STATE))])


def _build_extra_trees_pipeline(cat_cols: list[str], num_cols: list[str]) -> Pipeline:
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
    return Pipeline(
        [
            ("preprocessor", pre),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=500,
                    max_depth=None,
                    min_samples_leaf=2,
                    max_features=0.8,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _prepare_lgbm_frames(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    tr = X_train.copy()
    va = X_val.copy()
    tr_cats = enc.fit_transform(tr[cat_cols].astype(str)).astype(int) + 1
    va_cats = enc.transform(va[cat_cols].astype(str)).astype(int) + 1
    for idx, col in enumerate(cat_cols):
        tr[col] = pd.Series(tr_cats[:, idx], index=tr.index, dtype="category")
        va[col] = pd.Series(va_cats[:, idx], index=va.index, dtype="category")
    return tr, va


def _fit_eval_lightgbm(
    X_train: pd.DataFrame,
    y_train_log: np.ndarray,
    X_test: pd.DataFrame,
    cat_cols: list[str],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    lgbm_params = {
        "n_estimators": 1000,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbosity": -1,
    }
    fold_scores: list[float] = []
    best_iters: list[int] = []
    oof_preds = np.zeros(len(X_train), dtype=float)

    for tr_idx, va_idx in cv_splits:
        X_tr, X_va = _prepare_lgbm_frames(X_train.iloc[tr_idx], X_train.iloc[va_idx], cat_cols)
        model = LGBMRegressor(**lgbm_params)
        model.fit(
            X_tr,
            y_train_log[tr_idx],
            eval_set=[(X_va, y_train_log[va_idx])],
            callbacks=[early_stopping(stopping_rounds=75, verbose=False)],
        )
        preds = model.predict(X_va)
        oof_preds[va_idx] = preds
        fold_scores.append(_rmse_log(y_train_log[va_idx], preds))
        best_iters.append(int(model.best_iteration_ or lgbm_params["n_estimators"]))

    final_params = dict(lgbm_params)
    final_params["n_estimators"] = max(100, int(round(float(np.mean(best_iters)))))

    t0 = time.perf_counter()
    X_tr_full, X_te_full = _prepare_lgbm_frames(X_train, X_test, cat_cols)
    final_model = LGBMRegressor(**final_params)
    final_model.fit(X_tr_full, y_train_log)
    duration_s = round(time.perf_counter() - t0, 2)

    test_preds_log = final_model.predict(X_te_full)
    latency_ms = measure_prediction_latency_ms(final_model.predict, X_te_full)
    return {
        "model": final_model,
        "params": final_params,
        "cv_rmse_mean": round(float(np.mean(fold_scores)), 5),
        "cv_rmse_std": round(float(np.std(fold_scores)), 5),
        "oof_preds_log": oof_preds,
        "test_preds_log": test_preds_log,
        "training_duration_s": duration_s,
        "prediction_latency_ms": latency_ms,
    }


def _evaluate_catboost_cv(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train_log: np.ndarray,
    cat_cols: list[str],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float, int, np.ndarray]:
    fold_scores: list[float] = []
    best_iters: list[int] = []
    oof_preds = np.zeros(len(X_train), dtype=float)

    for tr_idx, va_idx in cv_splits:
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
        fold_scores.append(_rmse_log(y_train_log[va_idx], preds))
        best_iter = model.get_best_iteration()
        best_iters.append(int(best_iter + 1) if best_iter is not None and best_iter >= 0 else int(params["iterations"]))

    return (
        round(float(np.mean(fold_scores)), 5),
        round(float(np.std(fold_scores)), 5),
        max(100, int(round(float(np.mean(best_iters))))),
        oof_preds,
    )


def _fit_final_catboost(
    params: dict[str, Any],
    effective_iterations: int,
    X_train: pd.DataFrame,
    y_train_log: np.ndarray,
    cat_cols: list[str],
) -> tuple[CatBoostRegressor, float]:
    fit_params = dict(params)
    fit_params["iterations"] = effective_iterations
    fit_params.pop("od_type", None)
    fit_params.pop("od_wait", None)

    t0 = time.perf_counter()
    model = CatBoostRegressor(**fit_params)
    model.fit(X_train, y_train_log, cat_features=cat_cols, verbose=False)
    duration_s = round(time.perf_counter() - t0, 2)
    return model, duration_s


def _sample_catboost_candidates(
    n_trials: int = 20,
    device_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(RANDOM_STATE)
    depths = [4, 6, 8, 10]
    learning_rates = [0.02, 0.05, 0.08, 0.10]
    iterations_choices = list(range(500, 1501, 100))
    l2_choices = [3, 5, 7, 10]
    rsm_strength = [0.0, 0.5, 1.0, 2.0]
    bagging_temps = [0.0, 1.0, 3.0, 5.0]
    dev = device_kwargs or {"thread_count": -1}

    seen: set[tuple[Any, ...]] = set()
    candidates: list[dict[str, Any]] = []
    while len(candidates) < n_trials:
        cfg = (
            int(rng.choice(depths)),
            float(rng.choice(learning_rates)),
            int(rng.choice(iterations_choices)),
            int(rng.choice(l2_choices)),
            float(rng.choice(rsm_strength)),
            float(rng.choice(bagging_temps)),
        )
        if cfg in seen:
            continue
        seen.add(cfg)
        candidates.append(
            {
                "depth": cfg[0],
                "learning_rate": cfg[1],
                "iterations": cfg[2],
                "l2_leaf_reg": cfg[3],
                "random_strength": cfg[4],
                "bagging_temperature": cfg[5],
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "random_seed": RANDOM_STATE,
                "od_type": "Iter",
                "od_wait": 75,
                "allow_writing_files": False,
                **dev,
            }
        )
    return candidates


def run_training_pipeline(
    data_path: Path = DEFAULT_FEATURES_DATA_PATH,
    n_tuning_trials: int = 20,
    resume: bool = False,
) -> dict[str, Any]:
    """Run validation, grouped split, all model experiments, MLflow/S3 logging, and artifact export."""
    conn = verify_mlflow_and_s3()
    print("Connected to MLflow:", conn, flush=True)
    cb_device_kwargs = _detect_catboost_device()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(data_path)
    validated_df, val_report = validate_and_prepare_dataset(raw_df, include_source_in_dedup=False)
    val_report_path = REPORTS_DIR / "data_validation_report.json"
    val_report_path.write_text(json.dumps(val_report, indent=2), encoding="utf-8")

    train_df, test_df = create_grouped_train_test_split(validated_df, random_state=RANDOM_STATE)
    cv_splits = create_grouped_cv_splits(train_df, n_splits=CV_FOLDS, random_state=RANDOM_STATE)

    record_counts = {
        "validated_total": len(validated_df),
        "train_pool": len(train_df),
        "test_untouched": len(test_df),
        "cv_folds": CV_FOLDS,
    }
    split_strategy = f"StratifiedGroupKFold(80/20, {CV_FOLDS}-fold CV, group=near_dup_group_id, random_state={RANDOM_STATE})"

    y_train_lkr = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_train_log = np.log1p(y_train_lkr)
    y_test_lkr = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    # Canonical inference features (without source)
    feature_order, cat_cols, num_cols = get_feature_columns(include_source=False)
    X_train = build_feature_dataframe(train_df, include_source=False)
    X_test = build_feature_dataframe(test_df, include_source=False)

    schema_path = ARTIFACTS_DIR / "feature_schema.json"
    export_feature_schema(train_df, schema_path, include_source=False)

    comparison_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        # 1. Dummy median baseline
        existing_dummy = _get_existing_finished_run("dummy-median-v1") if resume else None
        if existing_dummy:
            print("Reusing finished MLflow run dummy-median-v1:", existing_dummy["mlflow_run_id"], flush=True)
            comparison_rows.append(existing_dummy)
        else:
            print("Running dummy-median-v1...", flush=True)
            cv_mean, cv_std = _evaluate_sklearn_cv(
                lambda: DummyRegressor(strategy="median"), X_train, y_train_log, cv_splits
            )
            t0 = time.perf_counter()
            dummy = DummyRegressor(strategy="median").fit(X_train, y_train_log)
            dur = round(time.perf_counter() - t0, 3)
            preds_log = dummy.predict(X_test)
            dummy_metrics = {
                "cv_rmse_mean": cv_mean,
                "cv_rmse_std": cv_std,
                **compute_regression_metrics(y_test_lkr, preds_log),
                "prediction_latency_ms": measure_prediction_latency_ms(dummy.predict, X_test),
                "training_duration_s": dur,
            }
            dummy_path = tmp_dir / "dummy.joblib"
            joblib.dump(dummy, dummy_path)
            dummy_metrics["model_size_bytes"] = dummy_path.stat().st_size
            run_id, _ = log_model_run(
                "dummy-median-v1", "dummy", dummy, {"strategy": "median"}, dummy_metrics,
                record_counts, split_strategy, False, [schema_path, val_report_path], dummy_path,
            )
            comparison_rows.append({"run_name": "dummy-median-v1", "mlflow_run_id": run_id, **dummy_metrics})

        # 2. Ridge + One-Hot baseline
        existing_ridge = _get_existing_finished_run("ridge-onehot-v1") if resume else None
        if existing_ridge:
            print("Reusing finished MLflow run ridge-onehot-v1:", existing_ridge["mlflow_run_id"], flush=True)
            comparison_rows.append(existing_ridge)
        else:
            print("Running ridge-onehot-v1...", flush=True)
            cv_mean, cv_std = _evaluate_sklearn_cv(
                lambda: _build_ridge_pipeline(cat_cols, num_cols), X_train, y_train_log, cv_splits
            )
            t0 = time.perf_counter()
            ridge = _build_ridge_pipeline(cat_cols, num_cols).fit(X_train, y_train_log)
            dur = round(time.perf_counter() - t0, 3)
            preds_log = ridge.predict(X_test)
            ridge_metrics = {
                "cv_rmse_mean": cv_mean,
                "cv_rmse_std": cv_std,
                **compute_regression_metrics(y_test_lkr, preds_log),
                "prediction_latency_ms": measure_prediction_latency_ms(ridge.predict, X_test),
                "training_duration_s": dur,
            }
            ridge_path = tmp_dir / "ridge.joblib"
            joblib.dump(ridge, ridge_path, compress=3)
            ridge_metrics["model_size_bytes"] = ridge_path.stat().st_size
            run_id, _ = log_model_run(
                "ridge-onehot-v1", "ridge", ridge, {"alpha": 10.0, "min_frequency": 5}, ridge_metrics,
                record_counts, split_strategy, False, [schema_path, val_report_path], ridge_path,
            )
            comparison_rows.append({"run_name": "ridge-onehot-v1", "mlflow_run_id": run_id, **ridge_metrics})

        # 3. Extra Trees experiment
        existing_et = _get_existing_finished_run("extra-trees-v1") if resume else None
        if existing_et:
            print("Reusing finished MLflow run extra-trees-v1:", existing_et["mlflow_run_id"], flush=True)
            comparison_rows.append(existing_et)
        else:
            print("Running extra-trees-v1...", flush=True)
            cv_mean, cv_std = _evaluate_sklearn_cv(
                lambda: _build_extra_trees_pipeline(cat_cols, num_cols), X_train, y_train_log, cv_splits
            )
            t0 = time.perf_counter()
            et = _build_extra_trees_pipeline(cat_cols, num_cols).fit(X_train, y_train_log)
            dur = round(time.perf_counter() - t0, 3)
            preds_log = et.predict(X_test)
            et_metrics = {
                "cv_rmse_mean": cv_mean,
                "cv_rmse_std": cv_std,
                **compute_regression_metrics(y_test_lkr, preds_log),
                "prediction_latency_ms": measure_prediction_latency_ms(et.predict, X_test),
                "training_duration_s": dur,
            }
            et_path = tmp_dir / "extra_trees.joblib"
            joblib.dump(et, et_path, compress=3)
            et_metrics["model_size_bytes"] = et_path.stat().st_size
            run_id, _ = log_model_run(
                "extra-trees-v1", "extra_trees", et,
                {"n_estimators": 500, "min_samples_leaf": 2, "max_features": 0.8},
                et_metrics, record_counts, split_strategy, False, [schema_path, val_report_path], et_path,
            )
            comparison_rows.append({"run_name": "extra-trees-v1", "mlflow_run_id": run_id, **et_metrics})

        # 4. LightGBM baseline (always compute predictions for voting comparison; reuse MLflow run if finished)
        print("Running lightgbm-baseline-v1...", flush=True)
        lgb_res = _fit_eval_lightgbm(X_train, y_train_log, X_test, cat_cols, cv_splits)
        lgb_metrics = {
            "cv_rmse_mean": lgb_res["cv_rmse_mean"],
            "cv_rmse_std": lgb_res["cv_rmse_std"],
            **compute_regression_metrics(y_test_lkr, lgb_res["test_preds_log"]),
            "prediction_latency_ms": lgb_res["prediction_latency_ms"],
            "training_duration_s": lgb_res["training_duration_s"],
        }
        existing_lgb = _get_existing_finished_run("lightgbm-baseline-v1") if resume else None
        if existing_lgb:
            print("Reusing finished MLflow run lightgbm-baseline-v1:", existing_lgb["mlflow_run_id"], flush=True)
            comparison_rows.append(existing_lgb)
        else:
            lgb_path = tmp_dir / "lightgbm.joblib"
            joblib.dump(lgb_res["model"], lgb_path, compress=3)
            lgb_metrics["model_size_bytes"] = lgb_path.stat().st_size
            run_id, _ = log_model_run(
                "lightgbm-baseline-v1", "lightgbm", lgb_res["model"], lgb_res["params"], lgb_metrics,
                record_counts, split_strategy, False, [schema_path, val_report_path], lgb_path,
            )
            comparison_rows.append({"run_name": "lightgbm-baseline-v1", "mlflow_run_id": run_id, **lgb_metrics})

        # 5. CatBoost baseline (without source)
        print("Running catboost-baseline-v1...", flush=True)
        cb_base_params = {
            "iterations": 800,
            "depth": 6,
            "learning_rate": 0.05,
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "l2_leaf_reg": 5,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
            "random_seed": RANDOM_STATE,
            "od_type": "Iter",
            "od_wait": 75,
            "allow_writing_files": False,
            **cb_device_kwargs,
        }
        cv_mean, cv_std, eff_iters, _ = _evaluate_catboost_cv(
            cb_base_params, X_train, y_train_log, cat_cols, cv_splits
        )
        cb_base_model, dur = _fit_final_catboost(cb_base_params, eff_iters, X_train, y_train_log, cat_cols)
        cb_base_preds = cb_base_model.predict(X_test)
        cb_base_metrics = {
            "cv_rmse_mean": cv_mean,
            "cv_rmse_std": cv_std,
            **compute_regression_metrics(y_test_lkr, cb_base_preds),
            "prediction_latency_ms": measure_prediction_latency_ms(cb_base_model.predict, X_test),
            "training_duration_s": dur,
        }
        cb_base_path = tmp_dir / "catboost_baseline.cbm"
        cb_base_model.save_model(str(cb_base_path))
        cb_base_metrics["model_size_bytes"] = cb_base_path.stat().st_size
        run_id, _ = log_model_run(
            "catboost-baseline-v1", "catboost", cb_base_model,
            {**cb_base_params, "effective_iterations": eff_iters},
            cb_base_metrics, record_counts, split_strategy, False,
            [schema_path, val_report_path], cb_base_path,
        )
        comparison_rows.append({"run_name": "catboost-baseline-v1", "mlflow_run_id": run_id, **cb_base_metrics})

        # 6. Ablation: CatBoost WITH 'source' column (Section 6.2)
        print("Running catboost-with-source-ablation...")
        _, cat_cols_src, _ = get_feature_columns(include_source=True)
        X_train_src = build_feature_dataframe(train_df, include_source=True)
        X_test_src = build_feature_dataframe(test_df, include_source=True)
        cv_mean_s, cv_std_s, eff_iters_s, _ = _evaluate_catboost_cv(
            cb_base_params, X_train_src, y_train_log, cat_cols_src, cv_splits
        )
        cb_src_model, dur_s = _fit_final_catboost(cb_base_params, eff_iters_s, X_train_src, y_train_log, cat_cols_src)
        cb_src_preds = cb_src_model.predict(X_test_src)
        cb_src_metrics = {
            "cv_rmse_mean": cv_mean_s,
            "cv_rmse_std": cv_std_s,
            **compute_regression_metrics(y_test_lkr, cb_src_preds),
            "prediction_latency_ms": measure_prediction_latency_ms(cb_src_model.predict, X_test_src),
            "training_duration_s": dur_s,
        }
        cb_src_path = tmp_dir / "catboost_with_source.cbm"
        cb_src_model.save_model(str(cb_src_path))
        cb_src_metrics["model_size_bytes"] = cb_src_path.stat().st_size
        run_id, _ = log_model_run(
            "catboost-with-source-ablation", "catboost", cb_src_model,
            {**cb_base_params, "effective_iterations": eff_iters_s},
            cb_src_metrics, record_counts, split_strategy, True,
            [val_report_path], cb_src_path,
        )
        comparison_rows.append({"run_name": "catboost-with-source-ablation", "mlflow_run_id": run_id, **cb_src_metrics})

        # 7. CatBoost hyperparameter search (20 trials on CV)
        print(f"Tuning CatBoost across {n_tuning_trials} random configurations (3-fold CV)...", flush=True)
        candidates = _sample_catboost_candidates(n_trials=n_tuning_trials, device_kwargs=cb_device_kwargs)
        tuning_records: list[dict[str, Any]] = []
        best_trial: dict[str, Any] | None = None

        for idx, cand in enumerate(candidates, start=1):
            c_mean, c_std, c_eff_iters, c_oof = _evaluate_catboost_cv(
                cand, X_train, y_train_log, cat_cols, cv_splits
            )
            trial_summary = {
                "trial": idx,
                "cv_rmse_mean": c_mean,
                "cv_rmse_std": c_std,
                "effective_iterations": c_eff_iters,
                **{k: cand[k] for k in ["depth", "learning_rate", "iterations", "l2_leaf_reg", "random_strength", "bagging_temperature"]},
            }
            tuning_records.append(trial_summary)
            print(f"  Trial {idx}/{n_tuning_trials}: cv_rmse={c_mean:.5f} +/- {c_std:.5f} (depth={cand['depth']}, lr={cand['learning_rate']})", flush=True)
            if best_trial is None or c_mean < best_trial["cv_rmse_mean"]:
                best_trial = {
                    **trial_summary,
                    "full_params": cand,
                    "oof_preds_log": c_oof,
                }

        assert best_trial is not None
        tuning_path = REPORTS_DIR / "catboost_tuning_trials.json"
        tuning_path.write_text(json.dumps(tuning_records, indent=2), encoding="utf-8")

        best_cb_model, dur_best = _fit_final_catboost(
            best_trial["full_params"],
            best_trial["effective_iterations"],
            X_train,
            y_train_log,
            cat_cols,
        )
        best_cb_preds = best_cb_model.predict(X_test)
        best_cb_metrics = {
            "cv_rmse_mean": best_trial["cv_rmse_mean"],
            "cv_rmse_std": best_trial["cv_rmse_std"],
            **compute_regression_metrics(y_test_lkr, best_cb_preds),
            "prediction_latency_ms": measure_prediction_latency_ms(best_cb_model.predict, X_test),
            "training_duration_s": dur_best,
        }

        # 8. Optional Weighted Voting blend (CatBoost tuned + LightGBM) selected by OOF CV RMSE
        print("Evaluating voting-cat-lgbm-v1 (OOF CV weight selection)...")
        best_w = 0.7
        best_blend_cv = float("inf")
        for w in [0.5, 0.6, 0.7, 0.8, 0.9]:
            oof_blend = w * best_trial["oof_preds_log"] + (1.0 - w) * lgb_res["oof_preds_log"]
            score = _rmse_log(y_train_log, oof_blend)
            if score < best_blend_cv:
                best_blend_cv = score
                best_w = w
        voting_preds_log = best_w * best_cb_preds + (1.0 - best_w) * lgb_res["test_preds_log"]
        voting_metrics = {
            "cv_rmse_mean": round(best_blend_cv, 5),
            "cv_rmse_std": 0.0,
            **compute_regression_metrics(y_test_lkr, voting_preds_log),
            "prediction_latency_ms": round(best_cb_metrics["prediction_latency_ms"] + lgb_metrics["prediction_latency_ms"], 3),
            "training_duration_s": round(dur_best + lgb_res["training_duration_s"], 2),
        }
        run_id_vote, _ = log_model_run(
            "voting-cat-lgbm-v1", "voting", None,
            {"catboost_weight": best_w, "lightgbm_weight": round(1.0 - best_w, 2)},
            voting_metrics, record_counts, split_strategy, False, [schema_path, val_report_path], None,
        )
        comparison_rows.append({"run_name": "voting-cat-lgbm-v1", "mlflow_run_id": run_id_vote, **voting_metrics})

        # 9. Temporal evaluation (train on pre-2026 rows, test on posted_year == 2026)
        temporal_path = REPORTS_DIR / "temporal_evaluation.json"
        if "posted_year" in validated_df.columns and (validated_df["posted_year"] == 2026).any():
            pre_2026 = validated_df[validated_df["posted_year"] < 2026].reset_index(drop=True)
            only_2026 = validated_df[validated_df["posted_year"] == 2026].reset_index(drop=True)
            X_pre = build_feature_dataframe(pre_2026, include_source=False)
            y_pre_log = np.log1p(pre_2026[TARGET_COLUMN].to_numpy(dtype=float))
            X_2026 = build_feature_dataframe(only_2026, include_source=False)
            y_2026_lkr = only_2026[TARGET_COLUMN].to_numpy(dtype=float)
            temp_model, temp_dur = _fit_final_catboost(
                best_trial["full_params"], best_trial["effective_iterations"], X_pre, y_pre_log, cat_cols
            )
            temp_preds = temp_model.predict(X_2026)
            temp_metrics = compute_regression_metrics(y_2026_lkr, temp_preds)
            temporal_report = {
                "train_rows_pre_2026": len(pre_2026),
                "test_rows_2026": len(only_2026),
                "training_duration_s": temp_dur,
                **temp_metrics,
            }
            temporal_path.write_text(json.dumps(temporal_report, indent=2), encoding="utf-8")

        # Export final production CatBoost artifacts & plots
        prod_model_path = ARTIFACTS_DIR / "rental_catboost.cbm"
        best_cb_model.save_model(str(prod_model_path))
        best_cb_metrics["model_size_bytes"] = prod_model_path.stat().st_size

        segment_stats = compute_segment_stability(test_df, best_cb_preds)
        segment_path = REPORTS_DIR / "segment_evaluation.json"
        segment_path.write_text(json.dumps(segment_stats, indent=2), encoding="utf-8")

        # Preliminary comparison CSV (updated with final run ID right after logging)
        pre_comp_df = pd.DataFrame(comparison_rows + [{"run_name": "catboost-tuned-v1", "mlflow_run_id": "pending", **best_cb_metrics}])
        figures = generate_evaluation_plots(
            y_true_lkr=y_test_lkr,
            y_pred_log=best_cb_preds,
            feature_names=feature_order,
            feature_importances=best_cb_model.get_feature_importance(),
            comparison_df=pre_comp_df,
            segment_stats=segment_stats,
            figures_dir=FIGURES_DIR,
        )

        metrics_path = ARTIFACTS_DIR / "metrics.json"
        metrics_path.write_text(
            json.dumps(
                {
                    "selected_model": "catboost-tuned-v1",
                    "selection_rationale": (
                        "CatBoost handles high-cardinality Sri Lankan location categories natively without wide "
                        "one-hot matrices, runs with sub-millisecond/low-millisecond latency in a single .cbm artifact, "
                        "and avoids multi-model deployment complexity."
                    ),
                    **best_cb_metrics,
                    "source_ablation_delta_cv_rmse": round(
                        cb_src_metrics["cv_rmse_mean"] - cb_base_metrics["cv_rmse_mean"], 5
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        train_cfg_path = REPORTS_DIR / "training_config.json"
        train_cfg_path.write_text(
            json.dumps(
                {
                    "random_state": RANDOM_STATE,
                    "split_strategy": split_strategy,
                    "record_counts": record_counts,
                    "selected_catboost_params": {
                        **best_trial["full_params"],
                        "effective_iterations": best_trial["effective_iterations"],
                    },
                    "library_versions": get_library_versions(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        comp_csv_path = REPORTS_DIR / "model_comparison.csv"
        pre_comp_df.to_csv(comp_csv_path, index=False)

        # Write initial metadata so MLflow logs it cleanly, then update with final run_id
        metadata_path = ARTIFACTS_DIR / "model_metadata.json"
        dataset_url = os.environ.get("DATASET_URL", "PENDING_PUBLICATION").strip() or "PENDING_PUBLICATION"
        metadata = {
            "model_name": MODEL_NAME,
            "model_version": "1",
            "mlflow_run_id": "pending",
            "dataset_version": DATASET_VERSION,
            "dataset_url": dataset_url,
            "git_commit": get_git_commit(),
            "target": TARGET_COLUMN,
            "target_transform": "log1p",
            "schema_version": SCHEMA_VERSION,
            "test_mae_lkr": best_cb_metrics["test_mae_lkr"],
            "test_rmse_lkr": best_cb_metrics["test_rmse_lkr"],
            "test_median_ae_lkr": best_cb_metrics["test_median_ae_lkr"],
            "test_rmsle": best_cb_metrics["test_rmsle"],
            "test_r2": best_cb_metrics["test_r2"],
            "library_versions": get_library_versions(),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        # Log winning CatBoost tuned run and register model
        print("Logging selected catboost-tuned-v1 run to MLflow & S3...")
        artifact_list = [
            schema_path,
            metadata_path,
            metrics_path,
            comp_csv_path,
            val_report_path,
            segment_path,
            tuning_path,
            train_cfg_path,
            *figures,
        ]
        if temporal_path.exists():
            artifact_list.append(temporal_path)

        best_run_id, reg_version = log_model_run(
            run_name="catboost-tuned-v1",
            model_family="catboost",
            model_obj=best_cb_model,
            params={**best_trial["full_params"], "effective_iterations": best_trial["effective_iterations"]},
            metrics=best_cb_metrics,
            record_counts=record_counts,
            split_strategy=split_strategy,
            include_source=False,
            artifact_paths=artifact_list,
            local_model_path=prod_model_path,
            register_catboost=True,
        )

        # Update metadata and comparison CSV with real MLflow run ID & version
        metadata["mlflow_run_id"] = best_run_id
        metadata["model_version"] = reg_version
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        comparison_rows.append({"run_name": "catboost-tuned-v1", "mlflow_run_id": best_run_id, **best_cb_metrics})
        final_comp_df = pd.DataFrame(comparison_rows)
        final_comp_df.to_csv(comp_csv_path, index=False)

        selected_run_txt = REPORTS_DIR / "selected_mlflow_run.txt"
        selected_run_txt.write_text(
            f"run_name=catboost-tuned-v1\n"
            f"mlflow_run_id={best_run_id}\n"
            f"registered_model_name={MODEL_NAME}\n"
            f"model_version={reg_version}\n"
            f"test_mae_lkr={best_cb_metrics['test_mae_lkr']}\n"
            f"test_rmse_lkr={best_cb_metrics['test_rmse_lkr']}\n",
            encoding="utf-8",
        )

    print("Training pipeline complete. Selected run:", best_run_id)
    return {"selected_run_id": best_run_id, "model_version": reg_version, "comparison": comparison_rows}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train, evaluate, and log Sri Lankan rental models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_FEATURES_DATA_PATH)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_training_pipeline(data_path=args.data, n_tuning_trials=args.trials, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
