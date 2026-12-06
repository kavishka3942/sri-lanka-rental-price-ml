"""Run Phase 2 reproducible baselines and Phase 3 Optuna CV hyperparameter searches.

Strictly isolated from the untouched test set: no test rows are ever read or
evaluated during baselines CV or hyperparameter optimization.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor

from src.candidate_predictor import FoldSafeCategoricalEncoder
from src.config import RANDOM_STATE
from src.evaluate import measure_prediction_latency_ms
from src.tuning_common import (
    EXPANDED_REPORTS_DIR,
    build_extra_trees_pipeline,
    build_ridge_pipeline,
    detect_catboost_device,
    evaluate_cv_catboost,
    evaluate_cv_lightgbm,
    evaluate_cv_sklearn,
    evaluate_cv_xgboost,
    load_locked_splits,
    log_expanded_mlflow_run,
    save_json_atomic,
    setup_mlflow_expanded,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Default experiment cutoff: 2026-12-06T21:50:00+05:30 (~32 min before 2h deadline)
DEFAULT_STOP_ISO = "2026-12-06T21:50:00+05:30"


def _measure_batch_latency_ms(predict_fn, df_batch: pd.DataFrame, repeats: int = 10) -> float:
    _ = predict_fn(df_batch)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict_fn(df_batch)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 3)


def run_baselines(data_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Run Phase 2 baselines strictly on training pool + 3-fold grouped CV."""
    setup_mlflow_expanded()
    EXPANDED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train = data_bundle["X_train"]
    y_train_log = data_bundle["y_train_log"]
    y_train_lkr = data_bundle["y_train_lkr"]
    cat_cols = data_bundle["cat_cols"]
    num_cols = data_bundle["num_cols"]
    cv_splits = data_bundle["cv_splits"]
    cb_device_kwargs, cb_dev_label = detect_catboost_device()

    rows: list[dict[str, Any]] = []
    sample_batch = X_train.iloc[:64].copy()

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        # 1. Dummy median
        print("[Baseline] Running dummy-median...", flush=True)
        cv_res = evaluate_cv_sklearn(
            lambda: DummyRegressor(strategy="median"), X_train, y_train_log, y_train_lkr, cv_splits
        )
        t0 = time.perf_counter()
        m_dummy = DummyRegressor(strategy="median").fit(X_train, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        p_dummy = tmp_dir / "dummy.joblib"
        joblib.dump(m_dummy, p_dummy, compress=3)
        size_b = p_dummy.stat().st_size
        lat_1 = measure_prediction_latency_ms(m_dummy.predict, X_train)
        lat_64 = _measure_batch_latency_ms(m_dummy.predict, sample_batch)
        metrics = {
            "cv_rmse_mean": cv_res["cv_rmse_mean"],
            "cv_rmse_std": cv_res["cv_rmse_std"],
            "cv_fold_0_rmse": cv_res["fold_scores"][0],
            "cv_fold_1_rmse": cv_res["fold_scores"][1],
            "cv_fold_2_rmse": cv_res["fold_scores"][2],
            "cv_oof_mae_lkr": cv_res["cv_oof_mae_lkr"],
            "cv_oof_rmse_lkr": cv_res["cv_oof_rmse_lkr"],
            "cv_oof_median_ae_lkr": cv_res["cv_oof_median_ae_lkr"],
            "cv_oof_rmsle": cv_res["cv_oof_rmsle"],
            "cv_oof_r2": cv_res["cv_oof_r2"],
            "training_duration_s": dur,
            "prediction_latency_ms": lat_1,
            "batch64_latency_ms": lat_64,
            "model_size_bytes": size_b,
        }
        run_id = log_expanded_mlflow_run(
            "baseline-dummy-median", "dummy", "baseline", {"strategy": "median"}, metrics,
            data_bundle, "CPU", "none",
        )
        rows.append({"run_name": "baseline-dummy-median", "model_family": "dummy", "mlflow_run_id": run_id, **metrics})

        # 2. Ridge + OneHot
        print("[Baseline] Running ridge-onehot...", flush=True)
        cv_res = evaluate_cv_sklearn(
            lambda: build_ridge_pipeline(cat_cols, num_cols), X_train, y_train_log, y_train_lkr, cv_splits
        )
        t0 = time.perf_counter()
        m_ridge = build_ridge_pipeline(cat_cols, num_cols).fit(X_train, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        p_ridge = tmp_dir / "ridge.joblib"
        joblib.dump(m_ridge, p_ridge, compress=3)
        size_b = p_ridge.stat().st_size
        lat_1 = measure_prediction_latency_ms(m_ridge.predict, X_train)
        lat_64 = _measure_batch_latency_ms(m_ridge.predict, sample_batch)
        metrics = {
            "cv_rmse_mean": cv_res["cv_rmse_mean"],
            "cv_rmse_std": cv_res["cv_rmse_std"],
            "cv_fold_0_rmse": cv_res["fold_scores"][0],
            "cv_fold_1_rmse": cv_res["fold_scores"][1],
            "cv_fold_2_rmse": cv_res["fold_scores"][2],
            "cv_oof_mae_lkr": cv_res["cv_oof_mae_lkr"],
            "cv_oof_rmse_lkr": cv_res["cv_oof_rmse_lkr"],
            "cv_oof_median_ae_lkr": cv_res["cv_oof_median_ae_lkr"],
            "cv_oof_rmsle": cv_res["cv_oof_rmsle"],
            "cv_oof_r2": cv_res["cv_oof_r2"],
            "training_duration_s": dur,
            "prediction_latency_ms": lat_1,
            "batch64_latency_ms": lat_64,
            "model_size_bytes": size_b,
        }
        run_id = log_expanded_mlflow_run(
            "baseline-ridge-onehot", "ridge", "baseline", {"alpha": 10.0, "min_frequency": 5}, metrics,
            data_bundle, "CPU", "OneHotEncoder(min_frequency=5)+StandardScaler",
        )
        rows.append({"run_name": "baseline-ridge-onehot", "model_family": "ridge", "mlflow_run_id": run_id, **metrics})

        # 3. Extra Trees baseline (existing config)
        print("[Baseline] Running extra-trees-baseline...", flush=True)
        et_base_params = {
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "max_features": 0.8,
            "bootstrap": False,
            "criterion": "squared_error",
            "n_jobs": 6,
            "random_state": RANDOM_STATE,
        }
        cv_res = evaluate_cv_sklearn(
            lambda: build_extra_trees_pipeline(cat_cols, num_cols, et_base_params),
            X_train, y_train_log, y_train_lkr, cv_splits,
        )
        t0 = time.perf_counter()
        m_et = build_extra_trees_pipeline(cat_cols, num_cols, et_base_params).fit(X_train, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        p_et = tmp_dir / "extra_trees_baseline.joblib"
        joblib.dump(m_et, p_et, compress=3)
        size_b = p_et.stat().st_size
        lat_1 = measure_prediction_latency_ms(m_et.predict, X_train)
        lat_64 = _measure_batch_latency_ms(m_et.predict, sample_batch)
        metrics = {
            "cv_rmse_mean": cv_res["cv_rmse_mean"],
            "cv_rmse_std": cv_res["cv_rmse_std"],
            "cv_fold_0_rmse": cv_res["fold_scores"][0],
            "cv_fold_1_rmse": cv_res["fold_scores"][1],
            "cv_fold_2_rmse": cv_res["fold_scores"][2],
            "cv_oof_mae_lkr": cv_res["cv_oof_mae_lkr"],
            "cv_oof_rmse_lkr": cv_res["cv_oof_rmse_lkr"],
            "cv_oof_median_ae_lkr": cv_res["cv_oof_median_ae_lkr"],
            "cv_oof_rmsle": cv_res["cv_oof_rmsle"],
            "cv_oof_r2": cv_res["cv_oof_r2"],
            "training_duration_s": dur,
            "prediction_latency_ms": lat_1,
            "batch64_latency_ms": lat_64,
            "model_size_bytes": size_b,
        }
        run_id = log_expanded_mlflow_run(
            "baseline-extra-trees", "extra_trees", "baseline", et_base_params, metrics,
            data_bundle, "CPU", "Pipeline(OrdinalEncoder(unknown=-1))",
        )
        rows.append({"run_name": "baseline-extra-trees", "model_family": "extra_trees", "mlflow_run_id": run_id, "params": et_base_params, **metrics})

        # 4. LightGBM baseline (existing config, fold-safe CategoricalDtype)
        print("[Baseline] Running lightgbm-baseline...", flush=True)
        lgb_base_params = {
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 20,
            "min_split_gain": 0.0,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": RANDOM_STATE,
            "n_jobs": 6,
            "verbosity": -1,
        }
        cv_res = evaluate_cv_lightgbm(
            lgb_base_params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits, stopping_rounds=75
        )
        final_lgb_params = {**lgb_base_params, "n_estimators": max(100, cv_res["effective_n_estimators"])}
        t0 = time.perf_counter()
        enc_lgb = FoldSafeCategoricalEncoder(cat_cols=cat_cols, as_int=False)
        X_tr_lgb = enc_lgb.fit_transform(X_train)
        m_lgb = LGBMRegressor(**final_lgb_params).fit(X_tr_lgb, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        p_lgb = tmp_dir / "lightgbm_baseline.joblib"
        joblib.dump({"encoder": enc_lgb, "model": m_lgb}, p_lgb, compress=3)
        size_b = p_lgb.stat().st_size
        lat_1 = measure_prediction_latency_ms(lambda d: m_lgb.predict(enc_lgb.transform(d)), X_train)
        lat_64 = _measure_batch_latency_ms(lambda d: m_lgb.predict(enc_lgb.transform(d)), sample_batch)
        metrics = {
            "cv_rmse_mean": cv_res["cv_rmse_mean"],
            "cv_rmse_std": cv_res["cv_rmse_std"],
            "cv_fold_0_rmse": cv_res["fold_scores"][0],
            "cv_fold_1_rmse": cv_res["fold_scores"][1],
            "cv_fold_2_rmse": cv_res["fold_scores"][2],
            "cv_oof_mae_lkr": cv_res["cv_oof_mae_lkr"],
            "cv_oof_rmse_lkr": cv_res["cv_oof_rmse_lkr"],
            "cv_oof_median_ae_lkr": cv_res["cv_oof_median_ae_lkr"],
            "cv_oof_rmsle": cv_res["cv_oof_rmsle"],
            "cv_oof_r2": cv_res["cv_oof_r2"],
            "effective_n_estimators": final_lgb_params["n_estimators"],
            "training_duration_s": dur,
            "prediction_latency_ms": lat_1,
            "batch64_latency_ms": lat_64,
            "model_size_bytes": size_b,
        }
        run_id = log_expanded_mlflow_run(
            "baseline-lightgbm", "lightgbm", "baseline", final_lgb_params, metrics,
            data_bundle, "CPU", "FoldSafeCategoricalEncoder(0=unknown, aligned CategoricalDtype)",
        )
        rows.append({"run_name": "baseline-lightgbm", "model_family": "lightgbm", "mlflow_run_id": run_id, "params": final_lgb_params, **metrics})

        # 5. CatBoost baseline (existing config)
        print("[Baseline] Running catboost-baseline...", flush=True)
        cb_base_params = {
            "iterations": 800,
            "depth": 6,
            "learning_rate": 0.05,
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "l2_leaf_reg": 5.0,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
            "random_seed": RANDOM_STATE,
            "od_type": "Iter",
            "od_wait": 75,
            "allow_writing_files": False,
            **cb_device_kwargs,
        }
        cv_res = evaluate_cv_catboost(cb_base_params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits)
        cb_fit_params = dict(cb_base_params)
        cb_fit_params["iterations"] = max(100, cv_res["effective_iterations"])
        cb_fit_params.pop("od_type", None)
        cb_fit_params.pop("od_wait", None)
        t0 = time.perf_counter()
        m_cb = CatBoostRegressor(**cb_fit_params)
        m_cb.fit(X_train, y_train_log, cat_features=cat_cols, verbose=False)
        dur = round(time.perf_counter() - t0, 3)
        p_cb = tmp_dir / "catboost_baseline.cbm"
        m_cb.save_model(str(p_cb))
        size_b = p_cb.stat().st_size
        lat_1 = measure_prediction_latency_ms(m_cb.predict, X_train)
        lat_64 = _measure_batch_latency_ms(m_cb.predict, sample_batch)
        metrics = {
            "cv_rmse_mean": cv_res["cv_rmse_mean"],
            "cv_rmse_std": cv_res["cv_rmse_std"],
            "cv_fold_0_rmse": cv_res["fold_scores"][0],
            "cv_fold_1_rmse": cv_res["fold_scores"][1],
            "cv_fold_2_rmse": cv_res["fold_scores"][2],
            "cv_oof_mae_lkr": cv_res["cv_oof_mae_lkr"],
            "cv_oof_rmse_lkr": cv_res["cv_oof_rmse_lkr"],
            "cv_oof_median_ae_lkr": cv_res["cv_oof_median_ae_lkr"],
            "cv_oof_rmsle": cv_res["cv_oof_rmsle"],
            "cv_oof_r2": cv_res["cv_oof_r2"],
            "effective_iterations": cb_fit_params["iterations"],
            "training_duration_s": dur,
            "prediction_latency_ms": lat_1,
            "batch64_latency_ms": lat_64,
            "model_size_bytes": size_b,
        }
        run_id = log_expanded_mlflow_run(
            "baseline-catboost", "catboost", "baseline", {**cb_base_params, "effective_iterations": cb_fit_params["iterations"]},
            metrics, data_bundle, cb_dev_label, "Native string categoricals (CatBoost)",
        )
        rows.append({"run_name": "baseline-catboost", "model_family": "catboost", "mlflow_run_id": run_id, "params": {**cb_base_params, "effective_iterations": cb_fit_params["iterations"]}, **metrics})

        # 6. XGBoost baseline (optional 4th model reference)
        print("[Baseline] Running xgboost-baseline...", flush=True)
        xgb_base_params = {
            "n_estimators": 1000,
            "max_depth": 6,
            "learning_rate": 0.05,
            "min_child_weight": 5.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "gamma": 0.0,
            "tree_method": "hist",
            "device": "cpu",
            "enable_categorical": True,
            "max_cat_to_onehot": 10,
            "early_stopping_rounds": 75,
            "random_state": RANDOM_STATE,
            "n_jobs": 6,
        }
        cv_res = evaluate_cv_xgboost(xgb_base_params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits)
        xgb_fit_params = dict(xgb_base_params)
        xgb_fit_params["n_estimators"] = max(100, cv_res["effective_n_estimators"])
        xgb_fit_params.pop("early_stopping_rounds", None)
        t0 = time.perf_counter()
        enc_xgb = FoldSafeCategoricalEncoder(cat_cols=cat_cols, as_int=False)
        X_tr_xgb = enc_xgb.fit_transform(X_train)
        m_xgb = XGBRegressor(**xgb_fit_params).fit(X_tr_xgb, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        p_xgb = tmp_dir / "xgboost_baseline.joblib"
        joblib.dump({"encoder": enc_xgb, "model": m_xgb}, p_xgb, compress=3)
        size_b = p_xgb.stat().st_size
        lat_1 = measure_prediction_latency_ms(lambda d: m_xgb.predict(enc_xgb.transform(d)), X_train)
        lat_64 = _measure_batch_latency_ms(lambda d: m_xgb.predict(enc_xgb.transform(d)), sample_batch)
        metrics = {
            "cv_rmse_mean": cv_res["cv_rmse_mean"],
            "cv_rmse_std": cv_res["cv_rmse_std"],
            "cv_fold_0_rmse": cv_res["fold_scores"][0],
            "cv_fold_1_rmse": cv_res["fold_scores"][1],
            "cv_fold_2_rmse": cv_res["fold_scores"][2],
            "cv_oof_mae_lkr": cv_res["cv_oof_mae_lkr"],
            "cv_oof_rmse_lkr": cv_res["cv_oof_rmse_lkr"],
            "cv_oof_median_ae_lkr": cv_res["cv_oof_median_ae_lkr"],
            "cv_oof_rmsle": cv_res["cv_oof_rmsle"],
            "cv_oof_r2": cv_res["cv_oof_r2"],
            "effective_n_estimators": xgb_fit_params["n_estimators"],
            "training_duration_s": dur,
            "prediction_latency_ms": lat_1,
            "batch64_latency_ms": lat_64,
            "model_size_bytes": size_b,
        }
        run_id = log_expanded_mlflow_run(
            "baseline-xgboost", "xgboost", "baseline", {**xgb_base_params, "effective_n_estimators": xgb_fit_params["n_estimators"]},
            metrics, data_bundle, "CPU", "FoldSafeCategoricalEncoder + XGBRegressor(enable_categorical=True)",
        )
        rows.append({"run_name": "baseline-xgboost", "model_family": "xgboost", "mlflow_run_id": run_id, "params": {**xgb_base_params, "effective_n_estimators": xgb_fit_params["n_estimators"]}, **metrics})

    save_json_atomic(EXPANDED_REPORTS_DIR / "baseline_cv_results.json", rows)
    pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in rows]).to_csv(
        EXPANDED_REPORTS_DIR / "baseline_cv_results.csv", index=False
    )
    print("Saved baseline CV results to reports/expanded_tuning/baseline_cv_results.json", flush=True)
    return rows


def _persist_trial_record(family: str, records: list[dict[str, Any]]) -> None:
    save_json_atomic(EXPANDED_REPORTS_DIR / f"trials_{family}.json", records)
    flat_rows = []
    for rec in records:
        row = {k: v for k, v in rec.items() if k != "params"}
        for pk, pv in rec.get("params", {}).items():
            row[f"hp_{pk}"] = pv
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(EXPANDED_REPORTS_DIR / f"trials_{family}.csv", index=False)


def run_optuna_tuning(
    family: str,
    n_trials: int,
    data_bundle: dict[str, Any],
    stop_iso: str,
) -> dict[str, Any]:
    """Run Optuna hyperparameter optimization for one model family on CV only."""
    setup_mlflow_expanded()
    EXPANDED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stop_ts = datetime.fromisoformat(stop_iso).timestamp()

    X_train = data_bundle["X_train"]
    y_train_log = data_bundle["y_train_log"]
    y_train_lkr = data_bundle["y_train_lkr"]
    cat_cols = data_bundle["cat_cols"]
    num_cols = data_bundle["num_cols"]
    cv_splits = data_bundle["cv_splits"]

    cb_device_kwargs, cb_dev_label = detect_catboost_device()
    exec_device = cb_dev_label if family == "catboost" else "CPU"
    pre_cfg = {
        "catboost": "Native string categoricals (CatBoost)",
        "lightgbm": "FoldSafeCategoricalEncoder(0=unknown, aligned CategoricalDtype)",
        "extra_trees": "Pipeline(OrdinalEncoder(unknown=-1))",
        "xgboost": "FoldSafeCategoricalEncoder + XGBRegressor(enable_categorical=True)",
    }[family]

    n_startup = 20 if family == "lightgbm" else 15
    study_path = EXPANDED_REPORTS_DIR / f"optuna_{family}.db"
    if study_path.exists():
        study_path.unlink()
    study = optuna.create_study(
        study_name=f"{family}_expanded_v2",
        storage=f"sqlite:///{study_path}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE, n_startup_trials=12),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=n_startup, n_warmup_steps=1, interval_steps=1),
    )

    # Seed initial trials across the three CatBoost grow policies
    if family == "catboost":
        study.enqueue_trial({
            "grow_policy": "SymmetricTree",
            "depth_sym": 8,
            "learning_rate": 0.08,
            "l2_leaf_reg": 10.0,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
            "border_count": 128,
        })
        study.enqueue_trial({
            "grow_policy": "Depthwise",
            "depth_dw": 8,
            "min_data_in_leaf_dw": 20,
            "learning_rate": 0.06,
            "l2_leaf_reg": 5.0,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
            "border_count": 128,
        })
        study.enqueue_trial({
            "grow_policy": "Lossguide",
            "depth_lg": 10,
            "max_leaves": 64,
            "min_data_in_leaf_lg": 20,
            "learning_rate": 0.06,
            "l2_leaf_reg": 5.0,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
            "border_count": 128,
        })
    elif family == "lightgbm":
        study.enqueue_trial({
            "max_depth": -1,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "min_child_samples": 20,
            "min_split_gain": 0.0,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha_zero": False,
            "reg_alpha_pos": 0.1,
            "reg_lambda_zero": False,
            "reg_lambda_pos": 1.0,
            "max_bin": 255,
            "cat_smooth": 10.0,
            "min_data_per_group": 100,
        })
    elif family == "extra_trees":
        study.enqueue_trial({
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "max_features": 0.8,
            "bootstrap": False,
            "criterion": "squared_error",
        })
    elif family == "xgboost":
        study.enqueue_trial({
            "max_depth": 6,
            "learning_rate": 0.05,
            "min_child_weight": 5.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "gamma_zero": True,
            "reg_alpha_zero": False,
            "reg_alpha_pos": 0.1,
            "reg_lambda": 1.0,
            "max_bin": 256,
            "max_cat_to_onehot": 10,
            "max_cat_threshold": 64,
        })

    records: list[dict[str, Any]] = []

    def _build_params(trial: optuna.Trial) -> dict[str, Any]:
        if family == "catboost":
            grow_policy = trial.suggest_categorical("grow_policy", ["SymmetricTree", "Depthwise", "Lossguide"])
            params: dict[str, Any] = {
                "grow_policy": grow_policy,
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
                "iterations": 1800,
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 10.0),
                "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "random_seed": RANDOM_STATE,
                "od_type": "Iter",
                "od_wait": 60,
                "allow_writing_files": False,
                **cb_device_kwargs,
            }
            if grow_policy == "SymmetricTree":
                params["depth"] = trial.suggest_int("depth_sym", 4, 9)
            elif grow_policy == "Depthwise":
                params["depth"] = trial.suggest_int("depth_dw", 4, 12)
                params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf_dw", 5, 100)
            else:  # Lossguide
                params["depth"] = trial.suggest_int("depth_lg", 4, 12)
                params["max_leaves"] = trial.suggest_int("max_leaves", 16, 96)
                params["min_data_in_leaf"] = trial.suggest_int("min_data_in_leaf_lg", 5, 100)
            return params

        if family == "lightgbm":
            max_depth = trial.suggest_categorical("max_depth", [-1, 5, 6, 7, 8, 10, 12, 16])
            raw_leaves = trial.suggest_int("num_leaves", 15, 255)
            eff_leaves = max(15, min(raw_leaves, (2**max_depth) - 1)) if max_depth > 0 else raw_leaves
            subsample = trial.suggest_float("subsample", 0.6, 1.0)
            subsample_freq = trial.suggest_int("subsample_freq", 1, 5) if subsample < 0.999 else 0
            reg_alpha = 0.0 if trial.suggest_categorical("reg_alpha_zero", [True, False]) else trial.suggest_float("reg_alpha_pos", 1e-4, 20.0, log=True)
            reg_lambda = 0.0 if trial.suggest_categorical("reg_lambda_zero", [True, False]) else trial.suggest_float("reg_lambda_pos", 1e-4, 50.0, log=True)
            return {
                "n_estimators": 3000,
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
                "num_leaves": eff_leaves,
                "max_depth": max_depth,
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
                "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
                "subsample": subsample,
                "subsample_freq": subsample_freq,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha": reg_alpha,
                "reg_lambda": reg_lambda,
                "max_bin": trial.suggest_categorical("max_bin", [127, 255, 511]),
                "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 50.0, log=True),
                "min_data_per_group": trial.suggest_int("min_data_per_group", 10, 150),
                "random_state": RANDOM_STATE,
                "n_jobs": 6,
                "verbosity": -1,
            }

        if family == "extra_trees":
            bootstrap = trial.suggest_categorical("bootstrap", [True, False])
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 300, 1500, step=100),
                "max_depth": trial.suggest_categorical("max_depth", [None, 12, 18, 24, 32, 45]),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.4, 0.6, 0.8, 1.0]),
                "bootstrap": bootstrap,
                "criterion": trial.suggest_categorical("criterion", ["squared_error", "poisson"]),
                "random_state": RANDOM_STATE,
                "n_jobs": 6,
            }
            if bootstrap:
                params["max_samples"] = trial.suggest_float("max_samples", 0.6, 1.0)
            return params

        # xgboost
        gamma = 0.0 if trial.suggest_categorical("gamma_zero", [True, False]) else trial.suggest_float("gamma_pos", 1e-4, 2.0, log=True)
        reg_alpha = 0.0 if trial.suggest_categorical("reg_alpha_zero", [True, False]) else trial.suggest_float("reg_alpha_pos", 1e-4, 20.0, log=True)
        return {
            "n_estimators": 3000,
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 100.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": gamma,
            "reg_alpha": reg_alpha,
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
            "max_bin": trial.suggest_categorical("max_bin", [128, 256, 512]),
            "max_cat_to_onehot": trial.suggest_categorical("max_cat_to_onehot", [4, 10, 20]),
            "max_cat_threshold": trial.suggest_categorical("max_cat_threshold", [32, 64, 128, 256]),
            "tree_method": "hist",
            "device": "cpu",
            "enable_categorical": True,
            "early_stopping_rounds": 100,
            "random_state": RANDOM_STATE,
            "n_jobs": 6,
        }

    def objective(trial: optuna.Trial) -> float:
        if time.time() >= stop_ts:
            study.stop()
            raise optuna.TrialPruned("Experiment stop cutoff reached before trial start.")

        trial_num = trial.number + 1
        params = _build_params(trial)
        t0 = time.perf_counter()

        try:
            if family == "catboost":
                res = evaluate_cv_catboost(params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits, trial=trial)
            elif family == "lightgbm":
                res = evaluate_cv_lightgbm(params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits, stopping_rounds=100, trial=trial)
            elif family == "extra_trees":
                res = evaluate_cv_sklearn(
                    lambda: build_extra_trees_pipeline(cat_cols, num_cols, params),
                    X_train, y_train_log, y_train_lkr, cv_splits, trial=trial,
                )
            else:
                res = evaluate_cv_xgboost(params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits, trial=trial)

            elapsed = round(time.perf_counter() - t0, 2)
            log_params = dict(params)
            if "effective_iterations" in res:
                log_params["effective_iterations"] = res["effective_iterations"]
            if "effective_n_estimators" in res:
                log_params["effective_n_estimators"] = res["effective_n_estimators"]

            metrics = {
                "cv_rmse_mean": res["cv_rmse_mean"],
                "cv_rmse_std": res["cv_rmse_std"],
                "cv_fold_0_rmse": res["fold_scores"][0],
                "cv_fold_1_rmse": res["fold_scores"][1],
                "cv_fold_2_rmse": res["fold_scores"][2],
                "cv_oof_mae_lkr": res["cv_oof_mae_lkr"],
                "cv_oof_rmse_lkr": res["cv_oof_rmse_lkr"],
                "cv_oof_median_ae_lkr": res["cv_oof_median_ae_lkr"],
                "cv_oof_rmsle": res["cv_oof_rmsle"],
                "cv_oof_r2": res["cv_oof_r2"],
                "training_duration_s": elapsed,
            }
            if "effective_iterations" in res:
                metrics["effective_iterations"] = res["effective_iterations"]
            if "effective_n_estimators" in res:
                metrics["effective_n_estimators"] = res["effective_n_estimators"]

            run_id = log_expanded_mlflow_run(
                run_name=f"tune-{family}-t{trial_num:03d}",
                model_family=family,
                stage="tuning",
                params=log_params,
                metrics=metrics,
                data_bundle=data_bundle,
                execution_device=exec_device,
                preprocessing_config=pre_cfg,
                trial_number=trial_num,
                status_tag="completed",
            )
            rec = {
                "trial": trial_num,
                "status": "completed",
                "mlflow_run_id": run_id,
                "params": log_params,
                **metrics,
            }
            records.append(rec)
            _persist_trial_record(family, records)
            print(
                f"[{family}] Trial {trial_num}/{n_trials} COMPLETED: cv_rmse={res['cv_rmse_mean']:.5f} +/- {res['cv_rmse_std']:.5f} ({elapsed}s)",
                flush=True,
            )
            return float(res["cv_rmse_mean"])

        except optuna.TrialPruned as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            fold0 = trial.user_attrs.get("fold_0_rmse")
            prune_metrics = {"training_duration_s": elapsed}
            if fold0 is not None:
                prune_metrics["cv_fold_0_rmse"] = float(fold0)
            run_id = log_expanded_mlflow_run(
                run_name=f"tune-{family}-t{trial_num:03d}-pruned",
                model_family=family,
                stage="tuning",
                params=params,
                metrics=prune_metrics,
                data_bundle=data_bundle,
                execution_device=exec_device,
                preprocessing_config=pre_cfg,
                trial_number=trial_num,
                status_tag="pruned",
                failure_reason=str(exc),
            )
            records.append({
                "trial": trial_num,
                "status": "pruned",
                "mlflow_run_id": run_id,
                "params": params,
                "reason": str(exc),
                **prune_metrics,
            })
            _persist_trial_record(family, records)
            print(f"[{family}] Trial {trial_num}/{n_trials} PRUNED ({elapsed}s): {exc}", flush=True)
            raise

        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            run_id = log_expanded_mlflow_run(
                run_name=f"tune-{family}-t{trial_num:03d}-failed",
                model_family=family,
                stage="tuning",
                params=params,
                metrics={"training_duration_s": elapsed},
                data_bundle=data_bundle,
                execution_device=exec_device,
                preprocessing_config=pre_cfg,
                trial_number=trial_num,
                status_tag="failed",
                failure_reason=str(exc),
            )
            records.append({
                "trial": trial_num,
                "status": "failed",
                "mlflow_run_id": run_id,
                "params": params,
                "reason": str(exc),
                "training_duration_s": elapsed,
            })
            _persist_trial_record(family, records)
            print(f"[{family}] Trial {trial_num}/{n_trials} FAILED ({elapsed}s): {exc}", flush=True)
            raise

    def _stop_check_callback(study_obj: optuna.Study, _trial: optuna.trial.FrozenTrial) -> None:
        if time.time() >= stop_ts:
            print(f"[{family}] Reached stop cutoff {stop_iso}. Stopping study cleanly.", flush=True)
            study_obj.stop()

    study.optimize(
        objective,
        n_trials=n_trials,
        catch=(Exception,),
        callbacks=[_stop_check_callback],
    )

    completed = [r for r in records if r["status"] == "completed"]
    pruned = [r for r in records if r["status"] == "pruned"]
    failed = [r for r in records if r["status"] == "failed"]
    best_rec = min(completed, key=lambda r: r["cv_rmse_mean"]) if completed else None

    try:
        param_importance = optuna.importance.get_param_importances(study)
    except Exception:
        param_importance = {}

    summary = {
        "family": family,
        "attempted_trials": len(records),
        "completed_trials": len(completed),
        "pruned_trials": len(pruned),
        "failed_trials": len(failed),
        "best_trial": best_rec,
        "param_importance": {k: round(float(v), 5) for k, v in param_importance.items()},
    }
    save_json_atomic(EXPANDED_REPORTS_DIR / f"summary_{family}.json", summary)
    print(f"[{family}] Finished: {len(completed)} completed, {len(pruned)} pruned, {len(failed)} failed.", flush=True)
    if best_rec:
        print(f"[{family}] Best CV RMSE: {best_rec['cv_rmse_mean']:.5f} +/- {best_rec['cv_rmse_std']:.5f} (trial {best_rec['trial']})", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run expanded CV baselines and Optuna hyperparameter tuning.")
    parser.add_argument("--mode", choices=["baselines", "tune"], required=True)
    parser.add_argument("--family", choices=["catboost", "lightgbm", "extra_trees", "xgboost"], default="lightgbm")
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--stop-iso", type=str, default=DEFAULT_STOP_ISO)
    args = parser.parse_args()

    data_bundle = load_locked_splits()
    if args.mode == "baselines":
        run_baselines(data_bundle)
    else:
        run_optuna_tuning(args.family, args.trials, data_bundle, args.stop_iso)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
