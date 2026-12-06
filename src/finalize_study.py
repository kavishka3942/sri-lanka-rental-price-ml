"""Phase 4-7 final evaluation, statistical bootstrap analysis, SHAP, plots, and MLflow export.

Run ONLY after all CV hyperparameter tuning has completed and been locked.
Evaluates each baseline and CV-selected configuration exactly once on the
untouched test holdout, computes group-aware bootstrap confidence intervals
and paired model comparisons, generates all Phase 5 diagnostic plots, saves
versioned candidate artifacts (without overwriting live production), and logs
complete evidence to MLflow.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from xgboost import XGBRegressor

from src.candidate_predictor import CandidateRentalPredictor, FoldSafeCategoricalEncoder
from src.config import ARTIFACTS_DIR, RANDOM_STATE, SCHEMA_VERSION, TARGET_COLUMN
from src.evaluate import compute_segment_stability, measure_prediction_latency_ms
from src.features import export_feature_schema
from src.tracking import get_git_commit
from src.tuning_common import (
    EXPANDED_EXPERIMENT_NAME,
    EXPANDED_FIGURES_DIR,
    EXPANDED_REPORTS_DIR,
    build_extra_trees_pipeline,
    build_ridge_pipeline,
    compute_all_metrics,
    detect_catboost_device,
    evaluate_cv_catboost,
    evaluate_cv_lightgbm,
    evaluate_cv_sklearn,
    evaluate_cv_xgboost,
    get_expanded_library_versions,
    load_locked_splits,
    log_expanded_mlflow_run,
    save_json_atomic,
    setup_mlflow_expanded,
)

CANDIDATES_DIR = ARTIFACTS_DIR / "candidates"


def _measure_batch_latency_ms(predict_fn, df_batch: pd.DataFrame, repeats: int = 10) -> float:
    _ = predict_fn(df_batch)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = predict_fn(df_batch)
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 3)


def _load_best_trial_from_records(family: str) -> dict[str, Any]:
    trials_path = EXPANDED_REPORTS_DIR / f"trials_{family}.json"
    if not trials_path.exists():
        raise FileNotFoundError(f"Missing tuning trials file for {family}: {trials_path}")
    records = json.loads(trials_path.read_text(encoding="utf-8"))
    completed = [r for r in records if r.get("status") == "completed"]
    if not completed:
        raise RuntimeError(f"No completed tuning trials found for {family}")
    best = min(completed, key=lambda r: (r["cv_rmse_mean"], r["cv_rmse_std"]))
    return best


def _group_bootstrap_metrics(
    y_true_lkr: np.ndarray,
    y_pred_log: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Compute 95% CIs via group-aware bootstrap over near_dup_group_id."""
    rng = np.random.default_rng(seed)
    df_tmp = pd.DataFrame({"g": groups, "idx": np.arange(len(y_true_lkr))})
    group_indices = [grp["idx"].to_numpy() for _, grp in df_tmp.groupby("g", sort=False)]
    n_groups = len(group_indices)

    y_true = np.asarray(y_true_lkr, dtype=float)
    y_true_log = np.log1p(y_true)
    y_pred_lkr = np.clip(np.expm1(np.asarray(y_pred_log, dtype=float)), 0.0, None)
    y_pred_log_clipped = np.log1p(y_pred_lkr)

    stats: dict[str, list[float]] = {k: [] for k in ("mae_lkr", "rmse_lkr", "median_ae_lkr", "rmsle", "r2")}
    for _ in range(n_boot):
        sampled_grp_ids = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[g] for g in sampled_grp_ids])
        yt = y_true[idx]
        yp = y_pred_lkr[idx]
        ytl = y_true_log[idx]
        ypl = y_pred_log_clipped[idx]
        stats["mae_lkr"].append(float(mean_absolute_error(yt, yp)))
        stats["rmse_lkr"].append(float(root_mean_squared_error(yt, yp)))
        stats["median_ae_lkr"].append(float(median_absolute_error(yt, yp)))
        stats["rmsle"].append(float(root_mean_squared_error(ytl, ypl)))
        stats["r2"].append(float(r2_score(yt, yp)))

    out: dict[str, dict[str, float]] = {}
    for k, vals in stats.items():
        arr = np.asarray(vals, dtype=float)
        digits = 5 if k in ("rmsle", "r2") else 2
        out[k] = {
            "mean": round(float(np.mean(arr)), digits),
            "ci95_low": round(float(np.percentile(arr, 2.5)), digits),
            "ci95_high": round(float(np.percentile(arr, 97.5)), digits),
        }
    return out


def _paired_group_bootstrap_diff(
    y_true_lkr: np.ndarray,
    pred_a_log: np.ndarray,
    pred_b_log: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Paired group-aware bootstrap comparing model A minus model B (negative = A has lower error)."""
    rng = np.random.default_rng(seed)
    df_tmp = pd.DataFrame({"g": groups, "idx": np.arange(len(y_true_lkr))})
    group_indices = [grp["idx"].to_numpy() for _, grp in df_tmp.groupby("g", sort=False)]
    n_groups = len(group_indices)

    yt = np.asarray(y_true_lkr, dtype=float)
    yt_log = np.log1p(yt)
    pa_lkr = np.clip(np.expm1(np.asarray(pred_a_log, dtype=float)), 0.0, None)
    pb_lkr = np.clip(np.expm1(np.asarray(pred_b_log, dtype=float)), 0.0, None)
    pa_log = np.log1p(pa_lkr)
    pb_log = np.log1p(pb_lkr)

    diffs: dict[str, list[float]] = {k: [] for k in ("rmsle", "mae_lkr", "rmse_lkr", "median_ae_lkr", "r2")}
    for _ in range(n_boot):
        sampled = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[g] for g in sampled])
        diffs["rmsle"].append(
            float(root_mean_squared_error(yt_log[idx], pa_log[idx]))
            - float(root_mean_squared_error(yt_log[idx], pb_log[idx]))
        )
        diffs["mae_lkr"].append(
            float(mean_absolute_error(yt[idx], pa_lkr[idx]))
            - float(mean_absolute_error(yt[idx], pb_lkr[idx]))
        )
        diffs["rmse_lkr"].append(
            float(root_mean_squared_error(yt[idx], pa_lkr[idx]))
            - float(root_mean_squared_error(yt[idx], pb_lkr[idx]))
        )
        diffs["median_ae_lkr"].append(
            float(median_absolute_error(yt[idx], pa_lkr[idx]))
            - float(median_absolute_error(yt[idx], pb_lkr[idx]))
        )
        diffs["r2"].append(
            float(r2_score(yt[idx], pa_lkr[idx]))
            - float(r2_score(yt[idx], pb_lkr[idx]))
        )

    summary: dict[str, Any] = {}
    for k, vals in diffs.items():
        arr = np.asarray(vals, dtype=float)
        digits = 5 if k in ("rmsle", "r2") else 2
        p_pos = float(np.mean(arr >= 0.0))
        p_neg = float(np.mean(arr <= 0.0))
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        summary[k] = {
            "mean_diff_A_minus_B": round(float(np.mean(arr)), digits),
            "ci95_low": round(float(np.percentile(arr, 2.5)), digits),
            "ci95_high": round(float(np.percentile(arr, 97.5)), digits),
            "p_value_two_sided": round(p_two, 5),
        }
    return summary


def _retrain_and_eval_candidate(
    family: str,
    role: str,
    params: dict[str, Any],
    data_bundle: dict[str, Any],
    cb_device_kwargs: dict[str, Any],
    cb_dev_label: str,
    save_dir: Path | None,
) -> dict[str, Any]:
    """Run exact 3-fold CV (for OOF + fold scores), retrain on full train pool, evaluate ONCE on test."""
    X_train = data_bundle["X_train"]
    y_train_log = data_bundle["y_train_log"]
    y_train_lkr = data_bundle["y_train_lkr"]
    X_test = data_bundle["X_test"]
    y_test_lkr = data_bundle["y_test_lkr"]
    cat_cols = data_bundle["cat_cols"]
    num_cols = data_bundle["num_cols"]
    cv_splits = data_bundle["cv_splits"]
    test_batch = X_test.iloc[:64].copy()

    # 1. Reconstruct CV OOF + fold scores
    if family == "dummy":
        cv_res = evaluate_cv_sklearn(
            lambda: DummyRegressor(strategy="median"), X_train, y_train_log, y_train_lkr, cv_splits
        )
        t0 = time.perf_counter()
        model = DummyRegressor(strategy="median").fit(X_train, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        test_preds_log = model.predict(X_test)
        lat_1 = measure_prediction_latency_ms(model.predict, X_test)
        lat_64 = _measure_batch_latency_ms(model.predict, test_batch)
        fit_params = {"strategy": "median"}
        exec_dev = "CPU"
        pre_cfg = "none"
    elif family == "ridge":
        cv_res = evaluate_cv_sklearn(
            lambda: build_ridge_pipeline(cat_cols, num_cols), X_train, y_train_log, y_train_lkr, cv_splits
        )
        t0 = time.perf_counter()
        model = build_ridge_pipeline(cat_cols, num_cols).fit(X_train, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        test_preds_log = model.predict(X_test)
        lat_1 = measure_prediction_latency_ms(model.predict, X_test)
        lat_64 = _measure_batch_latency_ms(model.predict, test_batch)
        fit_params = {"alpha": 10.0, "min_frequency": 5}
        exec_dev = "CPU"
        pre_cfg = "OneHotEncoder(min_frequency=5)+StandardScaler"
    elif family == "extra_trees":
        et_params = {k: v for k, v in params.items() if k != "n_jobs"}
        et_params["n_jobs"] = 6
        et_params["random_state"] = RANDOM_STATE
        cv_res = evaluate_cv_sklearn(
            lambda: build_extra_trees_pipeline(cat_cols, num_cols, et_params),
            X_train, y_train_log, y_train_lkr, cv_splits,
        )
        t0 = time.perf_counter()
        model = build_extra_trees_pipeline(cat_cols, num_cols, et_params).fit(X_train, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        test_preds_log = model.predict(X_test)
        lat_1 = measure_prediction_latency_ms(model.predict, X_test)
        lat_64 = _measure_batch_latency_ms(model.predict, test_batch)
        fit_params = et_params
        exec_dev = "CPU"
        pre_cfg = "Pipeline(OrdinalEncoder(unknown=-1))"
    elif family == "lightgbm":
        lgb_cv_params = {k: v for k, v in params.items() if k not in ("effective_n_estimators",)}
        lgb_cv_params["n_estimators"] = 3000 if role == "tuned" else 1000
        lgb_cv_params["random_state"] = RANDOM_STATE
        lgb_cv_params["n_jobs"] = 6
        lgb_cv_params["verbosity"] = -1
        stopping = 100 if role == "tuned" else 75
        cv_res = evaluate_cv_lightgbm(
            lgb_cv_params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits, stopping_rounds=stopping
        )
        fit_params = {**lgb_cv_params, "n_estimators": max(100, cv_res["effective_n_estimators"])}
        t0 = time.perf_counter()
        enc = FoldSafeCategoricalEncoder(cat_cols=cat_cols, as_int=False)
        X_tr_enc = enc.fit_transform(X_train)
        lgb_model = LGBMRegressor(**fit_params).fit(X_tr_enc, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        X_te_enc = enc.transform(X_test)
        test_preds_log = lgb_model.predict(X_te_enc)
        lat_1 = measure_prediction_latency_ms(lambda d: lgb_model.predict(enc.transform(d)), X_test)
        lat_64 = _measure_batch_latency_ms(lambda d: lgb_model.predict(enc.transform(d)), test_batch)
        model = {"encoder": enc, "model": lgb_model, "cat_cols": cat_cols}
        exec_dev = "CPU"
        pre_cfg = "FoldSafeCategoricalEncoder(0=unknown, aligned CategoricalDtype)"
    elif family == "xgboost":
        xgb_cv_params = {k: v for k, v in params.items() if k not in ("effective_n_estimators",)}
        xgb_cv_params["n_estimators"] = 3000 if role == "tuned" else 1000
        xgb_cv_params["early_stopping_rounds"] = 100 if role == "tuned" else 75
        xgb_cv_params["random_state"] = RANDOM_STATE
        xgb_cv_params["n_jobs"] = 6
        cv_res = evaluate_cv_xgboost(xgb_cv_params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits)
        fit_params = dict(xgb_cv_params)
        fit_params["n_estimators"] = max(100, cv_res["effective_n_estimators"])
        fit_params.pop("early_stopping_rounds", None)
        t0 = time.perf_counter()
        enc = FoldSafeCategoricalEncoder(cat_cols=cat_cols, as_int=False)
        X_tr_enc = enc.fit_transform(X_train)
        xgb_model = XGBRegressor(**fit_params).fit(X_tr_enc, y_train_log)
        dur = round(time.perf_counter() - t0, 3)
        X_te_enc = enc.transform(X_test)
        test_preds_log = xgb_model.predict(X_te_enc)
        lat_1 = measure_prediction_latency_ms(lambda d: xgb_model.predict(enc.transform(d)), X_test)
        lat_64 = _measure_batch_latency_ms(lambda d: xgb_model.predict(enc.transform(d)), test_batch)
        model = {"encoder": enc, "model": xgb_model, "cat_cols": cat_cols}
        exec_dev = "CPU"
        pre_cfg = "FoldSafeCategoricalEncoder + XGBRegressor(enable_categorical=True)"
    elif family == "catboost":
        cb_cv_params = {k: v for k, v in params.items() if k != "effective_iterations"}
        cb_cv_params["iterations"] = 1800 if role == "tuned" else 800
        cb_cv_params["od_type"] = "Iter"
        cb_cv_params["od_wait"] = 60 if role == "tuned" else 75
        cb_cv_params["random_seed"] = RANDOM_STATE
        cb_cv_params["allow_writing_files"] = False
        cb_cv_params.update(cb_device_kwargs)
        cv_res = evaluate_cv_catboost(cb_cv_params, X_train, y_train_log, y_train_lkr, cat_cols, cv_splits)
        fit_params = dict(cb_cv_params)
        fit_params["iterations"] = max(100, cv_res["effective_iterations"])
        fit_params.pop("od_type", None)
        fit_params.pop("od_wait", None)
        t0 = time.perf_counter()
        model = CatBoostRegressor(**fit_params)
        model.fit(X_train, y_train_log, cat_features=cat_cols, verbose=False)
        dur = round(time.perf_counter() - t0, 3)
        test_preds_log = model.predict(X_test)
        lat_1 = measure_prediction_latency_ms(model.predict, X_test)
        lat_64 = _measure_batch_latency_ms(model.predict, test_batch)
        exec_dev = cb_dev_label
        pre_cfg = "Native string categoricals (CatBoost)"
    else:
        raise ValueError(f"Unknown family: {family}")

    test_metrics = compute_all_metrics(y_test_lkr, test_preds_log, prefix="test_")
    test_metrics.pop("test_rmse_log", None)  # identical to test_rmsle (with clipping >=0)

    # Save artifact to measure size (and persist if save_dir provided)
    art_paths: list[Path] = []
    out_dir = save_dir if save_dir is not None else (EXPANDED_REPORTS_DIR / "_tmp_artifacts" / f"{family}_{role}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if family == "catboost":
        art_name = "rental_catboost.cbm"
        art_path = out_dir / art_name
        model.save_model(str(art_path))
    else:
        art_name = f"rental_{family}.joblib"
        art_path = out_dir / art_name
        joblib.dump(model, art_path, compress=3)
    size_bytes = art_path.stat().st_size
    art_paths.append(art_path)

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
        **test_metrics,
        "training_duration_s": dur,
        "prediction_latency_ms": lat_1,
        "batch64_latency_ms": lat_64,
        "model_size_bytes": size_bytes,
    }

    if save_dir is not None:
        schema_path = save_dir / "feature_schema.json"
        export_feature_schema(data_bundle["train_df"], schema_path, include_source=False)
        meta = {
            "model_name": f"sri-lanka-rental-{family}",
            "model_family": family,
            "model_version": "2.0.0-rc1",
            "artifact_filename": art_name,
            "dataset_version": "rental-features-v1",
            "git_commit": get_git_commit(),
            "target": TARGET_COLUMN,
            "target_transform": "log1p",
            "schema_version": SCHEMA_VERSION,
            "cv_rmse_mean": cv_res["cv_rmse_mean"],
            "cv_rmse_std": cv_res["cv_rmse_std"],
            **test_metrics,
            "library_versions": get_expanded_library_versions(),
        }
        meta_path = save_dir / "model_metadata.json"
        save_json_atomic(meta_path, meta)

        cfg_path = save_dir / "config.json"
        save_json_atomic(cfg_path, {"family": family, "role": role, "params": fit_params})

        cv_df = pd.DataFrame([
            {"fold": i, "rmse_log": s} for i, s in enumerate(cv_res["fold_scores"])
        ])
        cv_csv = save_dir / "cv_results.csv"
        cv_df.to_csv(cv_csv, index=False)

        preds_df = pd.DataFrame({
            "record_id": data_bundle["test_df"]["record_id"],
            "near_dup_group_id": data_bundle["test_df"]["near_dup_group_id"],
            "district": data_bundle["test_df"]["district"],
            "property_type": data_bundle["test_df"]["property_type"],
            "actual_rent_lkr": y_test_lkr,
            "actual_log": np.log1p(y_test_lkr),
            "pred_log": test_preds_log,
            "pred_rent_lkr": np.clip(np.expm1(test_preds_log), 0.0, None),
        })
        preds_df["residual_log"] = preds_df["actual_log"] - preds_df["pred_log"]
        preds_df["abs_error_lkr"] = np.abs(preds_df["actual_rent_lkr"] - preds_df["pred_rent_lkr"])
        preds_csv = save_dir / "test_predictions.csv"
        preds_df.to_csv(preds_csv, index=False)

        res_csv = save_dir / "residuals.csv"
        preds_df[["record_id", "actual_log", "pred_log", "residual_log", "abs_error_lkr"]].to_csv(res_csv, index=False)
        art_paths.extend([schema_path, meta_path, cfg_path, cv_csv, preds_csv, res_csv])

    return {
        "family": family,
        "role": role,
        "run_name": f"final-{role}-{family}",
        "params": fit_params,
        "metrics": metrics,
        "oof_preds_log": cv_res["oof_preds_log"],
        "test_preds_log": test_preds_log,
        "exec_dev": exec_dev,
        "pre_cfg": pre_cfg,
        "art_paths": art_paths,
        "model": model,
    }


def _generate_shap_for_winner(
    winner_res: dict[str, Any],
    winner_dir: Path,
    data_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Compute global and local SHAP summary + figures for the selected winning model."""
    family = winner_res["family"]
    X_test = data_bundle["X_test"]
    sample = X_test.sample(n=min(500, len(X_test)), random_state=RANDOM_STATE)
    feature_names = list(sample.columns)

    if family == "lightgbm":
        bundle = winner_res["model"]
        X_enc = bundle["encoder"].transform(sample)
        shap_with_base = np.asarray(bundle["model"].predict(X_enc, pred_contrib=True), dtype=float)
        method_name = "LightGBM TreeSHAP (pred_contrib=True)"
    elif family == "catboost":
        pool = Pool(sample, cat_features=data_bundle["cat_cols"])
        shap_with_base = np.asarray(winner_res["model"].get_feature_importance(pool, type="ShapValues"), dtype=float)
        method_name = "CatBoost TreeSHAP"
    elif family == "xgboost":
        import xgboost as xgb
        bundle = winner_res["model"]
        X_enc = bundle["encoder"].transform(sample)
        dm = xgb.DMatrix(X_enc, enable_categorical=True)
        shap_with_base = np.asarray(bundle["model"].get_booster().predict(dm, pred_contribs=True), dtype=float)
        method_name = "XGBoost TreeSHAP (pred_contribs=True)"
    else:
        return {"method": f"{family} (TreeSHAP skipped)", "global_importance": []}

    shap_vals = shap_with_base[:, :-1]
    base_vals = shap_with_base[:, -1]

    # Combine 44 amenity flags and amenity_count into one readable group
    grouped: dict[str, np.ndarray] = {}
    for idx, name in enumerate(feature_names):
        grp = "amenities_combined" if name.startswith("amenity_") else name
        if grp not in grouped:
            grouped[grp] = np.zeros(len(sample), dtype=float)
        grouped[grp] += shap_vals[:, idx]
    names = list(grouped.keys())
    mat = np.column_stack(list(grouped.values()))
    mean_abs = np.mean(np.abs(mat), axis=0)
    order = np.argsort(mean_abs)[::-1]

    sns.set_theme(style="whitegrid")
    top = order[:15][::-1]
    labels = [names[i].replace("_", " ").title() for i in top]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(labels, mean_abs[top], color="#0f766e")
    ax.set_xlabel("Mean |SHAP value| (log1p rent)")
    ax.set_title(f"Global TreeSHAP Importance ({family.upper()} Candidate, n={len(sample)} test rows)")
    fig.tight_layout()
    p_glob = EXPANDED_FIGURES_DIR / "shap_global_importance_v2.png"
    fig.savefig(p_glob, dpi=160)
    plt.close(fig)

    ex_idx = int(np.argmax(np.sum(np.abs(mat), axis=1)))
    loc_order = np.argsort(np.abs(mat[ex_idx]))[::-1][:10][::-1]
    loc_vals = mat[ex_idx, loc_order]
    loc_labels = [names[i].replace("_", " ").title() for i in loc_order]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(loc_labels, loc_vals, color=["#0f766e" if v >= 0 else "#dc2626" for v in loc_vals])
    ax.axvline(0.0, color="#334155", linewidth=0.9)
    ax.set_xlabel("SHAP contribution (log1p rent)")
    ax.set_title(f"Local TreeSHAP Explanation ({family.upper()} Candidate)")
    fig.tight_layout()
    p_loc = EXPANDED_FIGURES_DIR / "shap_local_example_v2.png"
    fig.savefig(p_loc, dpi=160)
    plt.close(fig)

    # Check local accuracy via CandidateRentalPredictor on 10 sample payloads
    predictor = CandidateRentalPredictor(winner_dir)
    max_err = 0.0
    for i in range(10):
        row = data_bundle["test_df"].iloc[i]
        selected_ams = [c for c in data_bundle["feature_order"] if c.startswith("amenity_") and int(row.get(c, 0)) == 1]
        payload = {
            "property_type": str(row["property_type"]),
            "district": str(row["district"]),
            "location": str(row["location"]),
            "furnishing_status": str(row["furnishing_status"]),
            "bedrooms": float(row["bedrooms"]),
            "bathrooms": float(row["bathrooms"]),
            "floor_area_sqft": float(row["floor_area_sqft"]),
            "land_perches": float(row["land_perches"]),
            "floor_number": float(row["floor_number"]),
            "car_parking_spaces": float(row["car_parking_spaces"]),
            "deposit_months": float(row["deposit_months"]),
            "advance_months": float(row["advance_months"]),
            "lease_term_months": float(row["lease_term_months"]),
            "is_short_term": bool(row["is_short_term"]),
            "amenities": selected_ams,
        }
        pred_res = predictor.predict(payload, include_explanation=True)
        if pred_res.explanation:
            max_err = max(max_err, abs(float(pred_res.explanation["local_accuracy_error"])))

    summary = {
        "model_family": family,
        "method": method_name,
        "output_space": "log1p(monthly_rent_lkr)",
        "sample_size": int(len(sample)),
        "mean_base_value_log": round(float(np.mean(base_vals)), 6),
        "max_local_accuracy_error_10_samples": max_err,
        "global_importance": [
            {"feature": names[i], "mean_abs_shap": round(float(mean_abs[i]), 6)}
            for i in order
        ],
        "figures": {
            "global_importance": str(p_glob),
            "local_example": str(p_loc),
        },
    }
    save_json_atomic(winner_dir / "shap_summary.json", summary)
    save_json_atomic(EXPANDED_REPORTS_DIR / "shap_summary_v2.json", summary)
    return summary


def _generate_all_plots(
    comp_df: pd.DataFrame,
    tuned_results: dict[str, dict[str, Any]],
    winner_res: dict[str, Any],
    runner_up_res: dict[str, Any],
    data_bundle: dict[str, Any],
) -> list[Path]:
    """Generate every Phase 5 diagnostic and comparison figure."""
    EXPANDED_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    created: list[Path] = []
    families = ["catboost", "lightgbm", "extra_trees", "xgboost"]
    labels_map = {"catboost": "CatBoost", "lightgbm": "LightGBM", "extra_trees": "Extra Trees", "xgboost": "XGBoost"}

    # 1. Baseline vs Tuned comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    base_sub = comp_df[(comp_df["role"] == "baseline") & (comp_df["family"].isin(families))].set_index("family")
    tune_sub = comp_df[(comp_df["role"] == "tuned") & (comp_df["family"].isin(families))].set_index("family")
    x = np.arange(len(families))
    w = 0.36
    axes[0].bar(x - w/2, [base_sub.loc[f, "cv_rmse_mean"] for f in families], w, label="Baseline", color="#94a3b8")
    axes[0].bar(x + w/2, [tune_sub.loc[f, "cv_rmse_mean"] for f in families], w, label="Tuned (Optuna)", color="#0f766e")
    axes[0].set_xticks(x, [labels_map[f] for f in families])
    axes[0].set_ylabel("3-Fold Grouped CV RMSE (log1p)")
    axes[0].set_title("Baseline vs Tuned CV RMSE (Lower is Better)")
    axes[0].legend()

    axes[1].bar(x - w/2, [base_sub.loc[f, "test_mae_lkr"] for f in families], w, label="Baseline", color="#94a3b8")
    axes[1].bar(x + w/2, [tune_sub.loc[f, "test_mae_lkr"] for f in families], w, label="Tuned (Optuna)", color="#2563eb")
    axes[1].set_xticks(x, [labels_map[f] for f in families])
    axes[1].set_ylabel("Untouched Test MAE (LKR)")
    axes[1].set_title("Baseline vs Tuned Test MAE (Lower is Better)")
    axes[1].legend()
    p1 = EXPANDED_FIGURES_DIR / "baseline_vs_tuned.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    created.append(p1)

    # 2. Optimization history (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, fam in zip(axes.flat, families):
        t_df = pd.read_csv(EXPANDED_REPORTS_DIR / f"trials_{fam}.csv")
        comp = t_df[t_df["status"] == "completed"].sort_values("trial")
        ax.scatter(comp["trial"], comp["cv_rmse_mean"], alpha=0.65, s=26, color="#2563eb", label="Completed trials")
        ax.plot(comp["trial"], comp["cv_rmse_mean"].cummin(), color="#dc2626", linewidth=2.0, label="Best so far")
        ax.set_title(f"{labels_map[fam]} Optuna History (n={len(comp)} completed)")
        ax.set_xlabel("Trial #")
        ax.set_ylabel("CV RMSE (log1p)")
        ax.legend(fontsize=8)
    p2 = EXPANDED_FIGURES_DIR / "optimization_history.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    created.append(p2)

    # 3. Hyperparameter importance (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, fam in zip(axes.flat, families):
        sum_path = EXPANDED_REPORTS_DIR / f"summary_{fam}.json"
        imp = json.loads(sum_path.read_text(encoding="utf-8")).get("param_importance", {})
        if imp:
            items = list(imp.items())[:8][::-1]
            ax.barh([k for k, _ in items], [v for _, v in items], color="#4f46e5")
            ax.set_xlabel("fANOVA Importance")
        else:
            ax.text(0.5, 0.5, "Insufficient trials for fANOVA", ha="center", va="center")
        ax.set_title(f"{labels_map[fam]} Hyperparameter Importance")
    p3 = EXPANDED_FIGURES_DIR / "hyperparameter_importance.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    created.append(p3)

    # 4. Parameter vs Score for top important parameters (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    top_param_specs = [
        ("catboost", "hp_learning_rate", True),
        ("lightgbm", "hp_learning_rate", True),
        ("extra_trees", "hp_max_features", False),
        ("xgboost", "hp_learning_rate", True),
    ]
    for ax, (fam, col, logx) in zip(axes.flat, top_param_specs):
        t_df = pd.read_csv(EXPANDED_REPORTS_DIR / f"trials_{fam}.csv")
        comp = t_df[t_df["status"] == "completed"].copy()
        sum_path = EXPANDED_REPORTS_DIR / f"summary_{fam}.json"
        imp = json.loads(sum_path.read_text(encoding="utf-8")).get("param_importance", {})
        if imp:
            top_hp = f"hp_{next(iter(imp))}"
            if top_hp in comp.columns:
                col = top_hp
                logx = comp[col].dtype.kind in "fc" and comp[col].min() > 0 and (comp[col].max() / max(comp[col].min(), 1e-9) > 20)
        is_num = pd.api.types.is_numeric_dtype(comp[col])
        if is_num and comp[col].nunique() > 8:
            ax.scatter(comp[col], comp["cv_rmse_mean"], alpha=0.7, color="#0f766e")
            pos_vals = comp[col].dropna()
            if len(pos_vals) > 0 and pos_vals.min() > 0 and (pos_vals.max() / max(pos_vals.min(), 1e-9) > 20):
                ax.set_xscale("log")
        else:
            vals = comp[col].fillna("None").astype(str)
            sns.boxplot(x=vals, y=comp["cv_rmse_mean"], ax=ax, color="#93c5fd")
            sns.stripplot(x=vals, y=comp["cv_rmse_mean"], ax=ax, color="#1d4ed8", size=4)
        ax.set_title(f"{labels_map[fam]}: {col.replace('hp_', '')} vs CV RMSE")
        ax.set_xlabel(col.replace("hp_", ""))
        ax.set_ylabel("CV RMSE (log1p)")
    p4 = EXPANDED_FIGURES_DIR / "parameter_vs_score.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    created.append(p4)

    # 5. CV Mean with error bars + per-fold markers
    fig, ax = plt.subplots(figsize=(8.5, 5))
    tuned_ordered = sorted([tuned_results[f] for f in families], key=lambda r: r["metrics"]["cv_rmse_mean"])
    y_pos = np.arange(len(tuned_ordered))
    means = [r["metrics"]["cv_rmse_mean"] for r in tuned_ordered]
    stds = [r["metrics"]["cv_rmse_std"] for r in tuned_ordered]
    names = [labels_map[r["family"]] for r in tuned_ordered]
    ax.errorbar(means, y_pos, xerr=stds, fmt="o", color="#0f766e", ecolor="#334155", elinewidth=2, capsize=5, markersize=8, label="CV Mean ± SD")
    for idx, r in enumerate(tuned_ordered):
        folds = [r["metrics"]["cv_fold_0_rmse"], r["metrics"]["cv_fold_1_rmse"], r["metrics"]["cv_fold_2_rmse"]]
        ax.scatter(folds, [idx]*3, color="#f97316", alpha=0.8, zorder=5, s=36, label="Individual folds" if idx == 0 else None)
    ax.set_yticks(y_pos, names)
    ax.invert_yaxis()
    ax.set_xlabel("3-Fold Grouped CV RMSE (log1p)")
    ax.set_title("Tuned Model Stability Across Grouped CV Folds")
    ax.legend()
    p5 = EXPANDED_FIGURES_DIR / "cv_mean_error_bars.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=160)
    plt.close(fig)
    created.append(p5)

    # 6. Actual vs Predicted & 7. Residual plot (Winner)
    y_true_log = np.log1p(data_bundle["y_test_lkr"])
    y_pred_log = winner_res["test_preds_log"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(y_true_log, y_pred_log, alpha=0.2, s=12, color="#2563eb", edgecolors="none")
    lims = [min(y_true_log.min(), y_pred_log.min()), max(y_true_log.max(), y_pred_log.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Ideal")
    ax.set_xlabel("Actual log1p(monthly_rent_lkr)")
    ax.set_ylabel("Predicted log1p(monthly_rent_lkr)")
    ax.set_title(f"Actual vs Predicted ({labels_map[winner_res['family']]} Tuned Candidate)")
    ax.legend()
    p6 = EXPANDED_FIGURES_DIR / "actual_vs_predicted_v2.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=160)
    plt.close(fig)
    created.append(p6)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(y_pred_log, y_true_log - y_pred_log, alpha=0.2, s=12, color="#0d9488", edgecolors="none")
    ax.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Predicted log1p(monthly_rent_lkr)")
    ax.set_ylabel("Residual (Actual - Predicted, log1p)")
    ax.set_title(f"Residuals vs Predicted ({labels_map[winner_res['family']]} Tuned Candidate)")
    p7 = EXPANDED_FIGURES_DIR / "residual_plot_v2.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=160)
    plt.close(fig)
    created.append(p7)

    # 8 & 9. Segment errors (Winner vs Runner-Up)
    seg_win = compute_segment_stability(data_bundle["test_df"], winner_res["test_preds_log"])
    seg_run = compute_segment_stability(data_bundle["test_df"], runner_up_res["test_preds_log"])

    bands = list(seg_win["by_price_band"].keys())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    xb = np.arange(len(bands))
    axes[0].bar(xb - 0.18, [seg_win["by_price_band"][b]["mae_lkr"] for b in bands], 0.36, label=labels_map[winner_res["family"]], color="#0f766e")
    axes[0].bar(xb + 0.18, [seg_run["by_price_band"][b]["mae_lkr"] for b in bands], 0.36, label=labels_map[runner_up_res["family"]], color="#64748b")
    axes[0].set_xticks(xb, bands, rotation=15)
    axes[0].set_ylabel("MAE (LKR)")
    axes[0].set_title("Test MAE by Rent Band")
    axes[0].legend()

    axes[1].bar(xb - 0.18, [seg_win["by_price_band"][b]["median_ae_lkr"] for b in bands], 0.36, label=labels_map[winner_res["family"]], color="#2563eb")
    axes[1].bar(xb + 0.18, [seg_run["by_price_band"][b]["median_ae_lkr"] for b in bands], 0.36, label=labels_map[runner_up_res["family"]], color="#94a3b8")
    axes[1].set_xticks(xb, bands, rotation=15)
    axes[1].set_ylabel("Median AE (LKR)")
    axes[1].set_title("Test Median AE by Rent Band")
    axes[1].legend()
    p8 = EXPANDED_FIGURES_DIR / "error_by_rent_band.png"
    fig.tight_layout()
    fig.savefig(p8, dpi=160)
    plt.close(fig)
    created.append(p8)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    dist_df = pd.DataFrame.from_dict(seg_win["by_district"], orient="index").sort_values("median_ae_lkr")
    axes[0].barh(dist_df.index, dist_df["median_ae_lkr"], color="#7c3aed")
    axes[0].set_xlabel("Median AE (LKR)")
    axes[0].set_title(f"Error by District ({labels_map[winner_res['family']]})")

    type_df = pd.DataFrame.from_dict(seg_win["by_property_type"], orient="index").sort_values("median_ae_lkr")
    axes[1].barh(type_df.index, type_df["median_ae_lkr"], color="#ea580c")
    axes[1].set_xlabel("Median AE (LKR)")
    axes[1].set_title(f"Error by Property Type ({labels_map[winner_res['family']]})")
    p9 = EXPANDED_FIGURES_DIR / "error_by_district_and_type.png"
    fig.tight_layout()
    fig.savefig(p9, dpi=160)
    plt.close(fig)
    created.append(p9)

    # 10. Latency & Model Size Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    lat_vals = [r["metrics"]["prediction_latency_ms"] for r in tuned_ordered]
    size_mb = [r["metrics"]["model_size_bytes"] / (1024 * 1024) for r in tuned_ordered]
    axes[0].barh(names, lat_vals, color="#0284c7")
    axes[0].set_xlabel("Single-Record Latency (ms)")
    axes[0].set_title("Prediction Latency (Tuned Models)")

    axes[1].barh(names, size_mb, color="#059669")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Model Artifact Size (MB, log scale)")
    axes[1].set_title("Serialized Artifact Size (Tuned Models)")
    p10 = EXPANDED_FIGURES_DIR / "latency_and_size_comparison.png"
    fig.tight_layout()
    fig.savefig(p10, dpi=160)
    plt.close(fig)
    created.append(p10)

    return created


def sync_existing_final_runs_to_mlflow() -> int:
    """Sync already-computed final candidate results and artifacts to MLflow without re-running eval."""
    import mlflow

    setup_mlflow_expanded()
    data_bundle = load_locked_splits()
    _, cb_dev_label = detect_catboost_device()
    comp_df = pd.read_csv(EXPANDED_REPORTS_DIR / "model_comparison.csv")
    best_params = json.loads((EXPANDED_REPORTS_DIR / "best_parameters.json").read_text(encoding="utf-8"))
    base_rows = json.loads((EXPANDED_REPORTS_DIR / "baseline_cv_results.json").read_text(encoding="utf-8"))
    base_by_fam = {r["model_family"]: r for r in base_rows}

    winner_family = best_params["cv_winner"]
    all_figs = list(EXPANDED_FIGURES_DIR.glob("*.png"))
    comp_csv = EXPANDED_REPORTS_DIR / "model_comparison.csv"
    exp_sum_csv = EXPANDED_REPORTS_DIR / "experiment_summary.csv"
    best_json = EXPANDED_REPORTS_DIR / "best_parameters.json"

    pre_map = {
        "dummy": "none",
        "ridge": "OneHotEncoder(min_frequency=5)+StandardScaler",
        "catboost": "Native string categoricals (CatBoost)",
        "lightgbm": "FoldSafeCategoricalEncoder(0=unknown, aligned CategoricalDtype)",
        "extra_trees": "Pipeline(OrdinalEncoder(unknown=-1))",
        "xgboost": "FoldSafeCategoricalEncoder + XGBRegressor(enable_categorical=True)",
    }

    existing = mlflow.search_runs(
        experiment_names=[EXPANDED_EXPERIMENT_NAME],
        filter_string="attributes.status = 'FINISHED'",
    )
    existing_map = {}
    for _, r in existing.iterrows():
        rn = r.get("tags.mlflow.runName")
        if rn and str(rn).startswith("final-"):
            existing_map[str(rn)] = str(r["run_id"])

    final_run_ids: dict[str, str] = {}
    for _, row in comp_df.iterrows():
        run_name = str(row["run_name"])
        fam = str(row["family"])
        role = str(row["role"])
        if run_name in existing_map:
            print("Reusing MLflow run:", run_name, existing_map[run_name], flush=True)
            final_run_ids[run_name] = existing_map[run_name]
            continue

        metrics = {
            k: float(row[k])
            for k in comp_df.columns
            if k not in ("run_name", "family", "role") and pd.notna(row[k])
        }
        if role == "tuned":
            cand_dir = CANDIDATES_DIR / f"{fam}_v2"
            cfg = json.loads((cand_dir / "config.json").read_text(encoding="utf-8"))
            params = cfg["params"]
            trial_num = best_params["best_configurations"][fam]["trial"]
            arts = [p for p in cand_dir.iterdir() if p.is_file()] + [comp_csv, exp_sum_csv, best_json]
            if fam == winner_family:
                arts += all_figs + [
                    EXPANDED_REPORTS_DIR / "shap_summary_v2.json",
                    EXPANDED_REPORTS_DIR / "segment_evaluation_v2.json",
                ]
            stage = "final-candidate"
        else:
            params = base_by_fam[fam].get("params", {})
            trial_num = None
            arts = []
            stage = "baseline-final"

        exec_dev = cb_dev_label if fam == "catboost" else "CPU"
        rid = log_expanded_mlflow_run(
            run_name=run_name,
            model_family=fam,
            stage=stage,
            params=params,
            metrics=metrics,
            data_bundle=data_bundle,
            execution_device=exec_dev,
            preprocessing_config=pre_map[fam],
            trial_number=trial_num,
            status_tag="completed",
            artifact_paths=arts,
        )
        print("Logged MLflow run:", run_name, rid, flush=True)
        final_run_ids[run_name] = rid

    for fam in ("catboost", "lightgbm", "extra_trees", "xgboost"):
        meta_p = CANDIDATES_DIR / f"{fam}_v2" / "model_metadata.json"
        meta_d = json.loads(meta_p.read_text(encoding="utf-8"))
        meta_d["mlflow_run_id"] = final_run_ids[f"final-tuned-{fam}"]
        save_json_atomic(meta_p, meta_d)

    win_name = f"final-tuned-{winner_family}"
    save_json_atomic(
        EXPANDED_REPORTS_DIR / "final_run_ids.json",
        {
            "experiment_name": EXPANDED_EXPERIMENT_NAME,
            "winner_family": winner_family,
            "winner_run_name": win_name,
            "winner_run_id": final_run_ids[win_name],
            "run_ids": final_run_ids,
        },
    )
    print("Finalization complete! Winner run ID:", final_run_ids[win_name], flush=True)
    return 0


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-mlflow-only", action="store_true")
    args = parser.parse_args()
    if args.sync_mlflow_only:
        return sync_existing_final_runs_to_mlflow()
    setup_mlflow_expanded()
    EXPANDED_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPANDED_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    data_bundle = load_locked_splits()
    cb_device_kwargs, cb_dev_label = detect_catboost_device()
    baseline_rows = json.loads((EXPANDED_REPORTS_DIR / "baseline_cv_results.json").read_text(encoding="utf-8"))
    baseline_by_family = {r["model_family"]: r for r in baseline_rows}

    families = ["catboost", "lightgbm", "extra_trees", "xgboost"]
    best_trials = {fam: _load_best_trial_from_records(fam) for fam in families}

    # Select final winner strictly by CV before evaluating test set
    ranked_by_cv = sorted(
        families,
        key=lambda f: (best_trials[f]["cv_rmse_mean"], best_trials[f]["cv_rmse_std"]),
    )
    winner_family = ranked_by_cv[0]
    runner_up_family = ranked_by_cv[1]
    print(f"CV-selected ranking: {ranked_by_cv}. Winner={winner_family}, Runner-up={runner_up_family}", flush=True)

    # Evaluate baselines + tuned candidates ONCE on untouched test set
    all_eval_results: list[dict[str, Any]] = []
    tuned_results: dict[str, dict[str, Any]] = {}

    for fam in ["dummy", "ridge", *families]:
        base_params = baseline_by_family[fam].get("params", {})
        print(f"[Final Eval] Baseline {fam}...", flush=True)
        res = _retrain_and_eval_candidate(
            fam, "baseline", base_params, data_bundle, cb_device_kwargs, cb_dev_label, save_dir=None
        )
        all_eval_results.append(res)

    for fam in families:
        print(f"[Final Eval] Tuned {fam}...", flush=True)
        cand_dir = CANDIDATES_DIR / f"{fam}_v2"
        res = _retrain_and_eval_candidate(
            fam, "tuned", best_trials[fam]["params"], data_bundle, cb_device_kwargs, cb_dev_label, save_dir=cand_dir
        )
        tuned_results[fam] = res
        all_eval_results.append(res)

    winner_res = tuned_results[winner_family]
    runner_up_res = tuned_results[runner_up_family]

    # Group-aware bootstrap CIs & paired comparison
    test_groups = data_bundle["test_df"]["near_dup_group_id"].to_numpy()
    train_groups = data_bundle["train_df"]["near_dup_group_id"].to_numpy()
    bootstrap_cis = {
        fam: _group_bootstrap_metrics(data_bundle["y_test_lkr"], tuned_results[fam]["test_preds_log"], test_groups)
        for fam in families
    }
    paired_test = _paired_group_bootstrap_diff(
        data_bundle["y_test_lkr"],
        winner_res["test_preds_log"],
        runner_up_res["test_preds_log"],
        test_groups,
    )
    paired_oof = _paired_group_bootstrap_diff(
        data_bundle["y_train_lkr"],
        winner_res["oof_preds_log"],
        runner_up_res["oof_preds_log"],
        train_groups,
    )
    fold_diffs = [
        round(
            winner_res["metrics"][f"cv_fold_{i}_rmse"] - runner_up_res["metrics"][f"cv_fold_{i}_rmse"],
            5,
        )
        for i in range(3)
    ]

    # Segment evaluation & SHAP for winner (plus CatBoost candidate for parity check)
    seg_winner = compute_segment_stability(data_bundle["test_df"], winner_res["test_preds_log"])
    save_json_atomic(EXPANDED_REPORTS_DIR / "segment_evaluation_v2.json", seg_winner)
    shap_summary = _generate_shap_for_winner(winner_res, CANDIDATES_DIR / f"{winner_family}_v2", data_bundle)

    # Save comparison tables
    comp_records = []
    for res in all_eval_results:
        comp_records.append({
            "run_name": res["run_name"],
            "family": res["family"],
            "role": res["role"],
            **res["metrics"],
        })
    comp_df = pd.DataFrame(comp_records)
    comp_csv = EXPANDED_REPORTS_DIR / "model_comparison.csv"
    comp_df.to_csv(comp_csv, index=False)

    # Build experiment_summary.csv (trial counts + CV + test)
    summary_rows = []
    for fam in families:
        s = json.loads((EXPANDED_REPORTS_DIR / f"summary_{fam}.json").read_text(encoding="utf-8"))
        base_m = next(r["metrics"] for r in all_eval_results if r["family"] == fam and r["role"] == "baseline")
        tune_m = tuned_results[fam]["metrics"]
        summary_rows.append({
            "family": fam,
            "attempted_trials": s["attempted_trials"],
            "completed_trials": s["completed_trials"],
            "pruned_trials": s["pruned_trials"],
            "failed_trials": s["failed_trials"],
            "baseline_cv_rmse": base_m["cv_rmse_mean"],
            "tuned_cv_rmse": tune_m["cv_rmse_mean"],
            "cv_rmse_improvement": round(base_m["cv_rmse_mean"] - tune_m["cv_rmse_mean"], 5),
            "baseline_test_mae_lkr": base_m["test_mae_lkr"],
            "tuned_test_mae_lkr": tune_m["test_mae_lkr"],
            "tuned_test_rmse_lkr": tune_m["test_rmse_lkr"],
            "tuned_test_median_ae_lkr": tune_m["test_median_ae_lkr"],
            "tuned_test_rmsle": tune_m["test_rmsle"],
            "tuned_test_r2": tune_m["test_r2"],
            "tuned_latency_ms": tune_m["prediction_latency_ms"],
            "tuned_size_bytes": tune_m["model_size_bytes"],
        })
    exp_sum_csv = EXPANDED_REPORTS_DIR / "experiment_summary.csv"
    pd.DataFrame(summary_rows).to_csv(exp_sum_csv, index=False)

    best_params_payload = {
        "cv_winner": winner_family,
        "cv_runner_up": runner_up_family,
        "cv_ranking": ranked_by_cv,
        "best_configurations": {
            fam: {
                "trial": best_trials[fam]["trial"],
                "cv_rmse_mean": best_trials[fam]["cv_rmse_mean"],
                "cv_rmse_std": best_trials[fam]["cv_rmse_std"],
                "params": tuned_results[fam]["params"],
            }
            for fam in families
        },
        "statistical_comparison": {
            "bootstrap_95ci_test": bootstrap_cis,
            "paired_test_winner_minus_runner_up": paired_test,
            "paired_oof_winner_minus_runner_up": paired_oof,
            "fold_rmse_diffs_winner_minus_runner_up": fold_diffs,
        },
    }
    best_params_json = EXPANDED_REPORTS_DIR / "best_parameters.json"
    save_json_atomic(best_params_json, best_params_payload)

    # Generate all Phase 5 plots
    figures = _generate_all_plots(comp_df, tuned_results, winner_res, runner_up_res, data_bundle)
    all_figs = list(EXPANDED_FIGURES_DIR.glob("*.png"))

    # Log all final baseline and candidate runs to MLflow
    final_run_ids: dict[str, str] = {}
    for res in all_eval_results:
        stage = "final-candidate" if res["role"] == "tuned" else "baseline-final"
        arts = list(res["art_paths"])
        if res["role"] == "tuned":
            arts.extend([comp_csv, exp_sum_csv, best_params_json])
            if res["family"] == winner_family:
                arts.extend(all_figs)
                arts.append(EXPANDED_REPORTS_DIR / "shap_summary_v2.json")
                arts.append(EXPANDED_REPORTS_DIR / "segment_evaluation_v2.json")
        run_id = log_expanded_mlflow_run(
            run_name=res["run_name"],
            model_family=res["family"],
            stage=stage,
            params=res["params"],
            metrics=res["metrics"],
            data_bundle=data_bundle,
            execution_device=res["exec_dev"],
            preprocessing_config=res["pre_cfg"],
            trial_number=best_trials[res["family"]]["trial"] if res["role"] == "tuned" else None,
            status_tag="completed",
            artifact_paths=arts,
        )
        final_run_ids[res["run_name"]] = run_id

        # Update candidate metadata with real MLflow run ID
        if res["role"] == "tuned":
            meta_p = CANDIDATES_DIR / f"{res['family']}_v2" / "model_metadata.json"
            meta_d = json.loads(meta_p.read_text(encoding="utf-8"))
            meta_d["mlflow_run_id"] = run_id
            save_json_atomic(meta_p, meta_d)

    save_json_atomic(
        EXPANDED_REPORTS_DIR / "final_run_ids.json",
        {
            "experiment_name": EXPANDED_EXPERIMENT_NAME,
            "winner_family": winner_family,
            "winner_run_name": winner_res["run_name"],
            "winner_run_id": final_run_ids[winner_res["run_name"]],
            "run_ids": final_run_ids,
        },
    )
    print("Finalization complete! Winner run ID:", final_run_ids[winner_res["run_name"]], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
