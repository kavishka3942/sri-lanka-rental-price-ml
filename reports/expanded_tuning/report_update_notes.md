# Expanded Hyperparameter Tuning & Model Selection — Report Update Notes

**IMPORTANT:** `reports/latex_final_report/final_report.tex`, `reports/final_report_latex.pdf`, `reports/final_report.pdf`, and `reports/final_report.docx` were **NOT** edited or recompiled. This package supplies all verified evidence, exact replacement LaTeX paragraphs, tables, figure paths/captions, MLflow references, and factual corrections for applying to `final_report.tex`.

---

## 1. Phase 1 Audit Summary & Experiment Methodology

### Audit of Prior Study (`src/train.py`, `reports/catboost_tuning_trials.json`, `reports/training_config.json`)
- **Previously tuned parameters:** Only `CatBoostRegressor` received a 20-trial random search (`depth` in `{4,6,8,10}`, `learning_rate` in `{0.02,0.05,0.08,0.10}`, `iterations` in `{500..1500}`, `l2_leaf_reg` in `{3,5,7,10}`, `random_strength` in `{0,0.5,1,2}`, `bagging_temperature` in `{0,1,3,5}`).
- **Previously fixed models:** `LGBMRegressor` (`n_estimators=1000`, `learning_rate=0.05`, `num_leaves=31`, `max_depth=-1`, `min_child_samples=20`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`) and `ExtraTreesRegressor` (`n_estimators=500`, `max_depth=None`, `min_samples_leaf=2`, `max_features=0.8`, `bootstrap=False`) were evaluated only as fixed baselines.
- **Leakage and fold-isolation audit:**
  - Exact feature+target duplicates (`3,354` rows) were removed before splitting, leaving `34,473` validated rows across `29,644` `near_dup_group_id` groups.
  - Outer 80/20 split (`27,578` train pool / `6,895` test holdout) and inner 3-fold CV (`StratifiedGroupKFold`, `random_state=42`) preserve zero `near_dup_group_id` overlap across outer split and all 3 CV folds.
  - `build_feature_dataframe` applies row-wise stateless transformations; `OrdinalEncoder` for Extra Trees (`Pipeline`) and LightGBM (`_prepare_lgbm_frames`) was fitted inside each fold; early stopping used only fold-validation data.
  - **Minor experimental-design defect identified & fixed in new study:** In `src/train.py:_prepare_lgbm_frames`, `pd.Series(tr_cats[:, idx], dtype="category")` and `pd.Series(va_cats[:, idx], dtype="category")` constructed independent `CategoricalDtype` category lists per split; if validation/inference contained unseen categories (`0`) absent from the training fold, pandas category lists diverged. In `src/candidate_predictor.py:FoldSafeCategoricalEncoder`, category code `0` is explicitly reserved for unseen/unknown values and both train and validation/test receive an identical `pd.CategoricalDtype(categories=range(0, n_known + 1))`.
  - **Prior test-set inspection limitation:** Because the 6,895-row outer test set from `StratifiedGroupKFold(random_state=42)` had already been evaluated in the prior study (`reports/model_comparison.csv`), this expanded study strictly isolated `X_test` during all 240 Optuna trials and locked model selection purely on 3-fold grouped CV, while explicitly noting as a limitation that prior baseline test metrics were previously observed before initiating expanded tuning.

### Optimization Protocol
- **Optimiser:** Optuna (`TPESampler(seed=42, n_startup_trials=12)` + `MedianPruner` with `n_warmup_steps=1`, pruning only after Fold 0 completes on ≥9,192 validation rows and after 15–20 startup trials).
- **Objective:** Minimize 3-fold grouped CV RMSE in `log1p(monthly_rent_lkr)` space (`cv_rmse_mean`), with `cv_rmse_std` as secondary tie-breaker.
- **Target transformation:** `y_log = log1p(monthly_rent_lkr)`; inverse transform `expm1(y_pred_log)` clipped at `0.0` before computing LKR MAE, RMSE, Median AE, RMSLE, and $R^2$.
- **One-time test evaluation:** After locking best hyperparameters per family via CV, each baseline and CV-selected configuration was retrained once on the full `27,578`-row training pool (using mean fold `best_iteration` for GBDTs without touching `X_test`) and evaluated once on the `6,895`-row holdout.

---

## 2. Leakage-Prevention Procedure

1. Excluded target/leakage/identifier/non-inference columns (`monthly_rent_lkr`, `log_monthly_rent_lkr`, `record_id`, `listing_id`, `source_file`, `has_description`, `description_length`, `feature_anomaly_count`, `posted_year`, `posted_month`, and `source`).
2. Verified zero `near_dup_group_id` overlap across outer train/test and across all 3 inner CV folds (`overlap=0` checked programmatically in `src/tuning_common.py:load_locked_splits`).
3. Computed deterministic split/dataset fingerprints (`dataset_fingerprint=0cf68b5...` / `split_fingerprint` logged on every MLflow run).
4. Fitted `FoldSafeCategoricalEncoder` and `ColumnTransformer(OrdinalEncoder)` strictly inside each CV fold and on `X_train` only during final refit.
5. Generated `feature_schema.json` `allowed_categories` exclusively from `train_df`.

---

## 3. Models Tested (Including Optional 4th Model Justification)

1. **Dummy Median (`dummy`)** — Non-learning sanity reference.
2. **Ridge + One-Hot (`ridge`)** — Linear regularized baseline (`alpha=10.0`, `min_frequency=5`).
3. **Extra Trees Regressor (`extra_trees`)** — Non-boosting randomized bagging ensemble (`ColumnTransformer` + fold-fitted `OrdinalEncoder`).
4. **LightGBM Regressor (`lightgbm`)** — Leaf-wise histogram gradient boosting with Fisher optimal categorical splitting via fold-fitted `FoldSafeCategoricalEncoder`.
5. **CatBoost Regressor (`catboost`)** — Gradient boosting with native string categorical handling and ordered target statistics (`SymmetricTree`, `Depthwise`, and `Lossguide`).
6. **XGBoost Regressor (`xgboost`, 4th model)** — Justified beyond CatBoost and LightGBM because XGBoost represents depth-wise (level-wise) histogram GBDT with partition-based categorical splits (`enable_categorical=True`) and exact second-order L1/L2 leaf regularization, complementing CatBoost's oblivious/ordered-TS paradigm and LightGBM's leaf-wise paradigm while adhering to the assessment's modern-ensemble requirement.

---

## 4. Complete Search Spaces & Trial Counts

| Family | Attempted | Completed | Pruned | Failed | Search Space Summary | Exclusions & Rationale |
|---|---:|---:|---:|---:|---|---|
| **LightGBM** | 80 | 80 | 0 | 0 | `max_depth` $\in\{-1,5,6,7,8,10,12,16\}$; `num_leaves` $\in[15,255]$ (clamped to $\le 2^{\text{max\_depth}}-1$); `learning_rate` $\in[0.01,0.20]$ (log); `n_estimators=3000` (early stop 100); `min_child_samples` $\in[5,100]$; `min_split_gain` $\in[0,0.5]$; `subsample` $\in[0.6,1.0]$; `subsample_freq` $\in[1,5]$ if `subsample<1` else 0; `colsample_bytree` $\in[0.6,1.0]$; `reg_alpha` $\in\{0\}\cup[10^{-4},20]$ (log); `reg_lambda` $\in\{0\}\cup[10^{-4},50]$ (log); `max_bin` $\in\{127,255,511\}$; `cat_smooth` $\in[1,50]$ (log); `min_data_per_group` $\in[10,150]$ | Prevents `num_leaves > 2^max_depth - 1` and `subsample < 1` with `subsample_freq=0`. |
| **CatBoost (GPU)** | 50 | 49 | 1 | 0 | `grow_policy` $\in\{\text{SymmetricTree}, \text{Depthwise}, \text{Lossguide}\}$; `SymmetricTree` `depth` $\in[4,9]$; `Depthwise` `depth` $\in[4,12]$, `min_data_in_leaf` $\in[5,100]$; `Lossguide` `depth` $\in[4,12]$, `max_leaves` $\in[16,96]$, `min_data_in_leaf` $\in[5,100]$; `learning_rate` $\in[0.01,0.20]$ (log); `iterations=1800` (early stop `od_wait=60`); `l2_leaf_reg` $\in[1,30]$ (log); `random_strength` $\in[0,5]$; `bagging_temperature` $\in[0,10]$; `border_count` $\in\{64,128,254\}$ | `rsm` excluded because CatBoost GPU throws `rsm on GPU is supported for pairwise modes only` for `RMSE`. `SymmetricTree` capped at depth 9 after benchmark showed depth 10–12 ($2^d$ leaves) exceeded 7 min/trial on 6 GB RTX 3050 GPU, whereas `Depthwise` & `Lossguide` explored full depth 4–12 in 13–48 s/trial. |
| **XGBoost (CPU)** | 60 | 58 | 2 | 0 | `max_depth` $\in[4,12]$; `learning_rate` $\in[0.01,0.20]$ (log); `n_estimators=3000` (early stop 100); `min_child_weight` $\in[1,100]$ (log); `subsample` $\in[0.6,1.0]$; `colsample_bytree` $\in[0.6,1.0]$; `gamma` $\in\{0\}\cup[10^{-4},2]$ (log); `reg_alpha` $\in\{0\}\cup[10^{-4},20]$ (log); `reg_lambda` $\in[10^{-3},50]$ (log); `max_bin` $\in\{128,256,512\}$; `max_cat_to_onehot` $\in\{4,10,20\}$; `max_cat_threshold` $\in\{32,64,128,256\}$; `tree_method="hist"`, `enable_categorical=True` | CPU `hist` used (`1.14 s/fold`) with aligned `FoldSafeCategoricalEncoder`. |
| **Extra Trees (CPU)** | 50 | 44 | 6 | 0 | `n_estimators` $\in[300,1500]$ (step 100); `max_depth` $\in\{\text{None},12,18,24,32,45\}$; `min_samples_split` $\in[2,30]$; `min_samples_leaf` $\in[1,20]$; `max_features` $\in\{\text{sqrt},0.4,0.6,0.8,1.0\}$; `bootstrap` $\in\{\text{True},\text{False}\}$; `max_samples` $\in[0.6,1.0]$ (only if `bootstrap=True`); `criterion` $\in\{\text{squared\_error},\text{poisson}\}$ | `friedman_mse` deprecated/aliased to `squared_error` in scikit-learn 1.9.1; `absolute_error` excluded due to $O(N^2)$ split cost. |

---

## 5. Baseline vs Selected Tuned Configurations

### Unchanged Baseline Configurations
- **CatBoost baseline:** `iterations=800` (effective 800 on full refit), `depth=6`, `learning_rate=0.05`, `l2_leaf_reg=5.0`, `random_strength=1.0`, `bagging_temperature=1.0`, `od_wait=75`, `task_type=GPU`, `max_ctr_complexity=1`, `one_hot_max_size=10`.
- **LightGBM baseline:** `n_estimators=1000` (CV effective `583`), `learning_rate=0.05`, `num_leaves=31`, `max_depth=-1`, `min_child_samples=20`, `min_split_gain=0.0`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`.
- **Extra Trees baseline:** `n_estimators=500`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=2`, `max_features=0.8`, `bootstrap=False`, `criterion=squared_error`.
- **XGBoost baseline:** `n_estimators=1000` (CV effective `393`), `max_depth=6`, `learning_rate=0.05`, `min_child_weight=5.0`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=1.0`, `gamma=0.0`, `tree_method=hist`, `enable_categorical=True`, `max_cat_to_onehot=10`.

### Best Configurations Found Within the Evaluated Search Space
- **LightGBM v2 (CV Winner — Trial 63/80):** `n_estimators=330` (CV early-stopped mean), `learning_rate=0.03030`, `num_leaves=125`, `max_depth=-1`, `min_child_samples=20`, `min_split_gain=0.02391`, `subsample=0.85357`, `subsample_freq=2`, `colsample_bytree=0.64133`, `reg_alpha=0.02034`, `reg_lambda=0.00051`, `max_bin=511`, `cat_smooth=4.63486`, `min_data_per_group=131`.
- **CatBoost v2 (Runner-Up — Trial 49/50):** `grow_policy=Depthwise`, `depth=12`, `min_data_in_leaf=87`, `learning_rate=0.01544`, `iterations=1544` (final refit effective; `1503` during tuning), `l2_leaf_reg=7.30329`, `random_strength=1.36350`, `bagging_temperature=3.28812`, `border_count=128`, `task_type=GPU`, `max_ctr_complexity=1`, `one_hot_max_size=10`.
- **XGBoost v2 (Trial 60/60):** `n_estimators=1638`, `max_depth=7`, `learning_rate=0.01633`, `min_child_weight=1.61773`, `subsample=0.94084`, `colsample_bytree=0.95690`, `gamma=0.0`, `reg_alpha=5.11652`, `reg_lambda=0.87640`, `max_bin=512`, `max_cat_to_onehot=20`, `max_cat_threshold=32`.
- **Extra Trees v2 (Trial 47/50):** `n_estimators=700`, `max_depth=None`, `min_samples_split=11`, `min_samples_leaf=1`, `max_features=0.8`, `bootstrap=False`, `criterion=poisson`.

---

## 6. Complete CV and Untouched-Test Results

| Run | CV RMSE Mean ± SD | Fold 0 / 1 / 2 | Test MAE (LKR) | Test RMSE (LKR) | Test MedAE (LKR) | Test RMSLE | Test $R^2$ | Train (s) | Latency 1-row / 64-row (ms) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `final-baseline-dummy` | 1.36843 ± 0.00507 | 1.3677 / 1.3750 / 1.3626 | 224,655.96 | 633,838.34 | 81,000.00 | 1.35540 | -0.06862 | 0.001 | 0.009 / 0.009 | 0.001 |
| `final-baseline-ridge` | 0.61301 ± 0.00545 | 0.6183 / 0.6153 / 0.6055 | 255,209.16 | 8,730,398.64 | 26,623.72 | 0.59791 | -201.73698 | 0.436 | 4.771 / 4.791 | 0.023 |
| `final-baseline-extra_trees` | 0.50243 ± 0.00553 | 0.5005 / 0.5100 / 0.4968 | 94,392.38 | 382,878.32 | 22,431.51 | 0.46919 | 0.61007 | 9.642 | 50.163 / 60.581 | 218.69 |
| `final-tuned-extra_trees` | 0.50100 ± 0.00557 | 0.4990 / 0.5086 / 0.4954 | 95,044.23 | 385,985.31 | 22,066.12 | 0.46579 | 0.60372 | 13.495 | 71.106 / 80.992 | 200.14 |
| `final-baseline-xgboost` | 0.50090 ± 0.00692 | 0.4939 / 0.5103 / 0.4985 | 94,520.83 | 403,411.92 | 21,907.15 | 0.46927 | 0.56713 | 1.351 | 10.206 / 9.502 | 2.13 |
| `final-tuned-xgboost` | 0.47554 ± 0.00865 | 0.4687 / 0.4877 / 0.4702 | 90,950.47 | 380,858.64 | 21,763.20 | 0.45179 | 0.61417 | 5.456 | 8.791 / 10.647 | 5.33 |
| `final-baseline-catboost` | 0.48571 ± 0.00904 | 0.4758 / 0.4977 / 0.4836 | 95,052.48 | 371,065.91 | 23,540.96 | 0.46633 | 0.63376 | 10.459 | 1.240 / 1.518 | 0.91 |
| `final-tuned-catboost` | 0.47144 ± 0.01008 | 0.4639 / 0.4857 / 0.4647 | 88,624.23 | 367,356.74 | 20,953.47 | **0.44533** | 0.64104 | 16.681 | **1.605** / **3.523** | 10.27 |
| `final-baseline-lightgbm` | 0.47636 ± 0.00954 | 0.4688 / 0.4898 / 0.4704 | 89,856.84 | 365,368.45 | 21,746.71 | 0.44983 | 0.64492 | 0.637 | 6.355 / 7.126 | 0.69 |
| **`final-tuned-lightgbm`** | **0.46882 ± 0.00952** | **0.4613 / 0.4823 / 0.4629** | **87,420.68** | **358,427.10** | **20,820.58** | 0.44819 | **0.65828** | **1.183** | 6.280 / 7.477 | **1.42** |

*(Note: Artifact sizes in MiB = `bytes / 1024^2`; in decimal MB: `lightgbm_v2` = 1.49 MB, `catboost_v2` = 10.77 MB, `xgboost_v2` = 5.59 MB, `extra_trees_v2` = 209.86 MB. Note also that `catboost` Trial 49 scored `0.47114` with `iterations=1800, od_wait=60` during tuning and `0.47144` during final verification due to minor GPU non-determinism.)*

---

## 7. Statistical Comparison (2,000 Group-Aware Bootstrap Resamples over `near_dup_group_id`)

### Untouched Test 95% Bootstrap CIs
- **LightGBM v2:** MAE `LKR 87,421.55 [79,741.96, 96,373.16]`, RMSE `LKR 353,186.80 [248,424.43, 480,141.17]`, MedAE `LKR 20,842.12 [19,699.26, 22,124.05]`, RMSLE `0.44812 [0.42907, 0.47042]`, $R^2$ `0.66212 [0.47752, 0.80682]`.
- **CatBoost v2:** MAE `LKR 88,639.66 [80,700.18, 97,831.86]`, RMSE `LKR 362,368.54 [256,091.03, 486,948.48]`, MedAE `LKR 20,961.94 [19,822.97, 22,308.01]`, RMSLE `0.44529 [0.42817, 0.46587]`, $R^2$ `0.64457 [0.46321, 0.79447]`.
- **XGBoost v2:** MAE `LKR 90,923.97 [82,837.54, 100,249.51]`, RMSLE `0.45169 [0.43397, 0.47227]`, $R^2$ `0.61822 [0.43545, 0.77136]`.
- **Extra Trees v2:** MAE `LKR 95,077.44 [86,614.63, 104,673.12]`, RMSLE `0.46570 [0.44793, 0.48509]`, $R^2$ `0.60719 [0.43785, 0.74520]`.

### Paired Differences: LightGBM v2 minus CatBoost v2
- **Per-fold CV log-RMSE differences (`LightGBM - CatBoost`):** `-0.00264`, `-0.00344`, `-0.00177` (LightGBM outperformed CatBoost on all 3 grouped folds).
- **Paired OOF CV bootstrap ($n=27,578$):** $\Delta\text{RMSLE} = -0.00259$ (95% CI `[-0.00511, -0.00011]`, $p = 0.037$, statistically significant); $\Delta\text{MAE} = -1,166.26$ LKR (95% CI `[-2,386.65, +65.00]`, $p = 0.059$).
- **Paired Untouched Test bootstrap ($n=6,895$):** $\Delta\text{MAE} = -1,218.11$ LKR (95% CI `[-3,186.15, +546.51]`, $p = 0.207$); $\Delta\text{RMSE} = -9,181.75$ LKR ($p = 0.107$); $\Delta\text{MedAE} = -119.82$ LKR ($p = 0.733$); $\Delta\text{RMSLE} = +0.00283$ ($p = 0.340$); $\Delta R^2 = +0.01755$ ($p = 0.107$).
- **Interpretation:** On the 27,578-row training pool CV, LightGBM v2 demonstrates a consistent, statistically significant edge in log-RMSE ($p = 0.037$). On the smaller 6,895-row untouched test set, LightGBM v2 achieves better point estimates on MAE, RMSE, Median AE, and $R^2$, while CatBoost v2 has slightly lower test RMSLE, and all test-set differences between the two tuned leaders lie within expected sampling variation ($p > 0.10$).

---

## 8. Final Selection Rationale, Deployment & SHAP Implications

- **CV-based winner:** **Tuned LightGBM (`lightgbm_v2`, Trial 63)** — lowest CV RMSE (`0.46882`), best test MAE (`LKR 87,421`), best test RMSE (`LKR 358,427`), best test $R^2$ (`0.65828`), smallest tuned footprint (`1.49 MB` vs `10.77 MB` for CatBoost v2), and fastest training (`1.18 s`).
- **Why not silently overwrite production (`artifacts/rental_catboost.cbm`):**
  1. `src/predict.py` currently hardcodes `CatBoostRegressor` and `rental_catboost.cbm`.
  2. `api/schemas.py` enforces `PredictionExplanation.method: Literal["CatBoost TreeSHAP"]`, and `api/main.py` hardcodes `"CatBoost TreeSHAP"` in `/model-info`.
  3. `Dockerfile` installs only `catboost`, `fastapi`, `numpy`, `pandas`, `pydantic`, `uvicorn` (not `lightgbm`, `scikit-learn`, or `joblib`).
  4. `frontend/src/App.jsx` references CatBoost in its subtitle.
- **SHAP implications:** `lightgbm_v2` supports exact additive local explanations via native `LGBMRegressor.predict(X, pred_contrib=True)` (`max_local_accuracy_error = 0.0` verified across 10 test samples in `shap_summary_v2.json`) with zero external `shap` dependency or background dataset. Top global TreeSHAP drivers on `lightgbm_v2` (500 test rows) are `property_type` (0.346), `location` (0.304), `floor_area_sqft` (0.287), `district` (0.172), `bathrooms` (0.155), and `amenities_combined` (0.139).
- **Safe staging & promotion paths:**
  - **Path A (Recommended after API/Docker update):** Promote `artifacts/candidates/lightgbm_v2/` after updating `src/predict.py` to support `CandidateRentalPredictor`, expanding `api/schemas.py` `Literal` to include `"LightGBM TreeSHAP"`, and adding `lightgbm`, `scikit-learn`, and `joblib` to `Dockerfile`.
  - **Path B (Zero-code drop-in upgrade):** Promote `artifacts/candidates/catboost_v2/rental_catboost.cbm`, which reduces test MAE by `LKR 5,276` (`93,900 -> 88,624`) and improves $R^2$ (`0.623 -> 0.641`) over live `v1` with zero API/Docker/frontend changes.
  - **Rollback:** Original `artifacts/rental_catboost.cbm`, `artifacts/model_metadata.json`, and `artifacts/metrics.json` remain untouched and immediately recoverable.

---

## 9. Segment Performance (`lightgbm_v2`) & Limitations

- **By price band (Test Median AE):** `<50k`: `LKR 5,439`; `50k-150k`: `LKR 17,331`; `150k-500k`: `LKR 50,589`; `>500k`: `LKR 204,724` (MAE `LKR 397,568`).
- **By property type (Test Median AE):** `Portion` `LKR 2,127`, `Annex` `LKR 7,134`, `House` `LKR 13,113`, `Apartment` `LKR 45,545`, `Office space` `LKR 75,673`, `Building` `LKR 80,408` (MAE `LKR 378,880`).
- **By district (Test Median AE):** `Kandy` `LKR 6,001`, `Kalutara` `LKR 6,812`, `Gampaha` `LKR 7,579`, `Galle` `LKR 10,046`, `Colombo` `LKR 18,097`, `unknown` `LKR 77,412` (MAE `LKR 193,748`).
- **Limitations:** Same outer 80/20 test indices were previously seen in v1 benchmarking (though completely isolated during v2 tuning); CatBoost `rsm` unsupported on GPU RMSE; CatBoost `SymmetricTree` capped at depth 9 on 6 GB GPU while `Depthwise`/`Lossguide` explored depth 4–12; `2026` temporal drift not re-evaluated on `lightgbm_v2` (flagged as future check).

---

## 10. Exact Proposed Replacement Paragraphs for `final_report.tex`

### Proposed Replacement — Executive Summary (Paragraph 2, lines 103)
> An expanded Optuna hyperparameter study across all four ensemble families (240 total trials under identical 3-fold `StratifiedGroupKFold` cross-validation) selected tuned LightGBM (`lightgbm_v2`, Trial 63) as the cross-validation winner (`CV RMSE = 0.46882 ± 0.00952`), followed closely by tuned Depthwise CatBoost (`catboost_v2`, Trial 49, `CV RMSE = 0.47144 ± 0.01008`). On the 6,895-row holdout, `lightgbm_v2` achieved `MAE = LKR 87,421`, `RMSE = LKR 358,427`, `Median AE = LKR 20,821`, and $R^2 = 0.658$ in a compact `1.49 MB` bundle (`6.28 ms` latency), while `catboost_v2` achieved `MAE = LKR 88,624` (`1.61 ms` latency, `10.77 MB`). Paired group-aware bootstrap testing confirms a statistically significant OOF CV advantage for LightGBM in log-RMSLE ($p = 0.037$), whereas the test-set difference between the two tuned leaders lies within sampling variation ($p = 0.207$ for MAE). The live production v1 CatBoost deployment was preserved undisturbed while `lightgbm_v2` and `catboost_v2` were staged as versioned candidates.

### Proposed Replacement — Section 5 (`Model Selection and Hyperparameter Tuning`, lines 188–228)
> To eliminate the tuning imbalance of the initial study—where only CatBoost received a 20-trial random search while LightGBM and Extra Trees remained fixed baselines—all candidate families were tuned using Optuna (`TPESampler`, `seed=42`, fold-0 `MedianPruner`) over the exact same `27,578`-row training pool and 3-fold `StratifiedGroupKFold` splits. XGBoost (`tree_method="hist"`, `enable_categorical=True`) was added as a fourth depth-wise gradient boosting comparator alongside LightGBM (leaf-wise), CatBoost (oblivious/depthwise/lossguide with ordered target statistics), and Extra Trees (randomized bagging). All categorical encoders (`FoldSafeCategoricalEncoder` reserving code `0` for unseen categories with aligned `CategoricalDtype` for LightGBM/XGBoost; `OrdinalEncoder` inside `Pipeline` for Extra Trees) and early stopping were executed strictly inside each fold. Within the evaluated search spaces and two-hour budget, LightGBM completed 80/80 trials (`0.47636 -> 0.46882`), CatBoost completed 49/50 trials (`1` pruned, `0.48571 -> 0.47144`), XGBoost completed 58/60 trials (`2` pruned, `0.50090 -> 0.47554`), and Extra Trees completed 44/50 trials (`6` pruned, `0.50243 -> 0.50100`).

### Proposed Replacement — Section 6 (`Evaluation Results`, lines 231–258)
> Every baseline and CV-selected configuration was retrained once on the full `27,578`-row training pool and evaluated once on the `6,895`-row holdout. Tuned LightGBM (`lightgbm_v2`) achieved the strongest overall accuracy (`MAE = LKR 87,421`, `RMSE = LKR 358,427`, `Median AE = LKR 20,821`, $R^2 = 0.658$) and improved substantially over its untuned baseline (`MAE = LKR 89,857`). Tuned Depthwise CatBoost (`catboost_v2`) also improved sharply over the prior `catboost-tuned-v1` model (`MAE = LKR 88,624` vs `LKR 93,900`, `RMSLE = 0.44533` vs `0.45868`), demonstrating that the initial 20-trial search had under-tuned CatBoost. Group-aware bootstrap resampling (`2,000` iterations over `near_dup_group_id`) shows overlapping 95% test CIs between `lightgbm_v2` (`LKR 79,742–96,373` MAE) and `catboost_v2` (`LKR 80,700–97,832` MAE; paired test $p = 0.207$). Consequently, `lightgbm_v2` is staged as the primary v2 candidate for its CV edge, LKR accuracy, and `1.49 MB` footprint, while `catboost_v2` is staged as a drop-in compatible alternative for the existing CatBoost serving container.

---

## 11. Proposed LaTeX Tables

```latex
\begin{table}[H]
\centering
\caption{Expanded Optuna hyperparameter study: CV and holdout comparison}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrrrrr}
\toprule
Model (Role) & Trials & CV RMSE $\pm$ SD & MAE (LKR) & RMSE (LKR) & MedAE (LKR) & RMSLE & $R^2$ & Size (MB) \\
\midrule
Extra Trees (Tuned) & 44/50 & 0.5010 $\pm$ 0.0056 & 95,044 & 385,985 & 22,066 & 0.4658 & 0.604 & 209.86 \\
XGBoost (Tuned) & 58/60 & 0.4755 $\pm$ 0.0087 & 90,950 & 380,859 & 21,763 & 0.4518 & 0.614 & 5.59 \\
CatBoost (Tuned v2) & 49/50 & 0.4714 $\pm$ 0.0101 & 88,624 & 367,357 & 20,953 & \textbf{0.4453} & 0.641 & 10.77 \\
\textbf{LightGBM (Tuned v2)} & 80/80 & \textbf{0.4688 $\pm$ 0.0095} & \textbf{87,421} & \textbf{358,427} & \textbf{20,821} & 0.4482 & \textbf{0.658} & \textbf{1.49} \\
\bottomrule
\end{tabular}}
\end{table}
```

---

## 12. New Figure Paths & Proposed Captions

1. `reports/expanded_tuning/figures/baseline_vs_tuned.png` — *Baseline versus Optuna-tuned 3-fold grouped CV RMSE and holdout MAE across CatBoost, LightGBM, Extra Trees, and XGBoost.*
2. `reports/expanded_tuning/figures/optimization_history.png` — *Optuna CV RMSE optimization trajectories and best-so-far curves across all four ensemble families.*
3. `reports/expanded_tuning/figures/hyperparameter_importance.png` — *fANOVA hyperparameter importance estimates from the Optuna studies.*
4. `reports/expanded_tuning/figures/parameter_vs_score.png` — *Sensitivity of 3-fold grouped CV RMSE to the most influential hyperparameters per model family.*
5. `reports/expanded_tuning/figures/cv_mean_error_bars.png` — *Mean 3-fold grouped CV RMSE ($\pm 1$ SD) and individual fold scores for tuned models.*
6. `reports/expanded_tuning/figures/actual_vs_predicted_v2.png` — *Actual versus predicted monthly rent in $\log(1+y)$ space for the CV-selected LightGBM v2 candidate.*
7. `reports/expanded_tuning/figures/residual_plot_v2.png` — *Log-space residuals versus predicted values for LightGBM v2 on the 6,895-row holdout.*
8. `reports/expanded_tuning/figures/error_by_rent_band.png` — *Holdout MAE and Median AE across rent price bands comparing LightGBM v2 and CatBoost v2.*
9. `reports/expanded_tuning/figures/error_by_district_and_type.png` — *LightGBM v2 Median AE across major Sri Lankan districts and property types.*
10. `reports/expanded_tuning/figures/latency_and_size_comparison.png` — *Single-record inference latency and serialized model artifact size (log scale) across tuned models.*
11. `reports/expanded_tuning/figures/shap_global_importance_v2.png` — *Global LightGBM TreeSHAP (`pred_contrib=True`) mean absolute contributions across 500 holdout listings.*
12. `reports/expanded_tuning/figures/shap_local_example_v2.png` — *Representative local LightGBM TreeSHAP explanation showing additive log-space contributions.*

---

## 13. MLflow Experiment & Winning Run Links

- **MLflow Tracking Server:** `http://13.235.68.121:5000/`
- **New Experiment (`sri-lanka-rental-price-expanded-tuning-v2`, ID 132):** `http://13.235.68.121:5000/#/experiments/132`
- **Winning Run (`final-tuned-lightgbm`):** `8af38138d6df4812987c4e29e03eab62` — `http://13.235.68.121:5000/#/experiments/132/runs/8af38138d6df4812987c4e29e03eab62`
- **Other Final Candidate Run IDs:**
  - `final-tuned-catboost`: `8b872967d1fc42b7b0d3832a3519ae68`
  - `final-tuned-xgboost`: `a9dc0257754f4c3b8379e2817de5a2b0`
  - `final-tuned-extra_trees`: `73f412054f5f49e5bd7fe839f6a80e5c`

---

## 14. Claims in Current `final_report.tex` That Must Be Corrected Later

1. **Line 101 / 190 ("compares three defensible ensemble models"):** Update to four ensemble families (`Extra Trees`, `LightGBM`, `CatBoost`, `XGBoost`).
2. **Line 103 & Table 1 (line 111) & Section 6 (lines 240–258) ("CatBoost was selected... MAE LKR 93,900, R2 0.623"):** Explain that in the expanded study, LightGBM (`lightgbm_v2`) won CV (`0.46882`) and achieved `MAE LKR 87,421` (`R2 0.658`), while CatBoost (`catboost_v2`) improved from `LKR 93,900` to `LKR 88,624` (`R2 0.641`). Clarify whether live deployment remains `v1` CatBoost or promotes `lightgbm_v2` / `catboost_v2`.
3. **Line 208–227 ("CatBoost was tuned using 20 random configurations... depth=10, SymmetricTree"):** Replace with the expanded Optuna study (50 CatBoost trials including `Depthwise` & `Lossguide`, 80 LightGBM trials, 60 XGBoost trials, 50 Extra Trees trials) and explicitly describe selected configs as "best configuration found within the evaluated search space."
4. **Line 257 ("LightGBM required a separately fitted ordinal-category transformation..."):** Note that `FoldSafeCategoricalEncoder` now guarantees aligned `CategoricalDtype` with explicit code `0` for unseen categories, removing training-serving category drift risk if LightGBM is promoted.
5. **Line 288 ("Floor area had the largest mean absolute SHAP value, followed by location..."):** If promoting `lightgbm_v2`, update top global SHAP ranking to `property_type`, `location`, `floor_area_sqft`, `district`, `bathrooms`, `amenities_combined`.
6. **Line 308–310 (Segment MAE/Median AE numbers):** Update from `v1` CatBoost figures to `lightgbm_v2` (e.g., Houses MedAE `LKR 13,113`, Apartments `LKR 45,545`, `>500k` MAE `LKR 397,568`).
7. **Line 347 & 355 ("19 automated test cases"):** Update test count once new tests (`tests/test_expanded_pipeline.py`, bringing total to `23` tests) are included.
8. **Line 351 & 400 (`sri-lanka-rental-price-prediction`, Experiment 131, Run `732e8665...`):** Add Experiment 132 (`sri-lanka-rental-price-expanded-tuning-v2`) and winning Run ID `8af38138d6df4812987c4e29e03eab62`.
