# Changed and Created Files Inventory

## Newly Created Files (Expanded Tuning Study)

### Source Modules & Tests
- `src/candidate_predictor.py` — Fold-safe categorical encoder (`FoldSafeCategoricalEncoder`) and versioned candidate predictor (`CandidateRentalPredictor`) supporting LightGBM native TreeSHAP (`pred_contrib=True`), CatBoost, XGBoost, and Extra Trees without touching production artifacts.
- `src/tuning_common.py` — Locked grouped split loader with SHA-256 dataset/split fingerprints, fold-independent CV evaluators for all 4 model families, MLflow experiment `sri-lanka-rental-price-expanded-tuning-v2` logging helpers with resilient S3 retry/large-artifact handling.
- `src/run_tuning.py` — CLI runner for Phase 2 baselines (`--mode baselines`) and Phase 3 Optuna searches (`--mode tune --family ...`) strictly isolated from the untouched test set, with continuous per-trial persistence and deadline cutoff enforcement.
- `src/finalize_study.py` — Phase 4–7 one-time untouched-test evaluator, 2,000-resample group-aware bootstrap CI and paired difference calculator, TreeSHAP summary/accuracy checker, 12-figure generator, versioned candidate exporter, and MLflow sync.
- `tests/test_expanded_pipeline.py` — Phase 8 tests for split reproducibility, zero group overlap, fold-safe categorical dtype alignment, unseen category handling, LightGBM candidate loading, deterministic inference, TreeSHAP local accuracy, and API response schema compatibility.

### Versioned Candidate Artifacts (Non-Production; Live `artifacts/rental_catboost.cbm` Preserved)
- `artifacts/candidates/lightgbm_v2/` (`rental_lightgbm.joblib`, `feature_schema.json`, `model_metadata.json`, `config.json`, `cv_results.csv`, `test_predictions.csv`, `residuals.csv`, `shap_summary.json`)
- `artifacts/candidates/catboost_v2/` (`rental_catboost.cbm`, `feature_schema.json`, `model_metadata.json`, `config.json`, `cv_results.csv`, `test_predictions.csv`, `residuals.csv`)
- `artifacts/candidates/xgboost_v2/` (`rental_xgboost.joblib`, `feature_schema.json`, `model_metadata.json`, `config.json`, `cv_results.csv`, `test_predictions.csv`, `residuals.csv`)
- `artifacts/candidates/extra_trees_v2/` (`rental_extra_trees.joblib`, `feature_schema.json`, `model_metadata.json`, `config.json`, `cv_results.csv`, `test_predictions.csv`, `residuals.csv`)

### Expanded Tuning Reports & Figures (`reports/expanded_tuning/`)
- `reports/expanded_tuning/baseline_cv_results.csv` and `.json`
- `reports/expanded_tuning/trials_catboost.csv` and `.json`, `optuna_catboost.db`, `summary_catboost.json`
- `reports/expanded_tuning/trials_lightgbm.csv` and `.json`, `optuna_lightgbm.db`, `summary_lightgbm.json`
- `reports/expanded_tuning/trials_extra_trees.csv` and `.json`, `optuna_extra_trees.db`, `summary_extra_trees.json`
- `reports/expanded_tuning/trials_xgboost.csv` and `.json`, `optuna_xgboost.db`, `summary_xgboost.json`
- `reports/expanded_tuning/model_comparison.csv`
- `reports/expanded_tuning/experiment_summary.csv`
- `reports/expanded_tuning/best_parameters.json`
- `reports/expanded_tuning/final_run_ids.json`
- `reports/expanded_tuning/segment_evaluation_v2.json`
- `reports/expanded_tuning/shap_summary_v2.json`
- `reports/expanded_tuning/report_update_notes.md`
- `reports/expanded_tuning/presentation_changes.md`
- `reports/expanded_tuning/changed_files.md`
- `reports/expanded_tuning/reproduction_commands.md`
- `reports/expanded_tuning/figures/` (12 PNG plots: `baseline_vs_tuned.png`, `optimization_history.png`, `hyperparameter_importance.png`, `parameter_vs_score.png`, `cv_mean_error_bars.png`, `actual_vs_predicted_v2.png`, `residual_plot_v2.png`, `error_by_rent_band.png`, `error_by_district_and_type.png`, `latency_and_size_comparison.png`, `shap_global_importance_v2.png`, `shap_local_example_v2.png`)

## Promoted Production Files (`lightgbm_v2` Active, `catboost_v1` Recoverable)
- `artifacts/backups/catboost_v1/` — Preserved backup of original `v1` CatBoost production artifacts (`rental_catboost.cbm`, `feature_schema.json`, `model_metadata.json`, `metrics.json`) for instant rollback.
- `artifacts/rental_lightgbm.joblib`, `artifacts/feature_schema.json`, `artifacts/model_metadata.json`, `artifacts/metrics.json` — Promoted `lightgbm_v2` (`v2.0.0`, MLflow Run ID `8af38138d6df4812987c4e29e03eab62`).
- `src/predict.py` — Updated `RentalPricePredictor` to support both `lightgbm` (`.joblib` + `FoldSafeCategoricalEncoder` + `LightGBM TreeSHAP` via `pred_contrib=True`) and `catboost` (`.cbm` + `CatBoost TreeSHAP`).
- `api/schemas.py` & `api/main.py` — Updated `PredictionExplanation.method` `Literal` and `/model-info` to report `predictor.explainability_method` dynamically (`LightGBM TreeSHAP` / `CatBoost TreeSHAP`).
- `Dockerfile` & `.dockerignore` — Added `lightgbm==4.7.0`, `scikit-learn==1.9.1`, `scipy==1.18.1`, `joblib==1.6.0`, and `src/candidate_predictor.py` to runtime image; excluded `artifacts/candidates` and `artifacts/backups` from Docker context.
- `frontend/src/App.jsx` — Updated UI subtitle to reference the tuned LightGBM regression model.

## Unmodified Existing Evidence & Final Report
- `reports/latex_final_report/final_report.tex` — **NOT modified**
- `reports/final_report_latex.pdf` — **NOT modified**
- `reports/final_report.pdf`, `reports/final_report.docx` — **NOT modified**
- `reports/model_comparison.csv`, `reports/catboost_tuning_trials.json`, `reports/training_config.json`, `reports/selected_mlflow_run.txt` — **NOT modified**
- `src/train.py` — **NOT modified**
