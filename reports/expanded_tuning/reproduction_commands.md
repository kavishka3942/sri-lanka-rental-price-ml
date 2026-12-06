# Reproduction Commands

Run all commands from the project root (`c:\Users\Kavishka\Desktop\Assesments\3Year1Sem\ML\Finale`) using the project virtual environment `.venv`. Ensure `.env` contains valid `MLFLOW_TRACKING_URI` and AWS S3 credentials (never commit or log `.env` secrets).

## 1. Install Expanded Tuning Dependencies (Already Installed in `.venv`)
```powershell
.\.venv\Scripts\python.exe -m pip install optuna xgboost
```

## 2. Run Phase 2 Reproducible Baselines (3-Fold Grouped CV Only)
```powershell
.\.venv\Scripts\python.exe -m src.run_tuning --mode baselines
```

## 3. Run Phase 3 Optuna Hyperparameter Searches (CV Only, Isolated from Test Set)
```powershell
# GPU-accelerated CatBoost search (50 trials)
.\.venv\Scripts\python.exe -m src.run_tuning --mode tune --family catboost --trials 50 --stop-iso 2026-12-06T21:50:00+05:30

# CPU-based LightGBM, Extra Trees, and XGBoost searches
.\.venv\Scripts\python.exe -m src.run_tuning --mode tune --family lightgbm --trials 80 --stop-iso 2026-12-06T21:50:00+05:30
.\.venv\Scripts\python.exe -m src.run_tuning --mode tune --family extra_trees --trials 50 --stop-iso 2026-12-06T21:50:00+05:30
.\.venv\Scripts\python.exe -m src.run_tuning --mode tune --family xgboost --trials 60 --stop-iso 2026-12-06T21:50:00+05:30
```

## 4. Run Phase 4-7 One-Time Final Evaluation, Bootstrap CIs, SHAP, Plots & MLflow Export
```powershell
.\.venv\Scripts\python.exe -m src.finalize_study
```
(If MLflow/S3 artifact upload needs resuming after local evaluation completes: `.\.venv\Scripts\python.exe -m src.finalize_study --sync-mlflow-only`.)

## 5. Run Complete Test Suite & Frontend Production Build
```powershell
.\.venv\Scripts\pytest.exe -v
cd frontend; npm run build
```
