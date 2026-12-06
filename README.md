# Sri Lankan Residential Rental Price Prediction

An end-to-end machine learning application that estimates monthly residential rental prices in Sri Lankan Rupees (LKR) from property characteristics, location, furnishing status, lease terms, and amenities.

> **Note:** Metric values, dataset URLs, and deployment URLs marked as `PENDING` will be populated only after each corresponding milestone is executed and verified.

## 1. Project Summary

This project predicts monthly residential rental prices in Sri Lanka using listing location, property type, dimensions, furnishing status, lease conditions, and amenities. Multiple regression models were evaluated using a reproducible split and tracked through MLflow. CatBoost was selected as the primary candidate because it handles categorical variables and non-linear tabular relationships effectively. The selected model is served through FastAPI and exposed through a publicly deployed web interface.

## 2. Sri Lankan Relevance

Residential rental pricing across Sri Lanka (especially across Colombo, Gampaha, Kandy, Kalutara, and regional hubs) varies non-linearly with property type, district/suburb, floor area, land size, furnishing, and building amenities. This application provides an accessible LKR rental estimate for prospective tenants, landlords, property platforms, and researchers.

## 3. Links (Updated Upon Verification)

- **Live Web Application:** `PENDING`
- **Live API Documentation (`/docs`):** `PENDING`
- **Published Dataset:** `PENDING`
- **MLflow Experiment Name:** `sri-lanka-rental-price-prediction`

## 4. Problem Statement

Given the known characteristics of a Sri Lankan rental listing, predict its monthly rental price (`monthly_rent_lkr`) in LKR as a supervised regression task. Because rental prices are strongly right-skewed, models are trained on `log1p(monthly_rent_lkr)` and predictions are converted back to LKR using `expm1`.

## 5. Dataset Description

See [data/README.md](data/README.md) for the complete Data Card (sources, exact record/column counts, full schema documentation, zero-vs-missing semantics, and limitations).

## 6. Leakage Prevention

- `monthly_rent_lkr` is the target; `log_monthly_rent_lkr` is strictly excluded from input features.
- Identifiers (`record_id`, `listing_id`, `source_file`) are strictly excluded from input features.
- Exact and near-duplicate listings are resolved and grouped prior to train/test splitting so related listings do not leak across splits.
- Only features reproducible at inference time in the FastAPI service are used in the final model pipeline.

## 7. Models & Evaluation

All models were trained on `log1p(monthly_rent_lkr)` using the exact same `StratifiedGroupKFold` 80/20 split (`27,578` train-pool rows, `6,895` untouched test rows, `random_state=42`) and 3-fold group CV, and evaluated on the untouched test set after inverse transformation with `expm1`.

| Model (`MLflow run_name`) | Role | CV RMSE (log) | Test MAE (LKR) | Test RMSE (LKR) | Median AE (LKR) | RMSLE | R² | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `dummy-median-v1` | Sanity baseline | 1.36843 | 224,655.96 | 633,838.34 | 81,000.00 | 1.35540 | -0.06862 | 0.036 |
| `ridge-onehot-v1` | Linear baseline | 0.61301 | 255,209.16 | 8,730,398.64 | 26,623.72 | 0.59791 | -201.73698 | 6.800 |
| `extra-trees-v1` | Tree ensemble | 0.50243 | 94,392.38 | 382,878.32 | 22,431.51 | 0.46919 | 0.61007 | 145.175 |
| `lightgbm-baseline-v1` | Gradient boosting | 0.47636 | 89,856.84 | 365,368.45 | 21,746.71 | 0.44983 | 0.64492 | 4.043 |
| `catboost-baseline-v1` | Primary candidate (default) | 0.48598 | 95,052.48 | 371,065.91 | 23,540.96 | 0.46633 | 0.63376 | 1.268 |
| `catboost-with-source-ablation` | Ablation (`+source`) | 0.47623 | 93,901.23 | 371,278.95 | 22,269.95 | 0.45672 | 0.63334 | 14.891 |
| `catboost-tuned-v1` | **Selected production model** | **0.48234** | **93,900.43** | **376,247.93** | **22,924.20** | **0.45868** | **0.62346** | **3.889** |
| `voting-cat-lgbm-v1` | Weighted blend check | 0.47090 | 90,242.30 | 367,159.55 | 21,340.84 | 0.44701 | 0.64143 | 25.623 |

- **Selected Production Run ID:** `732e8665ca8640baa15fa4630a606ed0` (`sri-lanka-rental-catboost`, Version `1`)
- **Selection Rationale:** `catboost-tuned-v1` (`depth=10`, `learning_rate=0.08`, `l2_leaf_reg=10`, `834` iterations) handles Sri Lanka's 1,529 location strings natively in a single `10.38 MB` `.cbm` file with `3.89 ms` single-request latency, avoiding `extra-trees-v1`'s `229 MB` footprint and multi-model ensemble deployment complexity (`voting-cat-lgbm-v1`).
- **`source` Ablation Decision:** Including marketplace `source` reduced CV RMSE by `0.00975` (`0.48598` → `0.47623`) because `lankapropertyweb` skews higher-end, but `source` is excluded in production because real end-users do not select a scraping portal when estimating rent.
- **Temporal Drift Check:** Training on pre-2026 rows (`32,111`) and testing on `posted_year == 2026` (`2,362` `ikman.lk` rows) yielded `MAE = LKR 153,429.90` (`Median AE = LKR 48,539.40`), highlighting inflation and marketplace shift over time.

## 8. Architecture

```text
+--------------------------+
| MLflow Tracking Server   |
| (parameters & metrics)   |
+------------+-------------+
             |
             v
+--------------------------+
| Amazon S3                |
| (models & artefacts)     |
+--------------------------+

Training Pipeline ---> exports verified artifacts/ ---> FastAPI (Cloud Run) <--- HTTPS POST /predict --- React/Vite UI (Vercel)
```

## 9. Local Setup

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned Python dependencies
pip install -r requirements.txt

# 3. Configure local environment variables (for MLflow/S3 training only)
Copy-Item .env.example .env
# Edit .env with your own MLflow URI and least-privilege AWS credentials
```

## 10. Commands (Populated as Milestones Complete)

- **Validate data & prepare splits:** `python -m src.data_validation` (see Milestone 2)
- **Train & evaluate models:** `python -m src.train` (see Milestone 4)
- **Run FastAPI locally:** `uvicorn api.main:app --host 0.0.0.0 --port 8080`
- **Run frontend locally:** `cd frontend; npm install; npm run dev`
- **Run automated tests:** `pytest -q`

## 11. Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .env.example
├── Dockerfile
├── data/
│   └── README.md
├── notebooks/
├── src/
├── api/
├── frontend/
├── artifacts/
├── reports/
├── slides/
└── tests/
```

## 12. Limitations & Future Work

- Online advertisements reflect asking rents rather than final negotiated rents and may contain outdated or incomplete metadata.
- Listings are heavily concentrated in Colombo and major portals (`ikman_category`, `lankapropertyweb`, `ikman.lk`).
- Zero values in some numeric attributes (e.g., `floor_number`, `deposit_months`) conflate genuine zeros with unavailable advertisement fields.
- Future improvements include geolocation coordinates, inflation/time adjustment, SHAP per-prediction explanations, and prediction intervals.
