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

| Model | Role | CV RMSE (log) | Test MAE (LKR) | Test RMSE (LKR) | Median AE (LKR) | RMSLE | R² |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy Median | Sanity baseline | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Ridge Regression | Linear baseline | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Extra Trees | Tree ensemble | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| LightGBM | Gradient boosting | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| CatBoost | Primary candidate | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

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
