# Sri Lankan Residential Rental Price Prediction

An end-to-end machine learning application that estimates monthly residential rental prices in Sri Lankan Rupees (LKR) from property characteristics, location, furnishing status, lease terms, and amenities.

## 1. Project Summary

This project predicts monthly residential rental prices in Sri Lanka using listing location, property type, dimensions, furnishing status, lease conditions, and amenities. Multiple regression models were evaluated using a reproducible `StratifiedGroupKFold` split and tracked through MLflow with Amazon S3 artefact storage. CatBoost was selected for production because it handles Sri Lanka's high-cardinality location categories natively and runs with low latency in a standalone `.cbm` file. The selected model is served through FastAPI on Google Cloud Run and exposed through a responsive React/Vite web interface on Vercel.

## 2. Sri Lankan Relevance

Residential rental pricing across Sri Lanka—spanning Colombo, Gampaha, Kandy, Kalutara, Galle, and regional centres—varies non-linearly with property type (`House`, `Apartment`, `Annex`, `Portion`, `Room`, etc.), suburb, floor area, land extent in perches, furnishing, lease conditions, and amenities. This application provides an accessible LKR rental estimate for prospective tenants, landlords, property platforms, and market researchers.

## 3. Live Links & Public Resources

- **Live Web Application (Vercel):** https://sri-lanka-rental-price-ml.vercel.app
- **Live Prediction API Base URL (Cloud Run):** https://rental-api-xnwsm3tr5q-el.a.run.app
- **Live API Documentation (`/docs`):** https://rental-api-xnwsm3tr5q-el.a.run.app/docs
- **GitHub Repository:** https://github.com/kavishka3942/sri-lanka-rental-price-ml
- **Published Dataset:** `https://huggingface.co/datasets/kavishka3942/Sri_Lanka_Rental_Prices`
- **MLflow Experiment Name:** `sri-lanka-rental-price-prediction`
- **Selected MLflow Run ID:** `732e8665ca8640baa15fa4630a606ed0` (`sri-lanka-rental-catboost`, Version `1`)

## 4. Problem Statement

Given the known characteristics of a Sri Lankan property rental listing, estimate its monthly asking rental price (`monthly_rent_lkr`) in LKR as a supervised regression task. Because rental prices are strongly right-skewed (`min = LKR 3,000`, `median = LKR 110,000`, `mean = LKR 283,897`, `max = LKR 21,580,000` across validated rows), models are trained on `log1p(monthly_rent_lkr)` and predictions are converted back to rupees via `expm1`.

## 5. Dataset Description

See [data/README.md](data/README.md) for the complete Data Card (sources, record counts, column definitions, zero-vs-missing semantics, and known limitations).

- **Raw/cleaned audit (`rental_cleaned.csv`):** 43,012 rows (`ikman_category`, `lankapropertyweb`, `ikman.lk`)
- **Pre-filtered feature dataset (`rental_features_v1.csv`):** 37,827 rows × 70 columns
- **Post-validation & exact-feature deduplication (`src.data_validation`):** **34,473** distinct listings grouped into **29,644** near-duplicate groups (`reports/data_validation_report.json`)

## 6. Leakage Prevention

1. **Target leakage:** `monthly_rent_lkr` is the target; `log_monthly_rent_lkr` (`max |log1p(y) - log_monthly_rent_lkr| == 0.0`) is strictly excluded from all feature matrices.
2. **Identifier leakage:** `record_id`, `listing_id`, and `source_file` are strictly excluded from input features.
3. **Duplicate leakage:** Exact feature duplicates (`3,354` rows) are removed before splitting, and near-duplicates sharing `(location, property_type, bedrooms, bathrooms, floor_area_sqft, monthly_rent_lkr)` are assigned a deterministic `near_dup_group_id` so `StratifiedGroupKFold` (`80/20` split, 3-fold CV, `random_state=42`) never splits versions of the same listing across train/CV/test.
4. **Inference-time feature parity:** Non-inference fields (`has_description`, `description_length`, `feature_anomaly_count`, `posted_year`, `posted_month`) are excluded from training features, and `amenity_count` is computed identically from the 44 `amenity_*` flags in both `src.features` and FastAPI.
5. **Source ablation:** Marketplace `source` was tested in `catboost-with-source-ablation` and excluded from production so end-users never depend on a scraping portal attribute.

## 7. Models Tested & Final Metrics

All models were trained on `log1p(monthly_rent_lkr)` using the exact same `StratifiedGroupKFold` split (`27,578` train-pool rows, `6,895` untouched test rows, `random_state=42`) and evaluated in original LKR after `expm1`:

| Model (`MLflow run_name`) | Role | CV RMSE (log) | Test MAE (LKR) | Test RMSE (LKR) | Median AE (LKR) | RMSLE | R² | Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy-median-v1` | Sanity baseline | 1.36843 | 224,655.96 | 633,838.34 | 81,000.00 | 1.35540 | -0.06862 | 0.036 |
| `ridge-onehot-v1` | Linear baseline | 0.61301 | 255,209.16 | 8,730,398.64 | 26,623.72 | 0.59791 | -201.73698 | 6.800 |
| `extra-trees-v1` | Tree ensemble | 0.50243 | 94,392.38 | 382,878.32 | 22,431.51 | 0.46919 | 0.61007 | 145.175 |
| `lightgbm-baseline-v1` | Gradient boosting | 0.47636 | 89,856.84 | 365,368.45 | 21,746.71 | 0.44983 | 0.64492 | 4.043 |
| `catboost-baseline-v1` | Primary candidate (default) | 0.48598 | 95,052.48 | 371,065.91 | 23,540.96 | 0.46633 | 0.63376 | 1.268 |
| `catboost-with-source-ablation` | Ablation (`+source`) | 0.47623 | 93,901.23 | 371,278.95 | 22,269.95 | 0.45672 | 0.63334 | 14.891 |
| `catboost-tuned-v1` | **Selected production model** | **0.48234** | **93,900.43** | **376,247.93** | **22,924.20** | **0.45868** | **0.62346** | **3.889** |
| `voting-cat-lgbm-v1` | Weighted blend check | 0.47090 | 90,242.30 | 367,159.55 | 21,340.84 | 0.44701 | 0.64143 | 25.623 |

- **Hyperparameter Selection:** 20 random configurations from `depth ∈ {4,6,8,10}`, `learning_rate ∈ {0.02,0.05,0.08,0.10}`, `iterations ∈ [500,1500]`, `l2_leaf_reg ∈ {3,5,7,10}`, `random_strength ∈ {0,0.5,1,2}`, `bagging_temperature ∈ {0,1,3,5}` with 3-fold CV and `od_wait=75`. Best: `depth=10`, `learning_rate=0.08`, `l2_leaf_reg=10`, `random_strength=1.0`, `bagging_temperature=1.0`, `effective_iterations=834`.
- **Segment Stability:** On residential properties, Median AE is `LKR 13,853` (`House`, n=3,075), `LKR 53,249` (`Apartment`, n=1,924), `LKR 7,317` (`Annex`, n=300), and `LKR 2,060` (`Portion`, n=349). Higher total MAE/RMSE is driven by luxury `>500k LKR` listings (`MAE = LKR 427,554`) and commercial `Building` (`MAE = LKR 406,292`).
- **Temporal Drift Check:** Training on pre-2026 rows (`32,111`) and testing on `posted_year == 2026` (`2,362` `ikman.lk` rows) yielded `MAE = LKR 153,429.90` (`Median AE = LKR 48,539.40`).

## 8. Explainable AI with CatBoost TreeSHAP

Every `/predict` response includes an exact local TreeSHAP explanation unless the request sets `include_explanation=false`. The API returns the SHAP baseline, the prediction in the model's `log1p(monthly_rent_lkr)` output space, and the six strongest factors. Positive values raise the estimate and negative values lower it. The 44 amenity flags and derived amenity count are combined into one additive `Amenities (combined)` factor so the explanation remains readable.

The UI renders these factors under **Why this estimate?** with the entered value, direction and approximate percentage effect. The percentage is an interpretation of the log-space contribution; the SHAP values themselves remain the exact additive explanation. Production uses CatBoost's native TreeSHAP implementation, so no separate background explainer or training dataset is required inside the Cloud Run container.

Generate reproducible global and local SHAP figures from a 500-row seeded sample:

```powershell
python -m src.explain --sample-size 500
```

Outputs:

- `reports/figures/shap_global_importance.png`
- `reports/figures/shap_local_example.png`
- `reports/shap_summary.json`

## 9. MLflow Experiment Tracking & S3 Storage

Every experiment run logs parameters, record counts, Git commit hash, library versions, CV metrics, untouched-test metrics, prediction latency, model size, and diagnostic plots (`reports/figures/`) to MLflow (`sri-lanka-rental-price-prediction`) with artefacts persisted in Amazon S3 (`s3://.../131`). The production FastAPI service bundles the exported model (`artifacts/rental_catboost.cbm`) and schema (`artifacts/feature_schema.json`) directly in the container, so live predictions do **not** call MLflow or require AWS credentials at request time.

## 10. System Architecture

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

Training Pipeline ---> exports verified artifacts/ ---> FastAPI on Cloud Run <--- HTTPS POST /predict --- React/Vite UI on Vercel
```

## 11. Local Setup & Environment Configuration

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned Python dependencies
pip install -r requirements.txt

# 3. Configure local .env (required only for MLflow/S3 training)
Copy-Item .env.example .env
# Populate AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION, S3_BUCKET_NAME, MLFLOW_TRACKING_URI
```

## 12. Training, API, Frontend & Test Commands

```powershell
# Validate dataset & generate reports/data_validation_report.json
python -m src.data_validation

# Run all experiments, CatBoost tuning, MLflow/S3 logging & export artifacts/
python -m src.train

# Run FastAPI backend locally
uvicorn api.main:app --host 0.0.0.0 --port 8080

# Run React/Vite frontend locally (set VITE_API_BASE_URL in frontend/.env)
cd frontend; npm install; npm run dev

# Run automated test suite (19 tests)
pytest -v
```

## 13. Deployment Instructions

- **Backend (Google Cloud Run):** Built from [Dockerfile](Dockerfile) via `gcloud builds submit` to Artifact Registry and deployed with `gcloud run deploy rental-api --region asia-south1 --allow-unauthenticated --port 8080 --memory 1Gi`, with `ALLOWED_ORIGINS=https://sri-lanka-rental-price-ml.vercel.app`.
- **Frontend (Vercel):** Imported from GitHub with Root Directory `frontend`, Build Command `npm run build`, Output Directory `dist`, and environment variable `VITE_API_BASE_URL=https://rental-api-xnwsm3tr5q-el.a.run.app`.

## 14. Repository Structure

```text
sri-lanka-rental-price-ml/
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .env.example
├── .dockerignore
├── Dockerfile
├── data/
│   └── README.md
├── notebooks/
│   ├── 01_subset_data_audit.ipynb
│   ├── 02_full_data_validation.ipynb
│   └── 03_model_experiments.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_validation.py
│   ├── features.py
│   ├── tracking.py
│   ├── train.py
│   ├── evaluate.py
│   ├── explain.py
│   └── predict.py
├── api/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   ├── .env.example
│   └── src/
├── artifacts/
│   ├── rental_catboost.cbm
│   ├── feature_schema.json
│   ├── model_metadata.json
│   └── metrics.json
├── reports/
│   ├── figures/
│   ├── data_validation_report.json
│   ├── model_comparison.csv
│   ├── segment_evaluation.json
│   ├── temporal_evaluation.json
│   ├── catboost_tuning_trials.json
│   ├── training_config.json
│   ├── selected_mlflow_run.txt
│   └── final_report.pdf
├── slides/
│   └── presentation.pdf
├── scripts/
│   └── build_submission_docs.py
└── tests/
    ├── test_data_validation.py
    ├── test_features.py
    ├── test_prediction.py
    └── test_api.py
```

## 15. Limitations & Future Improvements

- **Limitations:** Online ads reflect asking rents rather than negotiated rents; Colombo and major portals dominate the sample (`21,296` Colombo rows, `7,403` `lankapropertyweb` rows with `district='unknown'`); numeric zeroes conflate genuine zeros and unreported attributes; macro inflation causes temporal drift (`2026` holdout `MAE = LKR 153,430`); rare property types have higher variance; outputs are estimates rather than formal valuations.
- **Future Improvements:** Add geolocation coordinates and distance to transport/business hubs; apply inflation indexing across listing years; train dedicated residential vs. commercial models; add quantile prediction intervals; monitor SHAP-distribution changes alongside feature drift; schedule periodic retraining with a champion/challenger quality gate.

## 16. References

- Prokhorenkova, L. et al. (2018). *CatBoost: unbiased boosting with categorical features*. NeurIPS.
- Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
- MLflow Documentation — https://mlflow.org/docs/latest/
- FastAPI Documentation — https://fastapi.tiangolo.com/
- Sri Lankan Property Listing Sources: `ikman.lk` and `lankapropertyweb.com`.
