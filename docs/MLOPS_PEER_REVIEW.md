# MLOps Peer Repository Review

This review compares two public student projects and records which patterns were adopted for the Sri Lankan rental-price project.

## 1. CSE bank-ranking project

Repository: https://github.com/chirana07/cse-bank-ranking

Strong patterns:

- DVC defines reproducible prepare, backtest, evaluate, package and ensemble stages.
- MLflow records the dataset SHA-256, parameters, metrics and model/evaluation artefacts.
- A GitHub Actions workflow runs tests on pushes and pull requests.
- A manually triggered reproduction job rebuilds the release, records the MLflow run and uploads the regenerated artefacts.
- SHAP explanations are exported with the browser model and a SHAP-guided ablation experiment is preserved in reports.

Main lesson: a small project can demonstrate MLOps convincingly when a clean checkout can reproduce and verify the same release.

## 2. House-price-prediction project

Repository: https://github.com/Hesanka/house-price-prediction

Strong patterns:

- DVC connects prepare, train and evaluate stages and versions large datasets outside Git.
- MLflow tracks experiments and uses a model-registry alias named `champion`.
- A champion/challenger quality gate blocks a model that does not improve the selected metric.
- Separate CI, CD, monitoring and retraining workflows have clear responsibilities.
- Scheduled monitoring checks input drift and live error, then triggers retraining when thresholds are exceeded.
- SHAP global, dependence and waterfall figures are produced offline, while the application provides local factors for each prediction.
- The release records the Git SHA, supports rollback and verifies the published model with a smoke test.

Main lesson: production MLOps is more than tracking experiments; it includes release gates, provenance, monitoring, rollback and controlled retraining.

## 3. What this project now adopts

- Existing MLflow tracking and Amazon S3 artefact storage remain the experiment system of record.
- The deployed CatBoost model and feature schema remain bundled in the Cloud Run image, avoiding MLflow/S3 dependencies during live requests.
- CatBoost's exact TreeSHAP implementation now provides local explanations from the same production model.
- A reproducible script produces global SHAP importance and a representative local explanation.
- The React interface shows the strongest positive and negative factors for each estimate.
- GitHub Actions now runs the Python tests and frontend production build on pushes and pull requests.

## 4. Deliberately deferred items

The project does not claim to have a real production-feedback loop because negotiated rents are not collected. A scheduled drift workflow and automatic retraining would be misleading without trustworthy new labels. The next defensible steps are:

1. Store anonymous input-distribution summaries rather than personal property records.
2. Compare recent feature distributions and SHAP distributions with the training reference.
3. Retrain only after enough verified rental outcomes are available.
4. Evaluate the challenger on the same grouped and temporal holdouts.
5. Promote it only when a documented quality gate passes.

This scoped design is easier to defend in a viva than copying a complex monitoring stack that has not actually been operated.
