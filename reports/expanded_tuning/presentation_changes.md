# Presentation Update Guide (5-Minute Deck + Viva Backup Slides)

> **Status:** Automated Google Slides browser editing was canceled at user request (`22:15+05:30`) to finalize before the two-hour deadline. Verify the live Google Slides deck (`https://docs.google.com/presentation/d/1y47Fmnk81YpPQz3BeKdStEzaiAXAaAvYSeSmv0Swfb8/edit?usp=sharing`) and apply or review the exact slide updates below.

## Slides Affected by the Expanded Tuning Study

### Slide 4 — Models and Selected Model
- **Subtitle:** `Four ensemble models tuned via 3-fold grouped CV & Optuna (LightGBM selected on CV)`
- **Card 01 (Extra Trees):** `Randomised bagging benchmark. 50 Optuna trials | CV RMSE: 0.5010 | Test MAE: LKR 95,044` (`Non-Boosting Baseline`)
- **Card 02 (LightGBM — CV Winner):** `Fast leaf-wise GBDT. 80 Optuna trials | CV RMSE: 0.4688 | Test MAE: LKR 87,421 | 1.49 MB` (`CV & Accuracy Winner`)
- **Card 03 (CatBoost — Runner-Up):** `Native categoricals (Depthwise d=12). 50 trials | CV RMSE: 0.4714 | Test MAE: LKR 88,624 (+XGBoost 0.4755 in backup)` (`Drop-in Live Compatible`)

### Slide 5 — Model Comparison & Results
- **Visual:** Insert `reports/expanded_tuning/figures/baseline_vs_tuned.png`
- **Summary Table (Untouched 6,895-Row Test Set & 3-Fold Grouped CV):**
  - `LightGBM v2 (CV Winner)`: CV `0.4688 ± 0.0095` | Test MAE `LKR 87,421` | MedAE `LKR 20,821` | RMSLE `0.4482` | R² `0.658` | `6.28 ms` | `1.49 MB`
  - `CatBoost v2 (Runner-Up)`: CV `0.4714 ± 0.0101` | Test MAE `LKR 88,624` | MedAE `LKR 20,953` | RMSLE `0.4453` | R² `0.641` | `1.61 ms` | `10.77 MB`
  - `XGBoost v2 (4th Family)`: CV `0.4755 ± 0.0087` | Test MAE `LKR 90,950` | MedAE `LKR 21,763` | RMSLE `0.4518` | R² `0.614` | `8.79 ms` | `5.59 MB`
  - `Extra Trees v2`: CV `0.5010 ± 0.0056` | Test MAE `LKR 95,044` | MedAE `LKR 22,066` | RMSLE `0.4658` | R² `0.604` | `71.11 ms` | `209.86 MB`
- **Statistical Note:** Group-aware bootstrap (2,000 resamples): LGBM v2 − CatBoost v2 Test MAE diff = `-1,218 LKR (p = 0.207)`; OOF CV RMSLE diff = `-0.00259 (p = 0.037)`.

### Slide 6 — Selected Model & Hyperparameters (formerly "Catboost Model")
- **Title:** `Selected Model & Hyperparameters`
- **Left Panel (`CV-Selected Winner: Tuned LightGBM v2`):**
  - Best 3-fold grouped CV RMSE (`0.4688`) and untouched-test MAE (`LKR 87,421`, R² `0.658`) within evaluated search space
  - 7.2x smaller artifact (`1.49 MB` vs `10.77 MB`) and 14x faster training (`1.18 s`) than CatBoost v2
  - Fold-safe `OrdinalEncoder` + aligned `CategoricalDtype` (`0 = unseen`)
  - Exact local `LightGBM TreeSHAP` (`pred_contrib=True`, local accuracy error `0.0`)
  - Staged safely as versioned candidate `lightgbm_v2`; live CatBoost v1 preserved for rollback (`catboost_v2` also staged as zero-code drop-in at MAE `LKR 88,624`)
- **Right Panel (`Selected LightGBM v2 Hyperparameters — Trial 63/80`):**
  - `num_leaves`: `125` (`max_depth = -1`)
  - `learning_rate`: `0.0303` (`330` effective trees via CV early stopping)
  - `colsample_bytree / subsample`: `0.641 / 0.854` (`subsample_freq = 2`)
  - `min_child_samples / min_split_gain`: `20 / 0.0239`
  - `reg_alpha / reg_lambda`: `0.0203 / 0.00051`
  - `max_bin`: `511`
  - `cat_smooth / min_data_per_group`: `4.63 / 131`

### Slide 7 — Application, Deployment and Demonstration
- Note in Deployment Flow & Technologies table that `lightgbm_v2` is staged as the CV-selected candidate while live Cloud Run continues serving `CatBoost v1` safely until promotion.

### Slide 10 — Project Links
- Add MLflow Experiment 132:
  - `Exp 131 (v1): http://13.235.68.121:5000/#/experiments/131`
  - `Exp 132 (Expanded Tuning v2): http://13.235.68.121:5000/#/experiments/132` (Winner Run ID: `8af38138d6df4812987c4e29e03eab62`)

### Backup Slide 1 — Tuning Methodology & Search Spaces (After Slide 11)
- 80/20 `StratifiedGroupKFold` (`near_dup_group_id`, 27,578 train / 6,895 untouched test); 3-fold grouped CV (`seed=42`); fold-fitted encoders & early stopping; zero test access during 240 Optuna trials.
- LightGBM: 80/80 completed (`0.47636 -> 0.46882`); CatBoost: 49 completed / 1 pruned (`0.48571 -> 0.47144`; `rsm` excluded on GPU RMSE); XGBoost: 58 completed / 2 pruned (`0.50090 -> 0.47554`); Extra Trees: 44 completed / 6 pruned (`0.50243 -> 0.50100`).

### Backup Slide 2 — Statistical Evidence & Deployment Trade-offs (After Slide 11)
- Group-aware bootstrap 95% CIs (`2,000` resamples): LightGBM v2 Test MAE `LKR 87,421 [79,742, 96,373]`; CatBoost v2 Test MAE `LKR 88,624 [80,700, 97,832]`.
- LightGBM v2 won all 3 CV folds (`-0.00264`, `-0.00344`, `-0.00177`) with paired OOF RMSLE `p = 0.037`, whereas untouched-test differences (`ΔMAE = -1,218 LKR`, `p = 0.207`; `ΔRMSLE = +0.00283`, `p = 0.340`) lie within sampling variation.
- Promoting `lightgbm_v2` requires updating `src/predict.py`, `api/schemas.py` (`Literal`), and `Dockerfile`; `catboost_v2` offers a `-LKR 5,276` MAE improvement with zero code changes.
