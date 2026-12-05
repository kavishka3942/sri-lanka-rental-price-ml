# Sri Lankan Residential & Property Rental Dataset — Data Card

## 1. Dataset Identity

- **Dataset Name:** Sri Lankan Rental Price Features (`rental-features-v1`)
- **Version:** `rental-features-v1`
- **Publication Date:** `PENDING (publish to Kaggle / Hugging Face)`
- **Author:** Kavishka
- **Public URL:** `PENDING (add Kaggle / Hugging Face dataset URL once published)`
- **Licence & Intended Use:** Educational & research use (CM3720 Machine Learning assessment). Compiled from publicly visible Sri Lankan property rental advertisements.

## 2. Dataset Description

- **Sri Lankan Real-Estate Context:** Covers rental listings across all 25 Sri Lankan districts (and 1,529 normalized locations), capturing Sri Lankan property segments (`House`, `Apartment`, `Office space`, `Portion`, `Annex`, `Building`, `Room`, `Shop space`, `Warehouse`, etc.) and local lease conventions (perches for land, deposit months, advance months).
- **Data Sources:**
  - `ikman_category` (`apartment_rentals_properties.csv`, `house_rentals_properties.csv`, `commercial_property_rentals_properties.csv`, `room_&_annex_rentals_properties.csv`): 27,723 model-ready rows (31,550 cleaned rows)
  - `lankapropertyweb` (`rental_details_lankapropertyweb.csv`): 7,604 model-ready rows (8,362 cleaned rows)
  - `ikman.lk` (`ikman_rentals_2026.csv`): 2,500 model-ready rows (3,100 cleaned rows)
- **Data Collection Period:** Listings span `posted_year` values `2022` (11,494 rows), `2023` (16,228 rows), `2026` (2,500 rows), plus `0` / unreported (7,605 rows, primarily `lankapropertyweb`).
- **Complete Record Counts:**
  - Raw/cleaned combined audit (`rental_cleaned.csv`): **43,012 rows**
  - Excluded during cleaning (missing/impossible prices, impossible areas/land/rooms, non-rental listings, raw/identifier/near duplicates): **5,185 rows**
  - Feature dataset (`rental_features_v1.csv`): **37,827 rows × 70 columns**
  - Validated post-exact-feature-deduplication rows used for modelling: verified dynamically by `python -m src.data_validation` (see `reports/data_validation_report.json`).
- **Target Variable:** `monthly_rent_lkr` — advertised monthly rental price in Sri Lankan Rupees (`LKR`), ranging from `LKR 3,000` to `LKR 21,580,000` (median `LKR 120,000`, mean `LKR 279,615` across all 37,827 feature rows). `log_monthly_rent_lkr = log1p(monthly_rent_lkr)` is stored strictly as a transformed target and **never** used as an input feature.

## 3. Column Documentation

| Column(s) | Data Type | Description | Unit | Valid Range / Values | Zero / Missing Meaning | Used by Inference Model? |
| --- | --- | --- | --- | --- | --- | --- |
| `record_id`, `source_file`, `listing_id` | string | Ingestion lineage & listing identifiers | — | Unique strings | Never missing | **No** (identifier leakage) |
| `monthly_rent_lkr` | float | Monthly rental price (target) | LKR/month | 3,000 – 21,580,000 | Never missing/zero | **Target** |
| `log_monthly_rent_lkr` | float | `log1p(monthly_rent_lkr)` | log(LKR) | 8.01 – 16.89 | Never missing | **No** (target leakage) |
| `property_type` | string | Normalized property category | — | 21 categories (`House`, `Apartment`, etc.) | `"unknown"` if missing | **Yes** |
| `district` | string | Sri Lankan administrative district | — | 25 unique values | `"unknown"` for `lankapropertyweb` | **Yes** |
| `location` | string | Normalized town / suburb / road | — | 1,529 unique values | `"unknown"` if missing | **Yes** |
| `furnishing_status` | string | Furnishing level | — | `furnished`, `semi-furnished`, `unfurnished`, `unknown` | `"unknown"` if not stated | **Yes** |
| `source` | string | Marketplace source portal | — | `ikman_category`, `lankapropertyweb`, `ikman.lk` | Never missing | **Ablation tested** (excluded in production API if user-supplied) |
| `bedrooms` | float | Number of bedrooms | count | 0 – 20 | `0` = studio/commercial N/A or omitted | **Yes** |
| `bathrooms` | float | Number of bathrooms | count | 0 – 11 | `0` = commercial N/A or omitted | **Yes** |
| `floor_area_sqft` | float | Built floor area | sq ft | 0 – 150,000 | `0` = not provided (common in annexes/rooms) | **Yes** |
| `land_perches` | float | Land extent | perches | 0 – 1,000 | `0` = Not Applicable (apartments/rooms) or omitted | **Yes** |
| `floor_number` | float | Floor level of unit | floor | 0 – 32 | `0` = ground floor or unavailable (98.3% zero) | **Yes** |
| `car_parking_spaces` | float | Dedicated parking spaces | count | 0 – 25 | `0` = no parking or omitted (90.9% zero) | **Yes** |
| `deposit_months` | float | Security deposit duration | months | 0 – 60 | `0` = no deposit or omitted (96.8% zero) | **Yes** |
| `advance_months` | float | Advance rent required | months | 0 – 72 | `0` = no advance or omitted (96.9% zero) | **Yes** |
| `lease_term_months` | float | Minimum lease duration | months | 0 – 60 | `0` = flexible or omitted (95.6% zero) | **Yes** |
| `amenity_count` | float | Count of active amenity flags | count | 0 – 38 | `0` = no amenities listed | **Yes** (derived from amenities) |
| `amenity_*` (44 columns) | int (0/1) | Binary property amenity indicators | binary | `{0, 1}` | `0` = amenity not mentioned | **Yes** |
| `is_short_term` | int (0/1) | Short-term rental flag | binary | `{0, 1}` | `0` = standard long-term / not flagged | **Yes** |
| `posted_year`, `posted_month` | float | Listing posting year/month | calendar | `0` or `2022–2026` / `0–5` | `0` = unavailable | **No** (temporal evaluation only) |
| `has_description`, `description_length` | int | Description presence & character count | count | `0/1`, `>= 0` | `0` = no description | **No** (not collected in UI) |
| `feature_anomaly_count` | int | Count of cleaning-time anomaly flags | count | `>= 0` | `0` = no flags | **No** (cleaning-time target-bound dependency) |

## 4. Known Limitations

1. **Geographic Imbalance:** Colombo accounts for ~64% of all listings (24,236 of 37,827 rows, plus Colombo suburbs inside `lankapropertyweb` where `district="unknown"`), while outer districts have far fewer samples.
2. **Marketplace Selection Bias:** Listings come from online portals (`ikman.lk` and `lankapropertyweb`), under-representing informal offline rentals.
3. **Residual Near-Duplicate Listings:** Cross-portal or re-titled ads can share identical location, property type, room count, floor area, and rent; grouped splitting is enforced to avoid split leakage.
4. **Incorrect or Outdated Advertisements:** User-entered ads may contain typos, stale prices, or misclassified property types.
5. **Asking Rent vs. Negotiated Rent:** Advertised asking prices may exceed final negotiated monthly rents.
6. **Zero-vs-Missing Conflation:** In numeric fields (`land_perches`, `floor_number`, `car_parking_spaces`, `deposit_months`, `advance_months`, `lease_term_months`), `0` represents both genuine zeros and missing/not-applicable attributes.
7. **Rare Property Types & Districts:** Low-count segments (e.g., `Bungalow`, `Studio`, `Hostel`, remote districts) have higher prediction uncertainty.
8. **Historical Drift:** Listings span 2022–2026; Sri Lankan rental inflation and macroeconomic shifts can cause temporal drift.
