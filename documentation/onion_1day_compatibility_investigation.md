# Onion 1-Day Production Compatibility Investigation

**Assessment date:** 2026-12-14
**Status:** Complete (investigation only)
**Production change:** None

## 1. Executive Summary

The Onion 1-day request fails because the registry explicitly limits the XGBoost model to the exact non-APMC market label `Bara Bazar (Posta Bazar)`, while the currently available exact series is `Bara Bazar (Posta Bazar) APMC` / `Nasik`. `PredictionService._verify_xgboost_series` raises `NoHistoricalObservationsError` on that exact-label check. This occurs before feature construction and model loading. The exception is an intentional compatibility guard, not a model-loading error or a missing current APMC series.

The registered model's training manifest says APMC-labelled combinations were excluded. Its one-hot input schema contains a dummy column for the non-APMC label only. The request therefore cannot safely be made compatible by removing the guard: the APMC category was not a fitted market category, and name similarity does not establish market identity.

The historical training CSV has 126 APMC/Nasik one-day target rows through 2026-11-25, but the current cleaned and feature datasets contain only eight APMC/Nasik observations from 2026-11-14 through 2026-11-26. That mismatch means the larger historical sequence is not reproducible from the current cleaned/features inputs. The current APMC series also fails the established 12-observation/90-day descriptive screen. A separate experiment is not justified from the currently verifiable source chain.

## 2. Production Model Identity

| Item | Verified value |
| --- | --- |
| Registry key | `crop=onion`, `forecast_horizon_days=1` |
| Selection | `xgboost`, status `provisional`, version `provisional-v1.0.0` |
| Artifact | `ml_engine/saved_models/onion_1_day_xgboost.json` |
| Artifact SHA-256 | `dd44cf09707b1f4211b554b74a8e6d4a09c10763b8febb82c7fe68e09b1ec9a9` |
| Registry SHA-256 | `f811bde831c310de06764e0184f8e1f3a311312284c06dca78c92c7927cb9e61` |
| Recorded training dataset | `datasets/processed/training/onion_1_day_training.csv` |
| Recorded train period | 2008-10-16 to 2021-02-03, 2,786 rows |
| Recorded validation period | 2021-02-05 to 2023-10-05, 564 rows |
| Held-out test start | 2023-10-10 (excluded from selection) |
| Target | `target_price_1_day` |
| Market policy | APMC-labelled markets excluded; labels kept distinct |

The registry and `ml_engine/evaluation/reports/onion_1_day_report.json` list only these supported pairs: non-APMC `Bara Bazar (Posta Bazar)` / `Nasik` and `/ Other`. The report explicitly lists the APMC/Nasik and APMC/Other pairs as excluded with reason `APMC-labelled market excluded`.

Model features include current min/modal/max price, source record count, calendar fields, past-only price lags and rolling means, plus `Market` and `Variety`. The encoded schema includes `Market_Bara Bazar (Posta Bazar)`, `Variety_Nasik`, and `Variety_Other`. It has no APMC market dummy. The feature builder reindexes to the stored schema and fills absent dummy columns with zero, so bypassing the exact-series guard would encode the APMC market as no known market category; this would not establish compatibility.

The registered report records the trained identity and policy, but its `source_dataset` points to the training CSV rather than preserving the complete cleaned source version used at training. The current training CSV itself contains both labels; `train_models.prepare_experiment_data` excludes labels containing `APMC` before model fitting. The APMC rows in that shared prepared CSV are not evidence that they trained the artifact.

## 3. Current Data Identity

As-of date for age calculations: **2026-12-14**.

### Current cleaned and feature data

`datasets/processed/mandi_prices_onion_cleaned.csv` and `datasets/processed/features/mandi_prices_onion_features.csv` each contain 16 rows: only the exact APMC label, across two varieties.

| Exact market | Exact variety | Rows | First–latest observation | Age of latest | Largest interval | Duplicate dates |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `Bara Bazar (Posta Bazar) APMC` | `Nasik` | 8 | 2026-11-14 – 2026-11-26 | 18 days | 3 days | 0 |
| `Bara Bazar (Posta Bazar) APMC` | `Other` | 8 | 2026-11-14 – 2026-11-26 | 18 days | 3 days | 0 |

The latest quality report (`datasets/processed/data_quality/onion_series_quality.csv`, report date 2026-12-09) records zero invalid observations, duplicate observations, conflicting keys, and missing required fields for both current series. It flags price outliers under its IQR rule (one Nasik row and two Other rows); these are anomaly flags, not proof of invalid prices. The report says `suitable_for_training_preparation=false` for both series. No non-APMC row is present in current cleaned or feature data.

### Historical training CSV

The existing `onion_1_day_training.csv` contains a different and wider time span. The exact APMC/Nasik slice has 126 rows, dated 2025-11-03 through 2026-11-25, and the APMC/Other slice has 129 rows, dated 2025-11-18 through 2026-11-25. Both have unique dates and nonmissing one-day target values in this file. Their largest observed intervals are 24 and 44 days respectively. These prepared rows cannot be reproduced from the current 16-row cleaned/features files, which begin on 2026-11-14. They are therefore reported as a provenance inconsistency, not accepted as a validated historical source for a new experiment.

The same training CSV contains historical non-APMC series: Nasik has 1,424 rows from 2017-04-10 through 2025-11-03; Other has 2,335 rows from 2008-10-15 through 2025-10-15. The Nasik non-APMC series is 406 days old as of this assessment. Neither exact non-APMC pair exists in the current cleaned dataset, so the original model's historical training identity is still represented in its prepared file but is absent and stale in the live cleaned source.

The two market labels coexist as distinct keys in the historical prepared training CSV, which proves separate labeled records existed. It does not prove that they are the same physical market or economically interchangeable. No independent authoritative market-identity evidence was found in the reviewed registry, model report, current dataset, or acceptance report.

## 4. Inference Failure

Verified execution path:

1. `PredictionService._load_registry` reads the registry and `_registry_entry` selects the Onion / 1-day XGBoost entry.
2. `FeatureBuilder.load_crop_history` successfully reads the current cleaned Onion file.
3. `FeatureBuilder.latest_raw_observation` successfully finds APMC / Nasik and its latest valid row (2026-11-26).
4. The service sees the selected algorithm is `xgboost` and calls `_verify_xgboost_series`.
5. The request's exact `(Market, Variety)` pair is absent from the registry's eligible pairs. The service raises:

   `NoHistoricalObservationsError: The XGBoost artifact was not trained for this exact market-variety combination.`

6. Feature construction and `ModelLoader.load` are not reached. There is no XGBoost inference call and no prediction response.

This is specifically a **registered-series incompatibility**. The APMC data is not missing, required history was not yet evaluated, the model artifact was not attempted, and there was no observed numeric feature schema error. The one-hot schema provides additional evidence that merely removing the gate would still supply an untrained market encoding.

Direct service checks using the current first exact series in each cleaned dataset reproduced the result: Potato 1-day, Potato 7-day, Tomato 1-day, Tomato 7-day, and Onion 7-day succeeded; Onion 1-day failed with the exception above. An Onion 1-day request for the old non-APMC label instead fails earlier with `UnknownMarketError`, because that label is absent from the current cleaned history.

## 5. Market Identity Assessment

The APMC and non-APMC labels are not established as equivalent. The repository's training manifest explicitly kept market labels distinct and excluded APMC-labelled markets from this model. Both labels appear as separate exact keys in the prepared training CSV, while only the APMC version appears in the current cleaned source. No official market identifier, source documentation, or independently verified market crosswalk was found to connect them. The identity relationship is **unverified**; do not normalize, merge, or transfer prices between them.

## 6. Resolution Assessment

### Option A – Restrict the model to its verified training series

This matches the model manifest and exact-category schema. The original non-APMC Nasik history remains in the prepared training CSV through 2025-11-03 (1,424 rows), but it is absent from current cleaned data and 406 days stale. It cannot support a current forecast. Restoring that exact data would require source and refresh provenance verification; this investigation made no data changes.

### Option B – Investigate market identity

No authoritative identity evidence was available. Name similarity is insufficient. This option remains open only if a market identifier or credible official documentation can establish the mapping and whether prices have comparable coverage and definitions. Even then, a production model compatibility review would still be needed; a label equivalence alone does not prove the model's training distribution covers current records.

### Option C – Separate APMC research experiment

The current verifiable APMC/Nasik cleaned series has 8 observations over 12 days, below the project's descriptive minimum of 12 conflict-free observations spanning at least 90 days. It cannot supply the established chronological train/validation/test design (minimum 30 rows in each split, with horizon embargo, coverage across at least 10 target months and 2 years). The larger 126-row prepared slice contains exact one-day target values and permits a *screening-only* historical persistence calculation (MAE 73.61, RMSE 111.46, MAPE 2.45% over 126 rows), but its underlying sequence is absent from current cleaned/features inputs and starts only in 2025. Under the established date split, it has no qualifying pre-test training/validation history. Those metrics are not a qualified experiment and should not be interpreted as performance evidence.

Accordingly, APMC/Nasik does **not** currently qualify for a separate forecasting experiment. First obtain and validate the complete source observations, reconcile the dataset lineage discrepancy, and accumulate enough chronological history for the required partitions. No experiment was run in this investigation.

### Option D – Keep the unsupported series unavailable

This is the safest interim behavior and is what the current exact-series guard does: it refuses an unsupported pair instead of silently substituting another market, model, or price history. The response is currently a controlled domain error surfaced as HTTP 404 `no_historical_observations`. A clearer product-facing unsupported-series message could be considered separately, but changing API or production behavior is outside this assessment.

## 7. Recommended Resolution

Keep Onion 1-day unavailable for APMC/Nasik and preserve the exact-label guard. The registered model remains restricted to its verified non-APMC training categories, but the original non-APMC series is also unavailable and stale in current cleaned data. The smallest safe next step is a separately reviewed source-data reconciliation for the non-APMC history and APMC historical lineage. Do not change labels, registry, artifact, or inference behavior until the identity and data lineage are independently established. Any future replacement model should be evaluated on the exact intended series with the existing chronological, embargoed research methodology and approved through the normal model-selection process.

## 8. Protected Assets

SHA-256 values before and after this read-only investigation:

| Protected scope | Before | After | Result |
| --- | --- | --- | --- |
| `ml_engine/models/model_registry.json` | `f811bde831c310de06764e0184f8e1f3a311312284c06dca78c92c7927cb9e61` | `f811bde831c310de06764e0184f8e1f3a311312284c06dca78c92c7927cb9e61` | Unchanged |
| `ml_engine/saved_models/onion_1_day_xgboost.json` | `dd44cf09707b1f4211b554b74a8e6d4a09c10763b8febb82c7fe68e09b1ec9a9` | `dd44cf09707b1f4211b554b74a8e6d4a09c10763b8febb82c7fe68e09b1ec9a9` | Unchanged |
| All files under `research/` (543 files, deterministic tree digest) | `9e981202f9adfc3aa98d2019c2714f265180f1c1d72612c960e2ffaca85383db` | `9e981202f9adfc3aa98d2019c2714f265180f1c1d72612c960e2ffaca85383db` | Unchanged |
| All files under `datasets/processed/` (43 files, deterministic tree digest) | `b8ad5860e769e81900e392a209ea9dd8334592b274bc25b39231fa061cf91e3f` | `b8ad5860e769e81900e392a209ea9dd8334592b274bc25b39231fa061cf91e3f` | Unchanged |

Relevant report hashes also remained unchanged during inspection: `ml_engine/evaluation/reports/onion_1_day_report.json` SHA-256 `32575e5b04521399a303dce9bdf708af08cb56d126148cb0d3ed2a1867527b19`; `ml_engine/evaluation/experiments/model_selection_verification.json` SHA-256 `5e331058fdde803a201370fc9af2fc91b0e75b3d2f3fac54995700d765f547f6`.

## 9. Outstanding Questions

- What official market identifier, if any, is assigned to each exact label, and do those identifiers establish a physical-market relationship?
- What source snapshot and cleaned history generated the APMC rows in the training CSV? They are not reproducible from the current cleaned/features files.
- Can the non-APMC Nasik series be reacquired from the approved source with auditable provenance, and is it still an active exact label?
- Are the training CSV and production artifact built from exactly the same immutable source and feature snapshot? The registry records a prepared dataset path and training dates, but no source snapshot hash or full fit-row manifest.
