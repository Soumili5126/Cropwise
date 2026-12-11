# Cropwise 2.0 audit and implementation plan

## Existing functionality

- **Collection and refresh:** `ml_engine/data_collection/` has a paginated, retrying data.gov.in client and an incremental refresh pipeline. The pipeline preserves raw snapshots, merges by exact date/market/crop/variety keys, checks generated outputs, and stages processed data before publication.
- **Cleaning and features:** `ml_engine/preprocessing/` filters the source data and aggregates same-key records. `ml_engine/features/` builds per-series date, lag, and closed-left rolling-mean features. Existing features do not use later observations.
- **Training and evaluation:** `ml_engine/dataset_preparation/`, `ml_engine/models/`, and `ml_engine/evaluation/` prepare chronological splits, register persistence or XGBoost strategies, and contain baseline comparisons, walk-forward experiments, and crop/horizon error reports. Model choices are marked provisional; artifacts and registry are preserved.
- **Prediction and monitoring:** the registry-driven prediction service enforces exact market/variety selection and reports the last observation, model/version, and freshness. Django exposes catalog, forecast, history, and internal monitoring endpoints. Forecasts are reconciled against exact target observations and persistence baselines.
- **Frontend:** React uses backend catalog, forecast, history, and monitoring APIs. The primary app includes overview, forecasting, market prices, and about views, with loading/error states and actual history charts.
- **Data and docs:** raw/processed datasets, model artifacts, evaluation reports, API docs, refresh docs, and tests are already present. There is no `.env.example` credential value; the data API key is intentionally blank.

## Phase 1: forecast explanation (completed)

The forecast response already exposes its observed price and freshness, but did not quantify the forecast against that observation or report the recent movement in the selected series. This phase adds the forecast percentage change, the change from the previous valid exact-series observation, and a short explanation made only from those values. It does not add confidence claims, train models, or alter the registry.

## Phase 2: data quality and pipeline safety (completed)

The refresh pipeline already staged cleaned, feature, and training CSVs with rollback. This phase extracted that publisher for reuse in standalone preprocessing and feature generation. Cleaning now filters invalid numeric ranges, protects existing outputs on empty/failed processing, and publishes a per-series quality CSV atomically with cleaned data. The quality report distinguishes invalid rows from source-ineligible rows and flags anomalies without deleting unusual valid prices. Existing training preparation checks already cover exact target alignment, feature leakage, chronological ordering, horizon embargoes, and duplicate keys.

Monitoring tests now freeze the date used by the evaluation-status rule. Past-target forecasts remain non-evaluable in production.

## Phased implementation plan

| Phase | Work | Expected benefit | Main risk / control |
|---|---|---|---|
| 1. Forecast explanation (completed) | Add forecast and historical percent changes plus a factual explanation to the ML response; document null trend behavior. | Users can interpret the estimate relative to actual data. | A sparse series may lack a prior point; return `null` and say the trend is unavailable. |
| 2. Data-quality guardrails (completed) | Validate positive ordered prices; report exact-series duplicates, conflicts, freshness, missing fields, and anomalies; atomically publish standalone outputs; stabilize monitoring tests. | Catch source anomalies and retain valid prior processed data on failures. | Outlier thresholds are investigation flags, not automatic rejection rules. |
| 3. Evaluation review | Re-run supported chronological/walk-forward comparisons, inspect crop/market/horizon bias and sudden movements, and update internal reports. | Better evidence for production model decisions. | Sparse market histories limit statistical confidence; do not change production selection without reliable gains. |
| 4. Weather module design | Add a separate weather interface and location/date mapping design with observations and forecasts stored separately; keep it out of model inputs. | Enables controlled future weather experiments. | No verified weather source or mapping is currently configured; do not create synthetic weather data. |
| 5. UX/API consistency | Review mobile flows, response documentation, request errors, and ordinary-user/internal monitoring separation against the existing implementation. | More consistent user experience and maintainability. | Preserve existing API response envelopes and working routes. |

## Files changed in this phase

- `ml_engine/prediction/schemas.py`: adds explainability response fields.
- `ml_engine/prediction/prediction_service.py`: derives changes from the exact selected series and forecast.
- `tests/test_prediction_service.py`: checks response values for registered strategies.
- `documentation/prediction_engine.md`: documents field meanings and limits.

## Verify locally

```bash
python -m pytest -q tests/test_prediction_service.py
python -m pytest -q
```

The repository also has frontend tests under `frontend/`; run them with `npm test -- --run` from that directory. The current change is backend-only.

## Known limits

The historical comparison uses the immediately previous valid observation, which may be more or less than one calendar day earlier. It does not imply a daily trend or cause. Forecast change is a direct comparison with the latest observation. Data.gov refresh requires a configured API key. Weather, calibrated intervals, and model retraining are not part of this phase.
