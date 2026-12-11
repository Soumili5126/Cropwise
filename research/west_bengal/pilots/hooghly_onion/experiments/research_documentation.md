# Hooghly–Onion controlled baseline experiments

Analysis date: 2026-12-11. This is an isolated research experiment; no production integration was made.

## Selection

The review starts with each Phase 4.8 horizon-eligible series. A series is selected independently for a horizon only when its latest observation is at most 30 days old, its largest historical reporting gap is at most 60 days, and its post-embargo test set has at least 30 exact target pairs. Phase 4.8 already requires at least 30 rows in train, validation, and test, 10 target months, and 2 target years. No test score is used for selection.

Reviewed 10 one-day and 10 seven-day candidates. Selected 3 for one day and 3 for seven days.

See `series_selection.csv` for all candidate dates, conflict-free counts, recency, gaps, exact pair counts, split availability, and each inclusion/exclusion reason.

## Experiment design

Only exact market/variety series and conflict-free observations are used. Targets require an observation exactly one or seven calendar days after the origin. The shared chronological 70/15/15 split is applied to exact target pairs and horizon-crossing train/validation pairs are purged. Metrics use the test partition only.

Persistence predicts the observed modal price at the origin. The simple historical baseline predicts a median calculated only from training-pair origin prices, frozen through validation and test. Both methods use the same test origin and target dates. No missing target prices are filled.

## Test metrics

`per_series_metrics.csv` reports each series/horizon/method; `aggregate_metrics.csv` reports pooled test forecasts and `macro_average_metrics.csv` reports an unweighted average across series. MAPE excludes zero actuals and can be unstable near zero. MAE/RMSE are in INR per quintal.

### 1-day horizon

- persistence: n=122, MAE=97.13, RMSE=158.44, MAPE=2.38%.
- training_median: n=122, MAE=2614.14, RMSE=2636.24, MAPE=62.04%.

### 7-day horizon

- persistence: n=118, MAE=256.57, RMSE=380.92, MAPE=6.57%.
- training_median: n=118, MAE=2599.79, RMSE=2624.17, MAPE=61.89%.

## Error analysis and limits

`error_analysis.csv` groups test errors by the observed interval before the forecast origin and by whether the origin-to-target price move exceeds a threshold computed from training changes. `forecast_level_results.csv` contains every error; `largest_forecast_errors.csv` ranks the largest absolute errors within each series/horizon/method. These breakdowns are descriptive, not causal.

Pooled scores can hide weak series; compare the individual rows and macro averages. The evaluation covers only the selected exact series and its sparse observed target dates, not every calendar day. XGBoost was not run because the requested first comparison is between simple baselines. Weather and arrivals were not used.

Rebuild with `./.venv/bin/python -m ml_engine.agriculture.hooghly_onion_baseline_experiments`.
