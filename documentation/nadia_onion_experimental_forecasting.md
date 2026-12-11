# Nadia–Onion experimental forecasting

This experiment is isolated under `research/west_bengal/pilots/nadia_onion/experiments/`. It uses only exact market/variety series marked eligible in the Phase 4.2 horizon reports. It does not integrate forecasts into the production engine.

Reproduce with:

```bash
.venv/bin/python -m ml_engine.agriculture.nadia_onion_experiments
```

## Evaluation design

- Exact district, crop, market, variety, issue date, and target date are retained. Market aliases and varieties are not combined.
- All rows belonging to a repeated date/market/variety source key are excluded. Prices are neither averaged nor selected. Only exact calendar target matches are used; missing days are not interpolated or forward-filled.
- The existing 70/15/15 per-series chronological split helper is reused. The final test partition is split into three ordered windows. Each window is scored once; its model is fit on all eligible history whose target date is strictly before that window's first issue date. Earlier test-window labels enter later training only after their target dates pass. This maintains the horizon embargo and same-date isolation.
- Persistence predicts the current observed modal price at issue time, which is the latest available observation even when it predates the issue date by multiple days. XGBoost uses fixed documented settings and lagged/rolling market history, recent observation intervals, and known calendar features. Rolling price features include only observations available through the issue date. The target month is known from the forecast date. No weather features are used.
- Training requires 50 exact pairs; each of three test windows requires at least 5 rows. Series that fail these checks are recorded as insufficient instead of being forced into training. MAE, RMSE, MAPE, mean signed error and over/under counts are emitted per series, model, and window. MAPE excludes zero actuals and records their count.
- The three windows partition one final holdout. They are not independent seasonal replications. Fixed model settings were not tuned on these windows; the results are a controlled baseline comparison, not production evidence.

## Current result

All 9 qualified one-day series and all 9 qualified seven-day series were evaluated. XGBoost beat persistence on aggregate RMSE for 3 of the 18 exact series/horizon runs, but it beat persistence on aggregate MAE for 0 and MAPE for 0. Across all held-out forecasts, persistence had lower MAE, RMSE, and MAPE at both horizons. No series/model configuration is consistently promising under the three-metric comparison. Persistence remains the preferred experimental baseline; no model is promoted.

The per-series details and traceable out-of-sample predictions are in `per_series_model_metrics.csv`, `walk_forward_window_metrics.csv`, `walk_forward_predictions.csv`, and `error_analysis.csv`. Summary and aggregate outputs are stored alongside them. Error flags identify large movements, repeated target prices, and reporting gaps descriptively; they do not claim causes.

## Reproducibility artifacts

`dataset_manifest.json` records input hashes, qualification hashes, software versions, eligibility counts, conflict policy, split policy, model parameters, and prepared dataset hashes. `configuration.json` records fixed features and thresholds. `prepared_exact_pairs_1_day.csv` and `prepared_exact_pairs_7_day.csv` contain the exact conflict-free target pairs used as experiment inputs. Actual prices and predictions are preserved in the walk-forward prediction file.

Weather mapping remains unresolved, so no weather predictors are included. No Kolkata datasets, production model artifacts, registry selections, APIs, or frontend behavior were modified.
