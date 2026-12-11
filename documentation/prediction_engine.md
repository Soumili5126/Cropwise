# Crop price prediction engine

The local prediction service runs the provisional model selection recorded in `ml_engine/models/model_registry.json`. It supports Potato, Tomato, and Onion with 1-day and 7-day forecasts. Registry metadata is the source of truth for strategy, artifact, feature schema, and model version.

## Architecture

- `ml_engine/prediction/prediction_service.py` validates the request, looks up the crop and horizon in the registry, loads the latest cleaned observations, and executes the registered strategy.
- `feature_builder.py` keeps the requested commodity, market, and variety separate. For XGBoost, it calls the existing `engineer_features` implementation over the cleaned crop history and produces the feature columns in the exact registry order.
- `model_loader.py` resolves model artifact paths relative to the project root and loads the registered XGBoost model.
- `schemas.py` defines the request and successful response fields. Domain-specific failures are raised from `exceptions.py`.
- `predict_cli.py` provides a JSON command-line interface without requiring Django.

The registry currently selects persistence for Potato 1-day, Potato 7-day, Tomato 1-day, Tomato 7-day, and Onion 7-day. It selects the existing XGBoost artifact for Onion 1-day. These choices are provisional, not production approvals.

## Persistence forecasts

The service reads `datasets/processed/mandi_prices_<crop>_cleaned.csv`, filters the exact commodity, market, and variety, and chooses that series' latest valid observation on or before today. The forecast is that row's `Modal_Price`. It reports the observation date and price. It does not fill missing dates or borrow another series' price. APMC and non-APMC market labels remain separate.

The service also reports `data_freshness_status`, `days_since_last_observation`, and `stale_data_warning`. It reports `forecast_change_percent` relative to the last actual modal price and `historical_trend_percent` relative to the previous valid observation in the same exact series. The `explanation` field states these comparisons; when no unique previous observation is available, the historical trend is `null` and the explanation says so. These values are arithmetic comparisons, not confidence estimates or causal claims. The default maximum age is 30 days. Configure it with `CROP_PRICE_MAX_STALENESS_DAYS`, pass `max_staleness_days` to `PredictionService`, or override it for a CLI call with `--max-staleness-days`. Stale observations still produce an explicitly marked result; callers must not present `status: "stale_data"` as a current forecast.

## XGBoost forecasts

The registry specifies the Onion 1-day model artifact, the source feature columns, and the encoded input column order. The service rebuilds features using the project's `engineer_features` function. That function creates shifted historical lags and closed-left rolling means, so these values use only past observations. Same-day Min, Modal, and Max prices are used because this service forecasts after the latest market observation has arrived. The raw date, targets, and future fields are rejected as model inputs.

Missing exact 7-day or 30-day lags and rolling windows remain missing; the service does not interpolate or replace them. A prior observation is required because the registered XGBoost training rows require it. Market and Variety categories are encoded and reindexed to the exact columns used at training.

## CLI

From the project root:

```bash
./.venv/bin/python -m ml_engine.prediction.predict_cli \
  --commodity potato \
  --market "Bara Bazar (Posta Bazar)" \
  --variety Jyoti \
  --horizon 1
```

The service can also be called from Python:

```python
from ml_engine.prediction import PredictionService

result = PredictionService().predict(
    commodity="potato",
    market="Bara Bazar (Posta Bazar)",
    variety="Jyoti",
    horizon_days=1,
)
```

Output is JSON-compatible and includes commodity, market, variety, horizon, last observation date and price, predicted price, forecast change, historical trend, a factual explanation, `INR/quintal`, model type, model version, and freshness fields. Fresh results retain `status: "success"`; results older than the configured threshold use `status: "stale_data"` and include an explanatory warning.

## Error handling

The service raises custom `PredictionError` subclasses for unsupported commodities or horizons, unknown markets or varieties, missing history, missing artifacts or features, invalid prices, and insufficient XGBoost history. The CLI catches these errors, prints a JSON error object, and exits with status 2. No zero or substitute forecast is returned.

## Assumptions and limitations

- The cleaned CSVs must be refreshed through the existing data pipeline before new observations can be predicted. The service does not fetch live market data. See `ml_engine/evaluation/reports/data_freshness_audit.txt` for current coverage by exact market and variety.
- Prices are reported in INR per quintal, matching `documentation/project_requirements.md`.
- Exact market labels are significant. APMC and non-APMC labels remain separate.
- XGBoost only serves the market-variety combinations listed in its registry entry. Persistence can serve any exact series present in its crop's cleaned dataset.
- Model artifacts and selections are provisional. Potato 1-day fold 2 showed poor XGBoost behavior during a price regime shift; trees do not extrapolate well beyond their training range.
- The final test period was not used for selection or retraining as part of this prediction-engine implementation. No evaluation report or saved model was overwritten.
- This is a local Python service only. It does not include an API, authentication, deployment, or automatic data refresh.

Run the tests with:

```bash
./.venv/bin/python -m pytest -q
```
