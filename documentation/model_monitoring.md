# Prediction tracking and model monitoring

The Django API records each successful prediction request as an independent forecast event. Repeating an identical request creates another event, so the stored record represents what the application actually returned at that time. Failed requests and requests that cannot produce a valid positive price are not recorded.

## Forecast records

`ForecastRecord` stores the crop, exact market and variety labels, horizon, request time, last observed date and price, prediction, model type and version, freshness status, and the persistence baseline. The exact target date is the last observed date plus the requested calendar horizon. A target already in the past when requested is marked `not_evaluable`; it is never retroactively scored from data that may have been available before the forecast.

Apply the database migration before running Django:

```bash
./.venv/bin/python backend/manage.py migrate
```

## Actual reconciliation

The daily refresh pipeline identifies observation keys that were absent from the prior cleaned file and publishes cleaned CSV updates atomically. After publication, the Django refresh command sends only those newly added `(commodity, market, variety, date)` keys to monitoring. A forecast can be evaluated only when:

- its exact target key matches a newly published observation;
- the observation date is exactly the forecast target date;
- the observation became available after the forecast request;
- the actual series is unique and has a valid modal price; and
- the forecast is still pending.

No nearby date, alternate market, or alternate variety is used as a substitute. Each event transitions from pending to evaluated once. Non-negative actuals are accepted; a zero actual has no defined percentage error, so it is omitted from MAPE while remaining in MAE and RMSE. Historical rows that existed before a forecast are not re-scanned as new actuals.

The refresh command performs reconciliation after a successful non-dry-run data publish. Reconciliation is best effort: a monitoring storage or read failure is logged without rolling back published market data. The API prediction response also remains available if forecast-event storage fails.

## Monitoring endpoints

Both endpoints use the standard `{success, data}` response envelope and accept optional filters:

| Query parameter | Meaning |
| --- | --- |
| `commodity` | Crop, such as `potato` |
| `market` | Exact market label |
| `variety` | Exact variety label |
| `horizon_days` | `1` or `7` |
| `model_type` | Model identifier |
| `start_date` | Inclusive target date (`YYYY-MM-DD`) |
| `end_date` | Inclusive target date (`YYYY-MM-DD`) |

- `GET /api/monitoring/summary/` returns total, evaluated, pending, and not-evaluable event counts.
- `GET /api/monitoring/metrics/` returns grouped evaluated metrics for each exact crop/market/variety/horizon/model/version group.

MAE and RMSE are computed from the same evaluated events in each group. MAPE excludes zero actuals. Each group also includes persistence-baseline metrics calculated on the same forecast events and actual observations, which supports a like-for-like comparison.

## Dashboard

The dashboard's **Model performance** section reads both monitoring endpoints. It supports crop, horizon, and target-date filters and shows event counts, model metrics, and persistence metrics. Pending forecasts are clearly separated from evaluated scores. A group without evaluated forecasts is not shown as a zero-error model.

## Limitations and assumptions

- Monitoring begins with requests made after the database migration and application deployment. It does not backfill historical predictions.
- Reconciliation relies on the refresh pipeline's newly-added-key report. Manually editing cleaned CSVs does not qualify as a published refresh and will not evaluate forecasts.
- If an added key is published before a forecast request, it cannot score that forecast. If reconciliation cannot read or store data during refresh, the logged failure is not automatically retried by scanning all history; a later refresh must make an eligible new-key event available.
- Market and variety labels are matched exactly. APMC and non-APMC names remain separate.
- Each observed request is a separate event. This is request-level monitoring, so repeated user requests are counted repeatedly.
- Metrics are operational monitoring results, not a replacement for the held-out offline evaluation. They do not change model eligibility, the model registry, model artifacts, or training behavior.
- The persistence baseline is the last observed modal price stored with the prediction. It is compared against the model using exactly the same reconciled actual.

## Verification commands

```bash
./.venv/bin/python backend/manage.py makemigrations --check --dry-run
./.venv/bin/python backend/manage.py test predictions
./.venv/bin/python -m pytest -q
cd frontend && npm test && npm run build
```
