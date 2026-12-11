# Django REST API

This API exposes the existing `ml_engine.prediction.PredictionService`. Prediction logic, the model registry, and model artifacts remain in `ml_engine/`; the Django app validates HTTP requests, calls that service, and returns its response.

## Setup

From the project root, install the project dependencies into the existing environment:

```bash
./.venv/bin/pip install -r requirements.txt
```

Copy `.env.example` to `.env` if you need local configuration. Never commit `.env` or a production secret. Django uses SQLite at `backend/db.sqlite3` by default. Apply the application and Django built-in migrations before starting the server:

```bash
./.venv/bin/python backend/manage.py migrate
```

## Environment configuration

- `DJANGO_SECRET_KEY`: secret key; set a random value outside development.
- `DJANGO_DEBUG`: defaults to `False` when unset.
- `DJANGO_ALLOWED_HOSTS`: comma-separated host names; defaults to `127.0.0.1,localhost`.
- `CORS_ALLOWED_ORIGINS`: comma-separated browser origins; defaults to `http://localhost:3000,http://127.0.0.1:3000`. All-origin CORS is disabled.
- `DB_ENGINE`: `sqlite` (default) or `postgresql`.
- `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_HOST`, `DB_PORT`: database settings. PostgreSQL configuration is ready for later use; install a PostgreSQL driver such as `psycopg[binary]` when switching databases.
- `ML_ENGINE_PROCESSED_DIR`: optional override for the cleaned CSV directory.
- `ML_ENGINE_REGISTRY_PATH`: optional override for the model registry.
- `CROP_PRICE_MAX_STALENESS_DAYS`: optional prediction freshness threshold, defaulting to 30. The API returns the prediction service's stale status and warning unchanged.

The project root `.env` is loaded by Django settings. Data and registry paths default to the existing project files.

## Run the server

```bash
./.venv/bin/python backend/manage.py runserver 127.0.0.1:8000
```

The API is then available under `http://127.0.0.1:8000/api/`. The development server is for local development only.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health/` | Basic API health |
| `GET` | `/api/commodities/` | Crops in the model registry |
| `GET` | `/api/markets/?commodity=potato` | Exact market labels present in that crop's cleaned CSV |
| `GET` | `/api/varieties/?commodity=potato&market=Bara%20Bazar%20(Posta%20Bazar)` | Varieties for the exact market label |
| `POST` | `/api/predictions/` | Run the registered prediction strategy |
| `GET` | `/api/prices/history/?commodity=potato&market=...&variety=...` | Actual cleaned price observations for an exact series |
| `GET` | `/api/monitoring/summary/` | Forecast event counts, optionally filtered by crop, exact series, horizon, model, and target date |
| `GET` | `/api/monitoring/metrics/` | Evaluated model and persistence metrics for exact groups and matching observations |

Catalog options come from the current registry and cleaned datasets. APMC labels are returned as distinct market names and are never combined with non-APMC labels.

### Prediction request

```http
POST /api/predictions/
Content-Type: application/json
```

```json
{
  "commodity": "potato",
  "market": "Bara Bazar (Posta Bazar)",
  "variety": "Jyoti",
  "horizon_days": 1
}
```

`horizon_days` must be `1` or `7`. A successful prediction is wrapped in `success` and `data`:

```json
{
  "success": true,
  "data": {
    "commodity": "potato",
    "market": "Bara Bazar (Posta Bazar)",
    "variety": "Jyoti",
    "horizon_days": 1,
    "last_observed_date": "2025-11-03",
    "last_observed_price": 1540.0,
    "predicted_price": 1540.0,
    "price_unit": "INR/quintal",
    "model_type": "persistence",
    "model_version": "provisional-v1.0.0",
    "data_freshness_status": "stale",
    "days_since_last_observation": 388,
    "stale_data_warning": "Latest observation is 388 days old, exceeding the configured maximum of 30 days. Treat this forecast as stale.",
    "status": "stale_data"
  }
}
```

Freshness values depend on the current data and configured threshold. A stale prediction is still returned with its warning; clients should check `data_freshness_status` and `status` before showing it as current.

Errors use a consistent shape and an appropriate HTTP status:

```json
{
  "success": false,
  "error": {
    "code": "unknown_market",
    "message": "Unknown market 'Example' for potato; available markets: [...].",
    "details": null
  }
}
```

Invalid request fields and JSON return HTTP 400; unsupported crop/horizon returns 400; unknown market, variety, or history returns 404; missing model artifacts return 503. Stale data is a successful prediction response, not a server error.

## Database and migrations

SQLite is the initial local database. Successful prediction request events and their exact-date evaluation results are stored in the `ForecastRecord` table. Django's standard auth/admin/session tables are initialized by the same `migrate` command. To use PostgreSQL later, set `DB_ENGINE=postgresql` and the `DB_*` values, install a PostgreSQL DB-API driver, then run `migrate` against that database.

## Postman quick checks

1. Start the server and create a Postman request to `GET http://127.0.0.1:8000/api/health/`.
2. Check `GET http://127.0.0.1:8000/api/commodities/` and then `GET http://127.0.0.1:8000/api/markets/?commodity=potato`.
3. Request varieties with the exact market string, URL-encoding spaces and parentheses.
4. Send the JSON prediction request above to `POST http://127.0.0.1:8000/api/predictions/` with `Content-Type: application/json`.
5. Inspect `status`, `data_freshness_status`, and `stale_data_warning`; stale values are intentionally preserved.

Historical observations and their date filters are documented in [price_history_api.md](price_history_api.md). Forecast event reconciliation and monitoring metrics are documented in [model_monitoring.md](model_monitoring.md).

## Tests

Run the full existing and API pytest suite, then run Django's own discovery:

```bash
./.venv/bin/python -m pytest -q
./.venv/bin/python backend/manage.py test predictions
```

The API test module includes a real local integration test against the project's cleaned potato data when those files are present; otherwise that one test is skipped. Monitoring behavior and its lifecycle are covered by `predictions.test_monitoring`.
