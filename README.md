# Cropwise – Crop Price Prediction and Market Intelligence

Cropwise is a research-led agricultural market price application for exploring actual mandi observations and short-horizon estimates for Potato, Tomato, and Onion in Kolkata district, West Bengal. The repository includes a paginated data collection and validation pipeline, exact-series history, chronological model evaluation, a registry-driven prediction service, Django REST APIs, and a React dashboard. Production-facing estimates are based on actual local observations and the registered strategy; unsupported exact market/variety combinations stay unavailable.

District research pilots and the Nadia–Hooghly benchmark use isolated research datasets. They do not feed production predictions or automatically promote models. Model registry selections remain provisional.

## Phase 1 data collection

### Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

### Configure

Copy `.env.example` to `.env` and set `DATA_GOV_IN_API_KEY` to a key obtained from data.gov.in. `.env` is ignored by Git. The endpoint and resource ID can also be overridden in `.env`. Collection exits with a clear error if the key is missing; tests use mocked HTTP and do not need credentials.

```bash
cp .env.example .env
# Edit .env and set DATA_GOV_IN_API_KEY
```

### Collect

```bash
python -m ml_engine.data_collection.fetch_mandi_data --state "West Bengal" --commodity Potato
python -m ml_engine.data_collection.fetch_mandi_data --commodity Tomato --district Hooghly --page-size 100 --max-pages 100
python -m ml_engine.data_collection.fetch_mandi_data --commodity Onion --arrival-date 2025-01-02
```

The automated incremental refresh command fetches a configurable recent date window, preserves history, and regenerates cleaned and feature datasets without retraining models:

```bash
./.venv/bin/python backend/manage.py refresh_mandi_data --days 14
./.venv/bin/python backend/manage.py refresh_mandi_data --commodities potato tomato onion --days 14 --dry-run
```

See [documentation/data_refresh.md](documentation/data_refresh.md) for safe update behavior, logs, recovery, and cron scheduling.

The collector stores each collection's original JSON page payloads and a deduplicated CSV in `datasets/raw/`, with UTC timestamped filenames. The raw directory is git-ignored. Exact duplicate JSON records are removed from CSV only; raw page payloads remain as returned. An empty result creates a JSON export and an empty CSV.

The client uses the verified `www.data.gov.in/backend/dataapi/v1/resource/{resource_id}` endpoint and sends JSON accept, Referer, and User-Agent headers. State, district, and commodity filter names are configurable in `.env`. `--arrival-date` sends one exact `filters[Arrival_Date]` filter. Date-range filtering is not implemented because support for a start/end range has not been verified; the CLI rejects `--start-date` and `--end-date`.

### Tests and syntax validation

```bash
python -m pytest -v
python -m compileall -q ml_engine/data_collection
```

All API calls in the test suite are mocked. No live API compatibility is claimed until a request is separately verified with a configured key.

## Current application

The repository includes the data refresh and preprocessing pipeline, leakage-safe feature generation, chronological model evaluation, a registry-driven prediction service, Django REST APIs, and a React dashboard. Model registry selections remain provisional and are not replaced automatically. The dashboard uses backend catalog, forecast, and actual price-history data; it does not ship mock prices.

See [documentation/cropwise_2_upgrade.md](documentation/cropwise_2_upgrade.md) for the architecture audit, current priorities, and implementation phases. See [documentation/prediction_engine.md](documentation/prediction_engine.md), [documentation/django_api.md](documentation/django_api.md), and [documentation/frontend.md](documentation/frontend.md) for local API and UI usage.

See [documentation/portfolio_project_overview.md](documentation/portfolio_project_overview.md) for the end-to-end architecture, methodology, scope, and limitations. The final portfolio assessment and genuine local-app screenshots are in [documentation/phase_4_16_portfolio_readiness_report.md](documentation/phase_4_16_portfolio_readiness_report.md) and [documentation/screenshots/](documentation/screenshots/).

Read [documentation/model_evaluation_methodology.md](documentation/model_evaluation_methodology.md) for the offline evaluation design and [documentation/research_readiness.md](documentation/research_readiness.md) for the separate evidence dimensions and status meanings shown in Research Readiness.

Research Progress also includes a read-only District Observation Explorer over approved Nadia, Hooghly, and Purba Bardhaman Onion artifacts. Its API, filters, record definitions, and statistics are documented in [documentation/district_observation_explorer.md](documentation/district_observation_explorer.md).

The separate daily weather collector, source notes, data-quality rules, and experimental past-only feature utilities are described in [documentation/weather_intelligence.md](documentation/weather_intelligence.md).

The West Bengal district/crop production research, exact-label mandi coverage inventory, weather-location boundaries, and readiness audit are described in [documentation/west_bengal_agricultural_intelligence.md](documentation/west_bengal_agricultural_intelligence.md).

The Nadia–Onion historical acquisition pilot, raw page snapshots, exact market/variety series audit, production provenance, and readiness findings are described in [documentation/district_market_pilot.md](documentation/district_market_pilot.md). Its data stays under `research/west_bengal/pilots/` and is not used by production predictions.

### Run locally

Start the backend:

```bash
./.venv/bin/python backend/manage.py migrate
./.venv/bin/python backend/manage.py runserver
```

In another terminal, start the frontend:

```bash
cd frontend
npm install
npm run dev
```

Run the Python and React tests with `./.venv/bin/python -m pytest -q` from the project root and `npm test -- --run` from `frontend/`.
