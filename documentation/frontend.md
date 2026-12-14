# Crop Price Prediction dashboard

The React dashboard in `frontend/` consumes the existing Django REST API. It does not calculate predictions or build a local market catalog. Commodity choices come from the API registry; market and variety choices come from the cleaned crop datasets through the API.

## Requirements and installation

Use Node.js 20.19+ or 22.12+ for the current Vite toolchain. Install the frontend packages from the `frontend/` directory:

```bash
cd frontend
npm install
```

The application uses React, Vite, Axios, and Recharts. The chart is populated only from the historical price API's actual cleaned observations. It does not draw synthetic history or forecast points.

## Environment

Copy the frontend example configuration:

```bash
cp .env.example .env
```

`VITE_API_BASE_URL` defaults to `/api`, which sends browser requests through the Vite development proxy to Django. `VITE_DJANGO_PROXY_TARGET` defaults to `http://127.0.0.1:8000`. Set these in `frontend/.env` to point to a different backend during development.

For a direct absolute API URL, set `VITE_API_BASE_URL=http://127.0.0.1:8000/api` and add the frontend origin to Django's `CORS_ALLOWED_ORIGINS` in the project root `.env`. Do not enable allow-all origins.

## Run both servers

From the project root, use two terminals.

Terminal 1, Django:

```bash
./.venv/bin/python backend/manage.py runserver 127.0.0.1:8000
```

Terminal 2, React:

```bash
cd frontend
npm run dev -- --host 127.0.0.1
```

Open the Vite URL printed in Terminal 2, normally `http://127.0.0.1:5173`. The dashboard checks `GET /api/health/` and uses the same configured API base for all calls.

## API calls used

- `GET /api/health/` displays connection state.
- `GET /api/commodities/` fills the crop selection.
- `GET /api/markets/?commodity=...` fills market options when the crop changes.
- `GET /api/varieties/?commodity=...&market=...` fills varieties when the exact market changes.
- `GET /api/prices/history/?commodity=...&market=...&variety=...&start_date=...&end_date=...` loads exact-series records for the history chart.
- `POST /api/predictions/` submits commodity, exact market label, variety, and horizon.
- `GET /api/research/observations/` provides the approved district catalog, dependent exact filters, paginated research observations, and selected-series chart data on the Research Progress page.

The client unwraps the API's `{ "success": true, "data": ... }` shape. Unsupported exact-series forecast responses use a clear, generic explanation and do not expose model internals; server failures use a safe retry message. APMC and non-APMC names remain separate options. Stale predictions show an explicit warning, age, and stale status; the UI does not label them fresh.

The price-history panel supports 7-day, 30-day, 90-day, 1-year, and custom inclusive date ranges. The chart shows modal, minimum, and maximum historical prices in INR per quintal with date and price axes. Empty ranges and API errors are shown without filling missing dates. The model forecast remains a separate card and never appears as an observed chart point. A forecast result shows the last actual observation, an expected calendar target date computed from the requested horizon, the estimated change relative to the observed modal price, and freshness. See [price_history_api.md](price_history_api.md) for the endpoint contract.

The About Cropwise page describes actual application scope, intended users, source, methodology, technology, and limitations. Research Progress and Research Readiness are separate from the production forecast interface and load curated backend summaries. The read-only District Observation Explorer uses approved local research artifacts; see [district_observation_explorer.md](district_observation_explorer.md) for its filters and record semantics. See [portfolio_project_overview.md](portfolio_project_overview.md) for full project context.

## Build

```bash
cd frontend
npm run build
npm test
```
