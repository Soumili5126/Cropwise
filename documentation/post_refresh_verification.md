# Post-refresh end-to-end verification

**Verification date:** 2026-11-26  
**Freshness threshold:** 30 days (configured default)  
**Scope:** Existing refreshed cleaned/feature datasets, Django API, prediction service, and React dashboard integration. No datasets, models, registry entries, or application code were changed for this audit.

## Refreshed dataset audit

| Crop | Cleaned rows | Latest observation | Rows on 2026-11-25 | Duplicate observation keys | Feature rows on 2026-11-25 |
|---|---:|---|---:|---:|---:|
| Potato | 5,057 | 2026-11-25 | 1 | 0 | 1 |
| Tomato | 5,011 | 2026-11-25 | 1 | 0 | 1 |
| Onion | 5,459 | 2026-11-25 | 2 | 0 | 2 |

The refreshed feature CSV for each crop has the same latest date and the expected number of 2026-11-25 rows. Duplicate checks used `Arrival_Date`, `Commodity`, `Market`, and `Variety`.

### Six added observation keys

The additions below were identified by comparing the refreshed cleaned files with the pre-refresh raw CSV snapshots, using the project's existing preprocessing rules. The list agrees with `datasets/processed/refresh_history.jsonl` (Potato 1, Tomato 3, Onion 2).

| Crop | Date | Exact market | Variety | Modal price (INR/quintal) |
|---|---|---|---|---:|
| Potato | 2026-11-25 | Bara Bazar (Posta Bazar) APMC | Jyoti | 1,360 |
| Tomato | 2026-11-13 | Sealdah Koley Market APMC | Other | 2,800 |
| Tomato | 2026-11-21 | Sealdah Koley Market APMC | Other | 3,200 |
| Tomato | 2026-11-25 | Sealdah Koley Market APMC | Other | 3,200 |
| Onion | 2026-11-25 | Bara Bazar (Posta Bazar) APMC | Nasik | 5,000 |
| Onion | 2026-11-25 | Bara Bazar (Posta Bazar) APMC | Other | 4,950 |

Other latest observations on 2026-11-25 are Potato / Bara Bazar (Posta Bazar) APMC / Jyoti at 1,360; Tomato / Sealdah Koley Market APMC / Other at 3,200; and Onion / Bara Bazar (Posta Bazar) APMC / Nasik at 5,000 and Other at 4,950.

APMC and non-APMC labels are both present in the cleaned files as distinct exact strings. For example, `Bara Bazar (Posta Bazar)` and `Bara Bazar (Posta Bazar) APMC` remain separate. The refresh did not combine them.

## Django API verification

Used Django's API test client against `GET /api/prices/history/` with each new observation's exact crop, market, variety, and single-day date range. All six requests returned HTTP 200, exactly one record, and the same date and modal price as the cleaned CSV. Market and variety catalog lookups also returned the exact market and variety values used by the refreshed observations.

The Vite development server was also started against Django. The dashboard root returned HTTP 200, and its `/api/prices/history/` proxy returned HTTP 200 with the actual Potato / Bara Bazar (Posta Bazar) APMC / Jyoti observation for 2026-11-25 (modal 1,360; min 1,340; max 1,380).

## Prediction service verification

The service loads `datasets/processed/mandi_prices_<crop>_cleaned.csv` through `FeatureBuilder`; it does not use the training CSVs or an earlier snapshot. Predictions were run through the Django prediction endpoint, which calls this service. With the current date 2026-11-26, the fresh examples report one day since observation:

| Crop / horizon | Exact market / variety | Last observed date / price | Prediction | Freshness | Model |
|---|---|---|---:|---|---|
| Potato / 1 day | Bara Bazar (Posta Bazar) APMC / Jyoti | 2026-11-25 / 1,360 | 1,360 | Fresh, age 1 day | Persistence |
| Potato / 7 days | Bara Bazar (Posta Bazar) APMC / Jyoti | 2026-11-25 / 1,360 | 1,360 | Fresh, age 1 day | Persistence |
| Tomato / 1 day | Sealdah Koley Market APMC / Other | 2026-11-25 / 3,200 | 3,200 | Fresh, age 1 day | Persistence |
| Tomato / 7 days | Sealdah Koley Market APMC / Other | 2026-11-25 / 3,200 | 3,200 | Fresh, age 1 day | Persistence |
| Onion / 7 days | Bara Bazar (Posta Bazar) APMC / Nasik | 2026-11-25 / 5,000 | 5,000 | Fresh, age 1 day | Persistence |

**Coverage limitation:** Onion / 1 day uses the registered XGBoost artifact. A request for the newly refreshed APMC market returns HTTP 404 (`no_historical_observations`) because that exact market-variety combination is not eligible for the selected artifact. The registry and models were intentionally left unchanged. Onion / 7 days works for the same exact series with persistence.

The API freshness check also correctly marks older series stale. Examples checked through the prediction endpoint were Potato / Bara Bazar (Posta Bazar) / Jyoti (2025-11-03, 388 days), Tomato / Sealdah Koley Market / Other (2025-11-05, 386 days), and Onion / Bara Bazar (Posta Bazar) / Nasik (2025-11-04, 387 days).

## Remaining stale market-variety series

Computed by taking the latest date for each exact market-variety series and comparing with the 30-day threshold on 2026-11-26:

| Crop | Exact market | Variety | Latest date | Age |
|---|---|---|---|---:|
| Potato | Bara Bazar (Posta Bazar) | Other | 2025-10-10 | 412 days |
| Potato | Bara Bazar (Posta Bazar) | Jyoti | 2025-11-03 | 388 days |
| Potato | Bara Bazar (Posta Bazar) APMC | Other | 2026-10-14 | 43 days |
| Tomato | Sealdah Koley Market | Other | 2025-11-05 | 386 days |
| Onion | Bara Bazar (Posta Bazar) | Other | 2025-10-20 | 402 days |
| Onion | Bara Bazar (Posta Bazar) | Nasik | 2025-11-04 | 387 days |

Fresh exact series are Potato APMC / Jyoti, Tomato APMC / Other, and Onion APMC / Nasik and Other. The historical charts can still display older observations for stale series, while the prediction endpoint labels their forecasts stale.

## Dashboard verification

The React dashboard obtains commodity, market, and variety selections from Django and sends the exact selected labels to the history and prediction endpoints. Existing component tests cover historical chart rendering, loading, empty and error states, and date-range filtering. A live Vite-to-Django proxy request returned the refreshed observation as actual chart data. The prediction result panel reads the backend's `last_observed_date`, `days_since_last_observation`, and `data_freshness_status`; stale data is labeled separately. The production build succeeded. No automated browser-click test is currently configured, so interactive visual selection was verified through the API catalog responses, proxy request, component tests, and build rather than a browser automation run.

## Verification commands and results

- `./.venv/bin/python -m pytest -q` — **139 passed**, 259 warnings (existing Pandas/NumPy deprecation and expected data-pipeline warnings).
- `./.venv/bin/python backend/manage.py test predictions` — **16 passed**, Django system checks clean.
- `cd frontend && npm test` — **7 passed**.
- `cd frontend && npm run build` — passed; Vite emitted its existing advisory for a JavaScript chunk over 500 kB.
- Live Django history and prediction endpoint checks — all six history keys verified; fresh and stale prediction statuses checked as above.
- Live dashboard proxy check — Vite page and proxied history request both returned HTTP 200.

No training, registry, or model artifact changes were made.
