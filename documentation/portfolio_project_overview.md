# Cropwise – Agricultural Market Price Intelligence

## 1. Project Title

**Cropwise: AI-Powered Crop Price Prediction and Market Intelligence**

## 2. Project Overview

Cropwise is a local, research-led application for exploring wholesale mandi observations and short-horizon price estimates. The current production interface focuses on Potato, Tomato, and Onion market series in Kolkata district, West Bengal. Separate research tools assess district-level data without feeding research observations into production forecasts.

The application presents source observations, exact market/variety history, registry-selected estimates, data freshness and research evidence in one interface. Data and model artifacts are local project assets; forecasts are not fetched from an external prediction provider.

## 3. Business Problem

Agricultural market prices vary across crops, markets, varieties, and time. A single district or state average can obscure that variation. Cropwise makes available local observations easier to inspect and offers simple short-horizon estimates tied to an explicitly selected market series. Sparse coverage and old observations remain visible constraints.

## 4. Intended Users

- Farmers and producer groups seeking recent wholesale price context.
- Traders and agricultural planners comparing exact market series.
- Researchers and students studying market-data quality and baseline forecasting.
- Developers evaluating an end-to-end data and model workflow.

The application is a demonstration and decision-support aid. It is not a trading system, a guaranteed-price service, or financial advice.

## 5. Key Features

- API-driven crop, exact market, and variety selection.
- Registry-driven 1-day and 7-day prediction requests where the requested exact series is supported.
- Historical modal, minimum, and maximum price charts and observation tables.
- Last-observation date and price, expected calendar target date, estimate change, and freshness warning.
- Separate Research Progress and evidence-based Research Readiness views.
- Data refresh and prediction monitoring APIs for operational inspection.
- Exact labels remain distinct, including APMC and non-APMC labels.

## 6. Data Sources

Production market-price acquisition uses the Government of India Open Government Data platform (Data.gov.in) daily market-price resource through the project client. Raw source responses are retained locally by the collection pipeline; cleaned and derived files live under `datasets/processed/`. The frontend reads curated Django API responses and does not directly access research files or source credentials.

District production context uses documented official West Bengal horticulture estimates where available. Research pilots preserve their own source snapshots, provenance, and quality reports under `research/west_bengal/`. Weather observations are collected by a separate weather module and are not inputs to the production price models. Read [weather_intelligence.md](weather_intelligence.md) and [west_bengal_agricultural_intelligence.md](west_bengal_agricultural_intelligence.md) for limitations and source details.

## 7. Technical Architecture

```text
Data.gov.in daily market-price API
        │
        ▼
Python collection → raw snapshots → validation / preprocessing
                                      │
                                      ▼
                           cleaned exact-series CSVs
                                      │
                       ┌──────────────┴──────────────┐
                       ▼                             ▼
             feature / target preparation    Django REST API
                       │                     catalogs, history,
                       ▼                     predictions, research
          chronological evaluation / registry       │
                       │                             ▼
                       └──── local prediction   React dashboard
                             service                 │
                                                    user
```

The prediction service reads the model registry, loads exact-series cleaned observations, applies the selected strategy, and returns a structured response. Django wraps catalog, prediction, history, monitoring, and curated research responses. React retrieves those APIs. Research summaries are curated read-only server responses; raw snapshots are not exposed to browsers.

## 8. Technology Stack

- **Python 3** with pandas and NumPy for data processing and prediction logic.
- **XGBoost** for the existing Onion 1-day artifact; other registered crop/horizon strategies use persistence.
- **Django REST Framework** for local HTTP APIs and SQLite for the initial application database.
- **React**, Vite, Axios, Recharts, and Vitest for the browser dashboard and frontend checks.
- **pytest** for Python collection, data, model-service, and API tests.

The PostgreSQL settings are a future configuration path; SQLite is the local default. Registry model choices remain provisional.

## 9. Data Processing Workflow

1. The collector requests records with configured environment-based credentials, bounded pagination, and retry handling.
2. Original page responses and collection metadata are retained locally.
3. Preprocessing validates fields, dates, numeric and positive prices, and minimum/modal/maximum ordering; duplicates and conflicting keys are reported separately.
4. Valid observations are kept by exact commodity, market, variety, and date. Missing dates are not filled, and labels are not merged.
5. Feature generation calculates calendar fields, prior-observation values, exact 7/30-calendar-day lags, and past-only rolling summaries per exact series.
6. Training preparation creates exact-calendar-day targets for the requested horizon. Existing staged publishing and validation protect related processed outputs from partial replacement.

Details: [data_refresh.md](data_refresh.md), [`ml_engine/preprocessing/`](../ml_engine/preprocessing/), and [`ml_engine/features/`](../ml_engine/features/).

## 10. Machine Learning Methodology

The prediction service supports 1-day and 7-day horizon requests for Potato, Tomato, and Onion subject to exact series and registry compatibility. Current registry selections are persistence for Potato 1-day/7-day, Tomato 1-day/7-day, and Onion 7-day; Onion 1-day uses a provisional XGBoost artifact. Persistence returns the latest valid modal price for the exact selected series. The XGBoost service rebuilds past-only features and applies the recorded one-hot input schema.

The Onion 1-day artifact is restricted to non-APMC Bara Bazar (Posta Bazar) training categories. Current cleaned Onion records use the APMC-labelled market. That exact series is unsupported by the artifact and the application reports that a reliable estimate is unavailable. The labels are not treated as equivalent. See [onion_1day_compatibility_investigation.md](onion_1day_compatibility_investigation.md).

## 11. Model Evaluation Approach

Offline methodology uses chronological train, validation, and held-out test partitions, with horizon embargoes to prevent overlapping target leakage. Candidate models and baselines are compared on aligned observations. District research benchmarks use expanding-window/rolling-origin evaluation and report per-series and aggregate error metrics. MAE and RMSE measure price error; MAPE is reported with its limitations. Research screening eligibility is not forecast skill, model approval, or production readiness.

Evaluation references: [model_evaluation_methodology.md](model_evaluation_methodology.md), [prediction_engine.md](prediction_engine.md), [production_readiness.md](production_readiness.md), and the research pilot documentation under [`research/west_bengal/`](../research/west_bengal/).

## 12. Frontend and Backend Architecture

The React single-page interface contains Overview, Price Forecast, Market Prices, Research Progress, and About Cropwise sections. Catalog selectors update from actual API responses. Historical observations are separate from future estimates. The Django API contract is documented in [django_api.md](django_api.md) and [price_history_api.md](price_history_api.md).

The current backend is designed for local development and reads project datasets. SQLite stores prediction events and monitoring results. Production hosting, security hardening, and scaling are outside this portfolio demonstration phase.

## 13. Research Capabilities

Research pilot assets cover Nadia–Onion, Hooghly–Onion, and Purba Bardhaman–Onion, with a separate Nadia–Hooghly benchmark. The research interface reads approved summary and readiness artifacts. Exact series identity, data freshness, quality, evidence, experiment status, and production integration are assessed separately. Research assets are isolated and do not train or change production models.

Read [research_readiness.md](research_readiness.md), [end_to_end_acceptance_testing.md](end_to_end_acceptance_testing.md), and the pilot documentation linked from [district_market_pilot.md](district_market_pilot.md) for criteria and current findings.

## 14. Known Limitations

- Source reporting can be sparse, revised, delayed, or stale; no forecast is guaranteed to match a future transaction price.
- A successful API response does not by itself establish forecast quality. Provisional models and baselines need continued out-of-sample evaluation.
- The exact APMC Onion/Nasik series cannot use the current Onion 1-day XGBoost model. The historical non-APMC series is absent from current cleaned data and the labels have no verified equivalence.
- Research eligibility and benchmark results apply only to reviewed local data and must not be represented as production availability.
- District agricultural weather mapping and arrival-data feature eligibility are limited; neither is used by production prediction logic.
- The local project does not provide a live transaction feed, calibrated prediction intervals, or deployment/availability guarantees.

## 15. Future Improvements

- Reconcile market-series source lineage and identity with authoritative identifiers before any market mapping.
- Accumulate and validate additional exact-series history, then expand controlled out-of-sample benchmarks.
- Improve freshness and source-revision observability while preserving raw provenance.
- Evaluate uncertainty intervals and operational data-quality impacts before any production model promotion.
- Complete deployment security and reliability engineering separately from this local demonstration.

## 16. Conclusion

Cropwise demonstrates an end-to-end agricultural market data workflow: acquisition, validation, exact-series price history, registry-driven estimates, chronological model evaluation, and isolated district research. Its strongest portfolio value is the visible connection between data quality and what the application can responsibly claim. Forecasts remain estimates, unsupported combinations stay unavailable, and the research portfolio remains separate from production behavior.
