# Phase 4.15 – End-to-End Acceptance Testing

**Assessment date:** 2026-12-14
**Status:** Partially Complete

This review verified the existing acquisition, data preparation, prediction, API, frontend, and research-readiness paths. It did not make production model or data changes. A production Onion one-day series mismatch remains an acceptance blocker and is documented below.

## Workflow and coverage

| Stage | Verification | Outcome |
| --- | --- | --- |
| Data collection | `tests/test_api_client.py`, `tests/test_refresh_pipeline.py` | Mocked HTTP tests cover configuration, credential redaction, pagination, retry/failure handling, exact duplicate removal, conflict reporting, partial failure, and preservation of published files. No live government API request was made. |
| Preprocessing | `tests/test_preprocessing.py` | Covers required fields, invalid dates/prices, positive modal price and price ordering, duplicate/conflict reporting, and preservation of prior outputs on failure. |
| Features and training data | `tests/test_features.py`, `tests/test_dataset_preparation.py`, refresh tests | Covers exact calendar-day targets, separate market/variety histories, past-only lags and rolling windows, missing-value preservation, chronological partitions, embargo, and six crop/horizon dataset preparation. |
| Prediction service | `tests/test_prediction_service.py` | Tests all six registry crop/horizon strategies, exact series filtering, stale status, invalid/missing history, and the Onion one-day artifact contract with deterministic fixtures. |
| Django API | `predictions.test_api` and live read-only HTTP checks | API test module: 19 tests passed, including request validation and a real Potato API integration test against local cleaned data. All 11 requested GET endpoints returned HTTP 200 over the running local server. |
| React frontend | Full Vitest suite and headless Chrome against Vite + Django | Overview rendered actual observations. Commodity options populated from Django; selecting Potato loaded the exact APMC market and then its Jyoti variety. Research Progress and Research Readiness loaded their API content in the same browser session. |
| Research endpoints | `predictions.test_research_progress`, `predictions.test_research_readiness` and live GETs | Fixed-artifact reads, response validation, unavailable-artifact behavior, path-parameter ignoring, and POST rejection are covered. Current research files were unchanged. |

The live HTTP GET checks covered `/api/health/`, `/api/commodities/`, `/api/markets/`, `/api/varieties/`, `/api/prices/history/`, the four `/api/data-monitoring/` routes, and both research routes. Valid and invalid prediction POST handling was exercised with Django's test client; a valid local Potato prediction is part of that test module. The actual prediction service was also called directly for all six current crop/horizon combinations without recording forecast events.

## Production prediction compatibility finding

Five of six crop/horizon calls succeeded using the first available exact series in each cleaned crop file:

| Crop | Horizon | Result |
| --- | ---: | --- |
| Potato | 1 day | Success, persistence |
| Potato | 7 day | Success, persistence |
| Tomato | 1 day | Success, persistence |
| Tomato | 7 day | Success, persistence |
| Onion | 1 day | **Failure:** `NoHistoricalObservationsError` – the registered XGBoost artifact was not trained for the current exact market/variety label |
| Onion | 7 day | Success, persistence |

The current cleaned Onion rows use the exact market label `Bara Bazar (Posta Bazar) APMC` with variety `Nasik`. The Onion one-day registry entry lists the non-APMC label `Bara Bazar (Posta Bazar)`. The model service correctly preserves exact labels and refuses to borrow a neighboring label's price or silently rewrite the input. This is a verified current-data compatibility defect, not a reason to mutate the registry or market labels during acceptance testing.

**Suggested correction for a separately reviewed production change:** establish the intended exact series identity and either restore compatible input data or train/evaluate a replacement Onion one-day artifact on the intended exact label, then update the registry only through the normal model-selection approval. Retest against real current data before release. No model, registry, algorithm, or label was changed in this phase.

## Production and research integrity

SHA-256 snapshots were taken immediately before testing and compared after testing:

- Registry `ml_engine/models/model_registry.json`: unchanged; SHA-256 `f811bde831c310de06764e0184f8e1f3a311312284c06dca78c92c7927cb9e61`.
- Referenced model artifact `ml_engine/saved_models/onion_1_day_xgboost.json`: unchanged; SHA-256 `dd44cf09707b1f4211b554b74a8e6d4a09c10763b8febb82c7fe68e09b1ec9a9`.
- Research tree: 543 files before and after; no hash changes.
- Existing files under `datasets/processed/`: 43 files before and after; no hash changes. This includes cleaned, feature, training, quality, and refresh-history files present under that directory.
- No research endpoint write requests succeeded; POST is rejected with 405. No live data collection or refresh was run.

## Lockfile status

`frontend/package-lock.json` was already modified in the workspace when this acceptance phase started. It was not intentionally edited or reverted here. Relative to `HEAD`, its diff removes `@emnapi/core` and `@emnapi/runtime` entries and changes peer metadata; its current SHA-256 is `fdc98f889009c073e6f09275cf4397c298fe12d936aac22283c8c98c14a1c905`.

`npm ci --dry-run --offline --ignore-scripts --no-audit --no-fund` exited 0 in this environment, but emitted `ERESOLVE` warnings that `@emnapi/core` and `@emnapi/runtime` were unresolved (`undefined`). A non-dry-run clean installation was not performed, and the earlier CI `EUSAGE` error was not reproduced by this offline dry run. The lockfile is not needed for the application changes in this phase, but its discrepancy and warnings are relevant to reproducible clean installs and should be resolved independently before relying on CI installation. No claim is made that the prior CI issue is fixed.

## Test and build results

- Full Python suite: **285 passed**, 8 expected warnings from tests exercising missing-input handling.
- Full frontend suite: **31 passed**.
- Frontend production build: **passed** (`npm run build`).
- Django system check: **passed**, no issues.
- API integration tests: **22 passed** across `predictions.test_api` and `predictions.test_research_readiness`.
- Live HTTP endpoint checks: **11/11 GET routes returned 200**.
- Live browser check: Overview, dependent selectors, Research Progress, and Research Readiness rendered from the running local services.
- `git diff --check`: **passed**.

The headless browser emitted a desktop portal/DBus warning unrelated to rendering. The build and browser run completed. No tablet/mobile screenshot or visual inspection was performed; responsive layout is covered by existing CSS breakpoints but was not browser-acceptance tested at multiple viewport sizes.

## Outstanding issues and acceptance status

1. **High – Onion one-day exact-series incompatibility:** current cleaned market label does not match the registered model's exact label; that production combination cannot forecast from the available series. Resolve through a separately approved data/model compatibility change.
2. **Medium – Lockfile reproducibility:** current dirty lockfile has unresolved optional peer warnings, and the earlier `npm ci` failure was not disproven by an offline dry run. Run a clean install in the intended CI Node/npm environment after lockfile ownership and changes are reviewed.
3. **Low – Responsive browser acceptance:** no desktop/tablet/mobile viewport matrix was run.

Overall status is **Partially Complete** because one of the six production crop/horizon combinations fails on current exact-series data. The other tested workflows, test suites, build, API routes, and protected artifact integrity checks passed. Research eligibility is not treated as production readiness.

## Phase 4.16 portfolio follow-up

The Phase 4.15 assessment above is retained as the result of that phase. The later Phase 4.16 portfolio pass verified responsive layout at 1440×900, 1280×800, 768×1024, 390×844, and 360×800 across Overview, Forecast, Market Prices, Research Progress/Readiness, and About Cropwise. All 25 browser layout checks passed without horizontal overflow. The frontend now presents the known Onion one-day APMC/Nasik incompatibility as an unavailable estimate without model internals or substitution; this improves the user-facing behavior but does not resolve the underlying production compatibility issue.

Phase 4.16 verification: 285 Python tests passed (8 expected missing-input warnings), 35 frontend tests passed, the production build passed, Django checks reported no issues, and the relevant prediction/research API tests passed. The detailed UI, screenshot, integrity, and test report is [Phase 4.16 Portfolio Readiness](phase_4_16_portfolio_readiness_report.md).
