# Phase 4.16 Portfolio Readiness Report

### Phase 4.16 Status

**Complete** for the local portfolio demonstration scope. The existing Onion one-day APMC/Nasik model compatibility limitation remains visible and documented; the frontend does not imply that combination is supported.

### UI Improvements

- The forecast result now separates the last observed price from the estimate, shows the calendar target date and change from the observed price, and keeps the price unit explicit.
- Unsupported Onion one-day APMC/Nasik requests show a plain-language unavailable message. The response does not reveal model internals, invent a value, or switch to another series.
- Server errors shown to users are sanitized rather than rendering Django exception details.
- The About Cropwise view now explains the project, intended users, sources, method, scope, and limits.
- The mobile navigation wraps into visible rows. Research readiness evidence labels wrap on narrow screens instead of widening the page.
- Existing focus-visible outlines, labeled selectors, disabled dependent controls, and loading/error/empty states remain available.

### Responsive Testing

Browser checks covered Overview, Price Forecast, Market Prices, Research Progress/Readiness, and About Cropwise at all five requested sizes. All 25 page/viewport checks reported visible navigation and content, every navigation item inside the viewport, and no horizontal document overflow.

| Viewport | Result |
| --- | --- |
| 1440 × 900 | Pass |
| 1280 × 800 | Pass |
| 768 × 1024 | Pass |
| 390 × 844 | Pass |
| 360 × 800 | Pass |

The browser checks included the forecast form, market page, and expanded readiness details. Visual screenshots were captured at desktop and mobile sizes. These checks cover layout and overflow; they are not a full assistive-technology audit.

### Forecast Experience

The local integration check against current cleaned data confirms a supported Potato one-day estimate. Phase 4.15's direct current-data service checks confirmed five supported crop/horizon combinations: Potato 1-day and 7-day, Tomato 1-day and 7-day, and Onion 7-day. The one unsupported combination remains Onion 1-day for the current exact APMC/Nasik series. No model, registry, algorithm, or label was changed in this phase.

Forecast results distinguish observed and estimated prices, show the last observation date and expected calendar target date, and retain freshness warnings. The unsupported-series screenshot demonstrates the honest unavailable state.

### Research Pages

Research Progress and Research Readiness loaded through the local Django API using approved summary artifacts. District and exact market/variety identities are preserved; freshness and limitations remain visible. Readiness dimensions and research eligibility are not presented as production readiness. Missing approved evidence continues to render as unavailable/not assessed.

### Documentation

- Created [portfolio_project_overview.md](portfolio_project_overview.md).
- Created [model_evaluation_methodology.md](model_evaluation_methodology.md) and [research_readiness.md](research_readiness.md) to make the current evaluation and readiness interpretation explicit.
- Created this Phase 4.16 report.
- Updated [README.md](../README.md) and [frontend.md](frontend.md) with links and current UX behavior.
- Reviewed the existing [end-to-end acceptance report](end_to_end_acceptance_testing.md) and [Onion one-day compatibility investigation](onion_1day_compatibility_investigation.md). The earlier Phase 4.15 report remains a historical account of its own checks; this report records the added responsive/browser verification.
- Existing data collection, preprocessing, weather, district research, prediction, and monitoring documentation remains in place and is linked from the overview.

### Screenshots

All images are genuine captures from the running local frontend with its Django API and actual local data.

1. [Overview dashboard](screenshots/01-overview-desktop.png)
2. [Supported forecast](screenshots/02-supported-forecast-desktop.png)
3. [Unsupported Onion one-day series](screenshots/03-unsupported-series-honest-error.png)
4. [Historical market prices](screenshots/04-market-prices-desktop.png)
5. [Research Progress dashboard](screenshots/05-research-progress-desktop.png)
6. [District readiness assessment](screenshots/06-research-readiness-district-desktop.png)
7. [Exact-series readiness details](screenshots/07-research-readiness-series-desktop.png)
8. [About Cropwise](screenshots/08-about-cropwise-desktop.png)
9. [Mobile Overview, 390 × 844](screenshots/09-overview-mobile-390.png)
10. [Small mobile Overview, 360 × 800](screenshots/10-overview-small-mobile-360.png)

### Test Results

- **Python:** `./.venv/bin/python -m pytest` — 285 passed; 8 expected warnings from missing-input failure-path tests.
- **Frontend:** `npm test -- --run` — 35 passed across 6 test files.
- **Production build:** `npm run build` — passed.
- **Django checks:** `./.venv/bin/python backend/manage.py check` — passed, no issues.
- **API integration:** prediction, research progress, and readiness API test modules — 26 passed. This includes the valid local Potato prediction integration and research endpoint checks.
- **Responsive browser checks:** 25 page/viewport combinations passed at the five sizes above.
- **Diff validation:** `git diff --check` — passed after code and documentation changes; newly created Markdown files were also checked for trailing whitespace.

### Integrity

- Production registry SHA-256 matches the Phase 4.15 recorded value: `f811bde831c310de06764e0184f8e1f3a311312284c06dca78c92c7927cb9e61`.
- Onion one-day model artifact SHA-256 matches the Phase 4.15 recorded value: `dd44cf09707b1f4211b554b74a8e6d4a09c10763b8febb82c7fe68e09b1ec9a9`.
- The research tree contains 543 files, matching the Phase 4.15 recorded count; no research files were modified for this phase. Current tree SHA-256 snapshot: `a232e4ae01fd5afdc5398994041361bf4ed0a724b6859c4084a890dbcc865979`.
- `datasets/processed/` contains 43 files, matching the Phase 4.15 recorded count; it has no working-tree changes. Current tree SHA-256 snapshot: `7d0ff33399216fb7e27c50e973ca290d093a762f0cb54d4f7e133ae9656090c8`.
- No prediction algorithms, API contracts, research outputs, or model selections were changed for Phase 4.16. Existing uncommitted Phase 4.14 changes were preserved.

### Outstanding Issues

- The Onion one-day artifact does not support the currently available exact APMC/Nasik market series. The app handles this as unavailable; resolving compatibility requires a separately reviewed data/model change.
- Research freshness and eligibility reflect the connected source artifacts and assessment screens. They do not establish forecast quality or production readiness.

### Final Assessment

Cropwise is ready for a **local portfolio demonstration**. Its core pages render actual backend data, supported forecasts remain available, the known unsupported forecast is handled honestly, research evidence stays separate from production claims, and the five requested viewport sizes pass the browser layout checks. This assessment does not imply deployment or production readiness.
