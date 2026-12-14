# Phase 4.18 – District Observation Explorer Report

## Implementation status

**Complete.** The Research Progress page now includes a read-only District Observation Explorer backed by the approved Nadia, Hooghly, and Purba Bardhaman Onion datasets.

## API endpoint and response

`GET /api/research/observations/`

With no filters it returns the backend district catalog and availability. With `district`, it returns exact-value filter options, selected filters, source metadata, filtered summary statistics, pagination, exact-deduplicated observation rows, and chart points for a selected exact market/variety series.

Supported query parameters are `district`, `commodity`, `market`, `variety`, `start_date`, `end_date`, `page`, and `page_size`. District and source paths are allowlisted in the backend; extra parameters such as `path=/etc/passwd` are rejected. Date bounds use ISO `YYYY-MM-DD`, market and variety values are exact source labels, page size is capped at 100, and only GET/HEAD/OPTIONS are supported. Missing or invalid approved artifacts return a generic 503 response.

## Current observation populations

Counts are independently checked against the approved summary, collection manifest, and SHA-256 verified source pages. Exact-deduplicated counts are the records in each pilot's `historical_observations.csv`; retained conflict variants are included in that count and are marked individually in the table. The conflict count is the number of distinct exact date/market/variety keys.

| District | Crop | Retrieval | Source records | Exact-deduplicated records | Conflicting keys | Exact markets | Exact varieties | Date coverage |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Nadia | Onion | 2026-12-09 | 20,141 | 15,791 | 86 | 13 | 6 | 2008-02-05 to 2026-12-08 |
| Hooghly | Onion | 2026-12-11 | 12,400 | 11,100 | 6 | 11 | 8 | 2007-01-09 to 2026-12-10 |
| Purba Bardhaman | Onion | 2026-12-11 | 16,786 | 14,146 | 0 | 6 | 4 | 2003-01-22 to 2026-12-10 |

The unfiltered descriptive average modal prices currently shown are Nadia ₹2,441.20 (15,545 observations), Hooghly ₹2,148.18 (10,803), and Purba Bardhaman ₹1,977.37 (14,134). These averages use only valid, conflict-free observations in exact series marked eligible for historical visualization. They are descriptive statistics, not forecasts.

## Data integrity and presentation

- Source record totals are counted from raw page records named in the fixed manifests. Every page's content hash and returned count are verified before data is served.
- The table uses exact-deduplicated source records and preserves source date, market, commodity, variety, grade, and price strings. Exact duplicates are counted in the source total but not repeated in the table.
- Every row whose date/market/variety key is conflicted is marked, and its number of retained variants is shown. Conflicts are excluded from the average and chart; variants are not averaged or resolved.
- Historical visualization qualification is shown independently from conflict status. It is not represented as forecasting eligibility, forecast skill, or production availability.
- The chart displays actual modal prices for one exact selected market and variety and the chosen date range. It does not fill missing dates. Broad selections are not merged into a multi-identity line.
- The source metadata supports the `INR/quintal` price unit. Missing values remain unavailable.
- Original research CSVs, snapshots, manifests, production datasets, models, registry, and prediction behavior were not modified.

## Responsive verification

The actual local app and API were checked at 1440×900, 1280×800, 768×1024, 390×844, and 360×800. At each viewport, navigation and the explorer were visible, the document had no horizontal overflow, and the wide observation table remained inside its own horizontally scrollable wrapper. Exact Nadia/Nadia/Other filter values were exercised in the browser.

Screenshots captured from actual local data:

- [Desktop District Explorer](screenshots/phase-4-18-explorer-desktop.png)
- [Mobile District Explorer](screenshots/phase-4-18-explorer-mobile.png)

## Tests

- Python suite: `./.venv/bin/python -m pytest` — **293 passed**, 8 expected warnings from missing-input failure-path tests.
- New observation API tests: **8 passed**; cover all three districts, manifest/source counts, exact filters, date handling, conflicts, average exclusion, pagination, empty results, missing artifacts, and read-only/path restrictions.
- Frontend suite: `npm test -- --run` — **41 passed** across 7 test files.
- Production build: `npm run build` — passed.
- Django system check: `./.venv/bin/python backend/manage.py check` — passed with no issues.
- `git diff --check` — passed.

## Files created or updated for Phase 4.18

- Backend: `backend/predictions/research_observations.py`, `backend/predictions/test_research_observations.py`; additions to `serializers.py`, `views.py`, and `urls.py` for validated request/response schemas and the GET endpoint.
- Frontend: `frontend/src/DistrictObservationExplorer.jsx` and its tests; API client and tests; Research Progress integration and responsive explorer styles.
- Documentation: `documentation/district_observation_explorer.md`, this report, plus links/API notes in README and frontend documentation.
- Screenshots: `documentation/screenshots/phase-4-18-explorer-desktop.png` and `phase-4-18-explorer-mobile.png`.

## Integrity

The protected assets match the Phase 4.16 record: model registry SHA-256 `f811bde831c310de06764e0184f8e1f3a311312284c06dca78c92c7927cb9e61`; Onion one-day artifact SHA-256 `dd44cf09707b1f4211b554b74a8e6d4a09c10763b8febb82c7fe68e09b1ec9a9`. The `research/` tree remains at 543 files with SHA-256 snapshot `a232e4ae01fd5afdc5398994041361bf4ed0a724b6859c4084a890dbcc865979`; `datasets/processed/` remains at 43 files with SHA-256 snapshot `7d0ff33399216fb7e27c50e973ca290d093a762f0cb54d4f7e133ae9656090c8`. No changes were made to those trees for this feature. Pre-existing uncommitted workspace changes were preserved.

## Known limitations

- The explorer shows source counts but does not repeat exact duplicate source rows in the table.
- Summary and chart values depend on the current immutable local research snapshots; newly acquired data becomes visible after approved artifacts are updated and the backend process reloads them.
- The chart intentionally requires one exact market and one exact variety. It is an observation visualization, not a prediction.
- Research series and eligibility screens do not change production model availability or readiness.
