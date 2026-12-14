# District Observation Explorer

## Purpose and boundaries

The District Observation Explorer is a read-only view of the existing onion research pilots for Nadia, Hooghly, and Purba Bardhaman. It is embedded in the Research Progress page. It reads only the source-controlled district allowlist and its approved local research artifacts. It does not expose filesystem paths, accept a path parameter, write files, call the source API, or feed observations into production forecasts or model training.

## API

### `GET /api/research/observations/`

Calling without filters returns the backend district catalog. Calling with a district returns filters, summaries, a paginated observation table, and (when an exact market and variety are selected) chart points.

Query parameters:

| Parameter | Rules |
| --- | --- |
| `district` | Exact supported label: `Nadia`, `Hooghly`, or `Purba Bardhaman`. Required before applying other filters. |
| `commodity` | Exact label present in the district dataset. |
| `market` | Exact market label present for the selected district/commodity. APMC and non-APMC labels remain separate. |
| `variety` | Exact variety label present for the selected district/commodity/market options. |
| `start_date`, `end_date` | Optional ISO `YYYY-MM-DD` inclusive bounds; start must not be after end. |
| `page` | Positive integer, defaults to 1. |
| `page_size` | Integer from 1 to 100, defaults to 50. |

The response follows `{ "success": true, "data": { ... } }`. `districts` contains the approved district labels and artifact availability. For a selected district, `options` contains actual commodity, market, and variety labels from that dataset. `source_metadata` identifies the Data.gov.in/AGMARKNET resource, retrieval timestamp, district/source filters, and price unit. `pagination` describes the filtered table population. `observations` contains the current page. `chart` contains exact-series historical modal-price points only when both one exact market and one exact variety are selected; it uses the entire selected date range, not only the visible table page.

Invalid query parameters, unsupported labels, malformed dates, reversed ranges, and invalid pagination return HTTP 400. If an approved file is missing, malformed, mismatched, or fails its manifest hash/count check, the endpoint returns a generic HTTP 503 response without exposing local paths. The endpoint supports GET/HEAD/OPTIONS only.

## Data sources and integrity checks

The endpoint uses these fixed files for each district:

- `historical_observations.csv` for exact-deduplicated source records.
- `conflicting_observations.csv` for the exact date/market/variety keys and retained variant rows that must carry a conflict flag.
- `descriptive_readiness.csv` for the exact-series historical-visualization screen.
- `pilot_summary.json` and `collection_manifest.json` for source identity, source/retrieval counts, filters, and page provenance.
- The page snapshots named in that collection manifest for original source-record counts.

The loader verifies each page's SHA-256 against the manifest, checks returned page counts, validates district and crop identities, confirms that the source-row total matches the manifest, and confirms that the exact-deduplicated row count matches the pilot summary. Only manifest-listed pages inside the fixed pilot directory are read. The browser receives curated fields, not snapshots or arbitrary paths. Dataset reads are cached in the backend process; a process restart reloads changed approved artifacts.

## Record populations

- **Total source records** are raw source rows in the manifest-verified page snapshots after the selected commodity, exact market/variety, and inclusive dates are applied. This population includes exact duplicate rows.
- **Exact-deduplicated records** are rows in `historical_observations.csv` after exact duplicate removal. Distinct source variants for a conflicting date/market/variety key remain represented as multiple records and are visibly labelled `conflicted`; the count is not described as a conflict-free key count.
- **Conflicting observation count** is the number of distinct exact `(observation date, market label, variety label)` keys listed by the conflict artifact after the selected filters. Every deduplicated row for such a key is marked conflicted with the number of retained conflict variants.
- **Series qualification** is per exact market/variety pair and reflects the source qualification artifact's historical-visualization screen. It is not forecast eligibility or forecast performance.
- The table preserves original string values for arrival date, district, market, commodity, variety, grade, and min/max/modal prices. It also provides an ISO observation date for safe filtering and ordering. Empty source values remain missing; they are not imputed.

## Summary statistics

All summary filters apply to the selected district dataset. Market and variety counts use the exact labels in the exact-deduplicated table population. Earliest/latest dates are derived from those matching records. The modal-price average includes only records that are conflict-free, have finite positive minimum/modal/maximum values in `minimum ≤ modal ≤ maximum` order, and belong to an exact series marked historically eligible in the qualification artifact. The response reports the number of records in that average and describes this population beside it. If no records qualify, the average is `null`.

The source documents the Data.gov.in variety-wise market price resource in rupees per quintal; displayed prices use `INR/quintal`. Original numeric strings remain in table cells, while the average and chart use validated numeric values.

## Historical chart

To avoid merging different market or variety identities, the chart requires one exact market and one exact variety. It plots conflict-free observations with valid ordered prices for the selected dates. It does not insert missing calendar dates, forward-fill prices, or include conflicted rows. Chart values are actual modal prices; they are not forecasts. A date range that has no eligible points returns an explicit empty explanation.

## Current pilot coverage

Counts below come from the approved manifests and summaries in the current workspace; exact-deduplicated records include retained conflict variants.

| District | Commodity | Source rows | Exact-deduplicated records | Conflicting keys | Markets | Varieties | Date coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Nadia | Onion | 20,141 | 15,791 | 86 | 13 | 6 | 2008-02-05 to 2026-12-08 |
| Hooghly | Onion | 12,400 | 11,100 | 6 | 11 | 8 | 2007-01-09 to 2026-12-10 |
| Purba Bardhaman | Onion | 16,786 | 14,146 | 0 | 6 | 4 | 2003-01-22 to 2026-12-10 |

These are research snapshots retrieved in December 2026 and will age. In particular, a district's latest observation does not imply that every market/variety series is fresh. Historical visualization eligibility is not proof of forecasting skill or availability in the production application.

## Limitations

- Raw exact duplicate records are counted but are not repeated in the table.
- Conflict rows are shown from the approved deduplicated record artifact and marked using the accompanying conflict artifact; the API does not reconstruct missing source variants or request new source data.
- The reported average depends on the current historical-visualization qualification artifact and may be unavailable for a selected period.
- The chart is intentionally unavailable for broad multi-market or multi-variety selections so separate identities are not combined.
- These research observations are isolated from production training datasets, the model registry, prediction APIs, and frontend forecast behavior.
