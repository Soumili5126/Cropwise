# Hooghly–Onion data acquisition and qualification pilot

Research-only run date: 2026-12-11. Source: Data.gov.in / AGMARKNET, filtered to West Bengal / Hooghly / Onion. Retrieval date (UTC): 2026-12-11.

## Acquisition

- Retrieved source rows: 12,400; exact-deduplicated observations: 11,100.
- Exact market labels: 11; exact varieties: 8.
- Date coverage: 2007-01-09 through 2026-12-10.
- Pagination, per-page retrieval times, raw page hashes, filters, resource ID, and record totals are in `collection_manifest.json`; raw page payloads are in `raw/`.

## Data quality

- Exact duplicate extra rows: 1,300.
- Conflicted exact date/market/variety keys: 6, with 12 distinct source variants preserved.
- Invalid/missing arrival dates: 0; price-order violations among complete triplets: 0.
- APMC and non-APMC labels remain separate; gaps indicate missing observations in this dataset, not market closure or unchanged price.

## Series eligibility screens

- Historical visualization: 15 of 23 exact series.
- One-day forecasting research: 10 of 23.
- Seven-day forecasting research: 10 of 23.

Forecast eligibility is only a data/split screen using Nadia’s established rules: exact target-date observations, conflicted keys removed, chronological split with horizon embargo, at least 30 rows per split, at least 10 target months and 2 target years. It is not evidence of model accuracy or production suitability.

## Production context and boundaries

The existing research inventory lists Hooghly onion area and production for 2021–22 and 2022–23 in thousand hectares and thousand tonnes. Values were checked against the official district tables (2021–22 PDF page 10; 2022–23 PDF page 5). The source provides no season or reported yield. `production_context.csv` includes a separately labeled derived yield ratio (production / area × 1,000 kg per tonne); it is not represented as a source-reported yield. No market-to-farm mapping, weather, or arrivals are used.

Compared with Nadia–Onion, this pilot applies the same exact-label grouping, duplicate/conflict handling, descriptive minimum (12 valid conflict-free records spanning at least 90 days), exact target dates, 70/15/15 time split with horizon embargo, minimum 30 rows per split, and target coverage (10 months and 2 years). Hooghly is independently measured: none of Nadia’s market counts, dates, or series decisions are carried over. Eligibility is not forecasting performance.

This pilot is isolated under `research/west_bengal/pilots/hooghly_onion/`; it does not modify Nadia data or production prediction systems.
