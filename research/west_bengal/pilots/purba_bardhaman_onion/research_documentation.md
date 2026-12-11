# Purba Bardhaman–Onion data acquisition and qualification pilot

Research-only run date: 2026-12-11. Source: Data.gov.in / AGMARKNET, filtered to West Bengal / Purba Bardhaman / Onion. Retrieval date (UTC): 2026-12-11.

## Acquisition

- Retrieved source rows: 16,786; exact-deduplicated observations: 14,146.
- Exact market labels: 6; exact varieties: 4.
- Date coverage: 2003-01-22 through 2026-12-10.
- Pagination, per-page retrieval times, raw page hashes, filters, resource ID, and record totals are in `collection_manifest.json`; raw page payloads are in `raw/`.

## Data quality

- Exact duplicate extra rows: 2,640.
- Conflicted exact date/market/variety keys: 0, with 0 distinct source variants preserved.
- Invalid/missing arrival dates: 0; price-order violations among complete triplets: 0.
- APMC and non-APMC labels remain separate; gaps indicate missing observations in this dataset, not market closure or unchanged price.

## Series eligibility screens

- Historical visualization: 11 of 13 exact series.
- One-day forecasting research: 4 of 13.
- Seven-day forecasting research: 4 of 13.

Forecast eligibility is only a data/split screen using Nadia’s established rules: exact target-date observations, conflicted keys removed, chronological split with horizon embargo, at least 30 rows per split, at least 10 target months and 2 target years. It is not evidence of model accuracy or production suitability.

## Production context and boundaries

The official district tables report Purba Bardhaman onion area/production as 2.939 thousand hectares / 65.291 thousand metric tonnes in 2021–22, and 3.186 / 53.213 in 2022–23. These rows were checked against the 2021–22 PDF page 10 and 2022–23 PDF page 5 ([2021–22 source](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/1352888335_1684762845.pdf#page=10), [2022–23 source](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/622058725_1723626014.pdf#page=5)). The tables provide no season breakdown or reported yield. `production_context.csv` preserves reporting years and source units and includes a separately marked derived area/production ratio; it is not presented as source-reported yield. No market-to-farm mapping, weather, or arrivals are used.

## Comparison with Nadia and Hooghly

The same exact market/variety qualification methodology is used: exact labels, unresolved conflict exclusion, valid prices, descriptive minimum of 12 conflict-free observations spanning at least 90 days, exact calendar-day targets, chronological 70/15/15 splits with horizon embargo, at least 30 pairs per split, and at least 10 target months across 2 years. The districts' API retrievals occurred on different dates, and raw counts therefore are not a same-day census.

| District | Retrieved rows | Unique after dedup | Duplicate extras | Conflicting keys | Exact markets / varieties | Reviewed series | Visualization | 1-day / 7-day eligible | Latest data age |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nadia | 20,141 | 15,791 | 4,350 | 86 | 13 / 6 | 28 | 24 | 9 / 9 | 3d |
| Hooghly | 12,400 | 11,100 | 1,300 | 6 | 11 / 8 | 23 | 15 | 10 / 10 | 1d |
| Purba Bardhaman | 16,786 | 14,146 | 2,640 | 0 | 6 / 4 | 13 | 11 | 4 / 4 | 1d |

Purba Bardhaman has 11 visualization-eligible and four one-day and seven-day research-screen-eligible exact series. Those four series all have latest observations on 2025-11-05 (401 days before this pilot run), while newer `APMC` labels remain separate exact series and lack enough historical pairs to pass the inherited screen. The district-wide newest observation is from 2026-12-10, but that recency does not carry over to other labels. Therefore, the current data should not advance directly to controlled forecasting; refresh and qualify exact series with recent histories first. The existing Nadia and Hooghly datasets were read only; their artifacts were not rewritten.

This pilot is isolated under `research/west_bengal/pilots/purba_bardhaman_onion/`; it does not modify Nadia data or production prediction systems.
