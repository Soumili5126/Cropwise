# Nadia onion arrivals: Phase 4.5 qualification

## Finding

The collected CEDA quantity records are suitable for preserving and auditing as **daily-grain, unknown-unit research observations**. They are **not eligible as forecasting features**. The CEDA response does not provide a per-record unit, local-to-standard conversion metadata, variety, original reporting/publication time, update time, or revision history. The source's client collection timestamp is retrospective acquisition provenance, not historical availability.

The underlying AGMARKNET documentation gives a general DMI arrival standard of tons and says market-local units may differ and be converted. That establishes the system's general convention, not the unit or conversion applied to each Nadia onion value returned by CEDA. The normalized dataset therefore leaves `arrival_unit` null for all records and retains `unit_status=unit_not_returned_by_CEDA`; no unit is inferred from quantity magnitudes. The official manual also describes daily market entry and a DMI standard that can be “Tonne or No” depending on the local setup. See the [AGMARKNET manual, unit and daily entry sections](https://www.agmarknet.gov.in/DailyDataEntry/UserManual.pdf#page=7) and [CEDA API documentation](https://api.ceda.ashoka.edu.in/documentation/). The API documentation describes a quantities endpoint, while the collected JSON rows contain only `t`, `cmdty`, geography and market IDs/names, and `qty`.

## Completeness and reporting gaps

The preserved pull covers queried years **2022, 2024, and 2025**. There are 4,810 returned rows from 2022-01-01 through 2025-10-30, across six exact CEDA market labels. **2023 was not collected.** The 2024 June and July snapshots and 2025 November and December snapshots returned no rows. Those empty snapshots and dates are not zero arrivals.

| Exact market label | Distinct dates (2022 / 2024 / 2025) | Total rows | Exact price matches | Unmatched arrival rows | First to last returned date |
|---|---:|---:|---:|---:|---|
| Bethuadahari | 221 / 214 / 280 | 715 | 474 | 241 | 2022-01-01 to 2025-10-30 |
| Chakdah | 310 / 246 / 213 | 769 | 519 | 250 | 2022-01-01 to 2025-10-18 |
| Kalyani | 271 / 246 / 276 | 793 | 580 | 213 | 2022-01-01 to 2025-10-29 |
| Karimpur | 347 / 244 / 280 | 871 | 736 | 135 | 2022-01-01 to 2025-10-30 |
| Nadia | 293 / 247 / 256 | 796 | 593 | 203 | 2022-01-02 to 2025-10-17 |
| Ranaghat | 362 / 290 / 214 | 866 | 572 | 294 | 2022-01-01 to 2025-10-18 |

The endpoint query uses daily calculation and returns date `t`; the AGMARKNET interface is documented for daily market entries. Returned dates are sparse for some market/year combinations. Within each market-year's first-to-last observed span, absent calendar dates range from 3 (Ranaghat, 2022) to 317 (Bethuadahari, across the acquired 2022, 2024, and partial 2025 spans). Median time between adjacent returned dates is one day for each market-year, but that masks occasional gaps as long as 67 days. A separate gap file includes the year-sized gaps caused by the uncollected 2023 interval. These are **no-record intervals**, not verified no-trade or zero-arrival days.

The 4,810 returned values have parseable dates and nonnegative numeric quantities; there are no missing or negative quantities in the returned rows. There are **zero repeated exact market/commodity/date keys** and **zero conflicting quantity keys**. This only describes records returned by this collection, not source completeness. Full per-market/year counts, intra-span gaps, the 2023 gap, and duplicate/conflict audit are in the `market_year_completeness.csv`, `market_reporting_gaps.csv`, and `duplicate_conflict_audit.csv` files in the generated content-addressed assessment directory.

## Price alignment

All 4,810 source arrival records have commodity `Onion`; the Phase 4.3 Nadia pilot prices are also Onion. The audit matched valid prices only on the exact recorded commodity, exact market label, and same calendar-date label, while excluding conflicting price keys. This produced **3,474 exact market/date/crop matches** and **1,336 unmatched arrival rows**. Each match only establishes a daily market/crop overlap. Price data is variety-specific; CEDA quantities are not. No arrival value is assigned to a variety, copied across varieties, or joined by removing an `APMC` suffix. No source field establishes same-auction timestamps or time zone alignment, so same-date alignment remains descriptive.

`price_arrival_alignment.csv` preserves a row-level match status and reason; `unmatched_arrivals.csv` contains the unmatched rows only. Neither file creates zero-valued arrivals for absent dates.

## Historical availability and the 131 large-movement cases

The CEDA API record payload has no original report, publication, update, or revision time. The collection manifest's `collected_at_utc` timestamps record when this research job acquired a snapshot, not when an observation first became available. The AGMARKNET data-entry manual describes daily entry, correction of recent entries, and price validation; it does not expose a row-level historical publication or revision log in this response. A [government study of AGMARKNET usage](https://ccsniam.gov.in/images/pdfs/Reach-on-AGMARKNET-Report20.pdf#page=78) reported delayed uploads among surveyed market officials, further reason not to equate an observation date with its publication time.

For the 131 Phase 4.3 events, the new event audit finds a strictly earlier-dated retrospective observation for 130 rows. **Zero of 131 have a verified publication timestamp and zero can be certified as available at issue time.** One event is from 2011, outside the acquired arrival years. The previous 0.015 retrospective arrival-change/price-change correlation remains an unverified retrospective association; it is not a qualified predictor result. No causal conclusion is drawn. See `large_event_availability.csv`.

## Research schema and publication

The content-addressed schema bundle stores:

- `normalized_market_arrivals.csv`: observation date, exact market label and ID, commodity, raw quantity, unknown unit/status, CEDA source, acquisition timestamp, null publication timestamp/status, source snapshot path, original response record, quality status, and a false feature-eligibility flag.
- `market_year_completeness.csv`, `market_reporting_gaps.csv`, and `duplicate_conflict_audit.csv`.
- `price_arrival_alignment.csv`, `unmatched_arrivals.csv`, and `large_event_availability.csv`.
- A summary and SHA-256 manifest.

The bundle is serialized and validated in a temporary sibling directory, then published with an atomic directory rename. Its input fingerprint makes repeat runs idempotent. Existing Phase 4.4 datasets and raw snapshots remain intact.

Build or reuse the bundle with:

```bash
./.venv/bin/python -m ml_engine.agriculture.nadia_supply_qualification
```

The default output is an immutable, content-addressed directory below `research/west_bengal/pilots/nadia_onion/supply_arrivals/qualification/`.

## Feature eligibility and controlled design

No arrival feature qualifies for experimentation today because (1) the value's unit/conversion is not established per record, (2) historical publication availability is unknown, and (3) the Phase 4.3 targets are exact variety series while arrivals have only market/date/commodity grain. Arrival observations must not be attached to those variety outcomes. If an exact, source-timed market-wide outcome and unit-qualified arrival series become available later, assess that as a separately defined research target before any model comparison.

The controlled design remains:

- **A — Persistence:** current-price carry-forward benchmark.
- **B — Price-only:** existing Phase 4.3 features and split methodology.
- **C — Price plus arrivals:** deferred until units, target grain, exact matching, and issue-time availability all qualify.
- **D — Price plus weather:** deferred until agricultural geography and archived forecasts as issued are validated.
- **E — Combined:** only after C and D qualify independently.

For a future comparison, reuse the chronological expanding walk-forward evaluation and horizon purge: training targets must be strictly earlier than each evaluation window; preserve the existing 1-day and 7-day horizons, three walk-forward windows, and minimum training/evaluation sizes. Use identical splits and scoring dates across arms; fit transformations within each training window; compare per-series and aggregate MAE/RMSE/MAPE against persistence. Do not treat historical weather observations as issue-time forecasts or claim causality from association. No arrival model experiment was run and no production artifacts, APIs, Kolkata datasets, or model registry entries were changed.

## Tests and sources

Focused tests are in `tests/test_nadia_supply_qualification.py` and `tests/test_nadia_supply_weather.py`. They cover unknown units, record validation, exact market/date/crop matching, missing dates and values, duplicate/conflicting quantities, publication-time availability, feature eligibility, and immutable publication. CEDA, AGMARKNET, and source snapshots are preserved under the Nadia research pilot.
