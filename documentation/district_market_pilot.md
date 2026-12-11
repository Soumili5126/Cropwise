# West Bengal district market acquisition pilot

## Scope and selection

This is an isolated research pilot under `research/west_bengal/pilots/nadia_onion/`. It does not modify the Kolkata raw or processed price data, models, registry, API, or frontend.

I compared the candidates using the 2026-12-09 Data.gov.in district/crop snapshot, the latest 100 source rows per candidate, and the existing official horticulture table transcriptions. Nadia–Onion is the selected balance: its source filter reported 20,141 rows, the sample showed six distinct exact market labels and four varieties, and official Nadia onion area/production estimates exist for both 2021-22 and 2022-23. The closest production-backed onion alternatives were Hooghly (12,391 rows, five exact markets, two sample varieties), Purba Bardhaman (16,781 rows, five markets, three varieties), and Murshidabad (4,099 rows, two markets, two varieties). Potato filters had larger counts, but local production estimates are not ingested. Counts are cross-market/cross-variety filter totals, not series counts. Sampled labels are candidates, not a complete market inventory.

The exact Nadia–Onion labels in the existing latest-100 sample were Bethuadahari APMC, Chakdah APMC, Kalyani APMC, Karimpur APMC, Nadia APMC, and Ranaghat APMC. Varieties were Local, Nasik, Onion, and Other. No labels are normalized or joined; each market and variety remains a separate series.

## Acquired pilot results

The completed API retrieval reported and returned 20,141 source rows. Exact-record deduplication produced 15,791 distinct rows and flagged 4,350 additional exact duplicates. The local audit contains 28 exact market/variety series, spanning 2008-02-05 through 2026-12-08. Its exact market labels are Bethuadahari, Bethuadahari APMC, Chakdah, Chakdah APMC, Kalyani, Kalyani APMC, Karimpur, Karimpur APMC, Nadia, Nadia APMC, Ranaghat, Ranaghat APMC, and Ranaghat(Kalyani). Its exact varieties are Big, Dry F.A.Q., Local, Nasik, Onion, and Other. The inventory is broader than the latest-100 sample. Plain and APMC market names remain separate. The detailed inventory is in `exact_series_audit.csv` and `pilot_summary.json`.

All 28 series have valid modal prices and pass the row-wise min <= modal <= max consistency check. The audit identified 86 conflicting observation keys (same date, exact market and exact variety with different source records), retained as 172 variant rows. Nine series meet the pilot history/weekly coverage gate; 19 require continuity review, including short histories and gaps/conflicts. Series freshness varies: the source has recent rows overall, but not every exact series is current. The full set therefore remains `data_collected`, not `data_validated`. Conflicting source rows and duplicate multiplicities remain available for inspection.

## Collection and publishing

`ml_engine/agriculture/district_market_pilot.py` uses the existing `DataGovAPIClient` and API configuration with state, district, and commodity filters. It follows offsets until the reported total is reached, persists each decoded API page in `raw/pages/`, hashes pages in `collection_manifest.json`, and publishes only after the full reported count has been acquired. Failed runs leave page snapshots available for resume and do not publish a completion manifest or normalized dataset. HTTP 429 retries are delayed, and pages are paced to reduce throttling. Exact duplicate JSON records are represented once in `historical_observations.csv` and listed with their original multiplicity in `exact_duplicate_records.csv`; distinct records sharing arrival date, market and variety are preserved in both observations and `conflicting_observations.csv`.

Published research reports:

- `historical_observations.csv`: unique source rows plus parsed date and numeric price helper columns.
- `exact_series_audit.csv`: exact market/variety series counts, first/latest dates, date gaps, weekly coverage, duplicates, conflicts, valid modal price count, min/modal/max checks, freshness and history span.
- `exact_duplicate_records.csv` and `conflicting_observations.csv`: source observations retained for review.
- `production_validation.csv`: original area/production values and units, estimate years, source URL, blank yield, and verification caveat.
- `agricultural_blocks.csv`: official top-five onion growing blocks with coordinates and weather references left blank pending a defensible block/field point.
- `pilot_summary.json`: acquisition totals, exact market/variety inventory and high-level QA counts.
- `readiness.json`: conservative readiness status and rationale.

Date gaps are reported as counts of unobserved calendar days between consecutive distinct observation dates. Weekly coverage is descriptive; market closure days and expected reporting cadence are not known, so no daily completeness is claimed. The source API does not establish a forecast horizon or market-to-production supply relationship. A data-validated status requires at least one year of history, at least 50% observed-week coverage, internally consistent price ranges, and no unresolved conflicting keys for every series; this is a pilot gate, not a model acceptance test.

## Production and weather evidence

The pilot copies only Nadia onion rows from `district_crop_production.csv`. Values retain their 2021-22 and 2022-23 reporting years and original units (thousand hectares; thousand tonnes). Yield stays blank because the source table does not provide it. The figures were checked against the official Department PDFs: the Onion district-wise Final Estimate table on PDF page 10 for 2021-22 and page 5 for 2022-23. The Nadia rows read 3.670 / 74.577 and 3.655 / 74.330 respectively. See the [2021-22 official PDF](https://wbfpih.wb.gov.in/download?id=TVRNMU1qZzRPRE16TlY4eE5qZzBOell5T0RRMUxuQmtaZz09&n=VTNSaGRHbHpkR2xqY3c9PQ%3D%3D&t=WkdseVpuQnA%3D#page=10) and [2022-23 official PDF](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/622058725_1723626014.pdf#page=5).

The official [Nadia Food Processing Industries Survey](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/431498314_1484834249.pdf#page=12) identifies Karimpur-I, Chapra, Krishnaganj, Nakashipara, and Krishnagar-I as the top five onion-growing blocks, citing the Office of District Horticulture Officer. The source vintage and individual block rank were not established, so these are indicative production locations only. A defensible agricultural weather point still cannot be assigned: the source names blocks but supplies no farm coordinates or point locations, and no validated block centroid is in the project. Market locations, production blocks, and weather observation points remain separate. The Kolkata NASA POWER point is not substituted.

## Readiness

Readiness categories follow the sequence research candidate, data collected, data validated, eligible for experimental analysis, and eligible for model experimentation. Observation volume alone cannot advance readiness. Experimental analysis requires production evidence, validated market history and a defensible weather mapping; model experimentation additionally requires a selected exact series and explicit forecast horizon suitability. Nadia–Onion is currently `data_collected`; weather is unmapped, 19 series need continuity review, and the forecast horizon is not assessed. It is not eligible for experimental analysis or model experimentation. This pilot does not add a production prediction route.

Run the collector with the existing local Data.gov.in configuration:

```bash
.venv/bin/python -c 'from ml_engine.agriculture.district_market_pilot import collect_pilot; print(collect_pilot())'
```

Test the pilot logic with:

```bash
.venv/bin/pytest tests/test_district_market_pilot.py -q
```
