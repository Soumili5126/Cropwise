# District and commodity availability catalogue

`GET /api/district-availability/` returns the standard `{success, data}` envelope. It is read-only and does not change prediction eligibility or registry selections. It returns all 24 target district/commodity combinations, including combinations for which collection status is unknown. A missing approved dataset is **not** evidence that no source records exist.

## Response and method

The response includes the assessment date, state, thresholds and `combinations`. Each combination contains district, commodity, source classification, status, reason and grade-specific `series`. Each series includes exact market, variety and grade; observed row count; usable conflict-free date count; usable date range and age; largest inter-observation gap; duplicates in assessed rows; conflicting date count where known; invalid records; exact-calendar-day 1-day and 7-day pair counts; historical visualization eligibility; forecast eligibility; qualification status and reasons. Kolkata cleaned data has no grade field and reports grade as null. The research source has already been exactly deduplicated, so source duplicate counts per grade remain unknown. Source conflicts are audited at market/variety/date level and conservatively apply to every affected grade. Research historical qualification is inherited at market/variety level and is not an independent grade-level approval.

The screen excludes future dates, invalid/nonpositive/nonfinite prices, incorrectly ordered minimum/modal/maximum prices and conflicting dates from usable dates and pairs. Duplicate records with identical prices are counted and do not add dates. Gaps are calendar days between usable dates, not proof of missing scheduled market reports. Exact-date target pairs count both dates in the same exact series; they are a data availability screen, not evidence of chronological model performance. Historical visualization is separately reported and never implies forecast eligibility. Research historical eligibility additionally requires the existing research qualification. No series is approved for forecasting by this catalogue.

Defaults are 30 usable dates, 30 days maximum age, 30 days maximum observed gap and 10 exact target pairs per horizon. Override by setting Django `DISTRICT_QUALIFICATION_THRESHOLDS` to a dictionary with `min_observations`, `max_age_days`, `max_gap_days`, and/or `min_pairs`. Thresholds are screening conventions, not model validation. Statuses used are `data_collected`, `qualification_pending`, `data_quality_issue`, `insufficient_history`, `stale`, and `model_compatibility_pending`. Historical eligibility and forecast eligibility are independent boolean fields; `forecast_eligible` is always false in this stage. A missing file is reported as pending because collection cannot be inferred from file absence. `forecast_eligible` and `not_collected` are not asserted without appropriate evidence.

## Local coverage observed 2026-12-15

| District | Potato | Tomato | Onion |
| --- | --- | --- | --- |
| Kolkata | Cleaned, 1 series | Cleaned, 1 series | Cleaned, 2 series |
| Nadia | Unassessed | Unassessed | Research only, 41 grade-specific groups |
| Hooghly | Unassessed | Unassessed | Research only, 25 grade-specific groups |
| Purba Bardhaman | Unassessed | Unassessed | Research only, 14 grade-specific groups |
| Bankura | Unassessed | Unassessed | Unassessed |
| Murshidabad | Unassessed | Unassessed | Unassessed |
| Jalpaiguri | Unassessed | Unassessed | Unassessed |
| Cooch Behar | Unassessed | Unassessed | Unassessed |

These are local artifact counts, not claims about live API coverage. Research loading reuses the existing allowlisted manifest, source snapshot hash, scope and conflict validation. Kolkata cleaned data is read from the configured processed directory; grade and complete raw duplicate/conflict attribution are unknown. Raw Kolkata snapshots and other district source inventories have not been systematically reconciled by this implementation. The existing historical research qualification is not recalculated. The catalogue does not yet supply complete raw/clean counts, weekly coverage, per-grade source duplicate counts, or per-horizon model evaluation and approval; those remain unassessed. The existing Kolkata prediction endpoint retains its previous behavior.

## Stage 2.1: local snapshot inventory (2026-12-15)

The `source_availability` field is separate from the existing qualification `status`. `raw_data_available` below describes a locally retained bounded sample, not a complete acquisition. `local_snapshot_empty` means that particular recorded query returned an empty sample; it does not prove the source has no records today. `no_local_source_snapshot` means no matching snapshot was found in the two inventoried locations, not that data does not exist. Each `snapshots` item reports its own filename, SHA-256, raw row count, exact duplicate rows, conflicting exact market/variety/grade/date keys, invalid-price and missing-required-field counts, valid date range, and count of complete exact series. Snapshot counts are never summed across overlapping downloads. Sample query-reported totals are separate from retained sample rows. Source snapshot SHA-256 values for these files are computed at inspection; unlike the pilot page hashes, they are not a comparison against an independently retained expected hash.

| District | Potato | Tomato | Onion |
| --- | --- | --- | --- |
| Kolkata | Cleaned: 9; raw snapshots 5,902 / 9 / 9 | Cleaned: 12; raw snapshots 5,935 / 12 / 12 | Cleaned: 16; raw snapshots 5,528 / 16 / 16 |
| Nadia | No local snapshot | Sample: 100 | Research: 20,141 raw, 15,791 exact-deduplicated; sample: 100 |
| Hooghly | Sample: 100 | No local snapshot | Research: 12,400 raw, 11,100 exact-deduplicated; sample: 100 |
| Purba Bardhaman | Sample: 100 | No local snapshot | Research: 16,786 raw, 14,146 exact-deduplicated; sample: 100 |
| Bankura | Sample: 100 | No local snapshot | No local snapshot |
| Murshidabad | No local snapshot | Empty query snapshot | Sample: 100 |
| Jalpaiguri | No local snapshot | Sample: 100 | No local snapshot |
| Cooch Behar | No local snapshot | Empty query snapshot | No local snapshot |

Kolkata snapshot counts are in chronological filename order (November 25, 26 and 27); their basenames appear in the API. District samples are `research/west_bengal/source_snapshots/mandi/<crop>_<district>.json`; their filter metadata is validated and the retained latest sample is counted, not the separate first-source record. Their index is `candidate_market_query_index.json`. The three full research acquisitions are under `research/west_bengal/pilots/<district>_onion/`; `collection_manifest.json` supplies page hashes checked by the existing research loader. The full acquisition exact duplicate counts are 4,350, 1,300 and 2,640, respectively; its audited conflict keys at market/variety/date granularity are 86, 6 and 0. These are retained source rows, not production-cleaned data.

The full raw-to-cleaned lineage of the Kolkata files is not established: snapshots may overlap, cleaned rows aggregate or filter source records and do not preserve grade, and the current history may contain inputs beyond any single snapshot. Snapshot comparison is partial and does not establish actual provenance; subtracting snapshot totals from cleaned counts would be misleading. Per-grade independent historical approval, complete datasets for bounded sample queries, and a systematic inventory outside the enumerated locations remain unresolved; see the Stage 2.2 results below. The original series screening is retained; grade is null where the cleaned input lacks grade, and source conflicts from the research audit conservatively flag all grades at a market/variety/date key. None of these additions changes forecast approval or the existing Kolkata prediction route. Stage 2 remains incomplete until the missing reconciliation and per-grade provenance are established.

## Stage 2.2: grade evidence and snapshot comparison

The catalogue now independently deduplicates and applies the existing `preprocess_frame` rules to each Kolkata raw JSON snapshot, then compares the resulting row values against the current cleaned dataset (numeric values rounded to six decimal places). Matches are **not evidence of contribution**: a matching record can appear in overlapping snapshots, and refresh retains prior history. The refresh history records successful crop updates, but does not bind exported snapshot identifiers or source record hashes to individual cleaned rows. The cleaned files still omit grade. Reconciliation remains partial, not a provenance claim.

| Crop | Cleaned rows | Matched in at least one independently processed snapshot | Unmatched |
| --- | ---: | ---: | ---: |
| Potato | 9 | 9 | 0 |
| Tomato | 12 | 12 | 0 |
| Onion | 16 | 16 | 0 |

The API returns per-snapshot raw counts, exact duplicates removed, retained and excluded source rows, processed row counts and value matches. For the 2026-11-25 snapshots, respectively for potato/tomato/onion: raw counts were 5,902/5,935/5,528; exact duplicates removed were 817/902/0; retained unique records were 5,058/5,008/5,458; and excluded records were 27/25/70. These exclusions combine invalid and ineligible rows; they should not be interpreted as a single cause. The 2026-11-26 and 2026-11-27 snapshots independently reproduce 8/11/14 and 9/12/16 cleaned rows respectively. No snapshot is asserted to be the actual source of a matching cleaned row.

The full research source audit operates on manifest-hash-verified source records. Exact duplicates are attributed to the grade carried by each record; grade-unknown records remain their own group. Distinct complete source records at one date/market/variety/grade are reported as within-grade variants, with variant counts. Separate `cross_grade_ambiguities` list date/market/variety keys containing more than one grade, including unknown grades; these are not automatically classified as within-grade conflicts. Nadia, Hooghly and Purba Bardhaman respectively contain 20,141/12,400/16,786 grade-known source records and zero grade-unknown records, 4,350/1,300/2,640 exact duplicates, 2/3/0 within-grade variant keys, and 84/3/0 cross-grade keys. The pre-existing research qualification continues to apply its more conservative market/variety/date conflict screen across grades; this audit does not change historical approval or forecasting behavior.

The six additional nonempty bounded samples now expose separate grade-specific series under their snapshot `series` fields. As assessed on 2026-12-15, group counts and screening statuses were: Nadia tomato 4 (3 insufficient history, 1 stale); Hooghly potato 8 (all insufficient history); Purba Bardhaman potato 10 (all insufficient history); Bankura potato 10 (all insufficient history); Murshidabad onion 3 (1 insufficient history, 1 stale, 1 pending); Jalpaiguri tomato 15 (all insufficient history). These are bounded samples, not complete acquisitions. The two empty query snapshots remain empty. Sample historical visualization approval is false pending a proper qualification, and no forecast is enabled. Other overlapping onion samples are also assessed separately from the full research acquisitions.

Outstanding: actual Kolkata row-level source lineage is not proven; source snapshots and refresh history do not establish it. The inherited research historical eligibility is not an independent grade-level approval. The bounded samples cannot establish complete district coverage or forecast performance. Stage 2.1 is therefore not claimed complete.

## Stage 2 closure: Kolkata provenance investigation

Assessment of the local workspace on 2026-12-15: **exact row-level provenance was not recovered** for any of the three current Kolkata cleaned files. The existing API's `raw_to_cleaned_reconciliation.status: partial` remains appropriate. A snapshot value match is not an assertion of provenance.

### Evidence inspected

- Nine timestamped Kolkata raw JSON exports and their CSV companions under `datasets/raw/`; the JSON exports contain API page payloads and the CSVs contain deduplicated records. There is no retained Kolkata collection manifest binding source and output hashes to a processing run. The inventory's hashes are computed now and do not establish a historical chain of custody.
- `datasets/processed/refresh_history.jsonl`: four run records, including successful 2026-11-26 and 2026-11-27 refreshes. They record aggregate crop counts and updated output paths. The later entry lists newly added observation keys, but not source snapshot identifiers, source-row hashes, per-row values or the complete history of earlier and later transformations. The code logs export filenames separately, but no corresponding persistent application log was found in the local `logs/` directory, which is absent.
- The retained `datasets/processed/backups/pre_live_refresh_20261127T105346Z/` cleaned files and refresh history; current cleaned files, quality reports, feature and training artifacts; `documentation/post_refresh_verification.md`; and collection, preprocessing, refresh and dataset-preparation code. The backup is useful evidence of an earlier state but contains no row-to-source mapping.
- The standalone cleaner selects the most recently modified raw CSV at the time it runs. It filters and aggregates using date, market, commodity and variety, excluding grade from output. The refresh pipeline can replace incoming keys while retaining old keys. Neither mechanism provides a persisted mapping from the published row to a particular raw export and its source records. Feature/training files derive from processed data; they do not restore lost source identity.

### Reconciliation and unresolved difference

Independently processing the 2026-11-27 raw exports, then applying the current `merge_observations` implementation to the retained pre-refresh backup, gives the following **read-only reconstruction**. Matching keys and values do not verify that this was the actual published transformation, and timestamps alone cannot establish that the named exports were the inputs.

| Crop | Pre-refresh backup rows | Reconstructed merged rows | Current cleaned rows | Reconstructed keys absent from current |
| --- | ---: | ---: | ---: | ---: |
| Potato | 5,057 | 5,058 | 9 | 5,049 |
| Tomato | 5,011 | 5,012 | 12 | 5,000 |
| Onion | 5,459 | 5,461 | 16 | 5,445 |

All current keys occur in the reconstruction, but the reconstruction does **not** equal the current datasets. The current cleaned files and quality reports have local December 9 modification/report dates; the reports reflect the small current populations. The retained refresh history ends on November 27. Those facts do not identify what changed the files after the backup or why the historical rows are absent. No conclusion about the responsible operation is supported. The history is incomplete for tracing the current files; an independently recorded historical input manifest, output hashes, row-level source keys and transformation/publish log would be needed. The missing evidence is not recoverable from the retained files alone. Do not restore or merge backup data into production without a separately reviewed recovery and validation process.

The earlier comparison establishes only that all 9 potato, 12 tomato and 16 onion current rows have a six-decimal value match in at least one independently cleaned retained snapshot. It does not establish a unique source, source grade or actual transformation path. Aggregate counts in refresh history are verified as recorded run summaries, not a complete reconciliation of the current files to all raw inputs.

### Workstream closure assessment

| Workstream | Status | Remaining boundary |
| --- | --- | --- |
| Kolkata raw-to-cleaned lineage | **Unresolved** | Exact provenance and the loss of historical keys cannot be established from retained evidence. |
| Research duplicate/conflict attribution by grade | **Completed for the three validated onion acquisitions** | Cross-grade keys remain separately identified; inherited research qualification still uses a conservative coarser conflict rule. |
| Bounded-sample grade screening | **Implemented for retained samples** | Bounded samples do not establish full-series continuity or independent historical or production forecast approval. |
| 24-combination local inventory | **Catalogue implemented; coverage incomplete** | Ten combinations lack snapshots in the inventoried locations; empty and bounded snapshots do not prove current source availability or full coverage. |

Stage 2 is not closed. Isolated Stage 3 research evaluation can be planned or performed only on explicitly validated, exact-series research data with chronological holdouts and unchanged production models; the Kolkata provenance gap and incomplete data qualification must not be treated as approval for model selection, registry promotion or production forecasting.
