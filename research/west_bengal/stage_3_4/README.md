# Stage 3.4: issue-time data acquisition readiness

This stage adds an isolated, opt-in research capture path and a read-only readiness inventory. It does not perform a model evaluation, create a forecast, change the production collector, or modify a prior research snapshot. No live collection was run as part of this work.

## What can be captured now

For each newly retrieved Data.gov.in decoded page, the collector records a timezone-aware Cropwise retrieval time, canonical-page SHA-256, source resource ID, complete exact identity and observation date. For each exact source-record version it records the first time it was observed **within the new archive**. It deliberately leaves source publication and source revision times null. See [issue_time_metadata_schema.md](issue_time_metadata_schema.md) for verification and limitations.

The collector uses the existing pagination and retry client. Run only when acquisition is intended and `DATA_GOV_IN_API_KEY` is configured:

```bash
python -m ml_engine.research.issue_time_capture --district Nadia --commodity Onion
```

The default archive is `stage_3_4/captures/`. Each run uses a new directory, a completion manifest and a local lock. No prior completed capture is overwritten. Run `python -m ml_engine.research.issue_time_readiness` with a new output directory by calling `write_report(output=...)` to regenerate the report; it refuses to overwrite the existing CSV. Its historical inventory validates the existing allowlisted research manifests and can count verified new archive versions separately. It does not qualify those versions for model training merely because they were captured.

## Existing evidence and readiness

The nine locally retained Kolkata JSON exports contain 17,439 source records; all record fields observed were State, District, Market, Commodity, Commodity_Code, Variety, Grade, Arrival_Date, Min_Price, Max_Price and Modal_Price. The three full research onion acquisitions contain 49,327 raw source records; inspection found `Arrival_Date` as their only record field with a date/time-like name. These observations are limited to the retained snapshots, not a claim that the source will never expose more fields. Resource-level page metadata includes created/updated fields; those are not shown to be individual record publication/revision timestamps.

The official [Data.gov.in resource page](https://data.gov.in/resource/variety-wise-daily-market-prices-data-commodity) displays resource-level published/updated dates and daily granularity, but that does not establish row-level availability. The [AGMARKNET standard operating procedure](https://www.agmarknet.gov.in/DailyDataEntry/Docs/SOP_DEO.pdf#page=12) describes corrections after entry. Neither establishes original publication and revision timestamps for individual records in the retained Data.gov.in response. The observed `Arrival_Date` is therefore never treated as publication time.

The as-of-2026-12-15 `series_timestamp_readiness.csv` inventories 80 exact onion grade groups and 41,037 exact-deduplicated historical observations: Nadia 41 groups/15,791 observations; Hooghly 25/11,100; Purba Bardhaman 14/14,146. Twenty-two groups were evaluated retrospectively in Stage 3.1; that is not issue-time or production qualification. There are zero source publication or revision timestamps attributed to the historical rows and zero per-record first collection times attributed in this report. Fourteen groups are fresh under a descriptive 30-day date screen and 66 stale; freshness does not prove issue-time availability. All historical groups remain unqualified. The source manifests preserve page-level acquisition times but the report does not invent record-level first-seen times from them.

`feature_source_readiness.csv` gives source, mapping, units, timestamp semantics, collection frequency, missingness, readiness and acquisition requirements for each candidate. Calendar fields are conditional on an established issue time and timezone; historical price and external features remain unqualified. Prospective price capture can prove possession of an exact version after capture, but does not by itself qualify the series or supply a long enough new final test.

[acquisition_requirements.md](acquisition_requirements.md) lists the remaining evidence and prospective history needed. Stage 3.5 model evaluation is **not ready** under the strict issue-time requirements. No historical publication date is inferred and no model improvement is claimed.
