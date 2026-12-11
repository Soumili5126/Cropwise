# West Bengal agricultural intelligence foundation

This research layer builds an evidence-backed district, crop, market, and weather coverage inventory. It does not expand the production forecast registry or attach weather to mandi prices. District/crop candidates are research candidates supplied by the project brief, not an official suitability ranking.

## Research findings

### Production sources

The West Bengal Department of Food Processing Industries and Horticulture publishes district-wise horticulture area and production estimates. The 2021-22 and 2022-23 final estimate PDFs contain district rows for tomato and onion, with area in thousand hectares and production in thousand metric tonnes. The tables do not provide district yield or crop season for these entries. Candidate records for all four tomato districts and all four onion districts are transcribed for both years in research/west_bengal/district_crop_production.csv. The 2021-22 booklet labels these as final estimates; the 2022-23 file is a final estimate. The source spells the Paschim Medinipur row Midnapore(W); both names are retained, and the current-name crosswalk is marked for review. In the 2022-23 tomato table, Cooch Behar and Alipurduar show the same area and production figures. The report flags the Cooch Behar record for source verification rather than treating it as independently confirmed.

For potato, DES's district, season, crop, and year APY reporting is the suitable official avenue and exposes area, production, and yield selections. The OGD district-wise, season-wise crop production catalog also describes district/crop/season/year coverage and area/production fields. Source metadata indicates crop/year availability is not uniform; potato candidate figures have not been downloaded into this project. The official DES portal is interactive and requires selecting dimensions; the local report therefore says source identified / values not ingested rather than inventing values or interpreting absent rows as zero. State-level Agriculture Statistics at a Glance tables are useful for trends but cannot substitute for district potato figures.

### Candidate district production evidence

The transcribed 2022-23 values (area in thousand hectares, production in thousand tonnes) cover all shortlisted tomato and onion districts:

| Crop | Districts with local 2021-22 and 2022-23 rows | Example 2022-23 area / production |
|---|---|---|
| Tomato | Nadia, Murshidabad, Cooch Behar, Jalpaiguri | Nadia 4.905 / 122.625; Murshidabad 4.992 / 105.380 |
| Tomato | Hooghly, Purba Bardhaman, Bankura, Paschim Medinipur | Hooghly 1.168 / 21.737; Purba Bardhaman 2.621 / 48.694 |
| Onion | Murshidabad, Hooghly, Nadia, Purba Bardhaman | Murshidabad 12.834 / 282.348; Hooghly 3.786 / 74.343 |
| Potato | Hooghly, Paschim Medinipur, Purba Bardhaman, Bankura | DES district APY source identified; candidate values not ingested |

These observations establish official district estimates for the candidate set; two years are not enough to assess long-run stability or seasonal effects. The horticulture source tables do not state season/yield. Keep crop seasons and yields blank unless obtained from a matching source. Do not use the reported production districts to imply any market is supplied by those districts.

### Mandi data actually present locally

The existing Data.gov.in/AGMARKNET collector keeps source district and state in raw records. The local cleaned files and raw exports currently contain four exact series, all in Kolkata district:

| Crop | Exact source market | Variety | Rows | First–latest date |
|---|---|---:|---:|---|
| Potato | Bara Bazar (Posta Bazar) APMC | Jyoti | 9 | 2026-11-14 to 2026-11-26 |
| Tomato | Sealdah Koley Market APMC | Other | 12 | 2026-11-14 to 2026-11-26 |
| Onion | Bara Bazar (Posta Bazar) APMC | Nasik | 8 | 2026-11-14 to 2026-11-26 |
| Onion | Bara Bazar (Posta Bazar) APMC | Other | 8 | 2026-11-14 to 2026-11-26 |

This is a 13-calendar-day sample, not a long continuous price history. The current local response includes min, modal, and max prices, but no arrivals quantity. No candidate production district has a local matching price series. APMC and non-APMC labels remain exact distinct identifiers; no records are merged. Market names and source district are taken from the same raw records; this does not establish the origin of crops sold there.

### Live district-filtered OGD coverage

The existing Data.gov.in client was queried on 2026-12-09 using state + district + commodity filters for all 12 candidate pairs. The API reported source totals for 9 pairs; 3 returned zero rows. The query stored the exact labels and varieties found in a sample of the latest 100 rows for each non-empty pair. Sample dates extended through 2026-12-03 to 2026-12-08 for those results. Full unmodified page samples and metadata are in research/west_bengal/source_snapshots/mandi/.

| Crop | District | OGD matching rows | Latest date in sampled tail |
|---|---|---:|---|
| Potato | Hooghly | 28,756 | 2026-12-07 |
| Potato | Bankura | 23,679 | 2026-12-07 |
| Potato | Purba Bardhaman | 26,026 | 2026-12-08 |
| Potato | Paschim Medinipur | 0 | — |
| Tomato | Nadia | 7,426 | 2026-12-06 |
| Tomato | Jalpaiguri | 9,312 | 2026-12-03 |
| Tomato | Murshidabad | 0 | — |
| Tomato | Cooch Behar | 0 | — |
| Onion | Hooghly | 12,391 | 2026-12-07 |
| Onion | Murshidabad | 4,099 | 2026-12-06 |
| Onion | Nadia | 20,141 | 2026-12-03 |
| Onion | Purba Bardhaman | 16,781 | 2026-12-07 |

These are totals across every market/variety in a district/crop filter. They do not represent counts for each exact series. The latest-100 sample surfaces candidate market labels and varieties but is not a complete market registry. The sampled-series report records counts and observed price ranges only within each latest-100 sample; it does not estimate a complete series. The long source history spans multiple markets and separately labelled APMC/non-APMC rows; retain those labels exactly. The local cleaned training files remain Kolkata-only until a deliberate, reviewed district ingestion and quality run. Full candidate series continuity, arrivals, and market-to-production relationships have not been verified. The zero-return pairs describe the query snapshot only.

### Weather coverage and location mappings

The weather store has 696 valid NASA POWER daily values from 2025-01-01 through 2026-11-27 for kolkata_city_reference. It is a gridded city-point reference. No candidate production-region coordinates or weather locations have been mapped. We do not use this point as a district average or as weather for any market. Candidate district weather coverage can be expanded after coordinates are sourced for actual production locations. Keep wholesale market coordinates, production regions, and weather observation points in separate entities.

### Readiness conclusion

All 12 district/crop combinations remain research_candidate_data_gaps. Tomato and onion have local two-year official production estimates, but none of the candidate district/crops has a corresponding local mandi series or a validated local agricultural weather location. Potato production values still need to be ingested from the district APY source. Therefore no shortlisted combination is currently suitable for experimentation or eligible for forecasting. The existing Kolkata prediction series and registry are unchanged.

The assessment distinguishes source identification, local data availability, data-quality review, experiment suitability, and forecast eligibility. A count threshold alone is not used to claim readiness. Price continuity is assessed by date span and observed calendar-week coverage; market reporting schedules and holidays make daily-density assumptions inappropriate without a source calendar.

## Source inventory and limitations

The machine-readable source register is research/west_bengal/data_sources.csv.

- [West Bengal horticulture directorate](https://wbfpih.wb.gov.in/directorate?id=2) lists annual horticulture statistics and district horticulture contacts. Local tomato/onion values are from its [2021-22 estimate](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/1352888335_1684762845.pdf) and [2022-23 estimate](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/622058725_1723626014.pdf).
- [DES Area, Production & Yield reports](https://data.desagri.gov.in/website/crops-apy-report-web) provide the district/season/crop/year selection path for APY. The [OGD district-wise crop production catalog](https://data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0) documents district, season, crop, year, area, and production coverage. [Agricultural Statistics at a Glance](https://desagri.gov.in/document-report-category/agriculture-statistics-at-a-glance/) has state aggregates; those are not district values.
- [OGD Current Daily Price of Various Commodities from Various Markets (Mandi)](https://data.gov.in/resource/current-daily-price-various-commodities-various-markets-mandi) is sourced through AGMARKNET and updated daily. The [variety-wise resource](https://data.gov.in/resource/variety-wise-daily-market-prices-data-commodity) exposes state, district, market, commodity, and variety dimensions. The local raw payload is authoritative for which fields were actually returned; arrivals were not present in this sample.
- [AGMARKNET data-entry guidance](https://www.agmarknet.gov.in/DailyDataEntry/Docs/SOP_DEO.pdf) describes market entry of arrivals and variety-level minimum, maximum, and modal prices. The presence of an arrivals concept in the system does not mean this local feed response supplied it.
- Existing NASA POWER daily weather remains separate; one city point cannot represent candidate agricultural areas. See [weather_intelligence.md](weather_intelligence.md).

## Geography model and reports

research/west_bengal/geography.json defines the state, candidate districts, empty production-region and wholesale-market collections, and the separate Kolkata weather observation point. Stable local district IDs are used where no validated official identifier is included. Market IDs retain exact source labels and can be added once stable identifiers/coordinates are validated. No unnecessary Django models or application endpoints were added.

The assessment module reads the local cleaned mandi data; preserved raw mandi CSVs; the curated production table; and the separate weather table. It writes:

- district_crop_production_availability.csv
- district_market_coverage.csv
- district_market_source_coverage.csv
- district_market_sampled_series_coverage.csv
- price_history_availability.csv
- weather_location_coverage.csv
- district_readiness.csv

Run from the project root:

~~~bash
.venv/bin/python -m ml_engine.agriculture.geography_audit
~~~

To refresh the bounded source query snapshot (requires the existing Data.gov.in API configuration in the local environment):

~~~bash
.venv/bin/python -m ml_engine.agriculture.market_source_snapshot --max-workers 3
~~~

For a reproducible as-of date and alternate output directory:

~~~bash
.venv/bin/python -m ml_engine.agriculture.geography_audit \
  --as-of-date 2026-12-09 \
  --output-dir research/west_bengal/reports
~~~

The audit is read-only with respect to production datasets and the model registry. To refresh the underlying mandi source, use the existing Data.gov.in collector with an explicit district filter; review new raw records before updating reports. Do not expose a district forecast until production/market/weather geography has been independently mapped and the exact series passes the project's forecasting evaluation and registry process.
