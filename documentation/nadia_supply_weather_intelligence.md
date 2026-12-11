# Nadia onion supply and weather intelligence pilot (Phase 4.4)

This is a retrospective research supplement under `research/west_bengal/pilots/nadia_onion/`. It does not alter the production datasets, model artifacts, registry, or prediction API.

## Market arrivals

The existing Data.gov.in variety-wise daily price resource contains market, commodity, variety, and price observations, but no arrival quantity. An alternate CEDA Agri Market Data endpoint was queried for Nadia onion arrivals, using Nadia district and onion commodity IDs from the CEDA API. Collection used monthly bounded requests for 2022, 2024, and 2025 to avoid the endpoint's 1,000-row cap. Raw JSON responses are preserved under `supply_arrivals/raw/pages/`; `collection_manifest.json` records request windows, row counts, collection timestamps, and SHA-256 hashes.

The collection contains 4,810 quantity rows (4,810 with parseable nonnegative quantities), across six exact source labels: Bethuadahari, Chakdah, Kalyani, Karimpur, Nadia, and Ranaghat. Their recorded coverage is 2022-01-01 through 2025-10-30 (not a continuous calendar series). `market_arrival_coverage.csv` reports per-label dates and counts. The API response contains `t`, `cmdty`, market IDs and names, and `qty`; it contains neither variety nor unit. Quantities remain unscaled and `arrival_unit` is null. Although AGMARKNET documentation uses tonnes for its arrival reporting convention, this CEDA response does not return the unit, so the convention is not used to assert a unit for these retrieved values.

Exact market label and date alignment against the pilot prices produced 3,474 market/date matches and 1,336 unmatched arrival rows. This only means that at least one quality-valid price variety exists for that exact label and date; it does not assign the arrival to any variety. No fuzzy APMC suffix stripping or aliasing is applied. The 4,810 quantity observations cannot be joined to a variety-specific predictor. Missing source rows are not converted to zero, and invalid or missing quantity values are retained with a quality status. See `arrival_price_market_date_alignment.csv`.

CEDA describes the data as sourced from AGMARKNET/DMI and provides a public quantity endpoint. Its terms disclaim accuracy warranties; treat this as a research source and retain snapshots for audit. MoSPI's Sub-National Accounts Committee also notes that price and quantity records are not necessarily paired at the same item granularity and that quantity reporting has quality limitations. Sources: [CEDA API documentation](https://api.ceda.ashoka.edu.in/documentation/), [CEDA data portal](https://ceda.ashoka.edu.in/data-portal/), [CEDA API terms](https://ceda.ashoka.edu.in/api-terms-conditions/), [MoSPI Sub-National Accounts Committee report](https://www.mospi.gov.in/sites/default/files/publication_reports/Sub-National-Accounts-Committee_Final_Report-16March_2020.pdf), [AGMARKNET daily data entry manual](https://www.agmarknet.gov.in/DailyDataEntry/UserManual.pdf), and [Data.gov.in variety-wise daily prices](https://data.gov.in/resource/variety-wise-daily-market-prices-data-commodity).

## Production information

Two official West Bengal final-estimate rows are present for Nadia onion:

| Reporting year | Area | Production | Derived yield | Season |
|---|---:|---:|---:|---|
| 2021–22 | 3.670 thousand hectares | 74.577 thousand tonnes | 20.3207 tonnes/hectare | Not specified in source table |
| 2022–23 | 3.655 thousand hectares | 74.330 thousand tonnes | 20.3365 tonnes/hectare | Not specified in source table |

The yield is calculated as thousand tonnes divided by thousand hectares; the scale factors cancel. It is marked derived and not source-reported in `supply_arrivals/production_supply_summary.csv`. The source table/page references and transcription verification are preserved there. These annual district records do not establish block-level output, crop calendar, or a longer production trend. The five blocks mentioned in a survey are not treated as a complete or current production geography.

Source documents: [West Bengal horticulture final estimates 2021–22 (PDF)](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/1352888335_1684762845.pdf), [West Bengal horticulture final estimates 2022–23 (PDF)](https://wbfpih.wb.gov.in/assets/user_uploads/directorate_fpi/622058725_1723626014.pdf).

## Large price-change cases

`large_price_change_event_arrivals.csv` contains the 131 Phase 4.3 rows flagged as at least 20% target-price movement relative to persistence: 12 one-day and 119 seven-day cases. The issue-year counts are 2011: 1, 2022: 8, 2024: 66, and 2025: 56. For each event, the audit selects only a same-label quantity observation strictly before the recorded issue date, plus the latest earlier observation at least seven days before that quantity date where available. It found at least one such retrospective record for 130 events and a two-point descriptive change for those 130.

These are not proven available-at-issue predictors: CEDA's historical API response does not expose original publication/availability timestamps, and snapshots were collected retrospectively. One event is from 2011, before the collected quantity years. Quantity data has no variety dimension or confirmed unit. Arrival changes therefore remain descriptive contextual information. No event causality is claimed. The descriptive correlation and direction counts in `research_assessment.json` are exploratory and should not be interpreted as evidence of predictive value.

## Weather geography and data alignment

The Phase 4.3 weather mapping record remains `unmapped`. NATMO's [Nadia District Planning Map Series metadata](https://www.geoportal.natmo.gov.in/dataset/nadia) describes administrative/block boundaries, but a validated downloadable block geometry was not obtained. The survey's five named onion blocks have uncertain vintage and ranking basis. No centroid or farm coordinate is invented, and a wholesale market is not used as an agricultural weather proxy. No Nadia weather observations or forecasts have been collected.

The `weather/` directory separates `historical_observations/` from `forecasts_as_issued/`; currently both contain no dataset. `weather/dataset_alignment_plan.json` sets required provenance fields and spatial constraints. Historical weather must not stand in for weather forecasts known at issue time. A future archived forecast feature must have an issue timestamp no later than the prediction issue timestamp and a valid date appropriate to the forecast horizon.

## Controlled experiments

Keep the existing persistence forecast as the research benchmark and Phase 4.3 price-only walk-forward model as the comparison. Future arms are:

- A: persistence baseline.
- B: existing price-only features.
- C: price plus arrivals only after unit, exact market, variety linkage, source availability time, and missingness rules are resolved. Current data does not qualify.
- D: price plus weather only after an agricultural production location and issue-time archived forecasts are validated. Current data does not qualify.
- E: combined supply and weather only if both C and D qualify independently.

Use identical chronological walk-forward splits, forecast horizons, targets, and metrics across arms. Fit transformations only on each training window, apply issue-time cutoffs to every feature, report per-series and aggregate MAE/RMSE/MAPE, and compare against persistence. Do not treat future observed weather as forecast weather or make causal claims from retrospective associations. No new model was trained in this phase.

## Reproduction and tests

- Run `./.venv/bin/python -m ml_engine.agriculture.nadia_supply_weather` to rebuild alignment and event reports from local snapshots.
- Run `./.venv/bin/python -m pytest -q tests/test_nadia_supply_weather.py` for the focused validation suite.
- The collector is opt-in: use `--collect` to request data. It retries rate limits/server errors and splits capped date windows; failed responses are not written as source snapshots.

See `supply_arrivals/collection_manifest.json`, `market_arrival_coverage.csv`, `production_supply_summary.csv`, `large_price_change_event_arrivals.csv`, `research_assessment.json`, and `weather/dataset_alignment_plan.json` for machine-readable detail.

## Phase 4.5 update

The arrival-unit, reporting completeness, exact price alignment, and publication-time qualification follow-up is documented in [Nadia supply data qualification](nadia_supply_data_qualification.md). The new reports use a separate immutable, content-addressed qualification bundle; they do not replace the Phase 4.4 source snapshots or normalized research data.
