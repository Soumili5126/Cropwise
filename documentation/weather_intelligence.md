# Weather and rainfall intelligence (experimental)

This module collects daily weather for research and data-quality review. It is independent of the mandi price pipeline and production prediction models. Its initial location, `kolkata_city_reference`, is a city-point grid reference. It is not a Kolkata district average, a production-area measurement, or a wholesale-market observation. The location catalog leaves production-region and market mappings empty until they can be supported by explicit metadata.

## Source selection

NASA POWER's daily point API is the first source because it provides a self-serve historical series, supports the required daily meteorological variables, and worked in an unauthenticated sample request during implementation. The API documents daily data availability from 1981 to near-real-time and supports requests in UTC. POWER values are gridded meteorological analysis/reanalysis, not a local station gauge. Its meteorological grid is roughly 0.5 by 0.625 degrees (about 50 km); observations represent a grid-cell estimate. Near-real-time meteorology may be revised after roughly two to three months. The client makes small date-range requests and uses bounded retry for transient failures; avoid repeated high-volume requests and respect HTTP 429 responses.

IMD publishes APIs for current weather, forecasts, and rainfall products. Its API documentation describes client IP whitelisting, so it is not as immediately reproducible for an unconfigured local collector. A future source adapter can be added when access and historical coverage are confirmed. No source values should be called station observations unless the source supports that description.

Sources: [NASA POWER Daily API](https://power.larc.nasa.gov/docs/services/api/temporal/daily/), [NASA POWER API tutorial and resolution notes](https://power.larc.nasa.gov/docs/tutorials/service-data-request/api/), [NASA POWER data FAQ](https://power.larc.nasa.gov/docs/faqs/data/), and [IMD API documentation](https://mausam.imd.gov.in/imd_latest/contents/api.pdf). Cite NASA POWER and its API version when redistributing derived work; see [NASA POWER referencing guidance](https://power.larc.nasa.gov/docs/referencing/).

## Fields and collection

The collector requests daily corrected precipitation (`PRECTOTCORR`, mm/day), mean/minimum/maximum 2 m temperature (`T2M`, `T2M_MIN`, `T2M_MAX`, °C), 2 m relative humidity (`RH2M`, %), and 10 m wind speed (`WS10M`, m/s). It records both the requested point and the returned grid coordinates, source/API version, collection and availability timestamps, quality status, missing-variable list, and validation flags. POWER fill values become missing values; they are never replaced by zero. Out-of-range values are retained for traceability and marked invalid.

Run a small validation-only request:

```bash
python -m ml_engine.weather.collector --location-id kolkata_city_reference \
  --start-date 2025-01-01 --end-date 2025-01-07 --dry-run
```

Collect and publish a historical range:

```bash
python -m ml_engine.weather.collector --location-id kolkata_city_reference \
  --start-date 2025-01-01 --end-date 2026-11-27
```

Raw responses are retained under `datasets/weather/raw/`. The merged daily table and collection quality report are atomically published under `datasets/weather/processed/`. Re-running an overlapping range replaces those location/date keys, making refreshes idempotent. The collector does not write under the production price dataset or change model inputs.

## Past-only features and price experiment

`build_past_weather_features` calculates trailing 7-day and 30-day rainfall totals and trailing means for temperature, humidity, and wind. A row is eligible only when its observation date is strictly before the forecast issue date, its quality status is valid or partial, and its `available_at_utc` timestamp is no later than the issue timestamp. This also excludes historical values fetched after a simulated forecast issue time, preventing retrospective data-availability leakage. Missing values stay missing and observed-day counts accompany the aggregates.

`analyze_weather_price_correlations` is an opt-in exploratory utility. It requires an explicit crop + exact market + variety to weather-location mapping and compares aligned price labels with past-only weather features. It reports Pearson and Spearman associations with sample counts; it does not claim causality or control for confounding, and it is not connected to production prediction.

## Limitations and next steps

One city grid point cannot represent all farms or markets in a district. POWER rainfall is a gridded estimate and may differ from local gauges. Coverage, freshness, and missing dates are reported rather than silently imputed. Before expanding this experiment, curate separate weather-observation, production-region, and wholesale-market identifiers; document evidence for each relationship; compare POWER against available local station measurements; and review source attribution requirements. Keep any future price association analysis out of production until independently validated.
