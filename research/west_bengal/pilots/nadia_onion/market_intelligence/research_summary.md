# Nadia onion market intelligence (historical research)

Analysis date: **2026-12-11**  
Source dataset: `historical_observations.csv` (SHA-256 `beafbc6c41cd7846e1340f49ae3983a1d9e718c3daeed6023ec075f33f0ce3e6`)  
Qualified series analyzed: **24** across **12 exact market labels** and **6 exact varieties**.  
Conflict-free observations: **15545**, from **2008-02-05** to **2026-12-08**.

All modal prices are reported in INR per quintal. Summaries preserve exact market and variety labels. The existing qualification file selects only series approved for historical visualization; conflicted date/market/variety keys and invalid price triplets are excluded.

## Historical summary

See `market_series_summary.csv` for each exact series. Means and medians describe observed records; they are not daily averages and are sensitive to the observed reporting cadence.

## Same-variety market comparisons

Computed **27** exact-market pairs with at least one matched observation date; **12** have at least 12 matched dates over 90 or more calendar days. For each variety, the largest absolute median gap among eligible exact-date pairs was:

- Nasik: Bethuadahari APMC minus Nadia APMC = INR 150.00/quintal on 128 matched dates (2025-11-05 to 2026-12-07).
- Other: Chakdah APMC minus Kalyani APMC = INR -225.00/quintal on 24 matched dates (2025-11-10 to 2026-10-26).

`market_comparisons.csv` reports all matched-date differences and counts. A lower historical price does not establish the best market to buy from.

## Comparable-period rankings

**10** series meet the common-window ranking criteria. Rankings are only within the same exact variety and its common calendar window, and are not market recommendations.

### Highest median modal price within each comparable variety cohort

- Local: Bethuadahari APMC, INR 1575.00/quintal, n=50, 2026-03-25 to 2026-09-06.
- Nasik: Bethuadahari APMC, INR 2900.00/quintal, n=238, 2025-11-05 to 2026-12-07.
- Onion: Chakdah APMC, INR 2650.00/quintal, n=35, 2026-05-05 to 2026-08-26.
- Other: Ranaghat, INR 2300.00/quintal, n=2533, 2014-10-20 to 2025-03-07.

### Lowest median modal price within each comparable variety cohort

- Local: Karimpur APMC, INR 1500.00/quintal, n=54, 2026-03-25 to 2026-09-06.
- Nasik: Nadia APMC, INR 2800.00/quintal, n=162, 2025-11-05 to 2026-12-07.
- Onion: Kalyani APMC, INR 2200.00/quintal, n=34, 2026-05-05 to 2026-08-26.
- Other: Chakdah, INR 2100.00/quintal, n=2108, 2014-10-20 to 2025-03-07.

## Volatility and consistency

Volatility uses unannualized changes between consecutive observations. The interval can span multiple calendar days, so these values are not daily volatility estimates.

Highest volatility among comparable-window eligible series (standard deviation of consecutive-observation price changes):

- Local: Bethuadahari APMC, change standard deviation INR 296.77/quintal, n=50, 2026-03-25 to 2026-09-06.
- Nasik: Bethuadahari APMC, change standard deviation INR 242.51/quintal, n=238, 2025-11-05 to 2026-12-07.
- Onion: Kalyani APMC, change standard deviation INR 406.78/quintal, n=34, 2026-05-05 to 2026-08-26.
- Other: Ranaghat, change standard deviation INR 262.31/quintal, n=2533, 2014-10-20 to 2025-03-07.

Lowest median absolute change among comparable-window eligible series:

- Local: Karimpur APMC, median absolute change 6.67% between observations, n=54.
- Nasik: Nadia APMC, median absolute change 2.22% between observations, n=162.
- Onion: Kalyani APMC, median absolute change 0.00% between observations, n=34.
- Other: Chakdah, median absolute change 0.00% between observations, n=2108.

Highest observation coverage in each comparable cohort:

- Local: Karimpur APMC, 32.53% of common-window calendar dates observed, n=54.
- Nasik: Bethuadahari APMC, 59.80% of common-window calendar dates observed, n=238.
- Onion: Chakdah APMC, 30.70% of common-window calendar dates observed, n=35.
- Other: Ranaghat, 66.80% of common-window calendar dates observed, n=2533.

## Monthly, yearly and seasonal patterns

Monthly summaries contain 894 observed exact-series/calendar-month rows; yearly summaries contain 108 observed exact-series/calendar-year rows. Missing periods are omitted, never filled. **7** exact series have all 12 calendar months supported by at least three distinct year-month periods across three or more years. Their historical month-of-year median ranges were:

- Bethuadahari | Dry F.A.Q.: lowest median in May, highest in Nov, range INR 3100.00/quintal.
- Chakdah | Other: lowest median in Apr, highest in Oct, range INR 2500.00/quintal.
- Kalyani | Onion: lowest median in Apr, highest in Nov, range INR 2000.00/quintal.
- Karimpur | Nasik: lowest median in May, highest in Nov, range INR 2275.00/quintal.
- Nadia | Nasik: lowest median in Apr, highest in Jan, range INR 2725.00/quintal.
- Nadia | Other: lowest median in Apr, highest in Nov, range INR 2600.00/quintal.
- Ranaghat | Other: lowest median in Apr, highest in Nov, range INR 2625.00/quintal.

These are observed historical patterns only and do not establish causes or guarantee recurrence.

## Coverage and gaps

Across the analyzed exact series, the largest inside-series missing-date count is **4825**. Missing dates mean no observation in this dataset; they are not unchanged prices, zero prices, or proof a market was closed. See `observation_coverage.csv` and `missing_observation_intervals.csv`.

## Arrivals and weather

This analysis uses prices only. CEDA arrivals remain descriptive-only with unknown units and unavailable publication timestamps. No arrival values or weather data were used.

## Visualizations

See `visualizations/` for historical price trends, monthly median comparisons, price distributions, matched-date comparisons, volatility, and observation counts. All figures are historical research charts, not forecasts.

## Reproducibility and limitations

Rebuild with `./.venv/bin/python -m ml_engine.agriculture.nadia_market_intelligence`. Input hashes and output list are recorded in `analysis_manifest.json`. Different series have uneven reporting windows and gaps; market prices are not adjusted for transport, quality outside the source grade field, transaction size, or market access. No causal or future-price claim is made.
