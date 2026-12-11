# Nadia onion market intelligence: Phase 4.7

This is a research-only analysis of the 24 exact Nadia onion market/variety series marked `suitable_for_historical_visualization` in the Phase 4.2 qualification output. It reads `research/west_bengal/pilots/nadia_onion/historical_observations.csv`, `descriptive_readiness.csv`, and `conflicting_observations.csv`. It does not alter those inputs, forecasting experiments, production datasets, model artifacts, APIs, or frontend behavior.

## Method

- Select exact `(Market, Variety)` pairs from the descriptive qualification file only. This run selected 24 series across 12 exact market labels and 6 exact varieties.
- Drop exact duplicate source records. For any date/market/variety key with multiple distinct source records, exclude every variant. The 86 recorded conflict keys (172 rows) are retained in the source conflict file and excluded from analysis. No variants are selected, averaged, or otherwise resolved.
- Use a valid modal price only when it is positive and `Min_Price <= Modal_Price <= Max_Price`. This run found no further invalid price rows among the selected series.
- Preserve exact market and variety labels. In particular, `APMC` labels remain separate from similarly named non-APMC labels.
- Report modal prices in INR per quintal. Series statistics use the observed records; their means are not daily averages because reporting intervals differ.
- Consecutive-observation changes are the difference from the previous valid observation in the same exact series. Each change includes elapsed calendar days; no missing prices are filled, and no change is called a daily change unless the dates are one day apart.
- Monthly and yearly tables contain only observed periods and include observation counts. Month-of-year summaries are marked supported only when all 12 months each have observations in at least three distinct year-month periods and across at least three years.
- Market comparisons are restricted to the same exact variety and exact matched observation dates. All pairs with at least one matched date are reported. Descriptive ranking eligibility requires 12 matched dates spanning 90 calendar days. Median price ranking cohorts are selected within exact variety from the largest set of markets sharing a common calendar window, with at least 12 observations and 90 days for every member.
- Volatility summaries report both price-level dispersion and unannualized changes between consecutive observations. Gaps can span several calendar days, so change dispersion is not interpreted as daily volatility.

## Current run

Analysis date: 2026-12-11. The analysis retained 15,545 valid, conflict-free observations dated 2008-02-05 through 2026-12-08. It calculated 27 exact same-variety market pairs with at least one matched date; 12 met the stronger comparison threshold. Ten series were eligible for within-variety, common-window rankings across Local, Nasik, Onion, and Other cohorts. Seven exact series met the repeated month-of-year support rule.

The generated [research summary](../research/west_bengal/pilots/nadia_onion/market_intelligence/research_summary.md) reports per-variety comparison leaders, matched-date differences, seasonal median ranges, coverage limitations, and exact cohort windows. These describe the collected sample and do not establish causal drivers, future price direction, or the best market to buy from.

## Outputs

The dedicated output directory is `research/west_bengal/pilots/nadia_onion/market_intelligence/`:

- `market_series_summary.csv`, `market_summary.csv`, `variety_summary.csv`
- `price_changes.csv`, `monthly_price_summary.csv`, `yearly_price_summary.csv`, `month_of_year_patterns.csv`, `seasonal_patterns.csv`
- `market_comparisons.csv`, `matched_market_dates.csv`, `historical_rankings.csv`
- `volatility_report.csv`, `repeated_price_levels.csv`
- `observation_coverage.csv`, `missing_observation_intervals.csv`
- `research_summary.md`, `research_summary.json`, `analysis_manifest.json`
- `visualizations/`: historical trends, monthly median comparisons, price distributions, matched-date market comparisons, price-change volatility, and observation coverage

Every CSV includes the source dataset name and analysis date. The analysis manifest records SHA-256 hashes for the historical observations, qualification table, and conflict table, plus the generated outputs.

Rebuild the research reports and PNG charts with:

```bash
./.venv/bin/python -m ml_engine.agriculture.nadia_market_intelligence
```

Use `--no-plots` to regenerate only tables and text/JSON reports.

## Limits

Observation gaps mean no record in the local dataset; they do not imply zero prices, unchanged prices, or market closure. Comparisons cannot control for transport cost, transaction size, grade/quality differences not represented by the source fields, or market access. Historical month patterns may not recur. This phase uses price data only: CEDA arrivals remain descriptive-only with unverified units and no historical publication timestamps, and Nadia weather remains unmapped. No forecast or production integration is introduced.
