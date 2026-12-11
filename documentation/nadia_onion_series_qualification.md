# Nadia–Onion market series qualification

This research-only audit qualifies the 28 exact market/variety series in `research/west_bengal/pilots/nadia_onion/`. It does not alter production data, model artifacts, registry selections, or APIs.

Regenerate all CSV and JSON reports with:

```bash
.venv/bin/python -m ml_engine.agriculture.market_series_qualification
```

## Rules

- `Market` and `Variety` labels are exact group keys. Similar names such as `Nadia` and `Nadia APMC` are surfaced for review and never combined.
- The locally published observations have already had exact duplicate JSON records removed. `duplicate_analysis.csv` uses the retained source multiplicities to report extra source rows.
- A date/market/variety key with multiple distinct source records is considered conflicted. Every variant remains in `conflicting_observations.csv`; all variants are excluded from predictive source and target pairs. No price is selected or averaged.
- A valid price has a positive modal price and `Min_Price <= Modal_Price <= Max_Price`.
- Descriptive readiness requires at least 12 valid conflict-free observations over at least 90 days. This supports a historical visualization only; it is not a forecasting claim and does not require weather mapping.
- Each horizon requires an exact observation at source date plus 1 or 7 calendar days in the same exact series. No interpolation or forward fill is used. The existing 70/15/15 chronological split helper is applied to exact-target rows, with horizon-crossing rows purged at validation/test boundaries. Eligibility requires at least 30 rows in each split after purge, 10 target months, and 2 target years. These are screening thresholds for controlled experiments, not evidence of model skill.
- The freshness column is calculated relative to the date the report is generated. Gaps describe reporting intervals and do not prove a market stopped operating.

## Results from the current local dataset

- 28 exact series reviewed; 24 meet the descriptive visualization screen.
- 9 meet the one-day screen and 9 meet the seven-day screen. They are eligible only for controlled research experimentation, not production. Weather-based experiments remain ineligible because no production-location coordinate has been verified.
- All 86 conflicting keys contain distinct price signatures. Their variants remain preserved and excluded from predictive pairs. Exact duplicate API records are analyzed separately and do not justify resolving a conflict.
- All 28 series have at least one reporting interval with missing calendar dates. The detailed report classifies gaps by duration and does not interpret them as market closure. Several exact labels have an `APMC`/non-`APMC` name counterpart; they remain separate.
- Four series do not meet the descriptive screen, generally because the exact label/variety combination is too recent or has too little history. Nineteen series remain flagged by the prior coarse continuity review; this new audit reports exact gap and recency measurements for all 28.

## Weather mapping

The West Bengal Food Processing Industries Survey names Karimpur-I, Chapra, Krishnaganj, Nakashipara, and Krishnagar-I as Nadia onion-growing blocks. Its survey vintage and ranking basis are not established. NATMO's Nadia District Planning Map Series metadata describes geographic features and administrative/block boundaries, but a validated downloadable block geometry was not acquired for this audit. No block centroid, farm coordinate, wholesale market point, or weather station is asserted. NASA POWER grid coordinates are therefore intentionally left unset; a grid point cannot be chosen without a defensible agricultural coordinate. See `weather_mapping_investigation.json`.

## Reports

`series_level_coverage.csv`, `missing_date_continuity.csv`, `conflict_investigation.csv`, `duplicate_analysis.csv`, `market_label_transitions.csv`, `descriptive_readiness.csv`, `horizon_1_day_readiness.csv`, `horizon_7_day_readiness.csv`, `weather_mapping_investigation.json`, and `final_qualification_summary.json` are regenerated directly from the locally stored historical observations and duplicate report.
