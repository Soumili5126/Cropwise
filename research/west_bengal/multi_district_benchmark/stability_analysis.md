# Stability analysis

Persistence win rates are calculated for every exact district/market/variety series-window. Review per-window and district-window metrics with pooled scores.

- Hooghly 1-day: persistence MAE win rate 100.0% (12/12).
- Hooghly 7-day: persistence MAE win rate 100.0% (12/12).
- Nadia 1-day: persistence MAE win rate 100.0% (6/6).
- Nadia 7-day: persistence MAE win rate 100.0% (6/6).

## First and last window MAE

- Hooghly 1-day: MAE 110.45 in W01 (2024-11-11 to 2025-01-09) and 13.41 in W06 (2025-09-07 to 2025-11-05); intermediate windows are available in `district_window_metrics.csv`.
- Hooghly 7-day: MAE 564.18 in W01 (2024-11-11 to 2025-01-09) and 50.61 in W06 (2025-09-07 to 2025-11-05); intermediate windows are available in `district_window_metrics.csv`.
- Nadia 1-day: MAE 69.23 in W01 (2024-11-11 to 2025-01-09) and 47.14 in W06 (2025-09-07 to 2025-11-05); intermediate windows are available in `district_window_metrics.csv`.
- Nadia 7-day: MAE 395.65 in W01 (2024-11-11 to 2025-01-09) and 110.29 in W06 (2025-09-07 to 2025-11-05); intermediate windows are available in `district_window_metrics.csv`.

`freshness_gap_analysis.csv` joins per-series win rates to recency and reporting intervals. These data are descriptive and too sparse for causal attribution.
