# Nadia vs Hooghly Onion baseline benchmark

Common historical evaluation cutoff: 2025-11-05. Six synchronized 60-day windows cover 2024-11-11 through 2025-11-05.

## Shared methodology

Both districts were reevaluated from source observations after provenance verification. Data were truncated at the common cutoff before selection and scoring. Series are keyed by district plus exact market and variety labels. Conflicted keys and invalid prices are excluded; targets must exist exactly one or seven calendar days after the origin.

Nadia Phase 4.3 used the final chronological test partition split into three expanding windows; Hooghly Phase 4.10 used six 60-day windows in a later period. This benchmark changes both to the same six calendar windows, at least 50 embargo-safe training pairs per origin, at least 10 test pairs per window, and the same target embargo. Existing model scores were not reused.

Common screens: freshness <=30 days at common cutoff and each window start; largest historical reporting interval <=60 days; at least 100 conflict-free observations; at least 50 eligible train pairs at every origin; at least 10 exact targets in every window. Test scores do not affect selection.

## Selection

- Nadia, 1-day: reviewed 9 qualified series; selected 1.
  - Karimpur / Nasik.
- Nadia, 7-day: reviewed 9 qualified series; selected 1.
  - Karimpur / Nasik.
- Hooghly, 1-day: reviewed 10 qualified series; selected 2.
  - Champadanga / Nasik.
  - Kalipur / Nasik.
- Hooghly, 7-day: reviewed 10 qualified series; selected 2.
  - Champadanga / Nasik.
  - Kalipur / Nasik.

Every exclusion reason is recorded in `series_selection.csv`; candidate window statuses are in `window_eligibility.csv`.

## Metrics

- Hooghly 1-day persistence (pooled_within_district): n=472, MAE=44.81, RMSE=95.53, MAPE=1.89%.
- Hooghly 1-day training_median (pooled_within_district): n=472, MAE=707.20, RMSE=833.70, MAPE=36.72%.
- Hooghly 7-day persistence (pooled_within_district): n=471, MAE=205.20, RMSE=338.18, MAPE=8.72%.
- Hooghly 7-day training_median (pooled_within_district): n=471, MAE=727.60, RMSE=860.26, MAPE=37.47%.
- Nadia 1-day persistence (pooled_within_district): n=169, MAE=73.96, RMSE=134.01, MAPE=2.98%.
- Nadia 1-day training_median (pooled_within_district): n=169, MAE=683.00, RMSE=980.83, MAPE=24.34%.
- Nadia 7-day persistence (pooled_within_district): n=158, MAE=235.76, RMSE=354.28, MAPE=9.98%.
- Nadia 7-day training_median (pooled_within_district): n=158, MAE=671.88, RMSE=956.99, MAPE=24.88%.
- ALL 1-day persistence (equal_weighted_series_mean): n=641, MAE=54.76, RMSE=108.34, MAPE=2.27%.
- ALL 1-day training_median (equal_weighted_series_mean): n=641, MAE=698.67, RMSE=881.96, MAPE=32.57%.
- ALL 7-day persistence (equal_weighted_series_mean): n=629, MAE=215.83, RMSE=344.11, MAPE=9.16%.
- ALL 7-day training_median (equal_weighted_series_mean): n=629, MAE=708.02, RMSE=890.29, MAPE=33.25%.
- Nadia 1-day persistence (equal_weighted_series_mean): n=169, MAE=73.96, RMSE=134.01, MAPE=2.98%.
- Nadia 1-day training_median (equal_weighted_series_mean): n=169, MAE=683.00, RMSE=980.83, MAPE=24.34%.
- Nadia 7-day persistence (equal_weighted_series_mean): n=158, MAE=235.76, RMSE=354.28, MAPE=9.98%.
- Nadia 7-day training_median (equal_weighted_series_mean): n=158, MAE=671.88, RMSE=956.99, MAPE=24.88%.
- Hooghly 1-day persistence (equal_weighted_series_mean): n=472, MAE=45.16, RMSE=95.51, MAPE=1.91%.
- Hooghly 1-day training_median (equal_weighted_series_mean): n=472, MAE=706.50, RMSE=832.52, MAPE=36.69%.
- Hooghly 7-day persistence (equal_weighted_series_mean): n=471, MAE=205.87, RMSE=339.02, MAPE=8.75%.
- Hooghly 7-day training_median (equal_weighted_series_mean): n=471, MAE=726.09, RMSE=856.95, MAPE=37.43%.

Pooled metrics and equal-weighted series means are both reported.

## Stability and limits

- Hooghly 1-day persistence won MAE in 12/12 series-windows.
- Hooghly 7-day persistence won MAE in 12/12 series-windows.
- Nadia 1-day persistence won MAE in 6/6 series-windows.
- Nadia 7-day persistence won MAE in 6/6 series-windows.

The common cutoff is historical: Nadia's previously qualified candidate series end on 2025-11-05 and are stale relative to the 2026 analysis date. Hooghly's newer APMC observations are excluded to keep test dates synchronized; by the common cutoff, those exact APMC labels had too few observations to qualify. This is a fair historical comparison but not a contemporaneous test of current market regimes.

The benchmark contains only three selected exact series over one year. Reporting-gap and freshness ranges are limited, and their relation to errors is descriptive. MAPE can be unstable near zero. Results support a broader research benchmark but do not establish production readiness.
