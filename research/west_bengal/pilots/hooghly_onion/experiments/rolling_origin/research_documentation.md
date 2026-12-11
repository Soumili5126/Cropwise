# Hooghly–Onion rolling-origin baseline evaluation

Analysis date: 2026-12-11. Research only; no production integration.

## Design

Series labels are fixed from the Phase 4.9 selected-series report. Target-date windows are non-overlapping 60-day calendar blocks beginning 2026-01-01; the last block is truncated at the input cutoff. The training history expands after each forecast origin.

Targets require an exact observation at origin plus one or seven calendar days. Conflicted date/market/variety keys are excluded. For each forecast, training pairs are restricted to labels ending earlier than the evaluation origin minus the horizon, which provides the horizon embargo. Persistence uses the modal price at the exact origin. The median baseline is recalculated from eligible historical training-pair origin prices only.

A window is reported as ineligible if its freshness, exact pair count, or minimum embargo-safe training count fails the configured rule. See `window_eligibility.csv` for every series/horizon/window, including skipped windows and reasons.

## Aggregate scores

- 1-day persistence: n=637, MAE=72.00, RMSE=142.77, MAPE=2.97%.
- 1-day training_median: n=637, MAE=1031.92, RMSE=1510.31, MAPE=29.99%.
- 7-day persistence: n=626, MAE=196.66, RMSE=325.24, MAPE=7.53%.
- 7-day training_median: n=626, MAE=1078.28, RMSE=1539.26, MAPE=31.96%.

## Stability

`stability_by_window.csv` compares methods per non-overlapping test window and exact series. `stability_by_series.csv` summarizes the fraction of evaluated windows in which persistence has lower error. Aggregate wins do not imply wins in each window or series.

- 1-day Champadanga APMC / Nasik: persistence wins MAE in 6/6 windows.
- 1-day Pandua APMC / Dry F.A.Q.: persistence wins MAE in 6/6 windows.
- 1-day Sheoraphuly APMC / Nasik: persistence wins MAE in 6/6 windows.
- 7-day Champadanga APMC / Nasik: persistence wins MAE in 5/6 windows.
- 7-day Pandua APMC / Dry F.A.Q.: persistence wins MAE in 5/6 windows.
- 7-day Sheoraphuly APMC / Nasik: persistence wins MAE in 6/6 windows.

### Period changes

- 1-day persistence pooled MAE was 40.62 in W01 and 118.42 in W06; window-level scores are in `horizon_window_metrics.csv`.
- 7-day persistence pooled MAE was 103.32 in W01 and 313.00 in W06; window-level scores are in `horizon_window_metrics.csv`.

## Limits

MAPE can be unstable near zero. Only observed target dates are scored; no missing price is imputed. Error distributions and large errors describe the test data and do not establish causes. Recent histories cover roughly one year, limiting seasonal generalization. No weather, arrivals, or complex models are used.
