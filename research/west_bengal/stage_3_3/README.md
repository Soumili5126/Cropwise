# Stage 3.3: causal feature qualification and chronological readiness

Status: **evaluation deferred; no model was fit or scored**. This audit does not change production forecasts or select features based on the already inspected Stage 3.1 holdout. It records what is needed to perform the requested experiment honestly; it is not a new validation or final test result.

## Evidence and feature decisions

`feature_qualification.csv` records candidate-by-candidate decisions and the missing availability evidence. The audit reviewed the completed Stage 3.1 and Stage 3.2 results, the existing feature engineering and weather feature code, and the local weather and Nadia arrival qualification documents. Hashes of the Stage 3.1 source manifest inputs, Stage 3.1 result files, Stage 3.2 report and summary, and the principal weather/arrival qualification documents are recorded in `source_hashes.json`; source snapshots are validated by the existing research loader. A retrospective collection timestamp or current file hash is not proof of original publication time or historical revision status.

| Candidate | Decision | Evidence and limitations |
| --- | --- | --- |
| Weekday/month | Conditionally eligible | Deterministically known given a verified issue timestamp; requires no observed external values. A calendar feature alone cannot establish the price baseline's availability. |
| Lagged modal price, rolling statistics, historical seasonal price | Not qualified for strict issue-time replay | Exact labels and historical dates are present, but original row-level publication and revision timestamps are not verified. A row dated before issue is not itself proof it was available then. |
| Market arrivals | Not qualified | Nadia CEDA source has unknown per-record units/conversions, no variety, and no original publication or revision time; 2023 was not collected. Exact date/market overlaps are descriptive only. |
| Weather observations and forecasts | Not qualified | The retained Kolkata grid point is not a mapped district production location; Nadia research has no validated production-region mapping or archived as-issued forecast dataset. Backfilled weather can be revised and is acquired after historical issue times. |
| Other market prices | Not qualified | Exact source identity and issue-time publication/revision availability for a cross-market relationship are not established. |
| Festival and annual production indicators | Not qualified | Historical as-announced local festival applicability and production-estimate release/revision times are not validated. |

No unavailable source is replaced with zero, an interpolated price, a similarly named market, a Kolkata weather proxy, or a later-revised value. The existing timestamp gate in this audit requires a timezone-aware evidence-backed availability time no later than the issue time and verified geographic mapping; it does not assert that the current sources provide those fields.

## Population and chronological boundary check

`eligibility.csv` preserves all 44 previously evaluated exact district/commodity/market/variety/grade/horizon combinations for Nadia, Hooghly and Purba Bardhaman onion. Kolkata and bounded samples are excluded. It reports conflict-free valid observations and descriptive exact-target pair counts whose target falls **after the final target in that same series and horizon's Stage 3.1 holdout**. This does not turn those pairs into a fresh issue-time validated test: Stage 3.2 examined the old holdout, and the present retrospective snapshots do not establish what was published at each historical origin.

There are 16 one-day and 21 seven-day such pairs across 17 series-horizon combinations, with at most 4 and 7 respectively in any single series-horizon. These are counts of available retrospective source records, not qualified or independent final forecasts. No group reaches the prespecified provisional minimum of 15 final pairs, even before publication-time and revision requirements are applied. No series is approved for a Stage 3.3 final evaluation.

## Evaluation plan and boundaries

`config.json` records the candidate models, horizons, proposed minimum pair counts, metrics and isolation policy. A final start/end date is deliberately **not assigned**: no qualified dataset currently supports a genuine later final test. On future acquisition, freeze a dated protocol and source hashes before fitting, verify exact-series source and issue-time availability, define nonoverlapping chronological training/validation/final periods later than the inspected period, embargo labels crossing a boundary, and compare all four methods on identical observed origins. Reserve the final period from feature/model selection. Persistence and training median require qualified observed prices; a seasonal baseline requires its specified historical input; XGBoost requires qualified causal features. Score MAE, RMSE, MAPE excluding zero actuals, counts, per-series and pooled results, validation windows and an explicitly outcome-selected large-change subset. Minimum sizes are research conventions and need reassessment against the future dataset.

Since those preconditions are not met, this directory intentionally contains **no forecast-level predictions or model metrics**. No feature demonstrates a reproducible improvement over persistence in this stage. Historical Stage 3.1/3.2 figures are exploratory evidence, not a new untouched test, and cannot be used to promote a model.

## Reproduction and isolation

Files: `config.json`, `feature_qualification.csv`, `eligibility.csv`, `source_hashes.json`, and this report. To rerun the read-only audit without overwriting these files, call `run` with a new nonexistent directory, e.g. `python -c "from pathlib import Path; from ml_engine.research.causal_feature_audit import run; run(Path('/tmp/cropwise-stage33-audit'))"`. The source loader validates its allowlisted manifests and the audit checks hashes recorded in Stage 3.1. No production registry, prediction API, model artifact, cleaned production data, or protected source snapshot is modified.
