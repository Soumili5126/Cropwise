# Multi-district expansion: initial architecture assessment

Status: **Stage 1 assessment in progress; expansion not implemented.** This is not an approval of any additional forecasting series. Counts below describe local artifacts inspected on 2026-12-15, not current live-source availability.

## Findings

- The existing collection client supports district filters, but the refresh pipeline and cleaned crop files are scoped to Kolkata. The cleaned files do not contain state or district columns. Feature grouping and prediction lookup currently use commodity, exact market and variety, without district identity.
- The current model registry selects a strategy by crop and horizon. It does not independently resolve a district and exact series. Existing Kolkata persistence forecasts can return stale results with a warning; this differs from the proposed strict qualification gate. Backward compatibility and the new gate therefore require explicit separation.
- The existing research observation and readiness APIs already isolate approved Nadia, Hooghly and Purba Bardhaman onion artifacts from production forecasting. They should be reused as evidence, not promoted into production data. Research availability and eligibility are not model approval.
- Local Kolkata cleaned potato, tomato and onion files contain 9, 12 and 16 rows respectively, each with a latest observation of 2026-11-26. These small local snapshots are not evidence that individual series pass the proposed qualification gates.
- The research onion observation files contain 15,791 Nadia rows (latest 2026-12-08), 11,100 Hooghly rows (latest 2026-12-10), and 14,146 Purba Bardhaman rows (latest 2026-12-10). Dates are read from `arrival_date_iso`. These are district-wide maxima, not proof of freshness or eligibility for every exact series. Conflict artifacts and source provenance must be checked per series.
- The current API catalog derives commodities from the registry and markets and varieties from Kolkata crop files. The frontend holds the current selection in React state. Monitoring records are not district-aware. The district research explorer already provides a separate read-only API.
- Existing preprocessing aggregates some same-key conflicts. The expansion must preserve conflict evidence and cannot treat aggregate rows as conflict-free without checking source quality reports.

## Implementation plan

1. Audit all target district/commodity sources and existing tests. Define an explicit allowlisted dataset manifest and per-series qualification rules, with unknown evidence failing closed. Generate all 24 district/commodity availability entries without treating missing evidence as zero observations.
2. Reuse the collection client in an isolated district-aware acquisition path. Preserve source responses, exact labels, grade and conflicts; validate district scope before publishing. Do not promote research artifacts without provenance and compatibility checks.
3. Add independent chronological per-series evaluation and exact-series registry resolution. Retain existing Kolkata registry entries and model artifacts unchanged; require explicit approval before enabling new series. Never use the final test period for selection.
4. Extend prediction and discovery APIs with a documented legacy Kolkata default, fail closed for explicit unsupported districts, and avoid exposing paths. Maintain research-only and historical-only distinctions.
5. Add dependent frontend selectors and coverage displays, then extend monitoring with district identity. Test each stage and run the existing and new suites before claiming completion.

## Remaining work

The complete repository audit, availability catalogue, qualification implementation, district-aware evaluation, registry and prediction changes, API, frontend, monitoring, tests and remaining requested documentation are not yet complete. No new district forecasts are enabled by this assessment. No model artifact, registry selection, evaluation report or final test dataset has been changed.
