# Research Readiness: Evidence and Status Definitions

The Research Readiness API is a read-only evidence summary for approved Nadia–Onion, Hooghly–Onion, and Purba Bardhaman–Onion artifacts. It does not calculate new forecasts, change the model registry, or expose raw snapshots. Its endpoint is `GET /api/research/readiness/`; the response validates curated fields and returns `not_assessed` when an approved artifact is missing or invalid.

## Independent dimensions

Each district is assessed separately across source provenance/integrity, historical coverage, current freshness, reporting continuity, forecasting research eligibility, out-of-sample evaluation, performance stability, and production integration. A positive value on one dimension does not imply a positive value on another. Exact market and variety labels remain separate.

Series rows also expose freshness, a data-quality label, historical coverage, one-day and seven-day eligibility, out-of-sample status, stability, available experiment metrics, evidence references, and limitations. Metrics appear only where connected experiment summaries provide them. Missing series evidence is shown as not assessed or as an explicit limitation.

## Status meanings

| Status | Meaning in this view |
| --- | --- |
| `not_assessed` | The approved evidence is missing, invalid, or insufficient to assign the dimension. |
| `research_only` | The work remains an isolated research pilot and has no production integration evidence. |
| `data_eligible` | The connected source artifact explicitly passes the relevant historical or research-data screen. It does not establish forecast skill. |
| `experiment_completed` | An approved out-of-sample experiment artifact exists for the district or series. This does not establish stable performance. |
| `requires_more_evidence` | Freshness, continuity, provenance, repeated performance, or another required evidence dimension remains insufficient. |
| `ready_for_production_evaluation` | Requires repeated recent out-of-sample evidence, stable performance, data governance, monitoring, and documented operational review. The dashboard does not infer this status from eligibility. |
| `production_integrated` | Requires explicit production registry and monitoring evidence for the exact district/market/variety. Research eligibility alone cannot set it. |

Freshness uses a 30-day descriptive screen. That threshold is an assessment convention, not a claim about the source's publication schedule. District-level current freshness is distinct from per-series freshness. Historical qualification reports are not recomputed by the API.

## Current interpretation and limitations

The response is an evidence triage display, not a single score or approval gate. Nadia's exact-series qualification detail is limited by the fields available in its connected summary artifacts. Hooghly's rolling-origin report provides aggregate evidence, while the readiness endpoint may lack exact-series metric rows from its retained summary. Purba Bardhaman remains at its documented data qualification stage unless approved experiment evidence is added. None of these research pilots is treated as production-integrated.

For selection screens, raw-data provenance, and forecast evaluation design see the relevant district documentation under [`research/west_bengal/`](../research/west_bengal/) and [Model Evaluation Methodology](model_evaluation_methodology.md).
