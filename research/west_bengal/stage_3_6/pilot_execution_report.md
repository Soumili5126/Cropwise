# Pilot execution report

## Scope and preflight

The configured API key was present (its value was not printed), a resource ID and HTTPS endpoint were configured, and the resolved archive path was inside the Stage 3.5 research area. Production directories were not selected as output. Before the pilot, 57 focused acquisition/client tests passed, including dry-run no-write, confirmation, exact identity, hash tampering and partial-run behavior. The selected source combination was Nadia / Onion / exact arrival date 2026-12-08. Page size was 25, maximum 100 records, timeout 10 seconds, one retry and two-second configured retry delay. The cap would fail the run instead of silently truncating data.

The Stage 3.5 CLI previously had no exact-date option; an unfiltered Nadia onion query has more than 20,000 historical records and could not complete within the pilot cap. The isolated CLI was extended to forward the existing client's exact-date filter and fail if returned observation dates do not match. A regression test checks forwarding and rejection. Date-range filtering remains unsupported.

## Dry run

Command (with `--dry-run`):

```bash
./.venv/bin/python -m ml_engine.research.controlled_acquisition --district Nadia --commodity Onion --arrival-date 2026-12-08 --page-size 25 --max-records 100 --timeout 10 --retries 1 --retry-delay 2 --dry-run
```

The sandboxed request failed with a connection error. A subsequent approved network-access retry succeeded with one JSON page, six records and `archive_written: false`. The CLI did not record a per-page retrieval timestamp or page/record hashes for the dry run; those details cannot be retrospectively verified for that request. Date/scope validation ran, and the no-write behavior was checked by the focused tests and reported by the CLI. No source records from the dry run were retained.

## Confirmed captures

The same command was run twice with `--confirm-write` in place of `--dry-run`. The first completed and its archive was verified before the second was started. Neither archive write was automatically retried after a failure.

| Run ID | Page retrieval UTC | Retrieved and archived occurrences | New | Identical | Changed price candidates | Changed metadata candidates |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `20261215T114543433874Z` | 2026-12-15T11:45:43.959472+00:00 | 6 | 6 | 0 | 0 | 0 |
| `20261215T114724985440Z` | 2026-12-15T11:47:25.576385+00:00 | 6 | 0 | 6 | 0 | 0 |

Both returned one page. Across the two runs there are 12 archived occurrences, six distinct record-version hashes and six exact observation keys. All six identical record versions retained their first archive first-seen timestamps. No new or changed records appeared in the second live response; changed-price and metadata behavior is covered by synthetic tests, not asserted from live data.

All 12 occurrence records have UTC retrieval timestamps, a first-seen timestamp scoped to this research archive, a source ID matching the configured resource, a page reference, and complete source state/district/commodity/market/variety/grade/date identity. All original observation dates are `08/12/2026`. Publication and revision timestamps are null for all 12; no source availability timestamp was inferred. The six source identities are in `series_pilot_readiness.csv` and `record_version_verification.csv`.

The existing archive verifier re-read both completed manifests, checked page and observations-file hashes and checked every record fingerprint against the corresponding retained page and retrieval time. Four file-hash checks (two pages and two JSONL files) passed; details are in `hash_verification.csv`. The captured page representation is canonical decoded JSON, not the original HTTP wire bytes. The tests and data check establish archive consistency, not a source-signed chain of custody.

The successful acquisitions establish that the implementation can retrieve and retain this bounded response. Two closely spaced observations of a single day do not establish sufficient training history, source publication times, or strict issue-time research qualification. The capture did not alter production forecasting or promote records.

## Operating limitations

`--frequency-hours` is an annotation only; no scheduler was installed. Date-range filtering remains unsupported. The configured fixed retry delay does not honor `Retry-After`. Source publication/revision timestamps remain unverified. See the Stage 3.5 acquisition design for failure and version-classification boundaries.
