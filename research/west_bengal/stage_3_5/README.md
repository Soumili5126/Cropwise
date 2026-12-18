# Stage 3.5: controlled live research acquisition

**Implementation readiness:** a manual, opt-in research workflow is available for a controlled pilot. **Live acquisition:** none was run in this stage. **Issue-time research qualification:** none established. No models were trained or evaluated and no production forecasts, models, registry or datasets were changed.

The existing client and Stage 3.4 capture are reused; Stage 3.5 stores future captures separately. See [acquisition_design.md](acquisition_design.md) for version definitions, integrity checks, dry-run and partial failure behavior. Before any live pilot review [acquisition_requirements.md](acquisition_requirements.md). Configure the API key in the environment; it is not included in the archive.

A manual **dry run** still contacts the API, but writes no archive:

```bash
python -m ml_engine.research.controlled_acquisition --district Nadia --commodity Onion --page-size 100 --max-records 1000 --timeout 30 --retries 3 --retry-delay 1 --frequency-hours 24
```

Only after separately deciding to retain results, add `--confirm-write`. Frequency is an operator annotation, not an installed scheduler. If the limit is exceeded, the acquisition fails rather than reporting partial data as complete. Server-side date-range filtering is not implemented. A retry uses the configured fixed delay and does not currently honor a server `Retry-After` header.

The CSVs are a read-only baseline of the new Stage 3.5 archive: zero acquisition runs, zero records and zero publication/revision timestamps. Their empty data rows do not describe the prior Stage 3.4 research snapshots and do not assert absence at the source. `source_metadata_coverage.csv` contains the zero-count summary; the other CSVs contain headers until there are confirmed acquisitions. Future reports can be written to a new directory with `python -c "from pathlib import Path; from ml_engine.research.controlled_acquisition import write_monitoring; write_monitoring(Path('/tmp/cropwise-stage35-report'))"`; the reporter does not overwrite an existing directory.

Only verified completed bundles contribute to record or series counts. Archive first-seen time is the first occurrence of an identical source version in this archive, not source publication or historic availability. All new series remain unqualified until independent issue-time, data-quality, continuity, sample size and model evaluation gates are established. Existing Stage 3.4 capture results and other prior research outputs are preserved.
