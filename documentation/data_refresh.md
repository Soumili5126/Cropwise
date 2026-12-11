# Automated daily mandi data refresh

`refresh_mandi_data` uses the existing data.gov.in client, its pagination and retry behavior, the existing preprocessing rules, and the existing feature engineer. It regenerates and validates affected training datasets so they stay synchronized with refreshed processed observations. It does not retrain or replace model artifacts. The project scope is West Bengal, Kolkata district, and Potato, Tomato, and Onion.

## Configuration

Copy `.env.example` to `.env` and set `DATA_GOV_IN_API_KEY` to your data.gov.in key. The key is passed only to the API client and is not included in application logs or refresh history. API timeout, page size, retry count, endpoint, and filter parameter names use the existing `DATA_GOV_IN_*` settings.

`MANDI_REFRESH_DAYS` sets the default number of recent arrival dates queried by the Django command (14 by default). Each date is requested using the existing exact `Arrival_Date` filter and every result page is collected. The window is based on local `date.today()`; the returned observation dates, not the current date, determine the resulting latest observation.

## Run manually

From the project root:

```bash
./.venv/bin/python backend/manage.py refresh_mandi_data
./.venv/bin/python backend/manage.py refresh_mandi_data --commodities potato tomato --days 21
./.venv/bin/python backend/manage.py refresh_mandi_data --commodities onion --days 7 --dry-run
```

`--dry-run` fetches and validates records, computes the proposed cleaned and feature data, and prints a summary without exporting raw API files or replacing processed CSVs. A structured refresh-history entry and lock file are maintained under `datasets/processed/`.

For an existing raw snapshot, standalone cleaning and feature generation can be run without an API call:

```bash
./.venv/bin/python -m ml_engine.preprocessing.preprocess_mandi_data
./.venv/bin/python -m ml_engine.features.engineer_features
```

The cleaning command writes per-series quality rows to `datasets/processed/data_quality/<crop>_series_quality.csv`. Invalid required fields and non-finite, non-positive, or incorrectly ordered price ranges are counted and excluded. The report separately counts source-ineligible records, duplicate keys, and conflicting price observations. Large changes and per-series IQR outliers are flagged for investigation and retained. The report records its as-of date, exact market labels, latest observation date, freshness and a 30-observation `suitable_for_training_preparation` screen; that screen is a data volume indicator, not model-readiness approval. The source does not provide an authoritative market-name allowlist, so reports preserve and expose exact observed labels rather than declaring unseen names invalid.

## Data flow and safety

1. The command fetches each date in the recent window with the existing `DataGovAPIClient`, including its bounded pagination, timeout, rate-limit, and transient server retries.
2. Original response pages are retained in timestamped JSON under `datasets/raw/`; a deduplicated CSV companion is also written using the existing collector export function.
3. Exact duplicate records are removed. Malformed dates/prices, non-FAQ grades, impossible price ranges, unexpected crop scope, and Onion/Red records follow the validation and preprocessing rules. Conflicting same-key rows use the existing mean aggregation and source record count. Sudden changes are flagged in quality reports and are not removed solely for being unusual.
4. Incoming aggregates replace only the same `Arrival_Date`, `Market`, `Commodity`, and `Variety` keys in the cleaned history. Every existing key absent from the API response is retained. Market names, including APMC suffixes, are compared exactly and never combined.
5. The full feature file for an affected crop is regenerated with `engineer_features`; its existing per-market/per-variety grouping and past-only lags/rolling windows are preserved. Training datasets are regenerated and validated for the affected source and horizons; model artifacts and registry selections are not retrained or replaced.
6. All proposed cleaned, feature, and training CSVs are staged beside their destination, checked, then atomically replaced while a process lock is held. If preprocessing, feature generation, training dataset preparation, or validation fails, no staged outputs are published. If publishing one file fails, already-published files are restored from temporary backups.

An empty response does not remove history. An empty/invalid proposed cleaned dataset cannot replace an existing file. A transport, response, validation, or feature error marks the refresh failed and the management command exits non-zero.

## Logging and history

The management command emits structured key/value logging, including a JSON `mandi_refresh_summary` record. `datasets/processed/refresh_history.jsonl` stores one JSON record per run with start/end time, status, requested crops, fetched/accepted/added counts, exact duplicate and conflicting group counts, files, warnings, and error text. It contains no API credential. Raw API snapshots remain under `datasets/raw/` for inspection and recovery.

The command uses an exclusive Linux `flock` lock at `datasets/processed/.refresh.lock`. A second overlapping invocation fails with a clear error and non-zero exit status. Keep the processed directory on a local filesystem that supports `flock` and atomic same-filesystem rename semantics.

## Schedule with systemd on an always-on Linux server

Example unit files are provided in `deploy/systemd/`. They are templates for a server, not enabled on a development machine. They expect the repository at `/opt/crop-price-prediction-ai`, a dedicated `crop-price` user and group, a virtual environment at `.venv/`, and an environment file at `/etc/crop-price-prediction-ai/refresh.env`.

1. Create a dedicated account and install the application in `/opt/crop-price-prediction-ai`. Ensure the service account can read the application and virtual environment and can write `datasets/raw/`, `datasets/processed/`, and `backend/` (the last path contains the default SQLite database).
2. Create `/etc/crop-price-prediction-ai/refresh.env` owned by root and readable only by root and the service group, for example mode `0640`:

   ```ini
   DATA_GOV_IN_API_KEY=replace-with-your-secret
   MANDI_REFRESH_DAYS=14
   DJANGO_SECRET_KEY=replace-with-a-production-secret
   DJANGO_DEBUG=False
   ```

   Keep the API key and Django secret out of the unit file and source control. Environment values supplied by systemd take precedence over values in the project `.env`. The API client and refresh pipeline redact credential values from error messages and history.
3. Copy both unit files into `/etc/systemd/system/`, adjusting the user, group, paths, and schedule to match the server. Then reload systemd and run a manual service test before scheduling:

   ```bash
   sudo systemctl daemon-reload
   sudo systemctl start crop-price-refresh.service
   sudo systemctl status crop-price-refresh.service
   sudo journalctl -u crop-price-refresh.service --since today
   ```

4. After a successful manual run, enable the timer on the server:

   ```bash
   sudo systemctl enable --now crop-price-refresh.timer
   systemctl list-timers crop-price-refresh.timer
   systemctl status crop-price-refresh.timer
   ```

   `Persistent=true` requests a catch-up run if the scheduled time was missed while the server was off. The pipeline's `flock` remains the final guard against overlapping jobs.
5. To stop future scheduled runs:

   ```bash
   sudo systemctl disable --now crop-price-refresh.timer
   ```

   To also stop a currently running one-shot refresh, use `sudo systemctl stop crop-price-refresh.service`.

The systemd service writes stdout and stderr to the journal. The structured refresh history remains at `datasets/processed/refresh_history.jsonl`.

## Schedule with cron

Run the job from the repository root once per day after the API's expected publication time. For example, a cron entry at 06:30 local machine time:

```cron
30 6 * * * cd /path/to/crop-price-prediction-ai && ./.venv/bin/python backend/manage.py refresh_mandi_data >> logs/mandi-refresh.log 2>&1
```

Create the `logs/` directory before enabling this entry, or direct output to the system journal through a systemd timer/service. Ensure the scheduler inherits the environment or that the project `.env` is readable by the service account. The `.env` file must remain private.

## Failure recovery and limitations

- On a failed refresh, inspect the command output and latest entry in `datasets/processed/refresh_history.jsonl`; check the corresponding raw snapshot if one was saved.
- Correct API configuration or transient connectivity issues, then rerun. The update is idempotent for the queried window.
- Processed CSVs remain at their last known-good state on fetch, validation, feature-generation, or publication failure. Raw exports may exist even if later local processing fails; those are source snapshots and do not change prediction inputs.
- The current API client has verified exact-date filtering, not server-side date-range filtering. This pipeline requests one date at a time, which can take many calls for a large window and depends on the source honoring the configured `Arrival_Date` filter. The returned rows are additionally constrained to the requested Kolkata district and crop.
- This refresh does not update prepared training CSVs, validate model performance, retrain models, or change the model registry. Newly collected history is available through the existing cleaned-data consumers and feature files.
