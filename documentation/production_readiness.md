# Production readiness and technical cleanup

This pass removes date-unit deprecations, splits the dashboard's larger optional features into lazy-loaded chunks, and provides an unattended Linux refresh template. It does not retrain models, change the registry, alter historical observations, change prediction behavior, or enable scheduling on this development machine.

## Date arithmetic cleanup

All identified pandas date offsets now use explicit `pd.Timedelta(number, unit="D")` construction in target alignment, 7/30-day historical lookups, chronological embargo checks, and model-readiness auditing. Matching tests use the same explicit day unit. These changes preserve calendar-day offsets and the existing inclusive/exclusive comparisons, so target dates, feature lookups, split boundaries, and embargo lengths are unchanged.

The full Python suite now reports **149 passed, 2 warnings**. Both remaining warnings are expected `RuntimeWarning`s from tests that verify preprocessing skips missing Tomato and Onion raw files. The prior 257 NumPy/Pandas timedelta deprecation warnings are gone. No warnings were globally suppressed.

## Frontend build

`PriceHistory` (including Recharts) and `MonitoringPanel` are lazy-loaded with React `Suspense` fallbacks. Vite's normal dynamic-import splitting was sufficient; no manual chunk rules or extra packages were added.

Latest verified production build output:

| Asset | Raw size | Gzip size |
| --- | ---: | ---: |
| Initial JS | 298.40 kB | 95.53 kB |
| Price history / Recharts chunk | 415.23 kB | 117.79 kB |
| Monitoring chunk | 6.11 kB | 1.91 kB |
| CSS | 21.24 kB | 5.74 kB |

The former Vite advisory for a chunk above 500 kB no longer appears. Price history remains the largest deferred feature chunk.

## Automated daily refresh on Linux

Templates are in `deploy/systemd/crop-price-refresh.service` and `deploy/systemd/crop-price-refresh.timer`. They are examples only. They were not copied into the system service directory, enabled, or started here. Before use, adjust `/opt/crop-price-prediction-ai`, the dedicated `crop-price` account, writable paths, and the timer's local schedule.

See [data_refresh.md](data_refresh.md#schedule-with-systemd-on-an-always-on-linux-server) for installation, environment-file permissions, running a manual service test, enabling the timer on a server, viewing status and journal logs, and disabling it.

Refresh readiness checked in the existing implementation:

- `DATA_GOV_IN_API_KEY` and related API settings are loaded from environment variables (with local `.env` support for development). The systemd template supplies a protected `EnvironmentFile`.
- API client logs contain counts, not request URLs or parameters. Transport errors are raised without the original `requests` exception text, which can contain the query URL. Refresh errors redact the configured key and `api-key` query values before writing history or logs.
- An exclusive non-blocking Linux `flock` prevents overlapping runs.
- Fetch, validation, feature-generation, and publish failures produce a failed refresh-history record and the Django management command exits non-zero. A lock conflict follows the same failure path.
- Processed outputs are staged and validated before atomic replacement; existing files are restored if a multi-file publish fails. Raw source snapshots may have been saved before later processing fails, but prediction input datasets remain at their last known-good state.
- Forecast reconciliation after data publication is best effort and does not undo a successful dataset refresh.

Run the refresh user with only the file access it needs. Keep the API key and Django secret in a file readable only by root and the service group; never put them in unit files, command-line arguments, or source control. The sample unit uses `ProtectSystem=strict`, a private temporary directory, `NoNewPrivileges`, and explicit write access only to the data and default SQLite locations. If PostgreSQL or another storage path is configured, adapt those permissions.

## Final verification

Commands and results from this pass:

| Check | Result |
| --- | --- |
| `./.venv/bin/python -m pytest -q` | 149 passed, 2 expected missing-raw-file warnings |
| `./.venv/bin/python backend/manage.py test predictions -v 1` | 26 passed |
| `npm test` from `frontend/` | 13 passed |
| `npm run build` from `frontend/` | Passed; no large-chunk advisory |
| `./.venv/bin/python backend/manage.py check` | No issues |
| `./.venv/bin/python backend/manage.py makemigrations --check --dry-run` | No changes detected |

`systemd-analyze verify` parsed the provided units but reported the expected missing executable for the template's `/opt/crop-price-prediction-ai/.venv/bin/python` path on this development host. It will validate after the paths are adjusted for the target server. `manage.py check --deploy` currently reports five environment-specific Django warnings: HSTS duration, HTTPS redirect, weak local secret key, secure session cookie, and secure CSRF cookie. Configure these for the actual HTTPS/reverse-proxy deployment rather than enabling them blindly in local development.

## Remaining deployment work

- Install and validate the systemd units on the always-on target host; choose the correct server timezone and publication schedule.
- Configure a strong unique Django secret and production database credentials. Set HTTPS, HSTS, secure cookie, proxy, host, and CORS settings for the real TLS topology, then require `manage.py check --deploy` to pass or document any intentional exception.
- Decide whether SQLite is suitable for the expected API and refresh concurrency; use a supported production database and backups if needed.
- Configure frontend production API origin, static hosting, TLS, monitoring/alerting, log retention, and backup/restore procedures.
- Run a manual production-like refresh and verify the structured history, API-key redaction, output permissions, and recovery behavior before enabling the timer.
- Set operational thresholds for stale observations and alerting; monitoring scores accumulate only after forecasts are matched to newly published exact-date observations.
