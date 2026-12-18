# Dry-run verification

No live dry run was executed during Stage 3.7. Automated simulated-client tests exercised the read-only path, including UTC retrieval times, canonical page SHA-256 hashes, source-scoped record fingerprints, exact identities, response status, completion status and unique IDs. The test confirms no archive directory is created. A failed or interrupted request raises an error instead of presenting a successful completion; no incomplete dry-run evidence is persisted.

A dry run fetches live data when explicitly invoked, but creates no snapshot. Its page hashes and timestamps are transient output and cannot independently establish long-term provenance unless separately preserved by the caller. It does not archive prices or establish source publication or revision time.
