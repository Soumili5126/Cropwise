# Issue-time metadata schema, version 1

The opt-in `ml_engine.research.issue_time_capture` collector uses the existing DataGovAPIClient and writes a separate append-only research archive. It does not write the production collector, processed datasets or registry. Each capture bundle contains canonical UTF-8 JSON for each decoded response page, `observations.jsonl`, and a completion `manifest.json`. The page SHA-256 is over the canonical decoded JSON bytes written to disk, **not** the original HTTP response bytes. The existing client decodes responses and normalizes certain page metadata; do not describe this as a raw-byte HTTP archive.

| Field | Meaning |
| --- | --- |
| `state`, `district`, `commodity`, `market`, `variety`, `grade` | Exact source values; market, variety and grade are never combined or inferred. |
| `source_observation_date`, `source_observation_date_raw` | Parsed ISO date and original `Arrival_Date`; a market observation date, not a publication timestamp. Invalid/missing dates produce null. |
| `source_publication_at_utc` | Null: no verified record-level field mapping is implemented for the current source. A future verified source adapter must document semantics, timezone and evidence before populating it. |
| `source_revision_at_utc` | Null for the same reason; unknown is not evidence that no revision happened. |
| `first_collection_at_utc` | First retrieval of this **identical source-record version within this archive**, not the first collection anywhere in Cropwise or original source publication. Historical records are not backdated. |
| `retrieval_at_utc` | Local UTC clock recorded when the client yields the decoded page, after the network response was received. |
| `source_id` | Resource ID from the configured Data.gov.in client; required. |
| `snapshot_sha256` | SHA-256 of canonical decoded page JSON persisted in the bundle. |
| `source_record_sha256` | SHA-256 of canonical JSON containing source ID and the complete source record; changes in any source field form a new version. |
| `first_collection_scope`, `publication_revision_status` | Explicit caveats for the local first-seen time and unknown source timestamps. |

A first-seen timestamp establishes when this archive had that exact version, not when the source first published it or that the version was available before then. A new version is assigned its own first-seen timestamp; multiple grades, market names and varieties remain separate. Timezone-aware timestamps are required and normalized to UTC. Incomplete captures lack a completed manifest and are not counted as prior captures. Before retaining first-seen times from previous complete bundles, the capture checks manifest-bound observation and page hashes and verifies each observation's version and retrieval time against a retained page. The archive uses an exclusive local filesystem lock; it is intended for a single local filesystem, not distributed locking.

`issue_time_available` is a conservative helper for identical-version availability from this archive: a caller must independently verify the relevant full archive and pass `snapshot_verified=True`, and the first collection must be no later than a timezone-aware issue time. The serialized `snapshot_verified` field alone is not proof. The helper does not establish identity mapping, valid prices, quality, sufficient training history, publication time or model readiness; those are separate gates. Prior collection outside this archive remains unknown even if matching records exist elsewhere.
