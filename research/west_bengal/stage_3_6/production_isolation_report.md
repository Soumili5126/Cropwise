# Production isolation report

Before the live dry run, SHA-256 digests were computed for all files found under `datasets/raw/`, `datasets/processed/` (excluding the zero-length refresh lock), `ml_engine/saved_models/`, the production `ml_engine/models/model_registry.json`, and research stage directories `stage_3_1/`, `stage_3_1_run2/`, `stage_3_2/`, `stage_3_3/`, and `stage_3_4/`. After both captures and the full Python test suite, the same roots contained 100 files: **zero changed hashes, zero missing files, and zero added files** relative to the baseline. This establishes byte equality for the files actually present and enumerated, not a claim about external deployment state.

The two captures wrote to the separate Stage 3.5 research archive and the pilot reports were written to Stage 3.6. No prediction request, model training, model evaluation, or production dataset refresh was invoked. Production forecast output records or databases were not included in the pre-pilot hash inventory; their byte-level state was therefore not independently verified. No production forecast output was intentionally generated. The existing production prediction API and frontend were not modified in this stage.

The only implementation change made for this pilot was a bounded exact-arrival-date option in the research acquisition CLI, with a regression test. It uses the client's existing exact-date parameter and rejects source rows that do not match the requested date. It does not implement a date range or change the production collection path.

The focused acquisition/client tests passed 58 tests. The complete Python suite passed 330 tests with 1,359 warnings, principally existing NumPy timedelta deprecations plus missing-file test warnings.
