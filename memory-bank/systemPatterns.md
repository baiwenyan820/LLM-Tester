# System Patterns

## Architecture
A single Python package with a GTK application shell and separate networking, queueing, fingerprint detection, reasoning-control checks, and persistence modules.

## Module responsibilities
- `llm_model_tester/__main__.py`: module entry point.
- `llm_model_tester/app.py`: application lifecycle.
- `llm_model_tester/window.py`: setup/results/fingerprint/reasoning views, validation, profile editing, worker coordination, and rendering.
- `llm_model_tester/api.py`: model discovery, incremental SSE decoding, streaming measurements, and response errors.
- `llm_model_tester/runner.py`: sequential repeated model runs, progress events, stop/auth handling, and summaries using medians of successful measurements.
- `llm_model_tester/fingerprint.py`: standard-library detector worker. Builds the pinned `fpd` command and environment, streams detector progress from stderr, reads the `fpd-detection-v1` report from a temporary `--output` file, and runs one subprocess per model with sequential rounds.
- `llm_model_tester/reasoning.py`: pure off/on control validation, scoped override lookup, advisory support classification, and the sequential paired-probe worker and evidence summaries. Imports the API/catalog boundaries, never persistence or GTK; all request failures continue, and missing telemetry never becomes zero.
- `llm_model_tester/reasoning_catalog.py`: immutable reviewed exact-ID/explicit-alias support snapshot with protocol-specific pairs, conditions, and source revisions; no runtime fetching or family inference.
- `llm_model_tester/profiles.py`: versioned profile serialization, URL validation, secret-store abstraction, and serialized key mutations.
- `tests/`: API, queue, persistence, and fingerprint tests; `tests/mock_server.py` supplies a local HTTP fixture.

## Conventions
Network, secret-store, and detector work runs on background threads. Workers communicate through a queue drained by a GLib timer; GTK updates stay in the UI path. Cancellation is cooperative.

The fingerprint subprocess boundary passes `BASE_URL`, `API_KEY`, and `MODEL` only through the child environment; credentials never appear in argv, logs, reports, or streamed progress. One process handles all rounds for one model, and runtime reports are parsed into a separate UI data model rather than reusing comparison records. Stopping terminates the active child process; an HTTP 401/403 result stops the queue after the current model.

Profile JSON writes use a temporary file, fsync, restrictive file permissions, and atomic replacement. Invalid profile data is backed up. Keys use desktop Secret Service when bindings are available, with an in-memory fallback when unavailable.

TTFT begins at the first content or reasoning text event; stream gaps measure text-event spacing, not individual token timings. Token throughput uses server-reported completion usage, not a local tokenizer.
