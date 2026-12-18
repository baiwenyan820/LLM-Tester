# System Patterns

## Architecture
A single Python package with a GTK application shell and separate networking, queueing, fingerprint detection, and persistence modules.

## Module responsibilities
- `llm_model_tester/__main__.py`: module entry point.
- `llm_model_tester/app.py`: application lifecycle.
- `llm_model_tester/window.py`: setup/results/fingerprint views, validation, profile editing, worker coordination, and rendering.
- `llm_model_tester/api.py`: model discovery, incremental SSE decoding, streaming measurements, and response errors.
- `llm_model_tester/runner.py`: sequential repeated model runs, progress events, cooperative Stop handling, and summaries using medians of successful measurements.
- `llm_model_tester/fingerprint.py`: detector subprocess worker and fingerprint-library updater. Streams detector progress, parses temporary reports, and runs one process per model. The updater owns registry validation, bounded extraction, locked package replacement/rollback, and one-shot background sessions.
- `llm_model_tester/fpd_stall_guard.cjs`: Node preload limiting fingerprint chunk inactivity after data starts, without changing response-start timeouts.
- `llm_model_tester/profiles.py`: versioned profile serialization, URL validation, secret-store abstraction, and serialized key mutations.
- `tests/`: API, queue, persistence, and fingerprint tests; `tests/mock_server.py` supplies a local HTTP fixture.

## Conventions
Network, secret-store, and detector work runs on background threads. Workers communicate through a queue drained by a GLib timer; GTK updates stay in the UI path. Cancellation is cooperative.
Updater events carry a window generation; accepted close consumes the active terminal before dispatching close. Installation and tests exclude each other. Update checks are read-only apart from the success cache and do not block detection.

The fingerprint subprocess boundary passes `BASE_URL`, `API_KEY`, `MODEL`, and `FPD_STALL_TIMEOUT_MS` only through the child environment; credentials never appear in argv, logs, reports, or streamed progress. One process handles all rounds for one model, and runtime reports are parsed into a separate UI data model rather than reusing comparison records. Stopping terminates the active child process. HTTP failures, including 401/403, remain local to the current model/run in both workflows; subsequent models and all scheduled speed repetitions continue unless stopped or cancelled. Queue completion counts attempted work, not successful results.

Profile JSON writes use a temporary file, fsync, restrictive file permissions, and atomic replacement. Invalid profile data is backed up. Keys use desktop Secret Service when bindings are available, with an in-memory fallback when unavailable.

TTFT begins at the first content or reasoning text event; stream gaps measure text-event spacing, not individual token timings. Token throughput uses server-reported completion usage, not a local tokenizer.
