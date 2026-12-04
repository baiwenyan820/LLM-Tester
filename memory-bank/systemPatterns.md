# System Patterns

## Architecture
A single Python package with a GTK application shell and separate networking, queueing, and persistence modules.

## Module responsibilities
- `llm_model_tester/__main__.py`: module entry point.
- `llm_model_tester/app.py`: application lifecycle.
- `llm_model_tester/window.py`: setup/results views, validation, profile editing, worker coordination, and rendering.
- `llm_model_tester/api.py`: model discovery, incremental SSE decoding, streaming measurements, and response errors.
- `llm_model_tester/runner.py`: sequential repeated model runs, progress events, stop/auth handling, and summaries using medians of successful measurements.
- `llm_model_tester/profiles.py`: versioned profile serialization, URL validation, secret-store abstraction, and serialized key mutations.
- `tests/`: API, queue, and persistence tests; `tests/mock_server.py` supplies a local HTTP fixture.

## Conventions
Network and secret-store work runs on background threads. Workers communicate through a queue drained by a GLib timer; GTK updates stay in the UI path. Cancellation is cooperative.

Profile JSON writes use a temporary file, fsync, restrictive file permissions, and atomic replacement. Invalid profile data is backed up. Keys use desktop Secret Service when bindings are available, with an in-memory fallback when unavailable.

TTFT begins at the first content or reasoning text event; stream gaps measure text-event spacing, not individual token timings. Token throughput uses server-reported completion usage, not a local tokenizer.
