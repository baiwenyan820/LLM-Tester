# Active Context — LLM Model Tester

Last updated: 2026-12-06

## Current state
- The critique fixes are implemented: compact reasoning/fingerprint tables, models-first setup with wrapping footer, live controls validation and payload preview, variant-aware replacement review, honest result states, speed hierarchy, copy feedback, and result shortcuts.
- Focused verification passes: py_compile, 122 API/runner/profile/reasoning tests, and 189 native UI tests under DISPLAY=:1. GTK deprecation warnings remain non-fatal.
- Offscreen GTK captures at 1000×760 and 820×600 confirm: Models-first Setup with an inline Start/hint footer; four-column reasoning and fingerprint tables without horizontal clipping; the seven-variant comparison with a visible vertical scrollbar and whole rows; no Speed empty caveat; and a bold model heading leading Speed results.

## Recent changes
- Implemented the complete Impeccable critique fix plan across `window.py`, `tests/test_ui.py`, and README.
- Gave the reasoning variant list a 150 px minimum below its 220 px cap so GTK cannot collapse it to a clipped single row.
- Updated UI assertions and added coverage for compact table geometry, setup footer, live controls validation, and copy feedback.

## Next steps
1. Re-run the focused suites and captures after any further UI change.
2. Optionally verify a real provider when explicitly requested; evidence remains advisory.
3. Confirm the active local profile/config is intended; its prior contents remain unrecovered.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Gateway-specific routing can make a catalogued control behave differently; runtime evidence remains authoritative.
