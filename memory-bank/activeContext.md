# Active Context — LLM Model Tester

Last updated: 2026-12-07

## Current state
- Fingerprint detection and Speed comparison are the only tasks. Speed still displays endpoint-reported reasoning separately from the answer.
- Isolated verification passed: 85 API, runner, and profile tests and 159 GTK tests. X11 captures confirmed visible model checkboxes and the Start footer at 820×600 and 1000×760, plus separate reasoning and answer text in Speed.

## Recent changes
- Removed the reasoning-control workflow, catalog, editor, request controls, and saved control settings.
- Added regression coverage for old config preservation, exact task/page sets, discovery scope changes, stale replacement decisions, and ordinary reasoning display/report privacy.
- Retained Speed Runs completeness, frozen original settings, native result actions, and safe replacement review.

## Next steps
1. Confirm the current local profile and configuration before any live testing.
2. Verify a real provider only when explicitly requested; evidence remains advisory.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
