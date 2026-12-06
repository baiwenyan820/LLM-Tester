# Active Context — LLM Model Tester

Last updated: 2026-12-06

## Current state
- Bundled reasoning-catalog execution is complete. Every selected model with valid controls is testable; catalog support, endpoint metadata, and source links are advisory. Any duplicate saved controls for one exact scope—including identical repeats—block only that model. Reasoning probes continue independently after request failures, including 401/403, until completion or explicit Stop.
- Isolated verification passes: full suite 355 tests, `py_compile`, and native light/dark captures at 900×700 and 1000×760. No live provider was contacted and the active local profile/config was left untouched.
- Previous beginner UI refinement remains in place, including native replacement review, model-first reasoning findings, and retained frozen evidence.
- Real providers and desktop secret storage remain unverified.

## Recent changes
- Completed advisory catalog support, scoped control overrides, catalog provenance in results, version-2 migration, no-skip reasoning queue, and all-model testing.
- Implemented the reasoning parameter sweep with per-variant acceptance/evidence rows, persisted mode, frozen variant plan, loopback/native regressions, and aligned README/PRODUCT/GLOSSARY.
- Added the reasoning-control check with scoped controls, independent limits, evidence telemetry, loopback tests, and a stale-exit generation guard.
- Implemented fingerprint/speed critique fixes with UI regressions and isolated native captures.

## Next steps
1. Re-run isolated verification after any catalog source or gateway-behavior update.
2. Optionally verify a real provider when explicitly requested; evidence remains advisory.
3. Confirm the active local profile/config is intended; its prior contents remain unrecovered.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Gateway-specific routing can make a catalogued control behave differently; runtime evidence remains authoritative.
