# Active Context — LLM Model Tester

Last updated: 2026-12-06

## Current state
- Remaining UI critique fixes are complete and verified in this pass: compilation passes, 200 native UI regression tests pass, and 122 non-UI API/runner/profile/reasoning tests pass. Fingerprint has five summary columns; Reasoning retains four.
- Setup fits 820×600; stable bare tab names, queue-only Stop visibility, and collapsed key readiness preserve clear state and recovery. Compact result geometry is covered at 820×600 and 1000×760.
- Bounded Parameter sweep remains enabled by default; configuration persistence, credentials, and session-only results are unchanged.

## Recent changes
- Added Speed Runs completeness with frozen planned counts and human-readable run statuses; clarified scoped exploratory-control/request counts and the request-count estimate.
- Adapted compact Reasoning panes; added a discoverable variant scrollbar and scroll cue while preserving expanded evidence access.
- Separated secondary Copy results, prioritized Back to Setup, labeled Original test provenance, and added a three-column replacement review grid.
- Moved live capability errors beside their editors and added confirmed exact-scope reset; updated README and regression coverage for the remaining plan.

## Next steps
1. Re-run the isolated compile and test suites after any further edits; keep the bounded Parameter sweep default, credential redaction, and session-only evidence unchanged.
2. Verify a real provider only when explicitly requested; evidence remains advisory.
3. Confirm the active local profile/config is intended; its prior contents remain unrecovered.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Gateway-specific routing can make a catalogued control behave differently; runtime evidence remains authoritative.
