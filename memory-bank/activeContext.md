# Active Context — LLM Model Tester

Last updated: 2026-12-05

## Current state
- `../BEGINNER_UI_REFINEMENT_PLAN.md` is implemented: working connections compact with recovery; provider claims are explained before controls; reasoning findings lead by model and named control; fingerprint findings lead before provenance; Run current setup opens a native replacement review.
- Frozen evidence, eligibility, exact variant scope, independent off/on findings, and unavailable-versus-zero semantics are preserved. Replacement previews redact arbitrary strings, include hidden selections and effective usage, and cancellation/close/Escape retain results.
- Verification passed: syntax compilation, 190 non-UI tests, and 164 live-display GTK tests, isolated from user configuration with local mocks/loopback only.
- Reviewed 30 native workflow captures plus 8 fresh-window Setup captures with asserted widget and PNG dimensions of 900×700 and 1000×760 in both light/dark themes. Covered fingerprint complete/partial/no-reply findings, support disclosures, model-first/control comparison, and replacement review; fixed header alignment before final checks. Selected-row contrast measured 5.57:1 light and 7.60:1 dark; all four result lists registered.
- Real providers, detector execution, and desktop secret storage remain unverified. Existing active local profile/config was left untouched; the original pre-smoke contents remain unrecovered.

## Recent changes
- Completed beginner UI refinement, native replacement review, focused regressions, terminology, and isolated native visual/contrast verification.
- Added the reasoning parameter sweep with per-variant acceptance/evidence rows, persisted mode, frozen variant plan, loopback/native regressions, and aligned README/PRODUCT/GLOSSARY.
- Added the reasoning-control check with scoped declarations, independent limits, evidence telemetry, loopback tests, a stale-exit generation guard, and aligned product/glossary documentation.
- Implemented the fingerprint/speed critique fixes with UI regressions, README/GLOSSARY updates, and four isolated theme/size snapshots.
- Implemented the critique fixes plan with GTK regressions, README/GLOSSARY updates, and an 88-capture native visual matrix.

## Next steps
1. Confirm the active NBGATE profile/config is the intended local setup; the prior contents remain unrecovered.
2. Isolate `XDG_CONFIG_HOME` before imports and keep persistence patches active in future UI smoke drivers.
3. Live-test a Responses-only endpoint through the UI only with explicit provider-traffic allowance; current reasoning/protocol verification uses mocks and loopback responses.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Live provider UI integration remains unverified; current native reasoning evidence is isolated loopback/mock execution.
