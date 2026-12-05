# Active Context — LLM Model Tester

Last updated: 2026-12-05

## Current state
- `../REASONING_PARAMETER_SWEEP_PLAN.md` is implemented: the configured control runs first, followed by the deduplicated validated dialect catalogue, with a persisted single-control checkbox. Results keep exact disabling JSON, HTTP acceptance, and off/on evidence separately per control variant, and the frozen sweep plan survives later Setup/capability edits.
- The prior reasoning-control check is implemented: explicit eligible-only discovery/declarations, exact validated off/on controls, paired probes, conservative independent findings, and the third native workflow. Saved claims cannot override mandatory/conflicting/invalid metadata; missing telemetry stays Inconclusive.
- Focused verification passes: 84 joined backend/persistence/native tests, including both protocols × four loopback behaviors, seven/two-variant sweeps, single-control mode, rejection isolation, runtime `sweep=False` plumbing, and stale worker exits not clobbering newer runs. Real providers, detector execution, and desktop secret storage were not exercised.
- The isolated live GTK driver completed 84 real-widget captures across 900×700 and 1280×900, light and dark, including long IDs/payloads, mixed/rejected/unknown acceptance, keyboard selection, preserved variant selection, and shared horizontal scrolling. Parent reviewed the PNGs; an initial clipped `Requests sent` header was fixed and recaptured. Persistence and key-store patches stayed active through window destruction.
- Local profile config was overwritten by a throwaway smoke harness. The user chose to quarantine those fake files as `.smoke-overwrite-20261205T003542`. A new active NBGATE profile/config is now present; it was left untouched. The original pre-smoke contents were not recovered.

## Recent changes
- Added the reasoning parameter sweep with per-variant acceptance/evidence rows, persisted mode, frozen variant plan, loopback/native regressions, and aligned README/PRODUCT/GLOSSARY.
- Added the reasoning-control check with scoped declarations, independent limits, evidence telemetry, loopback tests, a stale-exit generation guard, and aligned product/glossary documentation.
- Implemented the fingerprint/speed critique fixes with UI regressions, README/GLOSSARY updates, and four isolated theme/size snapshots.
- Implemented the critique fixes plan with GTK regressions, README/GLOSSARY updates, and an 88-capture native visual matrix.
- Implemented the Impeccable critique plan with GTK UI regressions and native snapshot smoke verification.

## Next steps
1. Confirm the active NBGATE profile/config is the intended local setup; the prior contents remain unrecovered.
2. Isolate `XDG_CONFIG_HOME` before imports and keep persistence patches active in future UI smoke drivers.
3. Live-test a Responses-only endpoint through the UI only with explicit provider-traffic allowance; current reasoning/protocol verification uses mocks and loopback responses.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Live provider UI integration remains unverified; current native reasoning evidence is isolated loopback/mock execution.
