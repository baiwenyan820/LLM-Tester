# Active Context — LLM Model Tester

Last updated: 2026-12-05

## Current state
- `../REASONING_COMPLIANCE_PLAN.md` is implemented: explicit eligible-only discovery/declarations, exact validated off/on controls, paired probes, conservative independent findings, and the third native workflow. Saved claims cannot override mandatory/conflicting/invalid metadata; missing telemetry stays Inconclusive.
- Focused verification passes: 116 backend/caller tests and 139 actual GTK tests, including both protocols × four loopback behaviors, ID-only sourced-declaration reopening, and stale worker exits not clobbering newer runs. Real providers, detector execution, and desktop secret storage were not exercised.
- The isolated live GTK driver completed 60 real-widget captures across both requested sizes/themes and passed all driver-state assertions (setup, capability validation, running/results, technical details, both mismatch findings, unknown telemetry, stop/auth retention, replacement, old-workflow navigation). Image-content review was unavailable in this session, so the rendered pixels were not independently inspected.
- Existing protocol, fingerprint-first UX, queue-history, provenance, accessibility, and result-action behavior remains covered by the focused GTK regressions.
- Local profile config was overwritten by a throwaway smoke harness. The user chose to quarantine those fake files as `.smoke-overwrite-20261205T003542`. A new active NBGATE profile/config is now present; it was left untouched. The original pre-smoke contents were not recovered.

## Recent changes
- Added the reasoning-control check with scoped declarations, independent limits, evidence telemetry, loopback tests, a stale-exit generation guard, and aligned product/glossary documentation.
- Implemented `LLM_CRITIQUE_FIXES_PLAN.md` with UI regressions, README/GLOSSARY updates, and four isolated theme/size snapshots.
- Implemented the critique fixes plan with GTK regressions, README/GLOSSARY updates, and an 88-capture native visual matrix.
- Implemented the Impeccable critique plan with GTK UI regressions and native snapshot smoke verification.
- Added OpenAI Responses protocol support end to end and updated README/GLOSSARY terminology.

## Next steps
1. Confirm the active NBGATE profile/config is the intended local setup; the prior contents remain unrecovered.
2. Isolate `XDG_CONFIG_HOME` before imports and keep persistence patches active in future UI smoke drivers.
3. Live-test a Responses-only endpoint through the UI only with explicit provider-traffic allowance; current reasoning/protocol verification uses mocks and loopback responses.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Live provider UI integration remains unverified; current native reasoning evidence is isolated loopback/mock execution.
