# Active Context — LLM Model Tester

Last updated: 2026-12-19

## Current state
- GTK4 Setup uses a three-step Connection → Models → Start accordion with saved-connection controls in Connection, collapsed Advanced connection settings, collapsed Test settings with summaries, persistent scrollbars, status/validation feedback, and setup shortcuts.
- Verification after the final edits: Python compilation passed; `tests.test_profiles` passed 29 tests; full `tests.test_ui` passed 205 tests. KWin ScreenShot2 visual inspection covered 1000×760 and 820×600 states for connection missing key/validation, fetch spinner/cancel, loaded models and scrollbars, empty filter, and Start with Test settings collapsed/expanded.
- Fingerprint chunk-stall limits and the manual **Update library** action are implemented; the background startup check remains read-only. Disposable real update passed earlier (81 to 83 models, pinned package/workspace entries, one detector entry, no staging leftovers).
- Detector and speed-comparison behavior, persistence schemas, key handling, session-only results, and report redaction remain unchanged by the Setup overhaul.

## Recent changes
- Overhauled GTK4 Setup with the three-step accordion, saved connections, plain-language copy, Test settings summaries, persistent scrollbars, status/validation feedback, shortcuts, regression tests, and README/glossary updates; no commit created.
- Made the manual fingerprint check available at idle, removed update-pending gating, and updated status/README copy; kept read-only startup checks and busy/close guards.
- Added configurable fingerprint chunk inactivity limits, restored settings, report provenance, and actionable stall recovery while preserving response-start and speed-comparison limits.
- Added background release checks, installed-library details, verified explicit package updates with rollback, busy guards, accepted-close waiting, and focused updater/UI regressions. Preserved credentials, profiles, session-only results, and detector settings.
- Kept 401/403 failures local to each model/run while preserving Stop/cancellation and all speed repetitions.

## Next steps
1. No Setup-overhaul follow-up remains; complete any separate updater/package-manager reconciliation if still needed.

## Open questions / blockers
- Updater package-manager reconciliation remains unverified because available pnpm differs from the required machine version; no package manager was installed.
