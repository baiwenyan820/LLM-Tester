# Active Context — LLM Model Tester

Last updated: 2026-12-19

## Current state
- GTK4 Setup uses a three-step Connection → Models → Start accordion with saved-connection controls in Connection, collapsed Advanced connection settings, collapsed Test settings with summaries, persistent scrollbars, status/validation feedback, setup shortcuts, empty-field guidance and stored-key sentinel, humanized library status with technical details, Forget key confirmation, compact filter controls, collapsible active step, and polished review-dialog spacing/copy.
- Verification after the final edits: Python compilation passed; `tests.test_profiles` and `tests.test_fingerprint_update` passed 61 tests; full `tests.test_ui` passed 205 tests. KWin ScreenShot2 visual inspection covered 1000×760 and 820×600 states for empty/stored key, collapsed/summary states, filter no-match, review dialog, library available/technical/current, and Forget key confirmation.
- Fingerprint chunk-stall limits and the manual **Update library** action are implemented; the background startup check remains read-only, and Update library is hidden when the installed library is current. Disposable real update passed earlier (81 to 83 models, pinned package/workspace entries, one detector entry, no staging leftovers).
- Detector and speed-comparison behavior, persistence schemas, key handling, session-only results, and report redaction remain unchanged by the Setup overhaul.

## Recent changes
- Applied `SETUP_CRITIQUE_FIXES_PLAN.md`: removed misleading placeholders, added stored-key sentinel and secondary placeholder styling, humanized library status/technical details, standardized connection copy, confirmed Forget key with AlertDialog, compacted Clear filter and disabled no-op bulk actions, allowed active-step collapse, shortened default protocol summary, polished review dialog, hid Update library when current, and updated tests/visual smoke; no commit created.
- Overhauled GTK4 Setup with the three-step accordion, saved connections, plain-language copy, Test settings summaries, persistent scrollbars, status/validation feedback, shortcuts, regression tests, and README/glossary updates; no commit created.
- Made the manual fingerprint check available at idle, removed update-pending gating, and updated status/README copy; kept read-only startup checks and busy/close guards.
- Added configurable fingerprint chunk inactivity limits, restored settings, report provenance, and actionable stall recovery while preserving response-start and speed-comparison limits.
- Added background release checks, installed-library details, verified explicit package updates with rollback, busy guards, accepted-close waiting, and focused updater/UI regressions. Preserved credentials, profiles, session-only results, and detector settings.

## Next steps
1. No follow-up remains from `SETUP_CRITIQUE_FIXES_PLAN.md`; complete any separate updater/package-manager reconciliation if still needed.

## Open questions / blockers
- Updater package-manager reconciliation remains unverified because available pnpm differs from the required machine version; no package manager was installed.
