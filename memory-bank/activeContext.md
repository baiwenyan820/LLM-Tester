# Active Context — LLM Model Tester

Last updated: 2026-12-18

## Current state
- Fingerprint-library updater and GTK integration are implemented. Joined updater, detector, UI, and persistence checks passed: 321 tests, no failures or skips; Python compilation and pinned-baseline Floor Guard passed.
- Disposable real update passed: 81 to 83 models, new package/workspace pins, one detector entry, no staging leftovers, unchanged lockfile, and successful help invocation through the new top-level link. Baseline sensitivity failed at the expected missing updater import.
- Visual proof remains unavailable: isolated Broadway application exited with signal 11 and browser navigation was cancelled. Package-manager reconciliation was not run because available pnpm differs from the required machine version; no package manager was installed.

## Recent changes
- Added background release checks, installed-library details, verified explicit package updates with rollback, busy guards, accepted-close waiting, and focused updater/UI regressions. Preserved credentials, profiles, session-only results, and detector settings.
- Kept 401/403 failures local to each model/run while preserving Stop/cancellation and all speed repetitions.
- Removed duplicate accessibility, stop-state, and detection-block tests, retaining unique wrapping/selectability assertions.
- Shared temporary-file/fsync/atomic-replace persistence between profiles and configuration.
- Retained canonical fingerprint reports and library-relative evidence limits.

## Next steps
1. Obtain visual verification on a working isolated GTK display and reconcile the disposable update with the required package-manager version when available; do not treat these as verified.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- The latest standalone X11 replay receives no XTest key events even on the ordinary Fetch button, so repeat real-key verification is currently limited by input delivery rather than an observed widget failure.
