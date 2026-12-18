# Active Context — LLM Model Tester

Last updated: 2026-12-18

## Current state
- Configurable fingerprint chunk-stall limits are implemented. All 388 planned detector/config/GTK/neighbor tests passed without failures or skips; Node syntax and Python compilation passed.
- Disposable real update passed: 81 to 83 models, new package/workspace pins, one detector entry, no staging leftovers, unchanged lockfile, and successful help invocation through the new top-level link. Baseline sensitivity failed at the expected missing updater import.
- Native fingerprint Setup rendering was inspected on X11 with disposable configuration; defaults, range/step, endpoints, mnemonic association, and busy sensitivity passed. Live endpoint detection was not exercised.

## Recent changes
- Added configurable fingerprint chunk inactivity limits, restored settings, report provenance, and actionable stall recovery while preserving response-start and speed-comparison limits.
- Added background release checks, installed-library details, verified explicit package updates with rollback, busy guards, accepted-close waiting, and focused updater/UI regressions. Preserved credentials, profiles, session-only results, and detector settings.
- Kept 401/403 failures local to each model/run while preserving Stop/cancellation and all speed repetitions.
- Removed duplicate accessibility, stop-state, and detection-block tests, retaining unique wrapping/selectability assertions.
- Shared temporary-file/fsync/atomic-replace persistence between profiles and configuration.

## Next steps
1. Complete remaining updater visual and external-key verification, and reconcile the disposable update with the required package-manager version when available; do not treat these as verified.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- The latest standalone X11 replay receives no XTest key events even on the ordinary Fetch button, so repeat real-key verification is currently limited by input delivery rather than an observed widget failure.
- Full updater visual proof remains unavailable after the prior isolated Broadway application exited with signal 11. Package-manager reconciliation remains unverified because available pnpm differs from the required machine version; no package manager was installed.
