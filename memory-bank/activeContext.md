# Active Context — LLM Model Tester

Last updated: 2026-12-08

## Current state
- Queue error isolation is implemented in both workflows. The focused queue, fingerprint report, UI, loopback, and recovery selection passed: 88 tests with no failures or skips. The original diagnostic passed all four workflow/status cases.
- Isolated native X11 fixture windows were presented at 1000×760 and visually inspected with a first-model HTTP 403: failed details/recovery and healthy measurements/ranking remain visible; expanded Queue history shows one Finished and one Finished with errors in each workflow. Only fixture windows were captured; no saved configuration or external endpoint was used.
- Earlier fingerprint critique and cleanup work remains complete; its previous broader verification passed 331 tests with no failures or skips.

## Recent changes
- Kept 401/403 failures local to each model/run, removed the queue-wide authentication-stop state, and added mixed-result real-worker UI regressions while preserving Stop/cancellation and all speed repetitions.
- Removed duplicate accessibility, stop-state, and detection-block tests (merging the unique wrapping/selectability assertions), dropped unused test hint constants and helper options, and deleted write-only `_last_config` and `_result_action_actions` state.
- Shared the temporary-file/fsync/atomic-replace implementation between `save_profiles` and `save_config`; both caller-level failure tests remain.
- Pruned `StreamResult.gaps_ms`/`stream_complete` and `DetectionProgress.index` along with their assertions, and removed the detector subprocess `communicate()` fallback by giving the fake process a real `wait()`.
- Completed the fingerprint critique fixes and native Wayland verification using manually approved screenshot capture, retaining canonical reports and library-relative evidence limits.

## Next steps
1. Check a live endpoint only when explicitly requested, after confirming the current local profile and configuration; evidence remains advisory.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- The latest standalone X11 replay receives no XTest key events even on the ordinary Fetch button, so repeat real-key verification is currently limited by input delivery rather than an observed widget failure.
