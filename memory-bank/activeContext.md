# Active Context — LLM Model Tester

Last updated: 2026-12-07

## Current state
- Fingerprint critique fixes are implemented and verified; the duplicate no-ranking test stays removed with its assertions in `test_not_scored_interpretation`.
- Cleanup pass is complete: redundant UI tests merged or deleted, write-only window state removed, profile/config saves share one atomic writer, and test-only result fields and fixture seams pruned.
- Checks passed: all application modules compile; `tests.test_api`, `tests.test_runner`, `tests.test_profiles`, `tests.test_fingerprint`, and `tests.test_ui` ran together — 331 tests, no failures or skips.
- User-approved full-desktop Wayland captures were visually inspected with the fixture window visible: 1000×760 and 820×600 at normal font; the 1.5× font attempt settled at 820×636 (native minimum height), not 820×600. Found/Limits/Next and the unavailable-probability explanation remain visible without clipping. No live endpoint or billable request was made.

## Recent changes
- Removed duplicate accessibility, stop-state, and detection-block tests (merging the unique wrapping/selectability assertions), dropped unused test hint constants and helper options, and deleted write-only `_last_config` and `_result_action_actions` state.
- Shared the temporary-file/fsync/atomic-replace implementation between `save_profiles` and `save_config`; both caller-level failure tests remain.
- Pruned `StreamResult.gaps_ms`/`stream_complete` and `DetectionProgress.index` along with their assertions, and removed the detector subprocess `communicate()` fallback by giving the fake process a real `wait()`.
- Completed the fingerprint critique fixes and native Wayland verification using manually approved screenshot capture, retaining canonical reports and library-relative evidence limits.
- Added shown/selected/filter-hidden counts and native review of all selected model names without changing filter-scoped bulk actions; clearing selection or unloading models collapses and hides the review, with regression coverage for keyboard access after reselecting or reloading.

## Next steps
1. Check a live endpoint only when explicitly requested, after confirming the current local profile and configuration; evidence remains advisory.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- The latest standalone X11 replay receives no XTest key events even on the ordinary Fetch button, so repeat real-key verification is currently limited by input delivery rather than an observed widget failure.
