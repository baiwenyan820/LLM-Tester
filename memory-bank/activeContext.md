# Active Context — LLM Model Tester

Last updated: 2026-12-07

## Current state
- Fingerprint critique fixes are implemented and verified. Final diff/plan review is complete; the duplicate no-ranking test is removed and its full assertions remain in `test_not_scored_interpretation`.
- Checks passed: eight application modules and `tests/test_ui.py` compiled; 70 fingerprint tests, 25 focused GTK tests, and all 179 GTK UI tests passed without skips.
- User-approved full-desktop Wayland captures were visually inspected with the fixture window visible: 1000×760 and 820×600 at normal font; the 1.5× font attempt settled at 820×636 (native minimum height), not 820×600. Found/Limits/Next and the unavailable-probability explanation remain visible without clipping. No live endpoint or billable request was made.

## Recent changes
- Completed the fingerprint critique fixes and native Wayland verification using manually approved screenshot capture, retaining canonical reports and library-relative evidence limits.
- Added shown/selected/filter-hidden counts and native review of all selected model names without changing filter-scoped bulk actions; clearing selection or unloading models collapses and hides the review, with regression coverage for keyboard access after reselecting or reloading. Expansion-linked child visibility fixes review traversal and unrooted spin-button focus probes in Speed's Advanced disclosure. Result actions cannot bypass the close review.
- Sequenced first use from supplied address/key through fetching, selection, and test settings; moved profile management, Name, and Protocol into advanced connection settings.
- Put findings before the comparison table, moved provenance/actions below the evidence, grouped Copy with navigation, and kept replacement review without prominent destructive styling.
- Added close review with Keep open as default and per-workflow report copying; documented full workflow tab names and the Setup overflow hint.

## Next steps
1. Check a live endpoint only when explicitly requested, after confirming the current local profile and configuration; evidence remains advisory.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- The latest standalone X11 replay receives no XTest key events even on the ordinary Fetch button, so repeat real-key verification is currently limited by input delivery rather than an observed widget failure.
