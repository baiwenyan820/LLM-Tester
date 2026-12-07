# Active Context — LLM Model Tester

Last updated: 2026-12-07

## Current state
- Fingerprint detection and Speed comparison remain the only tasks; results and original test settings remain session-only. Speed keeps answer and endpoint-reported reasoning separate, and reports still exclude prompts, generated text, metadata, and keys.
- Critique-fix contracts are documented: visible selected/hidden scope and a full selection review; four-step Setup guidance with advanced connection controls collapsed; findings before result tables, with provenance and one action row below; Found/Limits/Next fingerprint reading and status-based Speed recovery; close review with a privacy-preserving report-copy path.
- Result tabs use full workflow names, and Setup signals when more settings remain below the viewport. All 175 UI tests pass with fatal GTK criticals enabled, including review reopening after clear/reselect and reload, and Escape/window-manager close handlers preserving evidence. Earlier rendered checks completed at requested 1000×760 and 820×600 sizes in light and dark themes and with GDK_SCALE=2 (compositor-clamped), including real Tab access to selected names and Start.

## Recent changes
- Added shown/selected/filter-hidden counts and native review of all selected model names without changing filter-scoped bulk actions; clearing selection or unloading models collapses and hides the review, with regression coverage for keyboard access after reselecting or reloading. Expansion-linked child visibility fixes review traversal and unrooted spin-button focus probes in Speed's Advanced disclosure. Result actions cannot bypass the close review.
- Sequenced first use from supplied address/key through fetching, selection, and test settings; moved profile management, Name, and Protocol into advanced connection settings.
- Put findings before the comparison table, moved provenance/actions below the evidence, grouped Copy with navigation, and kept replacement review without prominent destructive styling.
- Separated fingerprint Found/Limits/Next guidance and added HTTP-status-based Speed recovery while retaining technical errors and library-relative evidence limits.
- Added close review with Keep open as default and per-workflow report copying; documented full workflow tab names and the Setup overflow hint.

## Next steps
1. Check a live endpoint only when explicitly requested, after confirming the current local profile and configuration; evidence remains advisory.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- The latest standalone X11 replay receives no XTest key events even on the ordinary Fetch button, so repeat real-key verification is currently limited by input delivery rather than an observed widget failure.
