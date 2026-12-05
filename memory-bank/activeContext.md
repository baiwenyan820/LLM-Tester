# Active Context — LLM Model Tester

Last updated: 2026-12-05

## Current state
- `../OPENAI_RESPONSES_PROTOCOL_PLAN.md` is implemented: per-profile Chat Completions/Responses protocol persistence, Responses streaming measurement in `api.py`, runner and detector passthrough, setup selector with usage disabled for Responses, and protocol-labelled provenance snapshots.
- Focused verification passes: compile check, 135 tests across `tests.test_api tests.test_runner tests.test_profiles tests.test_fingerprint`, and 86 GTK UI tests including both new protocol cases.
- `../LLM_TESTER_CRITIQUE_FIXES_PLAN.md` is implemented: setup order and footer, fingerprint-first results, evidence/probability separation, technical-details disclosure, four-column speed table, immutable provenance snapshots, completed-result actions, duplicate-profile disambiguation, accessible rows, and selected-row contrast repair.
- Focused verification passes: `tests.test_fingerprint tests.test_ui` (151 tests) and `tests.test_api tests.test_runner tests.test_profiles` (57 tests). Native X11 smoke rendered 1000×760 and 820×600 in Breeze light and Adwaita-dark, with keyboard traversal, mnemonics, selection, expanders, Stop, replacement dialogs, and AT-SPI row summaries. Terminology is documented in `README.md` and `GLOSSARY.md`.
- Live provider smoke against the configured Octalabs endpoint completed exactly one speed request and one fingerprint round: speed returned HTTP 200 with 36 tokens; fingerprint returned `Complete ranking` (1/1 round, 97%, no sample errors). Both used the real worker/session APIs, not `MainWindow`; live UI event rendering remains unverified.
- Local profile config was overwritten by a throwaway smoke harness. The user chose to quarantine those fake files as `.smoke-overwrite-20261205T003542`. A new active NBGATE profile/config is now present; it was left untouched. The original pre-smoke contents were not recovered.

## Recent changes
- Added OpenAI Responses protocol support end to end and updated README/GLOSSARY terminology.
- Implemented the approved critique fixes across fingerprint evidence, speed summaries, result provenance/actions, setup discovery, accessibility, and selection contrast.
- Added focused regressions and updated terminology/provenance/rerun documentation.
- Replaced stale remembered test results with current focused-suite verification.
- Quarantined the harness-generated local config rather than guessing its original contents.

## Next steps
1. Confirm the active NBGATE profile/config is the intended local setup; the prior contents remain unrecovered.
2. Isolate `XDG_CONFIG_HOME` before imports and keep persistence patches active in future UI smoke drivers.
3. Live-test a Responses-only endpoint through the UI; protocol verification currently uses mock and loopback responses.
4. When another explicit live allowance is granted, exercise discovery/start/event handling through `MainWindow` against the provider.

## Open questions / blockers
- The original pre-smoke config has no known backup or recoverable source; the current NBGATE config was left untouched.
- Live UI integration remains unverified; only worker/session live calls were performed.
